/*
 * This file is part of OpenCorr, an open source C++ library for
 * study and development of 2D, 3D/stereo and volumetric
 * digital image correlation.
 *
 * Copyright (C) 2021-2025, Zhenyu Jiang <zhenyujiang@scut.edu.cn>
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one from http://mozilla.org/MPL/2.0/.
 *
 * More information about OpenCorr can be found at https://www.opencorr.org/
 */

#include <omp.h>

#include "oc_fftcc.h"
#include "oc_fourier.h"

namespace opencorr
{
	//The subsets are laid out row by row, x fastest, so the dimensions are given slowest first,
	//and it is x that the spectrum of a real image keeps half of. Until 2026-12-24 they were
	//given x first: right only where the radii are equal, and with (20, 12) not one of 160
	//displacements was.
	FFTCCBuffers::FFTCCBuffers(const std::vector<int>& dims) : dims(dims)
	{
		size_t size = 1;
		for (int dim : dims)
		{
			size *= dim;
		}
		const size_t half_size = size / dims.back() * (dims.back() / 2 + 1);

		ref_subset.resize(size);
		tar_subset.resize(size);
		zncc.resize(size);
		ref_freq.resize(half_size);
		tar_freq.resize(half_size);
	}

	void FFTCCBuffers::correlate()
	{
		fourier(dims, ref_subset.data(), ref_freq.data());
		fourier(dims, tar_subset.data(), tar_freq.data());

		//conj(ref) * tar, written out: std::complex's own product checks for infinities
		for (size_t n = 0; n < ref_freq.size(); n++)
		{
			const std::complex<float> a = ref_freq[n];
			const std::complex<float> b = tar_freq[n];
			ref_freq[n] = { a.real() * b.real() + a.imag() * b.imag(), a.real() * b.imag() - a.imag() * b.real() };
		}

		inverseFourier(dims, ref_freq.data(), zncc.data());
	}

	//FFT accelerated cross correlation 2D
	FFTCCBuffers& FFTCC2D::getInstance(int tid)
	{
		if (tid >= (int)instance_pool.size())
		{
			throw std::string("CPU thread ID over limit");
		}

		return instance_pool[tid];
	}

	FFTCC2D::FFTCC2D(int subset_radius_x, int subset_radius_y, int thread_number)
	{
		this->thread_number = thread_number;
		setSubset(subset_radius_x, subset_radius_y);
	}

	void FFTCC2D::setSubset(int radius_x, int radius_y)
	{
		DIC::setSubset(radius_x, radius_y);
		instance_pool.assign(thread_number, FFTCCBuffers({ 2 * subset_radius_y, 2 * subset_radius_x }));
	}

	FFTCC2D::~FFTCC2D() {}

	void FFTCC2D::prepare() {}

	void FFTCC2D::compute(POI2D* poi)
	{
		//set instance w.r.t. thread id 
		FFTCCBuffers& fftcc = getInstance(omp_get_thread_num());

		int subset_width = subset_radius_x * 2;
		int subset_height = subset_radius_y * 2;
		int subset_size = subset_width * subset_height;

		//set initial guess of displacement
		Point2D initial_displacement(poi->deformation.u, poi->deformation.v);

		//check if the position of POI is too close to the boundary
		if ((int)poi->x < subset_radius_x || (int)poi->x >= ref_img->width - subset_radius_x
			|| (int)poi->y < subset_radius_y || (int)poi->y >= ref_img->height - subset_radius_y
			|| int(poi->x + initial_displacement.x) < subset_radius_x || int(poi->x + initial_displacement.x) >= tar_img->width - subset_radius_x
			|| int(poi->y + initial_displacement.y) < subset_radius_y || int(poi->y + initial_displacement.y) >= tar_img->height - subset_radius_y)
		{
			return;
		}

		//initialize mean and norm in subsets
		float ref_mean = 0.f;
		float tar_mean = 0.f;
		float ref_norm = 0.f;
		float tar_norm = 0.f;

		//Issue #19: where the mask reaches this subset, only the pixels it keeps take part
		//-- in both subsets, at the same subset positions, with the means taken over them
		//and every other pixel zero after the zero-mean step, so it adds nothing to the
		//correlation. Otherwise what shows through a hole can outweigh the specimen and the
		//guess locks onto a background that did not move.
		std::vector<float> weight;
		int valid_count = subset_size;
		if (valid_pixels != nullptr)
		{
			weight.assign(subset_size, 1.f);
			//its subset is one pixel shorter to the right and below than the mask's
			Eigen::MatrixXf counts;
			valid_pixels->fillWeight((int)poi->x, (int)poi->y, subset_radius_x, subset_radius_y, counts);
			valid_count = 0;
			for (int r = 0; r < subset_height; r++)
			{
				for (int c = 0; c < subset_width; c++)
				{
					const bool ok = counts(r, c) != 0.f;
					weight[r * subset_width + c] = ok ? 1.f : 0.f;
					valid_count += ok ? 1 : 0;
				}
			}
			if (valid_count == 0)
			{
				return;
			}
			if (valid_count == subset_size)
			{
				weight.clear();
			}
		}
		const bool masked = !weight.empty();

		for (int r = 0; r < subset_height; r++)
		{
			for (int c = 0; c < subset_width; c++)
			{
				const float w = masked ? weight[r * subset_width + c] : 1.f;

				//fill reference subset
				Point2D ref_point(poi->x + c - subset_radius_x, poi->y + r - subset_radius_y);
				float value = ref_img->eg_mat((int)ref_point.y, (int)ref_point.x);
				fftcc.ref_subset[r * subset_width + c] = value;
				ref_mean += w * value;

				//fill the target subset with initial guess of displacement
				Point2D tar_point = ref_point + initial_displacement;
				value = tar_img->eg_mat((int)tar_point.y, (int)tar_point.x);
				fftcc.tar_subset[r * subset_width + c] = value;
				tar_mean += w * value;
			}
		}
		ref_mean /= valid_count;
		tar_mean /= valid_count;

		//zero-mean operation of gray-scale values in the two subsets
		for (int i = 0; i < subset_size; i++)
		{
			fftcc.ref_subset[i] -= ref_mean;
			fftcc.tar_subset[i] -= tar_mean;
			if (masked)
			{
				fftcc.ref_subset[i] *= weight[i];
				fftcc.tar_subset[i] *= weight[i];
			}
			ref_norm += fftcc.ref_subset[i] * fftcc.ref_subset[i];
			tar_norm += fftcc.tar_subset[i] * fftcc.tar_subset[i];
		}

		fftcc.correlate();

		//search for max ZCC
		float max_zncc = -2.f;
		int max_zncc_index = 0;
		for (int i = 0; i < subset_size; i++)
		{
			if (fftcc.zncc[i] > max_zncc)
			{
				max_zncc = fftcc.zncc[i];
				max_zncc_index = i;
			}
		}
		int local_displacement_u = max_zncc_index % subset_width;
		int local_displacement_v = max_zncc_index / subset_width;

		if (local_displacement_u > subset_radius_x)
		{
			local_displacement_u -= subset_width;
		}
		if (local_displacement_v > subset_radius_y)
		{
			local_displacement_v -= subset_height;
		}

		//store the final results
		poi->deformation.u = (float)local_displacement_u + initial_displacement.x;
		poi->deformation.v = (float)local_displacement_v + initial_displacement.y;

		poi->result.u0 = initial_displacement.x;
		poi->result.v0 = initial_displacement.y;
		poi->result.zncc = max_zncc / (sqrt(ref_norm * tar_norm) * subset_size); //convert ZCC to ZNCC
	}

	void FFTCC2D::compute(std::vector<POI2D>& poi_queue)
	{
		auto queue_length = poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i]);
		}
	}



	//FFT accelerated cross correlation 3D
	FFTCCBuffers& FFTCC3D::getInstance(int tid)
	{
		if (tid >= (int)instance_pool.size())
		{
			throw std::string("CPU thread ID over limit");
		}

		return instance_pool[tid];
	}

	FFTCC3D::FFTCC3D(int subset_radius_x, int subset_radius_y, int subset_radius_z, int thread_number)
	{
		this->subset_radius_x = subset_radius_x;
		this->subset_radius_y = subset_radius_y;
		this->subset_radius_z = subset_radius_z;
		this->thread_number = thread_number;

		setSubset(subset_radius_x, subset_radius_y, subset_radius_z);
	}

	void FFTCC3D::setSubset(int radius_x, int radius_y, int radius_z)
	{
		DVC::setSubset(radius_x, radius_y, radius_z);
		instance_pool.assign(thread_number, FFTCCBuffers({ 2 * subset_radius_z, 2 * subset_radius_y, 2 * subset_radius_x }));
	}

	FFTCC3D::~FFTCC3D() {}

	void FFTCC3D::prepare() {}

	void FFTCC3D::compute(POI3D* poi)
	{
		//set instance w.r.t. thread id 
		FFTCCBuffers& fftcc = getInstance(omp_get_thread_num());

		int subset_dim_x = subset_radius_x * 2;
		int subset_dim_y = subset_radius_y * 2;
		int subset_dim_z = subset_radius_z * 2;
		int subset_size = subset_dim_x * subset_dim_y * subset_dim_z;

		//set initial guess of displacement
		Point3D initial_displacement(poi->deformation.u, poi->deformation.v, poi->deformation.w);

		//both subsets have to lie in their volumes; false for a place that is not a number
		auto fits = [&](float x, float y, float z, const Image3D& image)
		{
			return x >= subset_radius_x && y >= subset_radius_y && z >= subset_radius_z
				&& x + subset_radius_x < image.dim_x && y + subset_radius_y < image.dim_y && z + subset_radius_z < image.dim_z;
		};
		if (!fits(poi->x, poi->y, poi->z, *ref_img)
			|| !fits(poi->x + initial_displacement.x, poi->y + initial_displacement.y, poi->z + initial_displacement.z, *tar_img))
		{
			poi->result.zncc = (float)STATUS_INVALID_SUBSET_OR_GUESS;
			return;
		}

		//initialize mean and norm in subsets
		float ref_mean = 0.f;
		float tar_mean = 0.f;
		float ref_norm = 0.f;
		float tar_norm = 0.f;

		//as in FFTCC2D: only what the mask keeps takes part, in both subsets
		std::vector<float> weight;
		int valid_count = subset_size;
		if (valid_voxels != nullptr)
		{
			weight.resize(subset_size);
			valid_count = 0;
			for (int row = 0; row < subset_dim_y * subset_dim_z; row++)
			{
				valid_count += valid_voxels->fillRow((int)poi->x - subset_radius_x, (int)poi->y + row % subset_dim_y - subset_radius_y,
					(int)poi->z + row / subset_dim_y - subset_radius_z, subset_dim_x, &weight[(size_t)row * subset_dim_x]);
			}
			if (valid_count == 0)
			{
				return;
			}
			if (valid_count == subset_size)
			{
				weight.clear();
			}
		}
		const bool masked = !weight.empty();

		for (int i = 0; i < subset_dim_z; i++)
		{
			for (int j = 0; j < subset_dim_y; j++)
			{
				for (int k = 0; k < subset_dim_x; k++)
				{
					const float w = masked ? weight[(i * subset_dim_y + j) * subset_dim_x + k] : 1.f;

					//fill the reference subset
					Point3D ref_point(poi->x + k - subset_radius_x, poi->y + j - subset_radius_y, poi->z + i - subset_radius_z);
					float value = ref_img->vol_mat[(int)ref_point.z][(int)ref_point.y][(int)ref_point.x];
					fftcc.ref_subset[(i * subset_dim_y + j) * subset_dim_x + k] = value;
					ref_mean += w * value;

					//fill the target subset with initial guess of displacement
					Point3D tar_point = ref_point + initial_displacement;
					value = tar_img->vol_mat[(int)tar_point.z][(int)tar_point.y][(int)tar_point.x];
					fftcc.tar_subset[(i * subset_dim_y + j) * subset_dim_x + k] = value;
					tar_mean += w * value;
				}
			}
		}
		ref_mean /= valid_count;
		tar_mean /= valid_count;

		//zero-mean operation of gray-scale values in the two subsets
		for (int i = 0; i < subset_size; i++)
		{
			fftcc.ref_subset[i] -= ref_mean;
			fftcc.tar_subset[i] -= tar_mean;
			if (masked)
			{
				fftcc.ref_subset[i] *= weight[i];
				fftcc.tar_subset[i] *= weight[i];
			}
			ref_norm += fftcc.ref_subset[i] * fftcc.ref_subset[i];
			tar_norm += fftcc.tar_subset[i] * fftcc.tar_subset[i];
		}

		fftcc.correlate();

		//search for max ZCC
		float max_zncc = -2.f;
		int max_zncc_index = 0;
		for (int i = 0; i < subset_size; i++)
		{
			if (fftcc.zncc[i] > max_zncc)
			{
				max_zncc = fftcc.zncc[i];
				max_zncc_index = i;
			}
		}
		int local_displacement_u = max_zncc_index % subset_dim_x;
		int local_displacement_v = (max_zncc_index / subset_dim_x) % subset_dim_y;
		int local_displacement_w = max_zncc_index / (subset_dim_x * subset_dim_y);

		if (local_displacement_u > subset_radius_x)
		{
			local_displacement_u -= subset_dim_x;
		}
		if (local_displacement_v > subset_radius_y)
		{
			local_displacement_v -= subset_dim_y;
		}
		if (local_displacement_w > subset_radius_z)
		{
			local_displacement_w -= subset_dim_z;
		}

		//store the final results
		poi->deformation.u = (float)local_displacement_u + initial_displacement.x;
		poi->deformation.v = (float)local_displacement_v + initial_displacement.y;
		poi->deformation.w = (float)local_displacement_w + initial_displacement.z;

		poi->result.u0 = initial_displacement.x;
		poi->result.v0 = initial_displacement.y;
		poi->result.w0 = initial_displacement.z;
		poi->result.zncc = max_zncc / (sqrt(ref_norm * tar_norm) * subset_size); //convert ZCC to ZNCC
	}

	void FFTCC3D::compute(std::vector<POI3D>& poi_queue)
	{
		auto queue_length = poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i]);
		}
	}

}//namespace opencorr