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

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>

#include "oc_cubic_bspline.h"
#include "oc_icgn_device.h"
#include "oc_icgn_device_shader.h"

namespace opencorr
{
	namespace
	{
		//as the shader has them
		struct Params
		{
			int32_t nx, ny, nz;
			uint32_t iterations;
			int32_t rx, ry, rz;
			float criterion;
			uint32_t first, count, masked;
			float least;
			int32_t tx, ty, tz;
			uint32_t pad;
		};

		struct Row
		{
			float x, y, z;
			float d[12];
			float zncc, iteration, convergence;
		};
	}

	ICGN3D1Device::ICGN3D1Device(std::shared_ptr<ComputeDevice> device, int subset_radius_x, int subset_radius_y, int subset_radius_z,
		float conv_criterion, float stop_condition, int thread_number)
		: device(std::move(device)), conv_criterion(conv_criterion), stop_condition(stop_condition)
	{
		this->subset_radius_x = subset_radius_x;
		this->subset_radius_y = subset_radius_y;
		this->subset_radius_z = subset_radius_z;
		this->thread_number = thread_number;
	}

	void ICGN3D1Device::prepare()
	{
		std::string why;
		if (!device->prepare(std::string(ICGN3D1_SHADER[0]) + ICGN3D1_SHADER[1], sizeof(Params), why))
		{
			throw why;
		}
		const int nx = ref_img->dim_x, ny = ref_img->dim_y, nz = ref_img->dim_z;
		const size_t voxels = (size_t)nx * ny * nz, others = (size_t)tar_img->dim_x * tar_img->dim_y * tar_img->dim_z;
		std::vector<uint32_t> bits(1, 0);
		if (valid_voxels != nullptr)
		{
			bits.assign((voxels + 31) / 32, 0);
			//a word may hold voxels of two slices, so the words are shared out, not the slices
#pragma omp parallel for num_threads(thread_number)
			for (int64_t word = 0; word < (int64_t)bits.size(); word++)
			{
				for (size_t i = (size_t)word * 32; i < std::min(voxels, (size_t)(word + 1) * 32); i++)
				{
					const int x = (int)(i % nx), y = (int)(i / nx % ny), z = (int)(i / nx / ny);
					bits[word] |= (uint32_t)valid_voxels->isValid(x, y, z) << (i % 32);
				}
			}
		}
		TricubicBspline spline(*tar_img);
		spline.prepare();
		if (!device->hold({ { ref_img->vol_mat[0][0], voxels * sizeof(float) }, { spline.filtered(), others * sizeof(float) },
			{ bits.data(), bits.size() * sizeof(uint32_t) } }, why))
		{
			throw why;
		}
	}

	void ICGN3D1Device::compute(std::vector<POI3D>& poi_queue)
	{
		//Shuffled: a refused point costs next to nothing, and after a stretch of them the next piece would
		//be far too long. But 64 neighbors at a time, since they read the same voxels.
		const size_t lot = 64, count = poi_queue.size();
		std::vector<uint32_t> lots((count + lot - 1) / lot), order;
		std::iota(lots.begin(), lots.end(), 0u);
		std::shuffle(lots.begin(), lots.end(), std::mt19937(1));
		order.reserve(count);
		for (uint32_t l : lots)
		{
			for (size_t i = l * lot; i < std::min(count, (l + 1) * lot); i++) order.push_back((uint32_t)i);
		}

		std::vector<Row> rows(count);
		for (size_t k = 0; k < count; k++)
		{
			const POI3D& poi = poi_queue[order[k]];
			Row& row = rows[k];
			row.x = poi.x;
			row.y = poi.y;
			row.z = poi.z;
			std::copy_n(poi.deformation.p, 12, row.d);
			row.zncc = poi.result.zncc;
			row.iteration = poi.result.iteration;
			row.convergence = poi.result.convergence;
		}
		Params params{ ref_img->dim_x, ref_img->dim_y, ref_img->dim_z, (uint32_t)stop_condition,
			subset_radius_x, subset_radius_y, subset_radius_z, conv_criterion, 0, 0, valid_voxels != nullptr, min_valid_share,
			tar_img->dim_x, tar_img->dim_y, tar_img->dim_z, 0 };
		std::string why;
		if (!device->run(rows.data(), count * sizeof(Row), (uint32_t)count, 1, [&](uint32_t first, uint32_t n) -> const void*
			{
				params.first = first;
				params.count = n;
				return &params;
			}, why))
		{
			throw why;
		}
		for (size_t k = 0; k < count; k++)
		{
			POI3D& poi = poi_queue[order[k]];
			const Row& row = rows[k];
			const bool refused = poi.result.zncc < 0 || row.zncc == (float)STATUS_INVALID_SUBSET_OR_GUESS
				|| row.zncc == (float)STATUS_TOO_FEW_VALID_PIXELS;
			poi.result.zncc = row.zncc;
			if (refused)
			{
				continue;
			}
			poi.subset_radius.x = subset_radius_x;
			poi.subset_radius.y = subset_radius_y;
			poi.subset_radius.z = subset_radius_z;
			if (row.zncc == (float)STATUS_HESSIAN_SINGULAR)
			{
				continue;
			}
			poi.result.u0 = poi.deformation.u;
			poi.result.v0 = poi.deformation.v;
			poi.result.w0 = poi.deformation.w;
			std::copy_n(row.d, 12, poi.deformation.p);
			poi.result.iteration = row.iteration;
			poi.result.convergence = row.convergence;
		}
	}

	void ICGN3D1Device::compute(POI3D* poi)
	{
		std::vector<POI3D> one(1, *poi);
		compute(one);
		*poi = one[0];
	}

}//namespace opencorr
