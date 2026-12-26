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

#include "oc_icgn.h"
#include "oc_inverse_compositional_body.h"

namespace opencorr
{
	ICGN2D1::ICGN2D1(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number)
		: InverseCompositional2D(subset_radius_x, subset_radius_y, conv_criterion, stop_condition, thread_number) {}

	void ICGN2D1::compute(POI2D* poi)
	{
		solve<Affine2D>(poi, Point2D(0.f, 0.f), nullptr);
	}

	void ICGN2D1::compute(POI2D* poi, Point2D& center_offset)
	{
		solve<Affine2D>(poi, center_offset, nullptr);
	}

	void ICGN2D1::compute(std::vector<POI2D>& poi_queue, std::vector<Point2D>& center_offset_queue)
	{
		const int queue_length = (int)poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i], center_offset_queue[i]);
		}
	}

	ICGN2D2::ICGN2D2(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number)
		: InverseCompositional2D(subset_radius_x, subset_radius_y, conv_criterion, stop_condition, thread_number) {}

	void ICGN2D2::compute(POI2D* poi)
	{
		solve<Quadratic2D>(poi, Point2D(0.f, 0.f), nullptr);
	}

	void ICGN2D2::compute(POI2D* poi, Point2D& center_offset)
	{
		solve<Quadratic2D>(poi, center_offset, nullptr);
	}

	void ICGN2D2::compute(std::vector<POI2D>& poi_queue, std::vector<Point2D>& center_offset_queue)
	{
		const int queue_length = (int)poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i], center_offset_queue[i]);
		}
	}

	ICGN3D1::ICGN3D1(int subset_radius_x, int subset_radius_y, int subset_radius_z, float conv_criterion, float stop_condition, int thread_number)
		: conv_criterion(conv_criterion), stop_condition(stop_condition), pool(thread_number)
	{
		this->subset_radius_x = subset_radius_x;
		this->subset_radius_y = subset_radius_y;
		this->subset_radius_z = subset_radius_z;
		this->thread_number = thread_number;
	}

	void ICGN3D1::setIteration(float conv_criterion, float stop_condition)
	{
		this->conv_criterion = conv_criterion;
		this->stop_condition = stop_condition;
	}

	void ICGN3D1::setIteration(POI3D* poi)
	{
		conv_criterion = poi->result.convergence;
		stop_condition = (int)poi->result.iteration;
	}

	void ICGN3D1::prepareRef()
	{
		//nothing: compute() works out the slopes of each cube, at no cost that could be
		//measured. Kept for the whole volume they took three times the memory of the volume.
	}

	void ICGN3D1::prepareTar()
	{
		tar_interp = std::make_unique<TricubicBspline>(*tar_img);
		tar_interp->prepare();
	}

	void ICGN3D1::prepare()
	{
		prepareRef();
		prepareTar();
	}

	//The slopes of the reference along a row of n voxels, as Gradient3D4 gives them: 0 along a
	//direction whose two neighbors on either side are not all in the volume.
	static void slopes(const Image3D& image, int x, int y, int z, int n, float* along_x, float* along_y, float* along_z)
	{
		const float near = 8.f / 12.f, far = 1.f / 12.f;
		const float* const row = image.vol_mat[z][y];
		for (int i = 0; i < n; i++)
		{
			const int at = x + i;
			along_x[i] = at < 2 || at >= image.dim_x - 2 ? 0.f
				: near * (row[at + 1] - row[at - 1]) - far * (row[at + 2] - row[at - 2]);
		}
		auto across = [&](bool inside, float*** volume, int dy, int dz, float* out)
		{
			if (!inside)
			{
				std::fill_n(out, n, 0.f);
				return;
			}
			const float *b2 = volume[z - 2 * dz][y - 2 * dy] + x, *b1 = volume[z - dz][y - dy] + x;
			const float *a1 = volume[z + dz][y + dy] + x, *a2 = volume[z + 2 * dz][y + 2 * dy] + x;
			for (int i = 0; i < n; i++) out[i] = near * (a1[i] - b1[i]) - far * (a2[i] - b2[i]);
		};
		across(y >= 2 && y < image.dim_y - 2, image.vol_mat, 1, 0, along_y);
		across(z >= 2 && z < image.dim_z - 2, image.vol_mat, 0, 1, along_z);
	}

	void ICGN3D1::compute(POI3D* poi)
	{
		InverseCompositionalWork& work = pool.mine();
		SubsetGrid grid;
		grid.radius_x = subset_radius_x;
		grid.radius_y = subset_radius_y;
		grid.radius_z = subset_radius_z;

		if ((poi->x - grid.radius_x) < 0 || (poi->y - grid.radius_y) < 0 || (poi->z - grid.radius_z) < 0
			|| (poi->x + grid.radius_x) > (ref_img->dim_x - 1) || (poi->y + grid.radius_y) > (ref_img->dim_y - 1) || (poi->z + grid.radius_z) > (ref_img->dim_z - 1)
			|| fabs(poi->deformation.u) >= ref_img->dim_x || fabs(poi->deformation.v) >= ref_img->dim_y || fabs(poi->deformation.w) >= ref_img->dim_z
			|| poi->result.zncc < 0 || std::isnan(poi->deformation.u) || std::isnan(poi->deformation.v) || std::isnan(poi->deformation.w))
		{
			poi->result.zncc = poi->result.zncc >= 0 ? (float)STATUS_INVALID_SUBSET_OR_GUESS : poi->result.zncc;
			return;
		}

		//The reference is read voxel by voxel, so a point between voxels is measured at the voxel
		//it falls in, and the answer carried to the point by its own gradient. Warping the target
		//from the point itself, as this did, put the answer wrong by the fraction.
		const int left = (int)poi->x - grid.radius_x, top = (int)poi->y - grid.radius_y, front = (int)poi->z - grid.radius_z;
		const Point3D voxel((float)(int)poi->x, (float)(int)poi->y, (float)(int)poi->z);
		const Point3D off(poi->x - voxel.x, poi->y - voxel.y, poi->z - voxel.z);

		const int columns = grid.columns(), rows = grid.rows();
		int valid = grid.size();
		if (valid_voxels != nullptr)
		{
			valid = valid_voxels->validCount((int)voxel.x, (int)voxel.y, (int)voxel.z, grid.radius_x, grid.radius_y, grid.radius_z);
			if ((float)valid < min_valid_share * (float)grid.size())
			{
				poi->result.zncc = (float)STATUS_TOO_FEW_VALID_PIXELS;
				return;
			}
		}
		const bool masked = valid < grid.size();

		work.resize(columns, rows, 3);
		for (int c = 0; c < columns; c++) work.along[c] = (float)(c - grid.radius_x);
		for (int row = 0; row < rows; row++)
		{
			const int y = top + row % (2 * grid.radius_y + 1), z = front + row / (2 * grid.radius_y + 1);
			const size_t start = (size_t)row * columns;
			std::copy_n(&ref_img->vol_mat[z][y][left], columns, &work.ref[start]);
			slopes(*ref_img, left, y, z, columns, &work.gradient[0][start], &work.gradient[1][start], &work.gradient[2][start]);
			if (masked)
			{
				valid_voxels->fillRow(left, y, z, columns, &work.weight[start]);
				for (int a = 0; a < 3; a++)
				{
					for (int c = 0; c < columns; c++) work.gradient[a][start + c] *= work.weight[start + c];
				}
			}
		}
		const float* weight = masked ? work.weight.data() : nullptr;
		const float ref_norm = zeroMeanNorm(work.ref.data(), weight, grid.size(), valid);

		GaussNewton<Affine3D> steps;
		if (!invertHessian(shapeHessian<Affine3D>(work, grid), steps.inverse))
		{
			poi->subset_radius.x = grid.radius_x;
			poi->subset_radius.y = grid.radius_y;
			poi->subset_radius.z = grid.radius_z;
			poi->result.zncc = (float)STATUS_HESSIAN_SINGULAR;
			return;
		}

		const DeformationVector3D guess = poi->deformation;
		Deformation3D1 current(guess.u - guess.ux * off.x - guess.uy * off.y - guess.uz * off.z, guess.ux, guess.uy, guess.uz,
			guess.v - guess.vx * off.x - guess.vy * off.y - guess.vz * off.z, guess.vx, guess.vy, guess.vz,
			guess.w - guess.wx * off.x - guess.wy * off.y - guess.wz * off.z, guess.wx, guess.wy, guess.wz);
		const InverseCompositionalRun run = iterate<Affine3D>(work, grid, weight, valid, ref_norm, *tar_interp, voxel, current, steps, conv_criterion, stop_condition);
		if (run.status == STATUS_INVALID_SUBSET_OR_GUESS)
		{
			poi->result.zncc = run.status;
			return;
		}

		DeformationVector3D& d = poi->deformation;
		d.u = current.u + current.ux * off.x + current.uy * off.y + current.uz * off.z;
		d.ux = current.ux; d.uy = current.uy; d.uz = current.uz;
		d.v = current.v + current.vx * off.x + current.vy * off.y + current.vz * off.z;
		d.vx = current.vx; d.vy = current.vy; d.vz = current.vz;
		d.w = current.w + current.wx * off.x + current.wy * off.y + current.wz * off.z;
		d.wx = current.wx; d.wy = current.wy; d.wz = current.wz;

		poi->result.u0 = guess.u;
		poi->result.v0 = guess.v;
		poi->result.w0 = guess.w;
		report(poi, run);
		poi->subset_radius.x = grid.radius_x;
		poi->subset_radius.y = grid.radius_y;
		poi->subset_radius.z = grid.radius_z;
		if (std::isnan(poi->result.zncc) || std::isnan(d.u) || std::isnan(d.v) || std::isnan(d.w))
		{
			d.u = poi->result.u0;
			d.v = poi->result.v0;
			d.w = poi->result.w0;
			poi->result.zncc = (float)STATUS_NAN_IN_RESULT;
		}
	}

	void ICGN3D1::compute(std::vector<POI3D>& poi_queue)
	{
		auto queue_length = poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i]);
		}
	}

}//namespace opencorr