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

/*
 * Portions of this file are ported from DICe (dicengine/dice), BSD-3-Clause.
 * See THIRD-PARTY-LICENSES.md for the required copyright notice, list of
 * conditions, and disclaimer.
 */

#pragma once

#ifndef _SUBSET_H_
#define _SUBSET_H_

#include <memory>
#include <set>
#include <utility>

#include "oc_image.h"
#include "oc_interpolation.h"
#include "oc_point.h"

namespace opencorr
{
	class ValidPixelMask2D;

	class Subset2D
	{
	public:
		Point2D center;
		int radius_x, radius_y;
		int height, width;
		int size;

		Eigen::MatrixXf eg_mat;

		Subset2D(Point2D center, int radius_x, int radius_y);
		~Subset2D() = default;

		void fill(Image2D* image);
		float zeroMeanNorm();

		//Issue #19: which of this subset's pixels count, as a 0/1 weight filled from a
		//ValidPixelMask2D at the subset's current centre. Returns the valid count, also
		//kept in valid_count. Empty until filled.
		Eigen::MatrixXf weight;
		int valid_count = 0;
		int fillWeight(const ValidPixelMask2D& mask);

		//zeroMeanNorm() over the pixels `weight` keeps: the mean is taken over those
		//pixels alone, and every other pixel is set to zero, so it drops out of any sum
		//the subset later takes part in. `weight` is passed rather than read from this
		//subset because a target subset is masked by its REFERENCE subset's weight.
		float maskedZeroMeanNorm(const Eigen::MatrixXf& weight, int valid_count);

		//Dynamic obstruction/occlusion masking, ported from DICe's
		//Subset::turn_off_obstructed_pixels()/turn_on_previously_obstructed_pixels()/
		//is_obstructed_pixel() concept (dicengine/dice, src/base/DICe_Subset.h/.cpp,
		//BSD-3-Clause) -- issue #14. Coordinates are GLOBAL image pixel coordinates, not
		//subset-local: obstruction (a grip, tab, fixture, or off-plane object crossing the
		//field of view) is a property of the scene at the current frame, shared by every
		//subset/POI that happens to overlap it, not a per-subset-local concept -- matching
		//how DICe's own obstructed-pixel set works. Stored behind a shared_ptr (default:
		//each instance gets its own independent, empty set, exactly like a plain member)
		//so that callers can opt into sharing one live mask across multiple Subset2D
		//instances via shareObstructionMaskFrom() below, matching that documented
		//scene-wide semantics instead of requiring every subset/POI overlapping an
		//obstruction to be marked individually.
		//
		//Scope note -- this set is still data only: the solvers do not read it. What they do
		//read, since issue #19, is a ValidPixelMask2D (oc_mask.h) set on the solver, which
		//a caller can build from the same pixels; a solver's subsets are its own, so an
		//obstruction marked on one of them could never reach it anyway.
		void markObstructed(int x, int y);
		void clearObstructed(int x, int y);
		void clearAllObstructed();
		bool isObstructed(int x, int y) const;

		//use the same live obstruction mask as source, instead of this instance's own
		//independent one -- marking/clearing a pixel through either instance (or any other
		//instance sharing the same mask) is then visible through all of them
		void shareObstructionMaskFrom(const Subset2D& source);

	private:
		std::shared_ptr<std::set<std::pair<int, int>>> obstructed_pixels = std::make_shared<std::set<std::pair<int, int>>>();
	};

	//true if the whole subset around `center` lies in an image of this size. False for a
	//center that is not a number.
	bool subsetFits(const Point2D& center, int radius_x, int radius_y, int width, int height);

	//Fills `subset` from `image` where the deformation puts each of its pixels. The one place
	//where a sample off the image is recognized, so that no solver blends the interpolator's
	//OUT_OF_BOUNDS in as if it were a gray value; that was done in seven places and was wrong
	//in several of them, up to 0.31 px with nothing to show it.
	//
	//Returns false, with the subset partly filled, if a pixel that counts falls off the image.
	//`mask` is the reference subset whose weight says which pixels count, nullptr for all; a
	//pixel that does not count may fall anywhere and is left at zero.
	//
	//⚑ Compared for EQUALITY with the sentinel, never "is it negative": a bicubic B-spline
	//undershoots beside a sharp edge, which is what a speckle dot is. Measured on a synthetic
	//speckle image, 48 of 18281 good samples were negative, down to -8.02, and that test
	//refused 157 of 209 good points.
	template <class Deformation>
	bool sampleWarped(Subset2D& subset, Interpolation2D& image, Deformation& deformation, const Subset2D* mask = nullptr)
	{
		Point2D local_coor, warped_coor, global_coor;
		for (int r = 0; r < subset.height; r++)
		{
			for (int c = 0; c < subset.width; c++)
			{
				if (mask != nullptr && mask->weight(r, c) == 0.f)
				{
					subset.eg_mat(r, c) = 0.f;
					continue;
				}
				local_coor.x = c - subset.radius_x;
				local_coor.y = r - subset.radius_y;
				warped_coor = deformation.warp(local_coor);
				global_coor = subset.center + warped_coor;
				const float sample = image.compute(global_coor);
				if (sample == Interpolation2D::OUT_OF_BOUNDS)
				{
					return false;
				}
				subset.eg_mat(r, c) = sample;
			}
		}
		return true;
	}

	class Subset3D
	{
	public:
		Point3D center;
		int radius_x, radius_y, radius_z;
		int dim_x, dim_y, dim_z;
		int size;

		float*** vol_mat = nullptr;

		Subset3D(Point3D center, int radius_x, int radius_y, int radius_z);
		~Subset3D();

		void fill(Image3D* image);
		float zeroMeanNorm();
	};

}//namespace opencorr

#endif //_SUBSET_H_