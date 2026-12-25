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
#include <vector>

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

	//Fills `samples`, rows by y, from `image` where the deformation puts each pixel of the
	//subset around `center`. Returns false, with the subset partly filled, if a pixel that
	//counts falls off the image: a sample there is no gray value, and blended in as one was up
	//to 0.31 px wrong with nothing to show it. `weight` says which pixels count, nullptr for
	//all; one that does not may fall anywhere and is left at zero.
	template <class Image, class Deformation>
	bool sampleWarped(Eigen::MatrixXf& samples, const Point2D& center, const Image& image, const Deformation& deformation, const Eigen::MatrixXf* weight)
	{
		const int rows = (int)samples.rows(), columns = (int)samples.cols();
		static thread_local std::vector<float> work;
		work.resize((size_t)3 * columns);
		float *along = work.data(), *out = along + columns, *counts = out + columns;
		for (int c = 0; c < columns; c++) along[c] = (float)(c - columns / 2);
		for (int r = 0; r < rows; r++)
		{
			if (weight != nullptr)
			{
				for (int c = 0; c < columns; c++) counts[c] = (*weight)(r, c);
			}
			if (!image.sampleRow(deformation.row(center, (float)(r - rows / 2)), along, columns, weight ? counts : nullptr, out))
			{
				return false;
			}
			for (int c = 0; c < columns; c++) samples(r, c) = out[c];
		}
		return true;
	}

	//The same into a target subset; `mask` is the reference subset whose weight counts.
	template <class Image, class Deformation>
	bool sampleWarped(Subset2D& subset, const Image& image, const Deformation& deformation, const Subset2D* mask = nullptr)
	{
		return sampleWarped(subset.eg_mat, subset.center, image, deformation, mask ? &mask->weight : nullptr);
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