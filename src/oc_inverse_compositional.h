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

#pragma once

#ifndef _INVERSE_COMPOSITIONAL_H_
#define _INVERSE_COMPOSITIONAL_H_

#include <memory>
#include <vector>

#include "oc_cubic_bspline.h"
#include "oc_dic.h"
#include "oc_gradient.h"

namespace opencorr
{
	//The inverse compositional solvers, ICGN and IC-LM, of either order and in two directions
	//or three, are one solver: oc_inverse_compositional_body.h. This is what the classes
	//that name them have in common.

	//What one thread works in: a subset, row by row, sized for each point as it comes.
	struct InverseCompositionalWork
	{
		std::vector<float> ref, tar; //less their mean; `tar` then becomes what is left over
		std::vector<float> gradient[3]; //of the reference
		std::vector<float> weight; //0 or 1, where a mask reaches the subset
		std::vector<float> along; //x of each column, from the point

		void resize(int columns, int rows, int directions);
	};

	struct InverseCompositionalPool
	{
		explicit InverseCompositionalPool(int thread_number);
		InverseCompositionalWork& mine(); //that of the calling thread

	private:
		std::vector<std::unique_ptr<InverseCompositionalWork>> works;
	};

	struct DampingParameter
	{
		float lambda = 100.f;
		float alpha = 0.1f;
		float beta = 10.f;
	};

	class InverseCompositional2D : public DIC, public SplittablePrepare2D, public GradientPopulatingSolver2D
	{
	public:
		void setIteration(float conv_criterion, float stop_condition);
		void setIteration(POI2D* poi);

		void prepareRef() override; //calculate gradient maps of ref image
		void prepareTar() override; //take the values of tar image to interpolate between
		void prepare() override;

		void compute(POI2D* poi) override = 0;
		void compute(std::vector<POI2D>& poi_queue) override;

	protected:
		InverseCompositional2D(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number);

		//`damping` null for ICGN
		template <class Shape>
		void solve(POI2D* poi, const Point2D& center_offset, const DampingParameter* damping);

		std::unique_ptr<BicubicBspline> tar_interp;
		std::unique_ptr<Gradient2D4> ref_gradient;
		float conv_criterion; //convergence criterion: norm of maximum deformation increment in subset
		float stop_condition; //stop condition: max iteration
		InverseCompositionalPool pool;
	};

}//namespace opencorr

#endif //_INVERSE_COMPOSITIONAL_H_
