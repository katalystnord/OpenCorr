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

#ifndef _ICGN_H_
#define _ICGN_H_

#include "oc_inverse_compositional.h"

namespace opencorr
{
	//this part of module is the implementation of
	//Z. Jiang et al, Optics and Lasers in Engineering (2015) 65: 93-102.
	//https://doi.org/10.1016/j.optlaseng.2014.06.011

	class ICGN2D1 : public InverseCompositional2D
	{
	public:
		ICGN2D1(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number);

		using InverseCompositional2D::compute;
		void compute(POI2D* poi) override;

		//this part of module is the implementation of
		//Y. Zhou et al, Optics and Lasers in Engineering (2014) 55: 5-11.
		//https://doi.org/10.1016/j.optlaseng.2013.10.014

		void compute(POI2D* poi, Point2D& center_offset);
		void compute(std::vector<POI2D>& poi_queue, std::vector<Point2D>& center_offset_queue);
	};

	//this part of module is the implementation of
	//Y. Gao et al, Optics and Lasers in Engineering (2015) 65: 73-80.
	//https://doi.org/10.1016/j.optlaseng.2014.05.013

	class ICGN2D2 : public InverseCompositional2D
	{
	public:
		ICGN2D2(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number);

		using InverseCompositional2D::compute;
		void compute(POI2D* poi) override;

		//as ICGN2D1's
		void compute(POI2D* poi, Point2D& center_offset);
		void compute(std::vector<POI2D>& poi_queue, std::vector<Point2D>& center_offset_queue);
	};

	//the 3D part of module is the implementation of
	//J. Yang et al, Optics and Lasers in Engineering (2021) 136: 106323.
	//https://doi.org/10.1016/j.optlaseng.2020.106323

	class ICGN3D1 : public DVC
	{
	private:
		std::unique_ptr<TricubicBspline> tar_interp; //interpolation for generating target subset during iteration
		std::unique_ptr<Gradient3D4> ref_gradient; //gradient for calculating Hessian matrix of reference subset

		float conv_criterion; //convergence criterion: norm of maximum displacement increment in subset
		float stop_condition; //stop condition: max iteration
		InverseCompositionalPool pool;

	public:
		ICGN3D1(int subset_radius_x, int subset_radius_y, int subset_radius_z, float conv_criterion, float stop_condition, int thread_number);

		void prepareRef(); //calculate gradient matrices of ref image
		void prepareTar(); //calculate interpolation coefficient matrix of tar image
		void prepare() override;

		void compute(POI3D* poi) override;
		void compute(std::vector<POI3D>& poi_queue) override;

		void setIteration(float conv_criterion, float stop_condition);
		void setIteration(POI3D* poi);
	};

}//namespace opencorr

#endif //_ICGN_H_
