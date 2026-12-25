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

#include "oc_iclm.h"
#include "oc_inverse_compositional_body.h"

namespace opencorr
{
	ICLM2D1::ICLM2D1(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number)
		: InverseCompositional2D(subset_radius_x, subset_radius_y, conv_criterion, stop_condition, thread_number) {}

	void ICLM2D1::compute(POI2D* poi)
	{
		solve<Affine2D>(poi, Point2D(0.f, 0.f), &damping);
	}

	void ICLM2D1::setDamping(float lambda, float alpha, float beta)
	{
		damping.lambda = lambda;
		damping.alpha = alpha;
		damping.beta = beta;
	}

	ICLM2D2::ICLM2D2(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number)
		: InverseCompositional2D(subset_radius_x, subset_radius_y, conv_criterion, stop_condition, thread_number) {}

	void ICLM2D2::compute(POI2D* poi)
	{
		solve<Quadratic2D>(poi, Point2D(0.f, 0.f), &damping);
	}

	void ICLM2D2::setDamping(float lambda, float alpha, float beta)
	{
		damping.lambda = lambda;
		damping.alpha = alpha;
		damping.beta = beta;
	}

}//namespace opencorr
