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

#ifndef _ICLM_H_
#define _ICLM_H_

#include "oc_inverse_compositional.h"

namespace opencorr
{
	//this part of module is the implementation of
	//B. Chen & E. Jungstedt, Optics and Lasers in Engineering (2022) 151: 106930.
	//https://doi.org/10.1016/j.optlaseng.2021.106930

	class ICLM2D1 : public InverseCompositional2D
	{
	private:
		DampingParameter damping;

	public:
		ICLM2D1(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number);

		void setDamping(float lambda, float alpha, float beta);

		using InverseCompositional2D::compute;
		void compute(POI2D* poi) override;
	};

	class ICLM2D2 : public InverseCompositional2D
	{
	private:
		DampingParameter damping;

	public:
		ICLM2D2(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number);

		void setDamping(float lambda, float alpha, float beta);

		using InverseCompositional2D::compute;
		void compute(POI2D* poi) override;
	};

}//namespace opencorr

#endif //_ICLM_H_
