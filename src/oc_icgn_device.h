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

#ifndef _ICGN_DEVICE_H_
#define _ICGN_DEVICE_H_

#include <memory>
#include <string>
#include <vector>

#include "oc_compute_device.h"
#include "oc_dic.h"

namespace opencorr
{
	//ICGN3D1 on a graphics card: the same refusals, status codes and stopping rule, and answers within
	//single precision of its own. Where a step ends within rounding of the stopping rule one of
	//them may take another. ICGN3D1 stays what this is held to.
	//
	//⚑ Whatever the device cannot do is thrown as a std::string, by prepare() or compute(), and leaves the
	//points as they were: whoever calls goes on with ICGN3D1.
	class ICGN3D1Device : public DVC
	{
	private:
		std::shared_ptr<ComputeDevice> device;
		float conv_criterion, stop_condition;

	public:
		ICGN3D1Device(std::shared_ptr<ComputeDevice> device, int subset_radius_x, int subset_radius_y, int subset_radius_z,
			float conv_criterion, float stop_condition, int thread_number);

		//hands the volumes and the mask over; the volumes given to setImages() are not looked at after that
		void prepare() override;

		//far better many at a time than few
		void compute(std::vector<POI3D>& poi_queue) override;
		void compute(POI3D* poi) override;
	};

}//namespace opencorr

#endif //_ICGN_DEVICE_H_
