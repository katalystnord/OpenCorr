/*
 * This file is part of OpenCorr, an open source C++ library for
 * study and development of 2D, 3D/stereo and volumetric
 * digital image correlation.
 *
 * Copyright (C) 2021-2026, Zhenyu Jiang <zhenyujiang@scut.edu.cn>
 *
 * This Source Code Form is subject to the terms of the Mozilla
 * Public License v. 2.0. If a copy of the MPL was not distributed
 * with this file, You can obtain one from http://mozilla.org/MPL/2.0/.
 *
 * More information about OpenCorr can be found at https://www.opencorr.org/
 */

#pragma once

#ifndef _LOCAL_FIT_H_
#define _LOCAL_FIT_H_

#include <vector>

#include "oc_poi.h"

namespace opencorr
{
	//The displacement at `at`, and its first-order gradient there, as the plane fitted to the
	//displacements of `points` says; written into `fitted`, whose other members are left alone.
	//
	//Returns false if the points do not define a plane: too few, or all on a line (3D: in a
	//plane). `fitted` is then the smallest gradient that explains them, so nothing is claimed
	//in the direction they say nothing about. That is a sound place to start a solver from
	//and not a strain.
	bool fitDisplacement(const Point2D& at, const std::vector<POI2D>& points, DeformationVector2D& fitted);
	bool fitDisplacement(const Point3D& at, const std::vector<POI3D>& points, DeformationVector3D& fitted);

}//namespace opencorr

#endif //_LOCAL_FIT_H_
