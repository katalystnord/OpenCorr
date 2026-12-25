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

#ifndef _SUBSET_KERNELS_H_
#define _SUBSET_KERNELS_H_

//The loops over the samples of a subset, on plain arrays so that several samples are taken
//at a time. Nearly all of the solvers' time is spent here and in BicubicBspline::sampleRow()
//and TricubicBspline::sampleRow().

//Compiled twice where the compiler and the system can choose when the program is loaded:
//for any x86-64, and for one with AVX2 and FMA, which takes eight at a time. The last
//digits differ between the two. Not with the address sanitizer, which is not ready yet when
//that choice is made.
#if defined(__x86_64__) && defined(__linux__) && __GNUC__ >= 12 && !defined(__clang__) && !defined(__SANITIZE_ADDRESS__)
#define OPENCORR_WIDE __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define OPENCORR_WIDE
#endif

namespace opencorr
{
	//sum[k] = the sum of p * q * x^k over a row of n, for k from 0 to `degree`, 4 at most
	void rowMoments(const float* p, const float* q, const float* x, int n, int degree, float sum[]);

	//Takes the mean off and returns the norm of what is left. With a weight of 0 or 1 for
	//each, the mean is that of the `valid` samples it keeps, and the others become 0.
	float zeroMeanNorm(float* samples, const float* weight, int size, int valid);

	//samples = samples * scale - other; returns the sum of the squares
	float subtractScaled(float* samples, float scale, const float* other, int size);

}//namespace opencorr

#endif //_SUBSET_KERNELS_H_
