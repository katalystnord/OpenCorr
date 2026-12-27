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

//Compiled twice: for any x86-64, and for one with AVX2 and FMA, which takes eight at a time.
//Which of the two is asked of the processor when the program runs. The last digits differ
//between them. OPENCORR_BODY is the loop itself, OPENCORR_WIDE the second copy of it, and a
//function that is called picks by wideLoops().
#if (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(OPENCORR_NO_WIDE)
#define OPENCORR_HAS_WIDE 1
#define OPENCORR_WIDE __attribute__((target("avx2,fma")))
#define OPENCORR_BODY inline __attribute__((always_inline))
#else
#define OPENCORR_HAS_WIDE 0
#define OPENCORR_WIDE
#define OPENCORR_BODY inline
#endif

namespace opencorr
{
	inline bool wideLoops()
	{
#if OPENCORR_HAS_WIDE
		static const bool wide = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
		return wide;
#else
		return false;
#endif
	}

	//sum[k] = the sum of p * q * x^k over a row of n, for k from 0 to `degree`, 4 at most
	void rowMoments(const float* p, const float* q, const float* x, int n, int degree, float sum[]);

	//Takes the mean off and returns the norm of what is left. With a weight of 0 or 1 for
	//each, the mean is that of the `valid` samples it keeps, and the others become 0.
	float zeroMeanNorm(float* samples, const float* weight, int size, int valid);

	//samples = samples * scale - other; returns the sum of the squares
	float subtractScaled(float* samples, float scale, const float* other, int size);

}//namespace opencorr

#endif //_SUBSET_KERNELS_H_
