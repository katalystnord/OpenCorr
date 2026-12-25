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

#include "oc_subset_kernels.h"

#include <cmath>

namespace opencorr
{
	OPENCORR_WIDE void rowMoments(const float* p, const float* q, const float* x, int n, int degree, float sum[])
	{
		float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f;
		if (degree == 1)
		{
#pragma omp simd reduction(+:s0, s1)
			for (int i = 0; i < n; i++)
			{
				const float product = p[i] * q[i];
				s0 += product;
				s1 += product * x[i];
			}
		}
		else if (degree == 2)
		{
#pragma omp simd reduction(+:s0, s1, s2)
			for (int i = 0; i < n; i++)
			{
				const float product = p[i] * q[i], once = product * x[i];
				s0 += product;
				s1 += once;
				s2 += once * x[i];
			}
		}
		else
		{
#pragma omp simd reduction(+:s0, s1, s2, s3, s4)
			for (int i = 0; i < n; i++)
			{
				const float product = p[i] * q[i], once = product * x[i], square = x[i] * x[i];
				s0 += product;
				s1 += once;
				s2 += product * square;
				s3 += once * square;
				s4 += product * square * square;
			}
		}
		const float all[5] = { s0, s1, s2, s3, s4 };
		for (int k = 0; k <= degree; k++) sum[k] = all[k];
	}

	OPENCORR_WIDE float zeroMeanNorm(float* samples, const float* weight, int size, int valid)
	{
		float mean = 0.f, squares = 0.f;
		if (weight == nullptr)
		{
#pragma omp simd reduction(+:mean)
			for (int i = 0; i < size; i++) mean += samples[i];
			mean /= (float)size;
#pragma omp simd reduction(+:squares)
			for (int i = 0; i < size; i++)
			{
				samples[i] -= mean;
				squares += samples[i] * samples[i];
			}
		}
		else
		{
#pragma omp simd reduction(+:mean)
			for (int i = 0; i < size; i++) mean += samples[i] * weight[i];
			mean /= (float)valid;
#pragma omp simd reduction(+:squares)
			for (int i = 0; i < size; i++)
			{
				samples[i] = (samples[i] - mean) * weight[i];
				squares += samples[i] * samples[i];
			}
		}
		return std::sqrt(squares);
	}

	OPENCORR_WIDE float subtractScaled(float* samples, float scale, const float* other, int size)
	{
		float squares = 0.f;
#pragma omp simd reduction(+:squares)
		for (int i = 0; i < size; i++)
		{
			samples[i] = samples[i] * scale - other[i];
			squares += samples[i] * samples[i];
		}
		return squares;
	}

}//namespace opencorr
