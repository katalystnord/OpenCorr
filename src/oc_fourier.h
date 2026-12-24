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

#ifndef _FOURIER_H_
#define _FOURIER_H_

#include <complex>
#include <vector>

namespace opencorr
{
	//Discrete Fourier transforms of two and three dimensional arrays, by pocketfft
	//(deps/pocketfft, BSD). They were FFTW's until 2026-12-25, which is under the GPL: every
	//program linked with this library was then under it as well.
	//
	//The dimensions are given slowest first, as the array lies in memory. The spectrum of a
	//real array holds half of the last one, dims.back() / 2 + 1. None is scaled: there and
	//back again multiplies by the number of elements. Safe to call from many threads.
	void fourier(const std::vector<int>& dims, const float* real, std::complex<float>* half_spectrum);
	void inverseFourier(const std::vector<int>& dims, const std::complex<float>* half_spectrum, float* real);
	void fourierInPlace(const std::vector<int>& dims, std::complex<float>* data, bool forward);

}//namespace opencorr

#endif //_FOURIER_H_
