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

//what it works out for a length is kept, or every transform would work it out again
#define POCKETFFT_CACHE_SIZE 16
//the callers are the threads
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"

#include "oc_fourier.h"

namespace opencorr
{
	namespace
	{
		struct Layout
		{
			pocketfft::shape_t shape;
			pocketfft::shape_t axes;
			pocketfft::stride_t real;     //bytes from one element to the next, per dimension
			pocketfft::stride_t complex;  //the same for an array with this last dimension
		};

		Layout layoutOf(const std::vector<int>& dims, int last_complex)
		{
			const size_t n = dims.size();
			Layout layout{ pocketfft::shape_t(dims.begin(), dims.end()), pocketfft::shape_t(n),
				pocketfft::stride_t(n), pocketfft::stride_t(n) };
			ptrdiff_t real = sizeof(float);
			ptrdiff_t complex = sizeof(std::complex<float>);
			for (size_t i = n; i-- > 0;)
			{
				layout.axes[i] = i;
				layout.real[i] = real;
				layout.complex[i] = complex;
				real *= dims[i];
				complex *= i + 1 == n ? last_complex : dims[i];
			}
			return layout;
		}
	}

	void fourier(const std::vector<int>& dims, const float* real, std::complex<float>* half_spectrum)
	{
		const Layout layout = layoutOf(dims, dims.back() / 2 + 1);
		pocketfft::r2c(layout.shape, layout.real, layout.complex, layout.axes, pocketfft::FORWARD, real, half_spectrum, 1.f);
	}

	void inverseFourier(const std::vector<int>& dims, const std::complex<float>* half_spectrum, float* real)
	{
		const Layout layout = layoutOf(dims, dims.back() / 2 + 1);
		pocketfft::c2r(layout.shape, layout.complex, layout.real, layout.axes, pocketfft::BACKWARD, half_spectrum, real, 1.f);
	}

	void fourierInPlace(const std::vector<int>& dims, std::complex<float>* data, bool forward)
	{
		const Layout layout = layoutOf(dims, dims.back());
		pocketfft::c2c(layout.shape, layout.complex, layout.complex, layout.axes, forward, data, data, 1.f);
	}

}//namespace opencorr
