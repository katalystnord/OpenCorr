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

/*
 * Portions of this file are ported from DICe (dicengine/dice), BSD-3-Clause.
 * See THIRD-PARTY-LICENSES.md for the required copyright notice, list of
 * conditions, and disclaimer.
 */

#include <cmath>

#include "oc_fourier.h"
#include "oc_phase_correlation.h"

namespace opencorr
{
	PhaseCorrelation2D::PhaseCorrelation2D(int width, int height)
		: width(width), height(height), hamming_window(true)
	{
		//fillWindowed()'s Hamming window divides by (width-1)/(height-1); a single-row or
		//single-column image would divide by zero
		if (width <= 1 || height <= 1)
		{
			throw std::string("PhaseCorrelation2D::PhaseCorrelation2D(): width and height must both be > 1");
		}

		const size_t size = (size_t)width * height;
		buf_a.resize(size);
		buf_b.resize(size);
		buf_result.resize(size);
	}

	PhaseCorrelation2D::~PhaseCorrelation2D() {}

	bool PhaseCorrelation2D::getHammingWindow() const
	{
		return hamming_window;
	}

	void PhaseCorrelation2D::setHammingWindow(bool apply_hamming_window)
	{
		hamming_window = apply_hamming_window;
	}

	void PhaseCorrelation2D::fillWindowed(Image2D& image, std::vector<std::complex<float>>& buf)
	{
		//avoid M_PI: MSVC's <cmath> only defines it when _USE_MATH_DEFINES is set
		//before the include, which nothing in this build sets (same fix as oc_uncertainty.cpp)
		static const float two_pi = 2.f * (float)std::acos(-1.0);

		//about the mean, or the window itself is the pattern both images share, and two that
		//hold nothing at all agree on no movement with full confidence
		const float mean = (float)image.eg_mat.cast<double>().mean();

		for (int y = 0; y < height; y++)
		{
			float wy = hamming_window ? (0.54f - 0.46f * std::cos(two_pi * y / (height - 1))) : 1.f;
			for (int x = 0; x < width; x++)
			{
				float wx = hamming_window ? (0.54f - 0.46f * std::cos(two_pi * x / (width - 1))) : 1.f;
				buf[y * width + x] = (image.eg_mat(y, x) - mean) * wx * wy;
			}
		}
	}

	float PhaseCorrelation2D::compute(Image2D& ref_img, Image2D& tar_img, float& u, float& v)
	{
		if (ref_img.width != width || ref_img.height != height || tar_img.width != width || tar_img.height != height)
		{
			throw std::string("PhaseCorrelation2D::compute(): ref_img/tar_img size does not match the size this instance was constructed for");
		}

		fillWindowed(ref_img, buf_a);
		fillWindowed(tar_img, buf_b);

		//in place, rows and columns in one call rather than DICe's separate loops
		fourierInPlace({ height, width }, buf_a.data(), true);
		fourierInPlace({ height, width }, buf_b.data(), true);

		//cross-power spectrum, normalized by its own magnitude -- this normalization is
		//what turns plain cross-correlation into phase correlation: it whitens the
		//spectrum so the result depends only on phase (relative shift) rather than
		//magnitude (local contrast/texture strength), giving a sharper, more reliable
		//peak for large-motion/low-texture cases than plain cross-correlation would
		int size = width * height;
		for (int i = 0; i < size; i++)
		{
			//cross = A * conj(B)
			const std::complex<float> a = buf_a[i];
			const std::complex<float> b = buf_b[i];
			float cross_r = a.real() * b.real() + a.imag() * b.imag();
			float cross_i = a.imag() * b.real() - a.real() * b.imag();
			const float mag = std::hypot(cross_r, cross_i); //squares of 16-bit values overflow
			buf_result[i] = mag > 1e-10f ? std::complex<float>(cross_r / mag, cross_i / mag) : std::complex<float>();
		}

		fourierInPlace({ height, width }, buf_result.data(), false);
		//the inverse transform is unnormalized (a forward+inverse round trip scales
		//values by width*height); normalize so the returned peak magnitude is a stable,
		//comparable confidence score independent of image size
		float norm = 1.f / (float)size;

		//find the peak magnitude location; skip a spurious peak sitting exactly at (0,0)
		//if a comparable peak exists elsewhere -- ported from DICe's own workaround for a
		//false zero-shift peak this normalization can otherwise produce
		float max_real = 0.f, next_real = 0.f;
		int peak_x = 0, peak_y = 0, next_x = 0, next_y = 0;
		for (int y = 0; y < height; y++)
		{
			for (int x = 0; x < width; x++)
			{
				float val = std::fabs(buf_result[y * width + x].real()) * norm;
				if (val > max_real)
				{
					max_real = val;
					peak_x = x;
					peak_y = y;
				}
				if (x == 0 && y == 0) continue;
				if (val > next_real)
				{
					next_real = val;
					next_x = x;
					next_y = y;
				}
			}
		}
		//Only treat the (0,0) peak as spurious -- and only then, as a single atomic swap of
		//BOTH coordinates together -- when a genuinely comparable competing peak exists
		//elsewhere (next_real within half of max_real). The original DICe logic this was
		//ported from swaps peak_x and peak_y independently under two separate conditions,
		//which can fire asymmetrically (mixing peak_x from one candidate with peak_y left at
		//0, or vice versa -- a location that doesn't correspond to any actual FFT bin) and
		//unconditionally overrides even a strong, genuinely-correct zero-shift answer (e.g.
		//two frames with truly no motion) whenever ANY other bin is nonzero. Gating on
		//relative magnitude keeps the intent (suppress a weak DC-bias artifact when a real
		//competing peak exists) without either failure mode.
		if (peak_x == 0 && peak_y == 0 && next_real > 0.5f * max_real)
		{
			peak_x = next_x;
			peak_y = next_y;
			max_real = next_real;
		}

		//convert wrapped FFT bin index to a signed pixel displacement. The threshold must be
		//the true real-valued midpoint width/2.0, not integer-divided width/2: for odd width
		//(e.g. 7), integer division floors 3.5 to 3, so peak_x==3 (the correct threshold
		//boundary) was wrongly routed into the wraparound branch, sign-flipping the most-
		//negative representable displacement (peak_x=3 should give u=-3, not width-3=4).
		//peak_x > (width-1)/2 (integer division) gives the same split as the old code for
		//even width (unaffected) but the correct one for odd width.
		u = (peak_x > (width - 1) / 2) ? (float)(width - peak_x) : -(float)peak_x;
		v = (peak_y > (height - 1) / 2) ? (float)(height - peak_y) : -(float)peak_y;

		return max_real;
	}

}//namespace opencorr
