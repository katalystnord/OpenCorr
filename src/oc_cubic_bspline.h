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

#ifndef  _CUBIC_BSPLINE_H_
#define  _CUBIC_BSPLINE_H_

#include <vector>

#include "oc_deformation.h"
#include "oc_interpolation.h"

namespace opencorr
{
	//the 2D part of module is the implementation of
	//Z. Pan et al, Theoretical and Applied Mechanics Letters (2016) 6(3): 126-130.
	//https://doi.org/10.1016/j.taml.2016.04.003

	//The weights of the four samples around a place `t` of the way from the second to the third.
	//B * C of the paper: the cubic B-spline basis times what makes it go through the samples.
	inline float bicubicWeight0(float t) { return t * (-198.f + t * (342.f - 144.f * t)) * (1.f / 336.f); }
	inline float bicubicWeight1(float t) { return 1.f + t * (-18.f + t * (-702.f + 384.f * t)) * (1.f / 336.f); }
	inline float bicubicWeight2(float t) { return t * (270.f + t * (450.f - 384.f * t)) * (1.f / 336.f); }
	inline float bicubicWeight3(float t) { return t * (-54.f + t * (-90.f + 144.f * t)) * (1.f / 336.f); }

	class BicubicBspline : public Interpolation2D
	{
	private:
		//The target's own values, row by row. The weights of the sixteen around a location
		//are worked out when it is asked for. A table of coefficients for each pixel stood
		//here before: 104 bytes a pixel against 4, and slower, being mostly read from memory.
		std::vector<float> samples;

	public:

		BicubicBspline(Image2D& image);
		~BicubicBspline() = default;

		void setImage(Image2D& image); //set image to process

		void prepare(); //takes the image's values as they are now
		float compute(Point2D& location) override;

		//A row of a warped subset at once: `out` the values at the n columns `along`. False
		//if one lies out of bounds, except where a weight of 0 says it does not count.
		bool sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const;
	};

	//The weights of the six samples around a place `t` of the way from the third to the fourth:
	//the quintic B-spline (P. Thevenaz et al, IEEE Transactions on Medical Imaging (2000) 19(7): 739-758).
	inline void quinticWeights(float t, float (&w)[6])
	{
		const float a = 1.f - t, t2 = t * t, a2 = a * a;
		w[0] = a2 * a2 * a * (1.f / 120.f);
		w[1] = (26.f + t * (-50.f + t * (20.f + t * (20.f + t * (-20.f + 5.f * t))))) * (1.f / 120.f);
		w[2] = (66.f + t2 * (-60.f + t2 * (30.f - 10.f * t))) * (1.f / 120.f);
		w[3] = (66.f + a2 * (-60.f + a2 * (30.f - 10.f * a))) * (1.f / 120.f);
		w[4] = (26.f + a * (-50.f + a * (20.f + a * (20.f + a * (-20.f + 5.f * a))))) * (1.f / 120.f);
		w[5] = t2 * t2 * t * (1.f / 120.f);
	}

	//What the solvers read photographs with since 2026-12-28. BicubicBspline is off by an amount
	//that repeats with every pixel of movement, 0.002 to 0.034 px at worst on six pictures moved by
	//known fractions; this one by 0.0003 to 0.009, with no more scatter under noise. It looks at
	//six samples along each direction, and at a filtered picture, so a value draws a little on
	//what lies farther off: by a factor of 0.43 less for each pixel.
	class QuinticBspline : public Interpolation2D
	{
	private:
		static const int MARGIN = 2; //coefficients kept beyond each edge
		std::vector<float> coefficients;
		size_t line = 0; //from one row to the next

	public:

		QuinticBspline(Image2D& image);
		~QuinticBspline() = default;

		void setImage(Image2D& image); //set image to process

		void prepare(); //takes the image's values as they are now
		//what prepare() made, for a solver on another device: rows of width + 4, two more than the image at every edge
		const std::vector<float>& filtered() const { return coefficients; }
		float compute(Point2D& location) override; //within the same bounds as BicubicBspline's
		bool sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const;
	};

	//the 3D part of module is the implementation of
	//J. Yang et al, Optics and Lasers in Engineering (2021) 136: 106323.
	//https://doi.org/10.1016/j.optlaseng.2020.106323

	class TricubicBspline : public Interpolation3D
	{
	private:
		float*** coefficient = nullptr;

		//B-spline prefilter
		const float BSPLINE_PREFILTER[8] =
		{
			1.732176555412860f,  //b0
			-0.464135309171000f, //b1
			0.124364681271139f,  //b2
			-0.033323415913556f, //b3
			0.008928982383084f,  //b4
			-0.002392513618779f, //b5
			0.000641072092032f,  //b6
			-0.000171774749350f, //b7
		};

	public:
		static constexpr float OUT_OF_BOUNDS = Interpolation2D::OUT_OF_BOUNDS;

		TricubicBspline(Image3D& image);
		~TricubicBspline();

		void setImage(Image3D& image); //set image to process

		void prepare();
		const float* coefficients() const { return coefficient[0][0]; } //x fastest, once prepared
		float compute(Point3D& location);
		bool sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const; //as in 2D
	};

}//namespace opencorr

#endif //_CUBIC_BSPLINE_H_
