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

#ifndef _FFTCC_H_
#define _FFTCC_H_

#include <complex>
#include <vector>

#include "oc_dic.h"

namespace opencorr
{
	//What one thread needs to correlate one subset at a time.
	struct FFTCCBuffers
	{
		std::vector<int> dims; //slowest first
		std::vector<float> ref_subset;
		std::vector<float> tar_subset;
		std::vector<float> zncc;
		std::vector<std::complex<float>> ref_freq;
		std::vector<std::complex<float>> tar_freq;

		explicit FFTCCBuffers(const std::vector<int>& dims);

		//zncc = the cross correlation of the two subsets, for every shift of the target
		void correlate();
	};


	//the 2D part of module is the implementation of
	//Z. Jiang et al, Optics and Lasers in Engineering (2015) 65: 93-102.
	//https://doi.org/10.1016/j.optlaseng.2014.06.011

	//⚑ A starting guess, not a measurement. A point it cannot place (its subset off either
	//image, or wholly masked) is handed back as it came, zncc 0, for the solver that
	//follows to judge: a failure code here would have ICGN refuse points it can solve from
	//the guess they already had. Used alone, take zncc 0 as not measured.
	class FFTCC2D : public DIC
	{
	private:
		std::vector<FFTCCBuffers> instance_pool; //one for each thread
		FFTCCBuffers& getInstance(int tid); //get an instance according to the number of current thread id

	public:
		FFTCC2D(int subset_radius_x, int subset_radius_y, int thread_number);
		void setSubset(int radius_x, int radius_y) override; //the buffers follow
		~FFTCC2D();

		void prepare();

		void compute(POI2D* poi);
		void compute(std::vector<POI2D>& poi_queue);
	};


	//the 3D part of module is the implementation of
	//T. Wang et al, Experimental Mechanics (2016) 56(2): 297-309.
	//https://doi.org/10.1007/s11340-015-0091-4

	class FFTCC3D : public DVC
	{
	private:
		std::vector<FFTCCBuffers> instance_pool; //one for each thread
		FFTCCBuffers& getInstance(int tid); //get an instance according to the number of current thread id

	public:
		FFTCC3D(int subset_radius_x, int subset_radius_y, int subset_radius_z, int thread_number);
		void setSubset(int radius_x, int radius_y, int radius_z) override; //the buffers follow
		~FFTCC3D();

		void prepare();

		void compute(POI3D* poi);
		void compute(std::vector<POI3D>& poi_queue);
	};

}//namespace opencorr

#endif //_FFTCC_H_
