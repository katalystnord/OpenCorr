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

#ifndef _IMAGE_H_
#define _IMAGE_H_

#include <Eigen>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

#include "oc_array.h"

namespace opencorr
{
	//⚑ An image file as it is stored: one channel, at the file's own depth, and with an
	//orientation tag NOT obeyed. OpenCV on its own cuts 16 bits down to 8, which leaves 12
	//bits of camera data some 14 levels, and turns the picture by a tag in which the
	//camera only guesses how it was held. Empty if the file cannot be read.
	cv::Mat readStored(const std::string& file_path, int flags = cv::IMREAD_GRAYSCALE | cv::IMREAD_ANYDEPTH);

	//an image as 8 bits, for what takes no more (SIFT, the board detectors, a screen):
	//8-bit images as they are, others stretched so that all but the darkest and lightest
	//thousandth of the pixels fill the range. Never what is correlated.
	cv::Mat to8Bits(const cv::Mat& image);

	class Image2D
	{
	public:
		int height, width;
		unsigned int size;

		std::string file_path;

		cv::Mat cv_mat; //8 bits, to8Bits(): what features are found in
		Eigen::MatrixXf eg_mat; //the file's own values: what is correlated

		Image2D(int width, int height);
		Image2D(std::string file_path);
		~Image2D() = default;

		void load(std::string file_path);
	};

	class Image3D
	{
	public:
		int dim_x, dim_y, dim_z;
		size_t size;

		std::string file_path;

		float*** vol_mat = nullptr;

		Image3D(int dim_x, int dim_y, int dim_z);
		Image3D(std::string file_path);
		//⚑ It owns its voxels. Left to release(), a volume nobody remembered to release kept its
		//memory for good, and a copy of one shared it.
		~Image3D();
		Image3D(Image3D&& other) noexcept;
		Image3D& operator=(Image3D&& other) noexcept;
		Image3D(const Image3D&) = delete;
		Image3D& operator=(const Image3D&) = delete;

		void loadBin(std::string file_path);
		void loadTiff(std::string file_path);
		void load(std::string file_path);

		void release();
	};

	//class made to process colorful image
	class ColorfulImage2D
	{
	public:
		int height, width;
		unsigned int size;

		std::string file_path;

		cv::Mat cv_mat;
		std::vector<cv::Mat> cv_channels;
		Eigen::MatrixXf b_eg_mat, g_eg_mat, r_eg_mat;

		ColorfulImage2D(int width, int height);
		ColorfulImage2D(std::string file_path);
		~ColorfulImage2D() = default;

		void load(std::string file_path);
	};

}//namespace opencorr

#endif //_IMAGE_H_