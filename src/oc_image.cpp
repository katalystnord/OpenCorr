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

#include <algorithm>
#include <cmath>
#include <fstream>
#include <omp.h>

#include "oc_image.h"

namespace
{
	//where in a TIFF the value of its orientation tag is, and whether it asks for a turn;
	//-1 if it does not, or is no TIFF
	long turnedTiff(std::ifstream& file, bool& big_endian)
	{
		unsigned char head[16] = {};
		if (!file.read((char*)head, 8)) return -1;
		if (!(head[0] == 'I' && head[1] == 'I') && !(head[0] == 'M' && head[1] == 'M')) return -1;
		big_endian = head[0] == 'M';
		auto number = [&](const unsigned char* p, int bytes) {
			unsigned long long v = 0;
			for (int i = 0; i < bytes; i++) v |= (unsigned long long)p[big_endian ? bytes - 1 - i : i] << (8 * i);
			return v;
		};
		const unsigned long long magic = number(head + 2, 2);
		if (magic != 42 && magic != 43) return -1;
		const bool wide = magic == 43; //BigTIFF
		if (wide && !file.read((char*)head + 8, 8)) return -1;
		unsigned long long at = wide ? number(head + 8, 8) : number(head + 4, 4);

		unsigned char entry[20];
		const int count_bytes = wide ? 8 : 2, entry_bytes = wide ? 20 : 12;
		if (!file.seekg((std::streamoff)at) || !file.read((char*)entry, count_bytes)) return -1;
		const unsigned long long count = std::min(number(entry, count_bytes), 65535ull);
		at += count_bytes;
		for (unsigned long long i = 0; i < count; i++, at += entry_bytes)
		{
			if (!file.read((char*)entry, entry_bytes)) return -1;
			if (number(entry, 2) != 274) continue;
			return number(entry + entry_bytes - (wide ? 8 : 4), 2) > 1 ? (long)(at + entry_bytes - (wide ? 8 : 4)) : -1;
		}
		return -1;
	}
}

namespace opencorr
{
	cv::Mat readStored(const std::string& file_path, int flags)
	{
		flags |= cv::IMREAD_IGNORE_ORIENTATION;
		std::ifstream file(file_path, std::ios::in | std::ios::binary);
		bool big_endian = false;
		const long tag = turnedTiff(file, big_endian);
		if (tag < 0) return cv::imread(file_path, flags);

		//OpenCV turns a TIFF even when asked not to, so it is given one that does not ask
		//to be turned: in memory, never on disk
		file.clear();
		file.seekg(0, std::ios::end);
		std::vector<uchar> bytes((size_t)file.tellg());
		file.seekg(0);
		if (!file.read((char*)bytes.data(), (std::streamsize)bytes.size())) return cv::Mat();
		bytes[tag] = big_endian ? 0 : 1;
		bytes[tag + 1] = big_endian ? 1 : 0;
		return cv::imdecode(bytes, flags);
	}

	cv::Mat to8Bits(const cv::Mat& image)
	{
		if (image.empty() || image.depth() == CV_8U) return image;
		cv::Mat values;
		image.convertTo(values, CV_32F);
		std::vector<float> some;
		const size_t total = values.total(), step = std::max<size_t>(1, total / 200000);
		for (size_t i = 0; i < total; i += step)
		{
			const float v = values.at<float>(int(i / values.cols), int(i % values.cols));
			if (std::isfinite(v)) some.push_back(v);
		}
		cv::Mat out(values.size(), CV_8U, cv::Scalar(0));
		if (some.empty()) return out;
		std::sort(some.begin(), some.end());
		const size_t cut = some.size() / 1000;
		const double low = some[cut], high = some[some.size() - 1 - cut];
		if (high > low) values.convertTo(out, CV_8U, 255.0 / (high - low), -low * 255.0 / (high - low));
		return out;
	}
	//2D image
	Image2D::Image2D(int width, int height)
	{
		cv_mat = cv::Mat::zeros(height, width, CV_8UC1);
		eg_mat = Eigen::MatrixXf::Zero(height, width);
		this->width = width;
		this->height = height;
		size = height * width;
	}

	Image2D::Image2D(std::string file_path) : height(0), width(0)
	{
		load(file_path);
	}

	void Image2D::load(std::string file_path)
	{
		const cv::Mat stored = readStored(file_path);
		cv_mat = to8Bits(stored);

		if (!cv_mat.data)
		{
			throw std::string("Fail to load file: " + file_path);
		}

		this->file_path = file_path;

		if (width != cv_mat.cols || height != cv_mat.rows)
		{
			width = cv_mat.cols;
			height = cv_mat.rows;
			size = height * width;
			eg_mat.resize(height, width);
		}

		cv::cv2eigen(stored, eg_mat);
	}



	//3D image
	Image3D::Image3D(int dim_x, int dim_y, int dim_z)
	{
		vol_mat = new3D(dim_z, dim_y, dim_x);
		this->dim_x = dim_x;
		this->dim_y = dim_y;
		this->dim_z = dim_z;
		size = (size_t)dim_z * dim_y * dim_x;
	}

	Image3D::Image3D(std::string file_path)
	{
		load(file_path);
	}

	Image3D::~Image3D()
	{
		release();
	}

	Image3D::Image3D(Image3D&& other) noexcept
		: dim_x(other.dim_x), dim_y(other.dim_y), dim_z(other.dim_z), size(other.size), file_path(std::move(other.file_path)), vol_mat(other.vol_mat)
	{
		other.vol_mat = nullptr;
	}

	Image3D& Image3D::operator=(Image3D&& other) noexcept
	{
		if (this != &other)
		{
			release();
			dim_x = other.dim_x;
			dim_y = other.dim_y;
			dim_z = other.dim_z;
			size = other.size;
			file_path = std::move(other.file_path);
			vol_mat = other.vol_mat;
			other.vol_mat = nullptr;
		}
		return *this;
	}

	void Image3D::loadBin(std::string file_path)
	{
		if (vol_mat != nullptr)
		{
			delete3D(vol_mat);
		}

		std::ifstream file_in;
		file_in.open(file_path, std::ios::in | std::ios::binary);

		if (!file_in.is_open())
		{
			throw std::string("Failed to open bin file: " + file_path);
		}

		//get the length of data
		file_in.seekg(0, file_in.end);
		const long long file_length = (long long)file_in.tellg();
		file_in.seekg(0, file_in.beg);

		//head information is an array of int[3]: dimension of x, y, and z
		int img_dimension[3] = { 0 };
		file_in.read((char*)img_dimension, sizeof(int) * 3);
		const long long held = (file_length - (long long)sizeof(img_dimension)) / (long long)sizeof(float);
		if (!file_in || img_dimension[0] < 1 || img_dimension[1] < 1 || img_dimension[2] < 1
			|| held / img_dimension[0] / img_dimension[1] < img_dimension[2])
		{
			throw std::string("The bin file does not hold the volume it says it does: " + file_path);
		}
		dim_x = img_dimension[0];
		dim_y = img_dimension[1];
		dim_z = img_dimension[2];
		size = (size_t)dim_z * dim_y * dim_x;

		//create a 3D matrix and fill it with the data (float) in binary file
		vol_mat = new3D(dim_z, dim_y, dim_x);
		file_in.read((char*)**vol_mat, sizeof(float) * size);

		file_in.close();
	}

	void Image3D::loadTiff(std::string file_path)
	{
		if (vol_mat != nullptr)
		{
			delete3D(vol_mat);
		}

		//read a tiff image consisting of multiple pages and store it in a vector of cv::Mat
		std::vector<cv::Mat> tiff_mat;
		if (!cv::imreadmulti(file_path, tiff_mat, cv::IMREAD_GRAYSCALE | cv::IMREAD_ANYDEPTH) || tiff_mat.empty())
		{
			throw std::string("Fail to load multi-page tiff: " + file_path);
		}
		for (cv::Mat& page : tiff_mat)
		{
			if (page.size() != tiff_mat[0].size())
			{
				throw std::string("The pages of the volume differ in size: " + file_path);
			}
			page.convertTo(page, CV_32F);
		}

		//get the three dimensions of 3D image
		dim_x = tiff_mat[0].cols;
		dim_y = tiff_mat[0].rows;
		dim_z = (int)tiff_mat.size();
		size = (size_t)dim_z * dim_y * dim_x;

		//create a 3D matrix and fill it with the data ifnTIFF
		vol_mat = new3D(dim_z, dim_y, dim_x);

#pragma omp parallel for
		for (int i = 0; i < dim_z; i++)
		{
			for (int j = 0; j < dim_y; j++)
			{
				for (int k = 0; k < dim_x; k++) {
					vol_mat[i][j][k] = tiff_mat[i].at<float>(j, k);
				}
			}
		}
	}

	void Image3D::load(std::string file_path)
	{
		this->file_path = file_path;

		//check if the file is a bin or tiff
		size_t dot_pos = file_path.find_last_of(".");
		std::string file_ext = file_path.substr(dot_pos + 1);
		if (file_ext == "bin" || file_ext == "BIN")
		{
			loadBin(file_path);
		}
		else if (file_ext == "tif" || file_ext == "TIF" || file_ext == "tiff" || file_ext == "TIFF")
		{
			loadTiff(file_path);
		}
		else
		{
			throw std::string("Not binary file or multi-page tiff: " + file_path);
		}
	}

	void Image3D::release()
	{
		if (vol_mat != nullptr)
		{
			delete3D(vol_mat);
		}
	}


	//colorful image 2D
	ColorfulImage2D::ColorfulImage2D(int width, int height)
	{
		cv_mat = cv::Mat::zeros(height, width, CV_8UC3);
		b_eg_mat = Eigen::MatrixXf::Zero(height, width);
		g_eg_mat = Eigen::MatrixXf::Zero(height, width);
		r_eg_mat = Eigen::MatrixXf::Zero(height, width);
		this->width = width;
		this->height = height;
		size = height * width;
	}

	ColorfulImage2D::ColorfulImage2D(std::string file_path)
	{
		load(file_path);
	}

	void ColorfulImage2D::load(std::string file_path)
	{
		cv_mat = readStored(file_path, cv::IMREAD_COLOR);

		if (!cv_mat.data)
		{
			throw std::string("Fail to load file: " + file_path);
		}

		this->file_path = file_path;

		//clear channels
		std::vector<cv::Mat>().swap(cv_channels);
		//split the three color channels, following the order of B, G, and R
		split(cv_mat, cv_channels);

		if (width != cv_mat.cols || height != cv_mat.rows)
		{
			width = cv_mat.cols;
			height = cv_mat.rows;
			size = height * width;
			b_eg_mat.resize(height, width);
			g_eg_mat.resize(height, width);
			r_eg_mat.resize(height, width);
		}

		cv::cv2eigen(cv_channels[0], b_eg_mat);
		cv::cv2eigen(cv_channels[1], g_eg_mat);
		cv::cv2eigen(cv_channels[2], r_eg_mat);
	}

}//namespace opencorr

