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

#include <omp.h>

#include "oc_cubic_bspline.h"

namespace opencorr
{
	//auxiliary functions
	//return the lower value of the two inputs
	static int getLow(int x, int y)
	{
		return x < y ? x : y;
	}

	//retrun the higher value of the two inputs
	static int getHigh(int x, int y)
	{
		return x > y ? x : y;
	}

	//Four cubic B-spline basis functions when input falls in different range
	static float basis0(float coor_decimal)
	{
		return (1.f / 6.f) * (coor_decimal * (coor_decimal * (-coor_decimal + 3.f) - 3.f) + 1.f); //(1/6)*(2-(x+1))^3 for x-(-1)
	}

	static float basis1(float coor_decimal)
	{
		return (1.f / 6.f) * (coor_decimal * coor_decimal * (3.f * coor_decimal - 6.f) + 4.f); //(2/3)-(1/2)*(2-x)*x^2 for x-0
	}

	static float basis2(float coor_decimal)
	{
		return (1.f / 6.f) * (coor_decimal * (coor_decimal * (-3.f * coor_decimal + 3.f) + 3.f) + 1.f); //(2/3)-(1/2)*(2-(1-x))*(1-x)^2 for x-1
	}

	static float basis3(float coor_decimal)
	{
		return (1.f / 6.f) * (coor_decimal * coor_decimal * coor_decimal); //(1/6)*(2-(2-x))^3 for x-2
	}

	//bicubic B-spline interpolation
	BicubicBspline::BicubicBspline(Image2D& image)
	{
		setImage(image);
	}

	void BicubicBspline::setImage(Image2D& image)
	{
		if (image.height < 5 || image.width < 5)
		{
			std::cerr << "Too small image:" << image.width << ", " << image.height << std::endl;
		}
		else
		{
			interp_img = &image;
			height = image.height;
			width = image.width;
		}
	}

	void BicubicBspline::prepare()
	{
		samples.resize((size_t)width * height);
		Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(samples.data(), height, width) = interp_img->eg_mat;
	}

	float BicubicBspline::compute(Point2D& location)
	{
		//written so that a NaN is out of bounds
		if (!(location.x >= 1 && location.y >= 1 && location.x < width - 2 && location.y < height - 2))
		{
			return OUT_OF_BOUNDS;
		}
		const int x = (int)location.x;
		const int y = (int)location.y;
		float along[4], down[4];
		bicubicWeights(location.x - x, along);
		bicubicWeights(location.y - y, down);

		//Counted from the sample just before the place, whose own rounding would otherwise be
		//that of a gray value; the four weights along each direction come to one.
		const float* row = samples.data() + (size_t)(y - 1) * width + x - 1;
		const float middle = row[(size_t)width + 1];
		float value = 0.f;
		for (int i = 0; i < 4; i++, row += width)
		{
			value += down[i] * (along[0] * (row[0] - middle) + along[1] * (row[1] - middle)
				+ along[2] * (row[2] - middle) + along[3] * (row[3] - middle));
		}
		return middle + value;
	}


	bool BicubicBspline::sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const
	{
		const float right = (float)(width - 2), bottom = (float)(height - 2);
		const size_t line = width;
		const float* const start = samples.data();
		for (int i = 0; i < n; i++)
		{
			if (weight != nullptr && weight[i] == 0.f)
			{
				out[i] = 0.f;
				continue;
			}
			const float x = row.x[0] + along[i] * (row.x[1] + along[i] * row.x[2]);
			const float y = row.y[0] + along[i] * (row.y[1] + along[i] * row.y[2]);
			if (!(x >= 1.f && y >= 1.f && x < right && y < bottom))
			{
				return false;
			}
			const int column = (int)x, above = (int)y;
			float wx[4], wy[4], sum[4];
			bicubicWeights(x - column, wx);
			bicubicWeights(y - above, wy);
			const float* s = start + (above - 1) * line + column - 1;
			const float middle = s[line + 1];
			for (int k = 0; k < 4; k++)
			{
				sum[k] = wy[0] * (s[k] - middle) + wy[1] * (s[k + line] - middle)
					+ wy[2] * (s[k + 2 * line] - middle) + wy[3] * (s[k + 3 * line] - middle);
			}
			out[i] = middle + (wx[0] * sum[0] + wx[1] * sum[1] + wx[2] * sum[2] + wx[3] * sum[3]);
		}
		return true;
	}

	//tricubic B-spline interpolation
	TricubicBspline::TricubicBspline(Image3D& image)
		: coefficient(nullptr)
	{
		setImage(image);
	}

	TricubicBspline::~TricubicBspline()
	{
		if (coefficient != nullptr)
		{
			delete3D(coefficient);
		}
	}

	void TricubicBspline::setImage(Image3D& image)
	{
		if (image.dim_x < 15 || image.dim_y < 15 || image.dim_z < 15)
		{
			throw std::string("Too small volume image: " + std::to_string(image.dim_x) + ", " + std::to_string(image.dim_y) + ", " + std::to_string(image.dim_z));
		}
		else
		{
			interp_img = &image;
			dim_x = image.dim_x;
			dim_y = image.dim_y;
			dim_z = image.dim_z;
		}
	}

	void TricubicBspline::prepare()
	{
		if (coefficient != nullptr)
		{
			delete3D(coefficient);
		}
		coefficient = new3D(dim_z, dim_y, dim_x);
		float*** conv_buffer = new3D(dim_z, dim_y, dim_x);

		//convolution along x-axis
#pragma omp parallel for
		for (int i = 0; i < dim_z; i++)
		{
			for (int j = 0; j < dim_y; j++)
			{
				for (int k = 7; k < dim_x - 7; k++)
				{
					coefficient[i][j][k] = BSPLINE_PREFILTER[0] * interp_img->vol_mat[i][j][k]
						+ BSPLINE_PREFILTER[1] * (interp_img->vol_mat[i][j][k - 1] + interp_img->vol_mat[i][j][k + 1])
						+ BSPLINE_PREFILTER[2] * (interp_img->vol_mat[i][j][k - 2] + interp_img->vol_mat[i][j][k + 2])
						+ BSPLINE_PREFILTER[3] * (interp_img->vol_mat[i][j][k - 3] + interp_img->vol_mat[i][j][k + 3])
						+ BSPLINE_PREFILTER[4] * (interp_img->vol_mat[i][j][k - 4] + interp_img->vol_mat[i][j][k + 4])
						+ BSPLINE_PREFILTER[5] * (interp_img->vol_mat[i][j][k - 5] + interp_img->vol_mat[i][j][k + 5])
						+ BSPLINE_PREFILTER[6] * (interp_img->vol_mat[i][j][k - 6] + interp_img->vol_mat[i][j][k + 6])
						+ BSPLINE_PREFILTER[7] * (interp_img->vol_mat[i][j][k - 7] + interp_img->vol_mat[i][j][k + 7]);
				}
				for (int k = 0; k < 7; k++)
				{
					coefficient[i][j][k] = BSPLINE_PREFILTER[0] * interp_img->vol_mat[i][j][k]
						+ BSPLINE_PREFILTER[1] * (interp_img->vol_mat[i][j][getHigh(k - 1, 0)] + interp_img->vol_mat[i][j][k + 1])
						+ BSPLINE_PREFILTER[2] * (interp_img->vol_mat[i][j][getHigh(k - 2, 0)] + interp_img->vol_mat[i][j][k + 2])
						+ BSPLINE_PREFILTER[3] * (interp_img->vol_mat[i][j][getHigh(k - 3, 0)] + interp_img->vol_mat[i][j][k + 3])
						+ BSPLINE_PREFILTER[4] * (interp_img->vol_mat[i][j][getHigh(k - 4, 0)] + interp_img->vol_mat[i][j][k + 4])
						+ BSPLINE_PREFILTER[5] * (interp_img->vol_mat[i][j][getHigh(k - 5, 0)] + interp_img->vol_mat[i][j][k + 5])
						+ BSPLINE_PREFILTER[6] * (interp_img->vol_mat[i][j][getHigh(k - 6, 0)] + interp_img->vol_mat[i][j][k + 6])
						+ BSPLINE_PREFILTER[7] * (interp_img->vol_mat[i][j][getHigh(k - 7, 0)] + interp_img->vol_mat[i][j][k + 7]);
				}
				for (int k = dim_x - 7; k < dim_x; k++)
				{
					coefficient[i][j][k] = BSPLINE_PREFILTER[0] * interp_img->vol_mat[i][j][k]
						+ BSPLINE_PREFILTER[1] * (interp_img->vol_mat[i][j][k - 1] + interp_img->vol_mat[i][j][getLow(k + 1, dim_x - 1)])
						+ BSPLINE_PREFILTER[2] * (interp_img->vol_mat[i][j][k - 2] + interp_img->vol_mat[i][j][getLow(k + 2, dim_x - 1)])
						+ BSPLINE_PREFILTER[3] * (interp_img->vol_mat[i][j][k - 3] + interp_img->vol_mat[i][j][getLow(k + 3, dim_x - 1)])
						+ BSPLINE_PREFILTER[4] * (interp_img->vol_mat[i][j][k - 4] + interp_img->vol_mat[i][j][getLow(k + 4, dim_x - 1)])
						+ BSPLINE_PREFILTER[5] * (interp_img->vol_mat[i][j][k - 5] + interp_img->vol_mat[i][j][getLow(k + 5, dim_x - 1)])
						+ BSPLINE_PREFILTER[6] * (interp_img->vol_mat[i][j][k - 6] + interp_img->vol_mat[i][j][getLow(k + 6, dim_x - 1)])
						+ BSPLINE_PREFILTER[7] * (interp_img->vol_mat[i][j][k - 7] + interp_img->vol_mat[i][j][getLow(k + 7, dim_x - 1)]);
				}
			}
		}

		//convolution along y-axis
#pragma omp parallel for
		for (int k = 0; k < dim_x; k++)
		{
			for (int i = 0; i < dim_z; i++)
			{
				for (int j = 7; j < dim_y - 7; j++)
				{
					conv_buffer[i][j][k] = BSPLINE_PREFILTER[0] * coefficient[i][j][k]
						+ BSPLINE_PREFILTER[1] * (coefficient[i][j - 1][k] + coefficient[i][j + 1][k])
						+ BSPLINE_PREFILTER[2] * (coefficient[i][j - 2][k] + coefficient[i][j + 2][k])
						+ BSPLINE_PREFILTER[3] * (coefficient[i][j - 3][k] + coefficient[i][j + 3][k])
						+ BSPLINE_PREFILTER[4] * (coefficient[i][j - 4][k] + coefficient[i][j + 4][k])
						+ BSPLINE_PREFILTER[5] * (coefficient[i][j - 5][k] + coefficient[i][j + 5][k])
						+ BSPLINE_PREFILTER[6] * (coefficient[i][j - 6][k] + coefficient[i][j + 6][k])
						+ BSPLINE_PREFILTER[7] * (coefficient[i][j - 7][k] + coefficient[i][j + 7][k]);
				}
				for (int j = 0; j < 7; j++)
				{
					conv_buffer[i][j][k] = BSPLINE_PREFILTER[0] * coefficient[i][j][k]
						+ BSPLINE_PREFILTER[1] * (coefficient[i][getHigh(j - 1, 0)][k] + coefficient[i][j + 1][k])
						+ BSPLINE_PREFILTER[2] * (coefficient[i][getHigh(j - 2, 0)][k] + coefficient[i][j + 2][k])
						+ BSPLINE_PREFILTER[3] * (coefficient[i][getHigh(j - 3, 0)][k] + coefficient[i][j + 3][k])
						+ BSPLINE_PREFILTER[4] * (coefficient[i][getHigh(j - 4, 0)][k] + coefficient[i][j + 4][k])
						+ BSPLINE_PREFILTER[5] * (coefficient[i][getHigh(j - 5, 0)][k] + coefficient[i][j + 5][k])
						+ BSPLINE_PREFILTER[6] * (coefficient[i][getHigh(j - 6, 0)][k] + coefficient[i][j + 6][k])
						+ BSPLINE_PREFILTER[7] * (coefficient[i][getHigh(j - 7, 0)][k] + coefficient[i][j + 7][k]);
				}
				for (int j = dim_y - 7; j < dim_y; j++)
				{
					conv_buffer[i][j][k] = BSPLINE_PREFILTER[0] * coefficient[i][j][k]
						+ BSPLINE_PREFILTER[1] * (coefficient[i][j - 1][k] + coefficient[i][getLow(j + 1, dim_y - 1)][k])
						+ BSPLINE_PREFILTER[2] * (coefficient[i][j - 2][k] + coefficient[i][getLow(j + 2, dim_y - 1)][k])
						+ BSPLINE_PREFILTER[3] * (coefficient[i][j - 3][k] + coefficient[i][getLow(j + 3, dim_y - 1)][k])
						+ BSPLINE_PREFILTER[4] * (coefficient[i][j - 4][k] + coefficient[i][getLow(j + 4, dim_y - 1)][k])
						+ BSPLINE_PREFILTER[5] * (coefficient[i][j - 5][k] + coefficient[i][getLow(j + 5, dim_y - 1)][k])
						+ BSPLINE_PREFILTER[6] * (coefficient[i][j - 6][k] + coefficient[i][getLow(j + 6, dim_y - 1)][k])
						+ BSPLINE_PREFILTER[7] * (coefficient[i][j - 7][k] + coefficient[i][getLow(j + 7, dim_y - 1)][k]);
				}
			}
		}


		//convolution along z-axis
#pragma omp parallel for
		for (int j = 0; j < dim_y; j++)
		{
			for (int k = 0; k < dim_x; k++)
			{
				for (int i = 7; i < dim_z - 7; i++)
				{
					coefficient[i][j][k] = BSPLINE_PREFILTER[0] * conv_buffer[i][j][k]
						+ BSPLINE_PREFILTER[1] * (conv_buffer[i - 1][j][k] + conv_buffer[i + 1][j][k])
						+ BSPLINE_PREFILTER[2] * (conv_buffer[i - 2][j][k] + conv_buffer[i + 2][j][k])
						+ BSPLINE_PREFILTER[3] * (conv_buffer[i - 3][j][k] + conv_buffer[i + 3][j][k])
						+ BSPLINE_PREFILTER[4] * (conv_buffer[i - 4][j][k] + conv_buffer[i + 4][j][k])
						+ BSPLINE_PREFILTER[5] * (conv_buffer[i - 5][j][k] + conv_buffer[i + 5][j][k])
						+ BSPLINE_PREFILTER[6] * (conv_buffer[i - 6][j][k] + conv_buffer[i + 6][j][k])
						+ BSPLINE_PREFILTER[7] * (conv_buffer[i - 7][j][k] + conv_buffer[i + 7][j][k]);
				}
				for (int i = 0; i < 7; i++)
				{
					coefficient[i][j][k] = BSPLINE_PREFILTER[0] * conv_buffer[i][j][k] +
						+BSPLINE_PREFILTER[1] * (conv_buffer[getHigh(i - 1, 0)][j][k] + conv_buffer[i + 1][j][k])
						+ BSPLINE_PREFILTER[2] * (conv_buffer[getHigh(i - 2, 0)][j][k] + conv_buffer[i + 2][j][k])
						+ BSPLINE_PREFILTER[3] * (conv_buffer[getHigh(i - 3, 0)][j][k] + conv_buffer[i + 3][j][k])
						+ BSPLINE_PREFILTER[4] * (conv_buffer[getHigh(i - 4, 0)][j][k] + conv_buffer[i + 4][j][k])
						+ BSPLINE_PREFILTER[5] * (conv_buffer[getHigh(i - 5, 0)][j][k] + conv_buffer[i + 5][j][k])
						+ BSPLINE_PREFILTER[6] * (conv_buffer[getHigh(i - 6, 0)][j][k] + conv_buffer[i + 6][j][k])
						+ BSPLINE_PREFILTER[7] * (conv_buffer[getHigh(i - 7, 0)][j][k] + conv_buffer[i + 7][j][k]);
				}
				for (int i = dim_z - 7; i < dim_z; i++)
				{
					coefficient[i][j][k] = BSPLINE_PREFILTER[0] * conv_buffer[i][j][k]
						+ BSPLINE_PREFILTER[1] * (conv_buffer[i - 1][j][k] + conv_buffer[getLow(i + 1, dim_z - 1)][j][k])
						+ BSPLINE_PREFILTER[2] * (conv_buffer[i - 2][j][k] + conv_buffer[getLow(i + 2, dim_z - 1)][j][k])
						+ BSPLINE_PREFILTER[3] * (conv_buffer[i - 3][j][k] + conv_buffer[getLow(i + 3, dim_z - 1)][j][k])
						+ BSPLINE_PREFILTER[4] * (conv_buffer[i - 4][j][k] + conv_buffer[getLow(i + 4, dim_z - 1)][j][k])
						+ BSPLINE_PREFILTER[5] * (conv_buffer[i - 5][j][k] + conv_buffer[getLow(i + 5, dim_z - 1)][j][k])
						+ BSPLINE_PREFILTER[6] * (conv_buffer[i - 6][j][k] + conv_buffer[getLow(i + 6, dim_z - 1)][j][k])
						+ BSPLINE_PREFILTER[7] * (conv_buffer[i - 7][j][k] + conv_buffer[getLow(i + 7, dim_z - 1)][j][k]);
				}
			}
		}

		delete3D(conv_buffer);
	}

	float TricubicBspline::compute(Point3D& location)
	{
		float value = 0.f;
		if (location.x < 1 || location.y < 1 || location.z < 1
			|| location.x >= dim_x - 2 || location.y >= dim_y - 2 || location.z >= dim_z - 2
			|| std::isnan(location.x) || std::isnan(location.y) || std::isnan(location.z))
		{
			value = OUT_OF_BOUNDS;
		}
		else
		{
			int x_integral = floor(location.x);
			int y_integral = floor(location.y);
			int z_integral = floor(location.z);

			float x_decimal = location.x - x_integral;
			float y_decimal = location.y - y_integral;
			float z_decimal = location.z - z_integral;

			float basis_x[4], basis_y[4], basis_z[4];
			float sum_x[4], sum_y[4];

			basis_x[0] = basis0(x_decimal);
			basis_x[1] = basis1(x_decimal);
			basis_x[2] = basis2(x_decimal);
			basis_x[3] = basis3(x_decimal);

			basis_y[0] = basis0(y_decimal);
			basis_y[1] = basis1(y_decimal);
			basis_y[2] = basis2(y_decimal);
			basis_y[3] = basis3(y_decimal);

			basis_z[0] = basis0(z_decimal);
			basis_z[1] = basis1(z_decimal);
			basis_z[2] = basis2(z_decimal);
			basis_z[3] = basis3(z_decimal);

			for (int i = 0; i < 4; i++)
			{
				for (int j = 0; j < 4; j++)
				{
					sum_x[j] = basis_x[0] * coefficient[z_integral + i - 1][y_integral + j - 1][x_integral - 1]
						+ basis_x[1] * coefficient[z_integral + i - 1][y_integral + j - 1][x_integral]
						+ basis_x[2] * coefficient[z_integral + i - 1][y_integral + j - 1][x_integral + 1]
						+ basis_x[3] * coefficient[z_integral + i - 1][y_integral + j - 1][x_integral + 2];
				}
				sum_y[i] = basis_y[0] * sum_x[0] + basis_y[1] * sum_x[1] + basis_y[2] * sum_x[2] + basis_y[3] * sum_x[3];
			}
			value = basis_z[0] * sum_y[0] + basis_z[1] * sum_y[1] + basis_z[2] * sum_y[2] + basis_z[3] * sum_y[3];
		}

		return value;
	}

	bool TricubicBspline::sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const
	{
		const float right = (float)(dim_x - 2), bottom = (float)(dim_y - 2), back = (float)(dim_z - 2);
		const size_t line = dim_x, slice = line * dim_y;
		const float* const start = coefficient[0][0];
		for (int i = 0; i < n; i++)
		{
			if (weight != nullptr && weight[i] == 0.f)
			{
				out[i] = 0.f;
				continue;
			}
			const float x = row.x[0] + along[i] * row.x[1];
			const float y = row.y[0] + along[i] * row.y[1];
			const float z = row.z[0] + along[i] * row.z[1];
			if (!(x >= 1.f && y >= 1.f && z >= 1.f && x < right && y < bottom && z < back))
			{
				return false;
			}
			const int column = (int)x, above = (int)y, before = (int)z;
			const float tx = x - column, ty = y - above, tz = z - before;
			const float wx[4] = { basis0(tx), basis1(tx), basis2(tx), basis3(tx) };
			const float wy[4] = { basis0(ty), basis1(ty), basis2(ty), basis3(ty) };
			const float wz[4] = { basis0(tz), basis1(tz), basis2(tz), basis3(tz) };
			const float* s = start + (before - 1) * slice + (above - 1) * line + column - 1;
			float sum[4] = { 0.f, 0.f, 0.f, 0.f };
			for (int l = 0; l < 4; l++, s += slice)
			{
				for (int k = 0; k < 4; k++)
				{
					sum[k] += wz[l] * (wy[0] * s[k] + wy[1] * s[k + line] + wy[2] * s[k + 2 * line] + wy[3] * s[k + 3 * line]);
				}
			}
			out[i] = wx[0] * sum[0] + wx[1] * sum[1] + wx[2] * sum[2] + wx[3] * sum[3];
		}
		return true;
	}

}//namespace opencorr
