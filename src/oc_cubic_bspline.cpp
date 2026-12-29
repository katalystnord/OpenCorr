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
#include <omp.h>

#include "oc_cubic_bspline.h"
#include "oc_subset_kernels.h"

namespace opencorr
{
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
		const float tx = location.x - x, ty = location.y - y;
		const float along[4] = { bicubicWeight0(tx), bicubicWeight1(tx), bicubicWeight2(tx), bicubicWeight3(tx) };
		const float down[4] = { bicubicWeight0(ty), bicubicWeight1(ty), bicubicWeight2(ty), bicubicWeight3(ty) };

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


	//Rows are taken in pieces of this many samples, worked out on the stack.
	static const int PIECE = 64;
	//A run shorter than this is not worth its start: the sixteen around each sample are then
	//taken four at a time.
	static const int SHORT = 6;

	//Neighboring samples mostly fall between neighboring pixels, so along such a run every
	//weight and every pixel is the next in memory, and they are taken eight at a time.
	//A run ends where the subset's stretch or turn skips a pixel.
	//`Weights` says how many samples a place is worked out from along each direction and what
	//each counts; `samples` is where the place (0, 0) lies, `line` apart from one row to the next.
	struct FourWeights
	{
		static const int N = 4;
		static void at(float t, float (&w)[4])
		{
			w[0] = bicubicWeight0(t); w[1] = bicubicWeight1(t); w[2] = bicubicWeight2(t); w[3] = bicubicWeight3(t);
		}
	};
	struct SixWeights
	{
		static const int N = 6;
		static void at(float t, float (&w)[6]) { quinticWeights(t, w); }
	};

	template <class Weights>
	static OPENCORR_BODY bool sampleRow2DBody(const float* samples, size_t line, int width, int height, const WarpedRow& row, const float* along, int n, const float* weight, float* out)
	{
		const float right = (float)(width - 2), bottom = (float)(height - 2);
		const int N = Weights::N, back = N / 2 - 1;
		for (; n > 0; n -= PIECE, along += PIECE, out += PIECE)
		{
			const int m = n < PIECE ? n : PIECE;
			float x[PIECE], y[PIECE];
			int inside = 0;
#pragma omp simd reduction(+:inside)
			for (int i = 0; i < m; i++)
			{
				x[i] = row.x[0] + along[i] * (row.x[1] + along[i] * row.x[2]);
				y[i] = row.y[0] + along[i] * (row.y[1] + along[i] * row.y[2]);
				inside += (x[i] >= 1.f) & (y[i] >= 1.f) & (x[i] < right) & (y[i] < bottom);
			}
			if (inside < m)
			{
				for (int i = 0; i < m; i++)
				{
					if (x[i] >= 1.f && y[i] >= 1.f && x[i] < right && y[i] < bottom) continue;
					if (weight == nullptr || weight[i] != 0.f) return false;
					x[i] = y[i] = 1.f; //anywhere: it does not count
				}
			}

			int column[PIECE], above[PIECE];
			float wx[N][PIECE], wy[N][PIECE];
#pragma omp simd
			for (int i = 0; i < m; i++)
			{
				column[i] = (int)x[i];
				above[i] = (int)y[i];
				const float tx = x[i] - column[i], ty = y[i] - above[i];
				float a[N], c[N];
				Weights::at(tx, a);
				Weights::at(ty, c);
				for (int k = 0; k < N; k++) { wx[k][i] = a[k]; wy[k][i] = c[k]; }
			}

			for (int from = 0, to; from < m; from = to)
			{
				for (to = from + 1; to < m && column[to] == column[to - 1] + 1 && above[to] == above[from]; to++);
				const int length = to - from;
				const float* const s = samples + (above[from] - back) * (ptrdiff_t)line + column[from] - back;
				const float* const middle = s + back * line + back;
				float* const o = out + from;
				if (length < SHORT)
				{
					for (int i = from; i < to; i++)
					{
						const float* const p = s + i - from;
						const float here = p[back * line + back];
						float each[N] = { 0.f }, value = 0.f;
						for (int l = 0; l < N; l++)
							for (int k = 0; k < N; k++) each[k] += wy[l][i] * (p[k + l * line] - here);
						for (int k = 0; k < N; k++) value += wx[k][i] * each[k];
						out[i] = here + value;
					}
					continue;
				}
				float sum[PIECE] = { 0.f };
				for (int k = 0; k < N; k++)
				{
					const float* const p = s + k * line;
					const float* const w = wy[k] + from;
#pragma omp simd
					for (int i = 0; i < length; i++)
					{
						float across = 0.f;
						for (int j = 0; j < N; j++) across += wx[j][from + i] * (p[i + j] - middle[i]);
						sum[i] += w[i] * across;
					}
				}
				for (int i = 0; i < length; i++) o[i] = middle[i] + sum[i];
			}
			if (weight != nullptr)
			{
				for (int i = 0; i < m; i++) if (weight[i] == 0.f) out[i] = 0.f;
				weight += PIECE;
			}
		}
		return true;
	}

	template <class Weights>
	OPENCORR_WIDE static bool sampleRow2DWide(const float* samples, size_t line, int width, int height, const WarpedRow& row, const float* along, int n, const float* weight, float* out)
	{
		return sampleRow2DBody<Weights>(samples, line, width, height, row, along, n, weight, out);
	}

	bool BicubicBspline::sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const
	{
		return wideLoops() ? sampleRow2DWide<FourWeights>(samples.data(), width, width, height, row, along, n, weight, out)
			: sampleRow2DBody<FourWeights>(samples.data(), width, width, height, row, along, n, weight, out);
	}

	//quintic B-spline interpolation
	QuinticBspline::QuinticBspline(Image2D& image)
	{
		setImage(image);
	}

	void QuinticBspline::setImage(Image2D& image)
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

	//Turns `n` lots of `m` values, `stride` apart, into the coefficients whose spline goes
	//through them, the picture being mirrored at its edges (M. Unser et al, IEEE Transactions on
	//Signal Processing (1993) 41(2): 821-833). In double: each value is a running sum.
	static void quinticCoefficients(double* c, int n, int m)
	{
		const double pole[2] = { std::sqrt(67.5 - std::sqrt(4436.25)) + std::sqrt(26.25) - 6.5,
			std::sqrt(67.5 + std::sqrt(4436.25)) - std::sqrt(26.25) - 6.5 };
		std::vector<double> first(m);
		for (double z : pole)
		{
			const double gain = (1.0 - z) * (1.0 - 1.0 / z);
			for (size_t i = 0; i < (size_t)n * m; i++) c[i] *= gain;
			//0.43 to the fortieth is nothing
			std::fill(first.begin(), first.end(), 0.0);
			double power = 1.0;
			for (int i = 0; i < 40; i++, power *= z)
			{
				int from = i % (2 * n - 2);
				if (from >= n) from = 2 * n - 2 - from;
				for (int k = 0; k < m; k++) first[k] += power * c[(size_t)from * m + k];
			}
			std::copy(first.begin(), first.end(), c);
			for (int i = 1; i < n; i++)
			{
				double* const here = c + (size_t)i * m;
				for (int k = 0; k < m; k++) here[k] += z * here[k - m];
			}
			double* const last = c + (size_t)(n - 1) * m;
			for (int k = 0; k < m; k++) last[k] = z / (z * z - 1.0) * (z * last[k - m] + last[k]);
			for (int i = n - 2; i >= 0; i--)
			{
				double* const here = c + (size_t)i * m;
				for (int k = 0; k < m; k++) here[k] = z * (here[k + m] - here[k]);
			}
		}
	}

	void QuinticBspline::prepare()
	{
		line = (size_t)width + 2 * MARGIN;
		coefficients.resize(line * (height + 2 * MARGIN));
		float* const origin = coefficients.data() + MARGIN * line + MARGIN;
		const int LOT = 32; //columns, or rows, filtered together

#pragma omp parallel
		{
			std::vector<double> lot((size_t)LOT * std::max(width, height));
#pragma omp for
			for (int from = 0; from < height; from += LOT)
			{
				const int m = std::min(LOT, height - from);
				for (int x = 0; x < width; x++)
					for (int k = 0; k < m; k++) lot[(size_t)x * m + k] = interp_img->eg_mat(from + k, x);
				quinticCoefficients(lot.data(), width, m);
				for (int x = 0; x < width; x++)
					for (int k = 0; k < m; k++) origin[(from + k) * line + x] = (float)lot[(size_t)x * m + k];
			}
#pragma omp for
			for (int from = 0; from < width; from += LOT)
			{
				const int m = std::min(LOT, width - from);
				for (int y = 0; y < height; y++) std::copy_n(origin + y * line + from, m, &lot[(size_t)y * m]);
				quinticCoefficients(lot.data(), height, m);
				for (int y = 0; y < height; y++)
					for (int k = 0; k < m; k++) origin[y * line + from + k] = (float)lot[(size_t)y * m + k];
			}
			//mirrored over the edges, as the picture was taken to be
#pragma omp for
			for (int y = 0; y < height; y++)
			{
				float* const row = origin + y * line;
				for (int i = 1; i <= MARGIN; i++)
				{
					row[-i] = row[i];
					row[width - 1 + i] = row[width - 1 - i];
				}
			}
		}
		for (int i = 1; i <= MARGIN; i++)
		{
			float* const start = coefficients.data() + MARGIN * line;
			std::copy_n(start + i * line, line, start - i * line);
			std::copy_n(start + (height - 1 - i) * line, line, start + (height - 1 + i) * line);
		}
	}

	float QuinticBspline::compute(Point2D& location)
	{
		//written so that a NaN is out of bounds
		if (!(location.x >= 1 && location.y >= 1 && location.x < width - 2 && location.y < height - 2))
		{
			return OUT_OF_BOUNDS;
		}
		const int x = (int)location.x;
		const int y = (int)location.y;
		float across[6], down[6];
		quinticWeights(location.x - x, across);
		quinticWeights(location.y - y, down);

		//counted from the one just before the place, as in BicubicBspline
		const float* row = coefficients.data() + (y + MARGIN - 2) * line + x + MARGIN - 2;
		const float middle = row[2 * line + 2];
		float value = 0.f;
		for (int i = 0; i < 6; i++, row += line)
		{
			float sum = 0.f;
			for (int k = 0; k < 6; k++) sum += across[k] * (row[k] - middle);
			value += down[i] * sum;
		}
		return middle + value;
	}

	bool QuinticBspline::sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const
	{
		const float* const origin = coefficients.data() + MARGIN * line + MARGIN;
		return wideLoops() ? sampleRow2DWide<SixWeights>(origin, line, width, height, row, along, n, weight, out)
			: sampleRow2DBody<SixWeights>(origin, line, width, height, row, along, n, weight, out);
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

	//Filters along the lines, each of `n` values and `stride` after the one before: line i of
	//`out` from the seven lines on either side of line i of `in`, the outermost repeated.
	static OPENCORR_BODY void prefilterLinesBody(const float* in, size_t stride, int lines, int n, const float* factor, float* out)
	{
		for (int i = 0; i < lines; i++, out += n)
		{
			const float* const middle = in + i * stride;
#pragma omp simd
			for (int k = 0; k < n; k++) out[k] = factor[0] * middle[k];
			for (int reach = 1; reach < 8; reach++)
			{
				const float* const before = in + std::max(i - reach, 0) * stride;
				const float* const after = in + std::min(i + reach, lines - 1) * stride;
				const float f = factor[reach];
#pragma omp simd
				for (int k = 0; k < n; k++) out[k] += f * (before[k] + after[k]);
			}
		}
	}

	OPENCORR_WIDE static void prefilterLinesWide(const float* in, size_t stride, int lines, int n, const float* factor, float* out)
	{
		prefilterLinesBody(in, stride, lines, n, factor, out);
	}

	static void prefilterLines(const float* in, size_t stride, int lines, int n, const float* factor, float* out)
	{
		if (wideLoops()) prefilterLinesWide(in, stride, lines, n, factor, out);
		else prefilterLinesBody(in, stride, lines, n, factor, out);
	}

	//Filtered in place, a plane at a time: a second volume to filter into would be the most
	//this needs at any moment, and a volume may take most of the memory there is.
	void TricubicBspline::prepare()
	{
		if (coefficient != nullptr)
		{
			delete3D(coefficient);
		}
		coefficient = new3D(dim_z, dim_y, dim_x);
		const size_t slice = (size_t)dim_x * dim_y;
		const float* const factor = BSPLINE_PREFILTER;

#pragma omp parallel
		{
			std::vector<float> line(dim_x + 14), plane(slice);
			//along x and y
#pragma omp for
			for (int z = 0; z < dim_z; z++)
			{
				for (int y = 0; y < dim_y; y++)
				{
					const float* const from = interp_img->vol_mat[z][y];
					std::copy_n(from, dim_x, &line[7]);
					std::fill_n(&line[0], 7, from[0]);
					std::fill_n(&line[dim_x + 7], 7, from[dim_x - 1]);
					const float* const p = &line[7];
					float* const out = &plane[(size_t)y * dim_x];
					for (int x = 0; x < dim_x; x++)
					{
						out[x] = factor[0] * p[x] + factor[1] * (p[x - 1] + p[x + 1]) + factor[2] * (p[x - 2] + p[x + 2])
							+ factor[3] * (p[x - 3] + p[x + 3]) + factor[4] * (p[x - 4] + p[x + 4]) + factor[5] * (p[x - 5] + p[x + 5])
							+ factor[6] * (p[x - 6] + p[x + 6]) + factor[7] * (p[x - 7] + p[x + 7]);
					}
				}
				prefilterLines(plane.data(), dim_x, dim_y, dim_x, factor, coefficient[z][0]);
			}

			//along z
			plane.resize((size_t)dim_x * dim_z);
#pragma omp for
			for (int y = 0; y < dim_y; y++)
			{
				prefilterLines(coefficient[0][y], slice, dim_z, dim_x, factor, plane.data());
				for (int z = 0; z < dim_z; z++) std::copy_n(&plane[(size_t)z * dim_x], dim_x, coefficient[z][y]);
			}
		}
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

	//as BicubicBspline's
	static OPENCORR_BODY bool sampleRow3DBody(const float* coefficients, int dim_x, int dim_y, int dim_z, const WarpedRow& row, const float* along, int n, const float* weight, float* out)
	{
		const float right = (float)(dim_x - 2), bottom = (float)(dim_y - 2), back = (float)(dim_z - 2);
		const size_t line = dim_x, slice = line * dim_y;
		for (; n > 0; n -= PIECE, along += PIECE, out += PIECE)
		{
			const int m = n < PIECE ? n : PIECE;
			float x[PIECE], y[PIECE], z[PIECE];
			int inside = 0;
#pragma omp simd reduction(+:inside)
			for (int i = 0; i < m; i++)
			{
				x[i] = row.x[0] + along[i] * row.x[1];
				y[i] = row.y[0] + along[i] * row.y[1];
				z[i] = row.z[0] + along[i] * row.z[1];
				inside += (x[i] >= 1.f) & (y[i] >= 1.f) & (z[i] >= 1.f) & (x[i] < right) & (y[i] < bottom) & (z[i] < back);
			}
			if (inside < m)
			{
				for (int i = 0; i < m; i++)
				{
					if (x[i] >= 1.f && y[i] >= 1.f && z[i] >= 1.f && x[i] < right && y[i] < bottom && z[i] < back) continue;
					if (weight == nullptr || weight[i] != 0.f) return false;
					x[i] = y[i] = z[i] = 1.f;
				}
			}

			int column[PIECE], above[PIECE], before[PIECE];
			float wx[4][PIECE], wy[4][PIECE], wz[4][PIECE];
#pragma omp simd
			for (int i = 0; i < m; i++)
			{
				column[i] = (int)x[i];
				above[i] = (int)y[i];
				before[i] = (int)z[i];
				const float tx = x[i] - column[i], ty = y[i] - above[i], tz = z[i] - before[i];
				wx[0][i] = basis0(tx); wx[1][i] = basis1(tx); wx[2][i] = basis2(tx); wx[3][i] = basis3(tx);
				wy[0][i] = basis0(ty); wy[1][i] = basis1(ty); wy[2][i] = basis2(ty); wy[3][i] = basis3(ty);
				wz[0][i] = basis0(tz); wz[1][i] = basis1(tz); wz[2][i] = basis2(tz); wz[3][i] = basis3(tz);
			}

			for (int from = 0, to; from < m; from = to)
			{
				for (to = from + 1; to < m && column[to] == column[to - 1] + 1 && above[to] == above[from] && before[to] == before[from]; to++);
				const int length = to - from;
				const float* const s = coefficients + (before[from] - 1) * slice + (above[from] - 1) * line + column[from] - 1;
				if (length < SHORT)
				{
					for (int i = from; i < to; i++)
					{
						const float* p = s + i - from;
						const float w0 = wy[0][i], w1 = wy[1][i], w2 = wy[2][i], w3 = wy[3][i];
						float each[4] = { 0.f, 0.f, 0.f, 0.f };
						for (int l = 0; l < 4; l++, p += slice)
						{
							const float deep = wz[l][i];
							for (int k = 0; k < 4; k++)
							{
								each[k] += deep * (w0 * p[k] + w1 * p[k + line] + w2 * p[k + 2 * line] + w3 * p[k + 3 * line]);
							}
						}
						out[i] = wx[0][i] * each[0] + wx[1][i] * each[1] + wx[2][i] * each[2] + wx[3][i] * each[3];
					}
					continue;
				}
				const float *x0 = wx[0] + from, *x1 = wx[1] + from, *x2 = wx[2] + from, *x3 = wx[3] + from;
				float sum[PIECE] = { 0.f };
				const float *y0 = wy[0] + from, *y1 = wy[1] + from, *y2 = wy[2] + from, *y3 = wy[3] + from;
				for (int l = 0; l < 4; l++)
				{
					const float* const deep = wz[l] + from;
					const float *p = s + l * slice, *q = p + line, *r = q + line, *t = r + line;
#pragma omp simd
					for (int i = 0; i < length; i++)
					{
						sum[i] += deep[i] * (y0[i] * (x0[i] * p[i] + x1[i] * p[i + 1] + x2[i] * p[i + 2] + x3[i] * p[i + 3])
							+ y1[i] * (x0[i] * q[i] + x1[i] * q[i + 1] + x2[i] * q[i + 2] + x3[i] * q[i + 3])
							+ y2[i] * (x0[i] * r[i] + x1[i] * r[i + 1] + x2[i] * r[i + 2] + x3[i] * r[i + 3])
							+ y3[i] * (x0[i] * t[i] + x1[i] * t[i + 1] + x2[i] * t[i + 2] + x3[i] * t[i + 3]));
					}
				}
				for (int i = 0; i < length; i++) out[from + i] = sum[i];
			}
			if (weight != nullptr)
			{
				for (int i = 0; i < m; i++) if (weight[i] == 0.f) out[i] = 0.f;
				weight += PIECE;
			}
		}
		return true;
	}

	OPENCORR_WIDE static bool sampleRow3DWide(const float* coefficients, int dim_x, int dim_y, int dim_z, const WarpedRow& row, const float* along, int n, const float* weight, float* out)
	{
		return sampleRow3DBody(coefficients, dim_x, dim_y, dim_z, row, along, n, weight, out);
	}

	bool TricubicBspline::sampleRow(const WarpedRow& row, const float* along, int n, const float* weight, float* out) const
	{
		return wideLoops() ? sampleRow3DWide(coefficient[0][0], dim_x, dim_y, dim_z, row, along, n, weight, out) : sampleRow3DBody(coefficient[0][0], dim_x, dim_y, dim_z, row, along, n, weight, out);
	}

}//namespace opencorr
