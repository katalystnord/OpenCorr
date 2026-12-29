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
#include <limits>
#include <string>

#include "oc_mask.h"

namespace opencorr
{
	namespace
	{
		//true where any of `invalid` lies within `reach` along one axis: a running count
		//over the window, so the cost does not grow with the reach. Pixels beyond the
		//ends count as valid.
		void growAlongRows(const Eigen::Array<uint8_t, Eigen::Dynamic, Eigen::Dynamic>& invalid,
			Eigen::Array<uint8_t, Eigen::Dynamic, Eigen::Dynamic>& grown, int reach)
		{
			const int rows = (int)invalid.rows(), cols = (int)invalid.cols();
			grown.setZero(rows, cols);
			for (int r = 0; r < rows; r++)
			{
				int count = 0;
				for (int c = 0; c < std::min(reach, cols); c++)
				{
					count += invalid(r, c);
				}
				for (int c = 0; c < cols; c++)
				{
					if (c + reach < cols) count += invalid(r, c + reach);
					if (c - reach - 1 >= 0) count -= invalid(r, c - reach - 1);
					grown(r, c) = count > 0 ? 1 : 0;
				}
			}
		}
	}

	ValidPixelMask2D::ValidPixelMask2D(const Shape2D& valid_region, int width, int height, int pull_in)
		: width(width), height(height), pull_in(pull_in)
	{
		if (width < 1 || height < 1 || pull_in < 0)
		{
			throw std::string("ValidPixelMask2D: the image must have pixels, and pull_in must not be negative");
		}

		Eigen::Array<uint8_t, Eigen::Dynamic, Eigen::Dynamic> invalid(height, width);
		for (int y = 0; y < height; y++)
		{
			for (int x = 0; x < width; x++)
			{
				invalid(y, x) = valid_region.contains(x, y) ? 0 : 1;
			}
		}

		//a square neighbourhood is separable: grow along rows, then along columns
		if (pull_in > 0)
		{
			Eigen::Array<uint8_t, Eigen::Dynamic, Eigen::Dynamic> along_rows, along_both;
			growAlongRows(invalid, along_rows, pull_in);
			Eigen::Array<uint8_t, Eigen::Dynamic, Eigen::Dynamic> transposed = along_rows.transpose();
			growAlongRows(transposed, along_both, pull_in);
			invalid = along_both.transpose();
		}

		valid = 1 - invalid;
	}

	void ValidPixelMask2D::leaveOut(const Eigen::Array<uint8_t, Eigen::Dynamic, Eigen::Dynamic>& pixels)
	{
		if (pixels.rows() != height || pixels.cols() != width)
		{
			throw std::string("ValidPixelMask2D: a value is needed for each pixel of the image");
		}
		if (left_out.size() == 0)
		{
			left_out.setZero(height, width);
		}
		left_out = (left_out != 0 || pixels != 0).cast<uint8_t>();
	}

	bool ValidPixelMask2D::isValid(int x, int y) const
	{
		return isGround(x, y) && (left_out.size() == 0 || x < 0 || y < 0 || x >= width || y >= height || left_out(y, x) == 0);
	}

	bool ValidPixelMask2D::isGround(int x, int y) const
	{
		if (x < 0 || y < 0 || x >= width || y >= height)
		{
			return true;
		}
		return valid(y, x) != 0;
	}

	int ValidPixelMask2D::validCount(int center_x, int center_y, int radius_x, int radius_y) const
	{
		int count = 0;
		for (int y = center_y - radius_y; y <= center_y + radius_y; y++)
		{
			for (int x = center_x - radius_x; x <= center_x + radius_x; x++)
			{
				count += isValid(x, y) ? 1 : 0;
			}
		}
		if (count == (2 * radius_x + 1) * (2 * radius_y + 1))
		{
			return count; //nearly every subset, and nothing to follow
		}
		Eigen::MatrixXf weight;
		return fillWeight(center_x, center_y, radius_x, radius_y, weight);
	}

	float ValidPixelMask2D::validShare(int center_x, int center_y, int radius_x, int radius_y) const
	{
		const int size = (2 * radius_x + 1) * (2 * radius_y + 1);
		return (float)validCount(center_x, center_y, radius_x, radius_y) / (float)size;
	}

	int ValidPixelMask2D::fillWeight(int center_x, int center_y, int radius_x, int radius_y, Eigen::MatrixXf& weight) const
	{
		const int rows = 2 * radius_y + 1, cols = 2 * radius_x + 1;
		weight.resize(rows, cols);
		int count = 0;
		for (int c = 0; c < cols; c++)
		{
			for (int r = 0; r < rows; r++)
			{
				const bool ok = isGround(center_x + c - radius_x, center_y + r - radius_y);
				weight(r, c) = ok ? 1.f : 0.f;
				count += ok ? 1 : 0;
			}
		}
		if (count == 0)
		{
			return 0;
		}
		if (count == rows * cols)
		{
			return withoutLeftOut(center_x - radius_x, center_y - radius_y, count, weight);
		}

		int start = radius_x * rows + radius_y; //counted down the columns, as the matrix is kept
		if (weight(radius_y, radius_x) == 0.f)
		{
			int nearest = std::numeric_limits<int>::max();
			for (int c = 0; c < cols; c++)
			{
				for (int r = 0; r < rows; r++)
				{
					const int distance = (r - radius_y) * (r - radius_y) + (c - radius_x) * (c - radius_x);
					if (weight(r, c) != 0.f && distance < nearest)
					{
						nearest = distance;
						start = c * rows + r;
					}
				}
			}
		}
		//2 marks what is reached
		std::vector<int> reached(1, start);
		weight.data()[start] = 2.f;
		for (size_t i = 0; i < reached.size(); i++)
		{
			const int r = reached[i] % rows, c = reached[i] / rows;
			const int beside[4][2] = { { r - 1, c }, { r + 1, c }, { r, c - 1 }, { r, c + 1 } };
			for (const auto& at : beside)
			{
				const int x = center_x + at[1] - radius_x, y = center_y + at[0] - radius_y;
				if (at[0] >= 0 && at[1] >= 0 && at[0] < rows && at[1] < cols && weight(at[0], at[1]) == 1.f
					&& x >= 0 && y >= 0 && x < width && y < height)
				{
					weight(at[0], at[1]) = 2.f;
					reached.push_back(at[1] * rows + at[0]);
				}
			}
		}
		weight = (weight.array() == 2.f).cast<float>();
		return withoutLeftOut(center_x - radius_x, center_y - radius_y, (int)reached.size(), weight);
	}

	int ValidPixelMask2D::withoutLeftOut(int left, int top, int count, Eigen::MatrixXf& weight) const
	{
		if (left_out.size() == 0)
		{
			return count;
		}
		for (int c = 0; c < weight.cols(); c++)
		{
			for (int r = 0; r < weight.rows(); r++)
			{
				if (weight(r, c) != 0.f && !isValid(left + c, top + r))
				{
					weight(r, c) = 0.f;
					count--;
				}
			}
		}
		return count;
	}

	int ValidPixelMask2D::invalidCount() const
	{
		return (int)(left_out.size() == 0 ? (valid == 0).count() : (valid == 0 || left_out != 0).count());
	}


	namespace
	{
		//growAlongRows() for one line of a volume, `stride` apart, through `line`
		void growLine(uint8_t* first, size_t stride, int n, int reach, std::vector<uint8_t>& line)
		{
			line.resize(n);
			int count = 0;
			for (int i = 0; i < std::min(reach, n); i++) count += first[i * stride] == 0;
			for (int i = 0; i < n; i++)
			{
				if (i + reach < n) count += first[(size_t)(i + reach) * stride] == 0;
				if (i - reach - 1 >= 0) count -= first[(size_t)(i - reach - 1) * stride] == 0;
				line[i] = count == 0;
			}
			for (int i = 0; i < n; i++) first[i * stride] = line[i];
		}
	}

	ValidVoxelMask3D::ValidVoxelMask3D(const std::vector<uint8_t>& valid, int dim_x, int dim_y, int dim_z, int pull_in)
		: dim_x(dim_x), dim_y(dim_y), dim_z(dim_z), pull_in(pull_in), valid(valid)
	{
		if (dim_x < 1 || dim_y < 1 || dim_z < 1 || pull_in < 0 || valid.size() != (size_t)dim_x * dim_y * dim_z)
		{
			throw std::string("ValidVoxelMask3D: a byte is needed for each voxel, and pull_in must not be negative");
		}

		//a cube is separable: grow what is not valid along x, then y, then z
		uint8_t* const all = this->valid.data();
		const size_t slice = (size_t)dim_x * dim_y;
#pragma omp parallel
		{
			std::vector<uint8_t> line;
#pragma omp for
			for (int z = 0; z < dim_z; z++)
			{
				for (int y = 0; y < dim_y; y++) growLine(all + z * slice + (size_t)y * dim_x, 1, dim_x, pull_in, line);
				for (int x = 0; x < dim_x; x++) growLine(all + z * slice + x, dim_x, dim_y, pull_in, line);
			}
#pragma omp for
			for (int y = 0; y < dim_y; y++)
			{
				for (int x = 0; x < dim_x; x++) growLine(all + (size_t)y * dim_x + x, slice, dim_z, pull_in, line);
			}
		}
	}

	bool ValidVoxelMask3D::isValid(int x, int y, int z) const
	{
		if (x < 0 || y < 0 || z < 0 || x >= dim_x || y >= dim_y || z >= dim_z)
		{
			return true;
		}
		return valid[((size_t)z * dim_y + y) * dim_x + x] != 0;
	}

	int ValidVoxelMask3D::validCount(int center_x, int center_y, int center_z, int radius_x, int radius_y, int radius_z) const
	{
		int count = 0;
		for (int z = center_z - radius_z; z <= center_z + radius_z; z++)
		{
			for (int y = center_y - radius_y; y <= center_y + radius_y; y++)
			{
				for (int x = center_x - radius_x; x <= center_x + radius_x; x++) count += isValid(x, y, z);
			}
		}
		return count;
	}

	int ValidVoxelMask3D::fillRow(int x, int y, int z, int n, float* weight) const
	{
		int count = 0;
		for (int i = 0; i < n; i++)
		{
			const bool ok = isValid(x + i, y, z);
			weight[i] = ok ? 1.f : 0.f;
			count += ok;
		}
		return count;
	}

}//namespace opencorr
