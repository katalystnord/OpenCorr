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

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <unordered_map>

#include "oc_camera_calibrator.h"
#include "oc_nearest_neighbor.h"

namespace opencorr
{
	namespace
	{
		//a dark patch that may be a dot. It need not even be round: counting along the board to
		//its rings, and then the size, tell a dot from lettering, dirt or a speckled background
		struct Dot
		{
			cv::Point2d center; //of its darkness, not of its outline
			double area; //of the outline, hole included
			double hole; //area of the hole, 0 for a solid dot
			double size; //area by how much darkness there is, which blur does not change
		};

		//The dark patches of a picture, each with the center of its darkness. A patch is dark
		//against the mean of a window around it, so that light falling off across the board
		//does not matter; the window has to be wider than a few dots, and since nothing is
		//known yet about how large the board is in the picture, the caller tries several.
		std::vector<Dot> findDots(const cv::Mat& smooth, int window, double contrast)
		{
			cv::Mat dark;
			cv::adaptiveThreshold(smooth, dark, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV, window, contrast);

			std::vector<std::vector<cv::Point>> outlines;
			std::vector<cv::Vec4i> hierarchy;
			cv::findContours(dark, outlines, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);

			std::vector<Dot> dots;
			for (size_t i = 0; i < outlines.size(); i++)
			{
				if (hierarchy[i][3] >= 0) //the outline of a hole
				{
					continue;
				}
				//contourArea() runs through the pixel centers and so misses half a pixel all round
				const double area = cv::contourArea(outlines[i]) + 0.5 * outlines[i].size();
				const cv::Rect box = cv::boundingRect(outlines[i]);
				if (area < 20.0 || area > 0.05 * smooth.total()
					|| box.x < 3 || box.y < 3 || box.br().x > smooth.cols - 3 || box.br().y > smooth.rows - 3)
				{
					continue; //a speck, too large, or cut off by the edge of the picture
				}
				Dot dot;
				dot.area = area;
				dot.hole = 0.0;
				int holes = 0;
				for (int k = hierarchy[i][2]; k >= 0; k = hierarchy[k][0])
				{
					const double hole = cv::contourArea(outlines[k]) - 0.5 * outlines[k].size();
					if (hole > 0.02 * area) //less is noise
					{
						holes++;
						dot.hole = hole;
					}
				}
				if (holes > 1)
				{
					continue;
				}

				//the center of the darkness, over the outline and two pixels more, against the
				//light just outside: every pixel of the edge counts by how dark it is, where an
				//outline can only say in or out
				const cv::Rect around = cv::Rect(box.x - 3, box.y - 3, box.width + 6, box.height + 6)
					& cv::Rect(0, 0, smooth.cols, smooth.rows);
				cv::Mat inside = cv::Mat::zeros(around.size(), CV_8U);
				cv::drawContours(inside, outlines, (int)i, cv::Scalar(255), cv::FILLED, cv::LINE_8, cv::noArray(), 0, -around.tl());
				cv::Mat wide, wider;
				cv::dilate(inside, wide, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
				cv::dilate(wide, wider, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
				const cv::Mat gray = smooth(around);
				double light = 0.0;
				int rim = 0;
				for (int y = 0; y < around.height; y++)
				{
					for (int x = 0; x < around.width; x++)
					{
						if (wider.at<uchar>(y, x) && !wide.at<uchar>(y, x))
						{
							light += gray.at<uchar>(y, x);
							rim++;
						}
					}
				}
				if (rim == 0)
				{
					continue;
				}
				light /= rim;
				double sum = 0.0, sum_x = 0.0, sum_y = 0.0;
				for (int y = 0; y < around.height; y++)
				{
					for (int x = 0; x < around.width; x++)
					{
						if (wide.at<uchar>(y, x))
						{
							const double darkness = light - gray.at<uchar>(y, x);
							sum += darkness;
							sum_x += darkness * x;
							sum_y += darkness * y;
						}
					}
				}
				if (sum <= 0.0)
				{
					continue;
				}
				dot.center = cv::Point2d(around.x + sum_x / sum, around.y + sum_y / sum);
				std::vector<uchar> values;
				for (int y = 0; y < around.height; y++)
				{
					for (int x = 0; x < around.width; x++)
					{
						if (inside.at<uchar>(y, x))
						{
							values.push_back(gray.at<uchar>(y, x));
						}
					}
				}
				std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
				dot.size = sum / std::max(1.0, light - values[values.size() / 2]);
				dots.push_back(dot);
			}
			return dots;
		}

		//the dots of a board by grid position (row * columns + column), -1 where none was found
		struct Numbered
		{
			std::vector<int> dot;
			int count = 0;
		};

		//The first step of each axis is the nearest dot on the way to that axis's ring, or
		//half of that where the first dot is missing. Counting from there has to arrive at
		//the ring after as many steps as the board has, which few wrong guesses do.
		bool firstStep(const std::vector<Dot>& dots, int origin, int ring, int steps, cv::Point2d& step)
		{
			const cv::Point2d start = dots[origin].center;
			const cv::Point2d way = dots[ring].center - start;
			const double length = std::hypot(way.x, way.y);
			double nearest = 1.001 * length;
			cv::Point2d first;
			for (const Dot& dot : dots)
			{
				const cv::Point2d to = dot.center - start;
				const double along = to.dot(way) / length, across = std::fabs(to.cross(way)) / length;
				if (along > 1.0 && along < nearest && across < 0.15 * along)
				{
					nearest = along;
					first = to;
				}
			}
			for (double part : { 1.0, 0.5 })
			{
				step = first * part;
				cv::Point2d here = start, pace = step;
				for (int i = 0; i < steps; i++)
				{
					const cv::Point2d expected = here + pace;
					double off = 0.3 * std::hypot(pace.x, pace.y);
					cv::Point2d next = expected; //a missing dot is stepped over
					for (const Dot& dot : dots)
					{
						const double distance = std::hypot(dot.center.x - expected.x, dot.center.y - expected.y);
						if (distance < off)
						{
							off = distance;
							next = dot.center;
						}
					}
					pace = next - here;
					here = next;
				}
				if (here == dots[ring].center)
				{
					return true;
				}
			}
			return false;
		}

		//Numbers the dots outward from the origin ring, each from where its neighbor says it
		//should be, so that neither perspective nor the lens can add up along a row. Given a
		//guess at which ring is which; a wrong guess does not arrive at the other two rings
		//where they should be, and returns nothing. What is not a dot but lies where one
		//should be is numbered here and dropped by its size in correctForSlant().
		Numbered numberDots(const std::vector<Dot>& dots, const std::vector<int>& rings, int origin, int x_ring, int y_ring,
			cv::Point2d step_x, cv::Point2d step_y,
			int columns, int rows, cv::Point origin_cell, cv::Point x_cell, cv::Point y_cell)
		{
			const Numbered none;
			Numbered result;
			result.dot.assign((size_t)columns * rows, -1);
			std::vector<char> used(dots.size(), 0);
			struct Cell
			{
				int column, row;
				cv::Point2d step_x, step_y;
			};
			std::vector<Cell> queue;
			auto place = [&](int column, int row, int dot, cv::Point2d sx, cv::Point2d sy)
			{
				result.dot[(size_t)row * columns + column] = dot;
				used[dot] = 1;
				result.count++;
				queue.push_back({ column, row, sx, sy });
			};
			place(origin_cell.x, origin_cell.y, origin, step_x, step_y);
			for (size_t q = 0; q < queue.size(); q++)
			{
				const Cell from = queue[q];
				const Dot& here = dots[result.dot[(size_t)from.row * columns + from.column]];
				for (const cv::Point& move : { cv::Point(1, 0), cv::Point(-1, 0), cv::Point(0, 1), cv::Point(0, -1) })
				{
					const int column = from.column + move.x, row = from.row + move.y;
					if (column < 0 || column >= columns || row < 0 || row >= rows || result.dot[(size_t)row * columns + column] >= 0)
					{
						continue;
					}
					const cv::Point2d step = move.x != 0 ? from.step_x * move.x : from.step_y * move.y;
					const double reach = 0.3 * std::hypot(step.x, step.y);
					int best = -1;
					double best_distance = reach;
					for (size_t k = 0; k < dots.size(); k++)
					{
						const cv::Point2d off = dots[k].center - here.center - step;
						const double distance = std::hypot(off.x, off.y);
						if (!used[k] && distance < best_distance)
						{
							best = (int)k;
							best_distance = distance;
						}
					}
					if (best >= 0)
					{
						const cv::Point2d taken = (dots[best].center - here.center) * (move.x + move.y);
						place(column, row, best, move.x != 0 ? taken : from.step_x, move.x != 0 ? from.step_y : taken);
					}
				}
			}

			//counting to the rings has settled this already; it costs nothing to hold the whole
			//board to it, and a wrongly numbered board must never get through
			if (result.dot[(size_t)x_cell.y * columns + x_cell.x] != x_ring || result.dot[(size_t)y_cell.y * columns + y_cell.x] != y_ring)
			{
				return none;
			}
			//What the walk did not reach: beyond a missing dot, or where the board is seen so
			//steeply that its steps grow too fast. The dots it did number say where the rest are.
			for (int before = 0; before != result.count && result.count < columns * rows;)
			{
				before = result.count;
				std::vector<cv::Point2f> grid, seen;
				for (int index = 0; index < columns * rows; index++)
				{
					if (result.dot[index] >= 0)
					{
						grid.push_back(cv::Point2f((float)(index % columns), (float)(index / columns)));
						seen.push_back(cv::Point2f(dots[result.dot[index]].center));
					}
				}
				const cv::Mat fitted = cv::findHomography(grid, seen, 0);
				if (fitted.empty())
				{
					break;
				}
				const cv::Matx33d h = fitted;
				const auto at = [&h](double x, double y)
				{
					const cv::Vec3d p = h * cv::Vec3d(x, y, 1.0);
					return cv::Point2d(p[0] / p[2], p[1] / p[2]);
				};
				for (int index = 0; index < columns * rows; index++)
				{
					if (result.dot[index] >= 0)
					{
						continue;
					}
					const int column = index % columns, row = index / columns;
					const cv::Point2d where = at(column, row);
					const cv::Point2d sx = at(column + 0.5, row) - at(column - 0.5, row), sy = at(column, row + 0.5) - at(column, row - 0.5);
					double nearest = 0.25 * std::min(std::hypot(sx.x, sx.y), std::hypot(sy.x, sy.y));
					int best = -1;
					for (size_t k = 0; k < dots.size(); k++)
					{
						const cv::Point2d off = dots[k].center - where;
						if (!used[k] && std::hypot(off.x, off.y) < nearest)
						{
							best = (int)k;
							nearest = std::hypot(off.x, off.y);
						}
					}
					if (best >= 0)
					{
						result.dot[index] = best;
						used[best] = 1;
						result.count++;
					}
				}
			}

			//and no other place of the board holds a ring
			for (int ring : rings)
			{
				if (ring != origin && ring != x_ring && ring != y_ring && used[ring])
				{
					return none;
				}
			}
			return result;
		}

		//Where the board's dots appear to be and where they are differ: a circle seen at a
		//slant is an ellipse whose middle is not the picture of the circle's middle, by some
		//0.05 px at 35 degrees on an ordinary board. Moves every center there.
		//
		//Drops the dots that are not the size the others are: something lies over part of
		//them, or touches them, and their middle is not the dot's.
		void correctForSlant(std::vector<cv::Point2f>& points, std::vector<int>& indices, const std::vector<Dot>& dots, int columns)
		{
			std::vector<cv::Point2f> grid;
			for (int index : indices)
			{
				grid.push_back(cv::Point2f((float)(index % columns), (float)(index / columns)));
			}
			const cv::Mat found = cv::findHomography(grid, points, 0);
			if (found.empty())
			{
				return;
			}
			const cv::Matx33d h = found;
			//how large a dot is on the board, in grid steps: the same for all of them, so the
			//middle of what the solid ones say
			std::vector<double> sizes, own(points.size(), 0.0);
			for (size_t i = 0; i < points.size(); i++)
			{
				if (dots[i].hole == 0.0)
				{
					//how large one square of the grid is in the picture, here
					const double depth = h(2, 0) * grid[i].x + h(2, 1) * grid[i].y + h(2, 2);
					const double square = std::fabs(cv::determinant(h) / (depth * depth * depth));
					own[i] = dots[i].size / (CV_PI * square);
					sizes.push_back(own[i]);
				}
			}
			if (sizes.empty())
			{
				return;
			}
			std::nth_element(sizes.begin(), sizes.begin() + sizes.size() / 2, sizes.end());
			const double r2 = sizes[sizes.size() / 2];
			size_t kept = 0;
			for (size_t i = 0; i < points.size(); i++)
			{
				const cv::Vec3d p = h * cv::Vec3d(grid[i].x, grid[i].y, 1.0);
				//a circle about (x, y) as a conic, and its picture's middle
				const double x = grid[i].x, y = grid[i].y;
				const cv::Matx33d dual(x * x - r2, x * y, x, x * y, y * y - r2, y, x, y, 1.0);
				const cv::Matx33d image = h * dual * h.t();
				cv::Point2d shift(image(0, 2) / image(2, 2) - p[0] / p[2], image(1, 2) / image(2, 2) - p[1] / p[2]);
				//what is missing from a ring is a smaller circle, whose middle is off by less
				shift *= 1.0 + dots[i].hole / dots[i].area;
				if (own[i] > 0.0 && std::fabs(own[i] / r2 - 1.0) > 0.15)
				{
					continue;
				}
				points[kept] = points[i] - cv::Point2f(shift);
				indices[kept++] = indices[i];
			}
			points.resize(kept);
			indices.resize(kept);
		}
	}

	CameraCalibrator::CameraCalibrator(int board_width, int board_height, float square_size)
		: target_type(CalibrationTargetType::CHECKER_BOARD),
		board_width(board_width), board_height(board_height), square_size(square_size)
	{
		for (int r = 0; r < board_height; r++)
		{
			for (int c = 0; c < board_width; c++)
			{
				object_points_template.push_back(cv::Point3f(c * square_size, r * square_size, 0.f));
			}
		}
	}

	CameraCalibrator::CameraCalibrator(int num_fiducials_x, int num_fiducials_y, float dot_spacing,
		int origin_x, int origin_y, int num_fiducials_origin_to_x_marker, int num_fiducials_origin_to_y_marker)
		: target_type(CalibrationTargetType::DOT_TARGET),
		board_width(num_fiducials_x), board_height(num_fiducials_y), square_size(dot_spacing),
		dot_origin_x(origin_x), dot_origin_y(origin_y),
		dot_origin_to_x_marker(num_fiducials_origin_to_x_marker), dot_origin_to_y_marker(num_fiducials_origin_to_y_marker)
	{
		for (int r = 0; r < board_height; r++)
		{
			for (int c = 0; c < board_width; c++)
			{
				object_points_template.push_back(cv::Point3f(c * square_size, r * square_size, 0.f));
			}
		}
	}

	CameraCalibrator::~CameraCalibrator() {}

	bool CameraCalibrator::loadAndCheckSize(const std::string& image_path, cv::Mat& img, cv::Size& size, bool& size_set)
	{
		img = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
		if (img.empty())
		{
			std::cerr << "CameraCalibrator: failed to load image: " << image_path << std::endl;
			return false;
		}

		if (!size_set)
		{
			size = img.size();
			size_set = true;
		}
		else if (img.size() != size)
		{
			std::cerr << "CameraCalibrator: image size mismatch, excluding: " << image_path << std::endl;
			return false;
		}

		return true;
	}

	bool CameraCalibrator::detectCorners(const std::string& image_path, std::vector<cv::Point2f>& corners, cv::Size& size, bool& size_set)
	{
		cv::Mat img;
		if (!loadAndCheckSize(image_path, img, size, size_set))
		{
			return false;
		}

		bool found = cv::findChessboardCorners(img, cv::Size(board_width, board_height), corners,
			cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);

		if (!found)
		{
			std::cerr << "CameraCalibrator: checkerboard not found, excluding: " << image_path << std::endl;
			return false;
		}

		cv::cornerSubPix(img, corners, cv::Size(11, 11), cv::Size(-1, -1),
			cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.01));

		return true;
	}

	bool CameraCalibrator::detectDots(const std::string& image_path, std::vector<cv::Point2f>& dots_out, std::vector<int>& grid_indices_out, cv::Size& size, bool& size_set)
	{
		dots_out.clear();
		grid_indices_out.clear();

		cv::Mat img;
		if (!loadAndCheckSize(image_path, img, size, size_set))
		{
			return false;
		}

		if (dot_origin_to_x_marker <= 1 || dot_origin_to_y_marker <= 1)
		{
			std::cerr << "CameraCalibrator: num_fiducials_origin_to_x/y_marker must be > 1" << std::endl;
			return false;
		}
		const cv::Point origin_cell(dot_origin_x, dot_origin_y);
		const cv::Point x_cell(dot_origin_x + dot_origin_to_x_marker - 1, dot_origin_y);
		const cv::Point y_cell(dot_origin_x, dot_origin_y + dot_origin_to_y_marker - 1);
		if (origin_cell.x < 0 || origin_cell.y < 0 || x_cell.x >= board_width || y_cell.y >= board_height)
		{
			std::cerr << "CameraCalibrator: a marker lies outside the board, check origin_x/y and num_fiducials_origin_to_x/y_marker" << std::endl;
			return false;
		}

		cv::Mat smooth;
		cv::GaussianBlur(img, smooth, cv::Size(), 0.8);
		cv::Scalar mean, spread;
		cv::meanStdDev(smooth, mean, spread);

		//every window, and every way of reading its rings; the one that finds most dots wins
		Numbered best;
		std::vector<Dot> best_dots;
		const int longest = std::max(img.cols, img.rows);
		for (int share : { 6, 14, 32 })
		{
			const std::vector<Dot> dots = findDots(smooth, std::max(15, longest / share) | 1, 0.25 * spread[0]);
			std::vector<int> rings;
			for (size_t i = 0; i < dots.size(); i++)
			{
				if (dots[i].hole > 0.05 * dots[i].area && dots[i].hole < 0.6 * dots[i].area)
				{
					rings.push_back((int)i);
				}
			}
			for (int origin : rings)
			{
				//the rings that a count along the board from here arrives at
				std::vector<std::pair<int, cv::Point2d>> on_x, on_y;
				for (int ring : rings)
				{
					cv::Point2d step;
					if (ring != origin && firstStep(dots, origin, ring, x_cell.x - origin_cell.x, step))
					{
						on_x.push_back({ ring, step });
					}
					if (ring != origin && firstStep(dots, origin, ring, y_cell.y - origin_cell.y, step))
					{
						on_y.push_back({ ring, step });
					}
				}
				for (const auto& x : on_x)
				{
					for (const auto& y : on_y)
					{
						if (x.first == y.first)
						{
							continue;
						}
						Numbered numbered = numberDots(dots, rings, origin, x.first, y.first, x.second, y.second,
							board_width, board_height, origin_cell, x_cell, y_cell);
						if (numbered.count > best.count)
						{
							best = numbered;
							best_dots = dots;
						}
					}
				}
			}
			if (best.count == board_width * board_height)
			{
				break;
			}
		}
		if (best.count == 0)
		{
			std::cerr << "CameraCalibrator: could not find all three rings of the board (each must be in the picture), excluding: " << image_path << std::endl;
			return false;
		}
		std::vector<Dot> placed;
		for (int index = 0; index < (int)best.dot.size(); index++)
		{
			if (best.dot[index] >= 0)
			{
				placed.push_back(best_dots[best.dot[index]]);
				dots_out.push_back(cv::Point2f(placed.back().center));
				grid_indices_out.push_back(index);
			}
		}
		correctForSlant(dots_out, grid_indices_out, placed, board_width);

		//integer arithmetic: 0.7 has no exact binary form, and 25 * 0.7 truncates to 17
		if ((int)dots_out.size() * 10 < board_width * board_height * 7)
		{
			std::cerr << "CameraCalibrator: not enough dots found (" << dots_out.size() << "/" << board_width * board_height
				<< "), excluding: " << image_path << std::endl;
			return false;
		}
		return true;
	}

	std::vector<cv::Point3f> CameraCalibrator::objectPointsFor(const std::vector<int>& grid_indices) const
	{
		std::vector<cv::Point3f> pts;
		pts.reserve(grid_indices.size());
		for (int gi : grid_indices)
		{
			pts.push_back(object_points_template[gi]);
		}
		return pts;
	}

	bool CameraCalibrator::addImage(const std::string& image_path)
	{
		std::vector<cv::Point2f> points;
		std::vector<int> grid_indices;
		bool found;

		if (target_type == CalibrationTargetType::DOT_TARGET)
		{
			found = detectDots(image_path, points, grid_indices, mono_image_size, mono_image_size_set);
		}
		else
		{
			found = detectCorners(image_path, points, mono_image_size, mono_image_size_set);
			if (found)
			{
				grid_indices.resize(object_points_template.size());
				std::iota(grid_indices.begin(), grid_indices.end(), 0);
			}
		}

		if (!found)
		{
			return false;
		}

		mono_image_points.push_back(points);
		mono_grid_indices.push_back(grid_indices);
		return true;
	}

	int CameraCalibrator::imageCount() const
	{
		return (int)mono_image_points.size();
	}

	const std::vector<cv::Point2f>& CameraCalibrator::imagePoints(int image) const
	{
		return mono_image_points.at(image);
	}

	const std::vector<int>& CameraCalibrator::gridIndices(int image) const
	{
		return mono_grid_indices.at(image);
	}

	bool CameraCalibrator::addImagePair(const std::string& left_image_path, const std::string& right_image_path)
	{
		std::vector<cv::Point2f> left_points, right_points;
		std::vector<int> left_indices, right_indices;
		bool left_found, right_found;

		if (target_type == CalibrationTargetType::DOT_TARGET)
		{
			left_found = detectDots(left_image_path, left_points, left_indices, left_image_size, left_image_size_set);
			right_found = detectDots(right_image_path, right_points, right_indices, right_image_size, right_image_size_set);
		}
		else
		{
			left_found = detectCorners(left_image_path, left_points, left_image_size, left_image_size_set);
			right_found = detectCorners(right_image_path, right_points, right_image_size, right_image_size_set);
			if (left_found)
			{
				left_indices.resize(object_points_template.size());
				std::iota(left_indices.begin(), left_indices.end(), 0);
			}
			right_indices = left_indices;
		}

		//DICe requires the target to be found in both cameras before an image set contributes
		//to the calibration (assemble_intersection_object_points() keeps only common points)
		if (!left_found || !right_found)
		{
			return false;
		}

		//grid index -> position in right_points, O(n) to build so the matching loop below
		//is O(n) total instead of O(n^2) -- grid indices are unique per side (each refers to
		//a distinct point in object_points_template), so this map is unambiguous
		std::unordered_map<int, size_t> right_index_position;
		right_index_position.reserve(right_indices.size());
		for (size_t j = 0; j < right_indices.size(); j++)
		{
			right_index_position[right_indices[j]] = j;
		}

		std::vector<cv::Point2f> common_left, common_right;
		std::vector<int> common_indices;
		for (size_t i = 0; i < left_indices.size(); i++)
		{
			auto found = right_index_position.find(left_indices[i]);
			if (found != right_index_position.end())
			{
				common_left.push_back(left_points[i]);
				common_right.push_back(right_points[found->second]);
				common_indices.push_back(left_indices[i]);
			}
		}

		//require the same 70%-of-grid floor detectDots() applies per image (mirrors DICe's own
		//per-image-set common-point tolerance in extract_dot_target_points()) -- a nonzero-only
		//floor isn't enough: two independently-thresholded detections can each individually
		//clear 70% while sharing very few common points (differing lighting/occlusion per
		//camera), and cv::stereoCalibrate/cv::initCameraMatrix2D need enough points per view for
		//a stable pose solve, not just a nonempty one
		//integer arithmetic, not common_indices.size() < object_points_template.size()*0.7 --
		//see the general dot-pass check's own comment (detectDots()) on why
		if (common_indices.size() * 10 < object_points_template.size() * 7)
		{
			std::cerr << "CameraCalibrator: too few common points between left/right images (" << common_indices.size()
				<< "/" << object_points_template.size() << "), excluding pair: "
				<< left_image_path << " / " << right_image_path << std::endl;
			return false;
		}

		stereo_left_points.push_back(common_left);
		stereo_right_points.push_back(common_right);
		stereo_grid_indices.push_back(common_indices);
		return true;
	}

	int CameraCalibrator::pairCount() const
	{
		return (int)stereo_left_points.size();
	}

	void CameraCalibrator::fillIntrinsics(const cv::Mat& camera_matrix, const cv::Mat& dist_coeffs, CameraIntrinsics& intrinsics)
	{
		intrinsics.fx = (float)camera_matrix.at<double>(0, 0);
		intrinsics.fy = (float)camera_matrix.at<double>(1, 1);
		intrinsics.fs = 0.f; //cv::calibrateCamera does not solve for skew by default
		intrinsics.cx = (float)camera_matrix.at<double>(0, 2);
		intrinsics.cy = (float)camera_matrix.at<double>(1, 2);

		//OpenCorr's Calibration::distort() uses the same rational model and parameter
		//order as OpenCV: k1, k2, p1, p2, k3, k4, k5, k6 -- direct mapping, no reordering
		const double* dc = dist_coeffs.ptr<double>();
		size_t n = dist_coeffs.total();
		intrinsics.k1 = n > 0 ? (float)dc[0] : 0.f;
		intrinsics.k2 = n > 1 ? (float)dc[1] : 0.f;
		intrinsics.p1 = n > 2 ? (float)dc[2] : 0.f;
		intrinsics.p2 = n > 3 ? (float)dc[3] : 0.f;
		intrinsics.k3 = n > 4 ? (float)dc[4] : 0.f;
		intrinsics.k4 = n > 5 ? (float)dc[5] : 0.f;
		intrinsics.k5 = n > 6 ? (float)dc[6] : 0.f;
		intrinsics.k6 = n > 7 ? (float)dc[7] : 0.f;
	}

	float CameraCalibrator::calibrate(Calibration& camera)
	{
		if (mono_image_points.size() < 2)
		{
			//addImage() silently excludes failed detections rather than treating them as an
			//error (matches DICe's own "exclude and continue" behavior) -- so it's reachable
			//in normal use for every image (or all but one) in a batch to fail (bad lighting,
			//wrong board_width/board_height). A single planar-target view cannot separate the
			//intrinsic matrix from the extrinsic pose at all (Zhang's method's own minimum,
			//not merely a lower-accuracy regime) -- cv::calibrateCamera doesn't necessarily
			//throw on 0 or 1 image (its own internal CV_Assert only guards nimages>0, and a
			//single-view solve can still numerically "succeed" while being degenerate/
			//near-singular), so this has to be caught here rather than relying on it to fail
			//loudly downstream.
			throw std::string("CameraCalibrator::calibrate(): at least 2 successfully-detected images are required "
				"(a single planar-target view cannot separate intrinsics from extrinsics); have "
				+ std::to_string(mono_image_points.size()));
		}

		std::vector<std::vector<cv::Point3f>> object_points;
		object_points.reserve(mono_image_points.size());
		for (auto& indices : mono_grid_indices)
		{
			object_points.push_back(objectPointsFor(indices));
		}

		cv::Mat camera_matrix, dist_coeffs;
		std::vector<cv::Mat> rvecs, tvecs;

		double rms = cv::calibrateCamera(object_points, mono_image_points, mono_image_size,
			camera_matrix, dist_coeffs, rvecs, tvecs);

		camera.clear();
		fillIntrinsics(camera_matrix, dist_coeffs, camera.intrinsics);
		camera.updateMatrices();
		//every existing caller of Calibration in this codebase (Stereovision, EpipolarSearch,
		//and every example that builds one) calls prepare() immediately after loading
		//intrinsics/extrinsics, before the Calibration is used -- it populates the
		//undistort() maps that Stereovision::reconstruct() indexes. Without this, a
		//Calibration produced here and handed directly to Stereovision/EpipolarSearch would
		//index an empty (0x0) map.
		camera.prepare(mono_image_size.height, mono_image_size.width);

		return (float)rms;
	}

	float CameraCalibrator::calibrateStereo(Calibration& left_camera, Calibration& right_camera, CameraExtrinsics& right_extrinsics)
	{
		if (stereo_left_points.size() < 2)
		{
			//see calibrate()'s own comment -- the same "at least 2 views" floor applies here,
			//for the same reason (a single pair can't separate intrinsics from extrinsics),
			//plus cv::stereoCalibrate solves for the relative pose (R, T) between cameras on
			//top of that, which is equally underdetermined from a single pair
			throw std::string("CameraCalibrator::calibrateStereo(): at least 2 successfully-detected image pairs are required "
				"(a single pair cannot separate intrinsics from extrinsics); have "
				+ std::to_string(stereo_left_points.size()));
		}

		std::vector<std::vector<cv::Point3f>> object_points;
		object_points.reserve(stereo_left_points.size());
		for (auto& indices : stereo_grid_indices)
		{
			object_points.push_back(objectPointsFor(indices));
		}

		cv::Mat camera_matrix_l = cv::initCameraMatrix2D(object_points, stereo_left_points, left_image_size, 0);
		cv::Mat camera_matrix_r = cv::initCameraMatrix2D(object_points, stereo_right_points, right_image_size, 0);
		cv::Mat dist_l, dist_r, R, T, E, F;

		//cv::stereoCalibrate() itself only accepts one combined imageSize (an OpenCV API
		//limitation, not something this wrapper can route around) -- left_image_size is used,
		//matching the "world origin at the left camera" convention already used throughout
		//this class. For a genuinely mismatched-resolution rig this is an approximation.
		if (left_image_size != right_image_size)
		{
			std::cerr << "CameraCalibrator: left/right image sizes differ (" << left_image_size << " vs "
				<< right_image_size << "); cv::stereoCalibrate() only accepts one combined size, using left's" << std::endl;
		}

		//CALIB_USE_INTRINSIC_GUESS: without it, cv::stereoCalibrate() silently DISCARDS
		//camera_matrix_l/camera_matrix_r on input and derives its own initial guess for BOTH
		//cameras internally from imageSize alone (confirmed empirically: with flags=0, seeding
		//camera_matrix_l/r with garbage vs. with the correct initCameraMatrix2D() result above
		//produces bit-identical output) -- silently throwing away the whole point of computing
		//each camera's own per-image-size intrinsic guess just above. With this flag set, the
		//already-correct per-camera guesses are used as the optimizer's actual starting point.
		double rms = cv::stereoCalibrate(object_points, stereo_left_points, stereo_right_points,
			camera_matrix_l, dist_l, camera_matrix_r, dist_r, left_image_size, R, T, E, F,
			cv::CALIB_USE_INTRINSIC_GUESS, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 1000, 1e-7));

		left_camera.clear();
		fillIntrinsics(camera_matrix_l, dist_l, left_camera.intrinsics);
		left_camera.updateMatrices(); //left camera stays at the identity/origin, right_extrinsics below is expressed relative to it
		left_camera.prepare(left_image_size.height, left_image_size.width); //see calibrate()'s own comment on why this is required

		right_camera.clear();
		fillIntrinsics(camera_matrix_r, dist_r, right_camera.intrinsics);

		cv::Mat rvec;
		cv::Rodrigues(R, rvec);
		right_extrinsics.rx = (float)rvec.at<double>(0);
		right_extrinsics.ry = (float)rvec.at<double>(1);
		right_extrinsics.rz = (float)rvec.at<double>(2);
		right_extrinsics.tx = (float)T.at<double>(0);
		right_extrinsics.ty = (float)T.at<double>(1);
		right_extrinsics.tz = (float)T.at<double>(2);
		right_camera.updateCalibration(right_camera.intrinsics, right_extrinsics);
		right_camera.prepare(right_image_size.height, right_image_size.width);

		//calibration quality check, following DICe::Calibration::calibrate() (DICe_Calibration.cpp):
		//because the fundamental matrix implicitly encodes the full stereo geometry, the epipolar
		//constraint m2^T*F*m1=0 gives a per-point residual that is a genuinely different signal
		//than the RMS reprojection error above -- a low RMS can still hide a poorly-conditioned
		//region if the calibration images didn't cover it well
		epipolar_residuals.clear();
		epipolar_residuals.reserve(stereo_left_points.size());
		for (size_t i = 0; i < stereo_left_points.size(); i++)
		{
			//undistort into NEW vectors rather than in place: cv::Mat's constructor from a
			//std::vector<Point2f> wraps that vector's own buffer without copying (verified),
			//so undistorting "in place" into the same cv::Mat used to view
			//stereo_left_points[i]/stereo_right_points[i] would silently overwrite this
			//class's own stored point queues -- fragile even where it happens to be
			//numerically harmless, and it very nearly hid a real bug here: F is only valid in
			//the undistorted domain, so the residual below must read the undistorted points,
			//never the original distorted ones
			std::vector<cv::Point2f> undist_l, undist_r;
			cv::undistortPoints(stereo_left_points[i], undist_l, camera_matrix_l, dist_l, cv::Mat(), camera_matrix_l);
			cv::undistortPoints(stereo_right_points[i], undist_r, camera_matrix_r, dist_r, cv::Mat(), camera_matrix_r);

			std::vector<cv::Vec3f> lines_l, lines_r;
			cv::computeCorrespondEpilines(undist_l, 1, F, lines_l);
			cv::computeCorrespondEpilines(undist_r, 2, F, lines_r);

			double pair_error = 0.0;
			int npt = (int)stereo_left_points[i].size();
			for (int j = 0; j < npt; j++)
			{
				double err = std::fabs(undist_l[j].x * lines_r[j][0] + undist_l[j].y * lines_r[j][1] + lines_r[j][2])
					+ std::fabs(undist_r[j].x * lines_l[j][0] + undist_r[j].y * lines_l[j][1] + lines_l[j][2]);
				pair_error += err;
			}
			epipolar_residuals.push_back((float)(pair_error / npt));
		}

		return (float)rms;
	}

	const std::vector<float>& CameraCalibrator::epipolarResiduals() const
	{
		return epipolar_residuals;
	}

}//namespace opencorr
