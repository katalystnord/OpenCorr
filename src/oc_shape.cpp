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

#include <algorithm>
#include <limits>

#include "oc_shape.h"

namespace opencorr
{
	std::vector<Point2D> Shape2D::getOwnedPixels() const
	{
		//Neither Circle2D nor Polygon2D's constructors bound how large a shape can be (only
		//that radius>0 / at least 3 vertices) -- without this check, a single malformed value
		//(e.g. a huge radius from bad user input in a GUI ROI tool) would make this loop
		//iterate a practically unbounded bounding box with no way for the caller to detect or
		//bound it in advance. The limit is generous (covers any realistic image many times
		//over) and computed in long long to avoid overflow on the multiplication itself.
		long long bbox_width = (long long)getMaxX() - getMinX() + 1;
		long long bbox_height = (long long)getMaxY() - getMinY() + 1;
		const long long max_bbox_pixels = 200000000LL; //200 megapixels
		if (bbox_width <= 0 || bbox_height <= 0 || bbox_width * bbox_height > max_bbox_pixels)
		{
			throw std::string("Shape2D::getOwnedPixels(): bounding box is invalid or unreasonably large ("
				+ std::to_string(bbox_width) + " x " + std::to_string(bbox_height) + ")");
		}

		std::vector<Point2D> pixels;
		for (int y = getMinY(); y <= getMaxY(); y++)
		{
			for (int x = getMinX(); x <= getMaxX(); x++)
			{
				if (contains(x, y))
				{
					pixels.push_back(Point2D((float)x, (float)y));
				}
			}
		}
		return pixels;
	}

	Polygon2D::Polygon2D(const std::vector<int>& vertex_x, const std::vector<int>& vertex_y)
		: vertex_x(vertex_x), vertex_y(vertex_y)
	{
		if (vertex_x.size() != vertex_y.size() || vertex_x.size() < 3)
		{
			throw std::string("Polygon2D: vertex_x/vertex_y must be the same size and have at least 3 points");
		}

		num_vertices = (int)vertex_x.size();

		//close the polygon by repeating the first vertex at the end, so edge i runs from
		//vertex i to vertex i+1 for every i in [0, num_vertices) without a special case for
		//the last edge
		this->vertex_x.push_back(vertex_x[0]);
		this->vertex_y.push_back(vertex_y[0]);

		min_x = max_x = vertex_x[0];
		min_y = max_y = vertex_y[0];
		for (int i = 1; i < num_vertices; i++)
		{
			min_x = std::min(min_x, vertex_x[i]);
			max_x = std::max(max_x, vertex_x[i]);
			min_y = std::min(min_y, vertex_y[i]);
			max_y = std::max(max_y, vertex_y[i]);
		}
	}

	bool Polygon2D::contains(int x, int y) const
	{
		if (x < min_x || x > max_x || y < min_y || y > max_y)
		{
			return false; //most pixels of a picture, and most of the time a mask took
		}

		//In whole numbers, so exact. A pixel on an edge is inside. Any other is inside if the
		//outline goes round it at all: the edges that cross its row to its right are counted,
		//down as one and up as minus one. DICe adds up the angles of the edges instead, which
		//gives the same answer, at an arctangent for each.
		int turns = 0;
		for (int i = 0; i < num_vertices; i++)
		{
			const int ax = vertex_x[i], ay = vertex_y[i], bx = vertex_x[i + 1], by = vertex_y[i + 1];
			if ((y < ay && y < by) || (y > ay && y > by))
			{
				continue;
			}
			const long long cross = (long long)(bx - ax) * (y - ay) - (long long)(by - ay) * (x - ax);
			if (cross == 0 && x >= std::min(ax, bx) && x <= std::max(ax, bx))
			{
				return true;
			}
			if (ay <= y && by > y)
			{
				turns += cross > 0;
			}
			else if (by <= y && ay > y)
			{
				turns -= cross < 0;
			}
		}
		return turns != 0;
	}

	int Polygon2D::getMinX() const { return min_x; }
	int Polygon2D::getMaxX() const { return max_x; }
	int Polygon2D::getMinY() const { return min_y; }
	int Polygon2D::getMaxY() const { return max_y; }
	int Polygon2D::numVertices() const { return num_vertices; }

	const std::vector<int>& Polygon2D::vertexX() const
	{
		return vertex_x;
	}

	const std::vector<int>& Polygon2D::vertexY() const
	{
		return vertex_y;
	}

	Circle2D::Circle2D(int center_x, int center_y, float radius)
		: center_x(center_x), center_y(center_y), radius(radius)
	{
		if (radius <= 0.f)
		{
			throw std::string("Circle2D: radius must be positive");
		}
	}

	bool Circle2D::contains(int x, int y) const
	{
		float dx = (float)(x - center_x), dy = (float)(y - center_y);
		return dx * dx + dy * dy <= radius * radius;
	}

	int Circle2D::getMinX() const { return (int)std::floor(center_x - radius); }
	int Circle2D::getMaxX() const { return (int)std::ceil(center_x + radius); }
	int Circle2D::getMinY() const { return (int)std::floor(center_y - radius); }
	int Circle2D::getMaxY() const { return (int)std::ceil(center_y + radius); }

	Ellipse2D::Ellipse2D(float center_x, float center_y, float semi_x, float semi_y)
		: center_x(center_x), center_y(center_y), semi_x(semi_x), semi_y(semi_y)
	{
		if (semi_x <= 0.f || semi_y <= 0.f)
		{
			throw std::string("Ellipse2D: both semi-axes must be positive");
		}
	}

	bool Ellipse2D::contains(int x, int y) const
	{
		//in double, so a large ellipse's boundary pixels are not decided by float rounding
		double dx = ((double)x - center_x) / semi_x;
		double dy = ((double)y - center_y) / semi_y;
		return dx * dx + dy * dy <= 1.0;
	}

	int Ellipse2D::getMinX() const { return (int)std::floor(center_x - semi_x); }
	int Ellipse2D::getMaxX() const { return (int)std::ceil(center_x + semi_x); }
	int Ellipse2D::getMinY() const { return (int)std::floor(center_y - semi_y); }
	int Ellipse2D::getMaxY() const { return (int)std::ceil(center_y + semi_y); }

	RegionWithHoles2D::RegionWithHoles2D(std::unique_ptr<Shape2D> outer, std::vector<std::unique_ptr<Shape2D>> holes)
		: outer(std::move(outer)), holes(std::move(holes))
	{
		if (this->outer == nullptr)
		{
			throw std::string("RegionWithHoles2D: outer shape must not be null");
		}

		for (const auto& hole : this->holes)
		{
			if (hole == nullptr)
			{
				throw std::string("RegionWithHoles2D: hole shape must not be null");
			}
		}
	}

	bool RegionWithHoles2D::contains(int x, int y) const
	{
		if (!outer->contains(x, y))
		{
			return false;
		}

		for (const auto& hole : holes)
		{
			if (hole->contains(x, y))
			{
				return false;
			}
		}

		return true;
	}

	int RegionWithHoles2D::getMinX() const { return outer->getMinX(); }
	int RegionWithHoles2D::getMaxX() const { return outer->getMaxX(); }
	int RegionWithHoles2D::getMinY() const { return outer->getMinY(); }
	int RegionWithHoles2D::getMaxY() const { return outer->getMaxY(); }

	void OrderedRegion2D::add(std::unique_ptr<Shape2D> shape)
	{
		if (shape == nullptr)
		{
			throw std::string("OrderedRegion2D: shape must not be null");
		}
		steps.push_back({ std::move(shape), false });
	}

	void OrderedRegion2D::cut(std::unique_ptr<Shape2D> shape)
	{
		if (shape == nullptr)
		{
			throw std::string("OrderedRegion2D: shape must not be null");
		}
		steps.push_back({ std::move(shape), true });
	}

	bool OrderedRegion2D::contains(int x, int y) const
	{
		//walked from the last shape back, so the first one found is the one that decides
		for (auto step = steps.rbegin(); step != steps.rend(); ++step)
		{
			if (step->shape->contains(x, y))
			{
				return !step->cut;
			}
		}
		return false;
	}

	//the union of the added shapes' boxes; min > max when nothing is added
	int OrderedRegion2D::getMinX() const
	{
		int value = std::numeric_limits<int>::max();
		for (const auto& step : steps) if (!step.cut) value = std::min(value, step.shape->getMinX());
		return value == std::numeric_limits<int>::max() ? 0 : value;
	}

	int OrderedRegion2D::getMaxX() const
	{
		int value = std::numeric_limits<int>::min();
		for (const auto& step : steps) if (!step.cut) value = std::max(value, step.shape->getMaxX());
		return value == std::numeric_limits<int>::min() ? -1 : value;
	}

	int OrderedRegion2D::getMinY() const
	{
		int value = std::numeric_limits<int>::max();
		for (const auto& step : steps) if (!step.cut) value = std::min(value, step.shape->getMinY());
		return value == std::numeric_limits<int>::max() ? 0 : value;
	}

	int OrderedRegion2D::getMaxY() const
	{
		int value = std::numeric_limits<int>::min();
		for (const auto& step : steps) if (!step.cut) value = std::max(value, step.shape->getMaxY());
		return value == std::numeric_limits<int>::min() ? -1 : value;
	}

	int OrderedRegion2D::numShapes() const { return (int)steps.size(); }

}//namespace opencorr
