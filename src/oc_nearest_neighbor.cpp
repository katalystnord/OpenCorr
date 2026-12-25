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

#include "oc_nearest_neighbor.h"

namespace opencorr
{
	NearestNeighbor::NearestNeighbor() {}

	NearestNeighbor::~NearestNeighbor() {}

	void NearestNeighbor::assign(size_t count, const std::function<Point(size_t)>& at)
	{
		std::vector<Point>& points = tree->point_cloud.pts;
		points.clear();
		points.reserve(count);
		tree->left_out.clear();
		for (size_t i = 0; i < count; i++)
		{
			const Point point = at(i);
			if (std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))
			{
				points.push_back(point);
			}
			else
			{
				tree->left_out.push_back((uint32_t)points.size());
			}
		}
	}

	void NearestNeighbor::assignPoints(std::vector<Point2D>& point_queue)
	{
		assign(point_queue.size(), [&](size_t i) { return Point{ point_queue[i].x, point_queue[i].y, 0.f }; });
	}

	void NearestNeighbor::assignPoints(std::vector<POI2D>& poi_queue)
	{
		assign(poi_queue.size(), [&](size_t i) { return Point{ poi_queue[i].x, poi_queue[i].y, 0.f }; });
	}

	void NearestNeighbor::assignPoints(std::vector<Point3D>& point_queue)
	{
		assign(point_queue.size(), [&](size_t i) { return Point{ point_queue[i].x, point_queue[i].y, point_queue[i].z }; });
	}

	void NearestNeighbor::assignPoints(std::vector<POI3D>& poi_queue)
	{
		assign(poi_queue.size(), [&](size_t i) { return Point{ poi_queue[i].x, poi_queue[i].y, poi_queue[i].z }; });
	}

	uint32_t NearestNeighbor::queueIndex(uint32_t in_tree) const
	{
		//left_out holds, for each point left out, how many were kept before it: in order
		return in_tree + uint32_t(std::upper_bound(tree->left_out.begin(), tree->left_out.end(), in_tree) - tree->left_out.begin());
	}

	float NearestNeighbor::getSearchRadius() const
	{
		return search_radius;
	}

	int NearestNeighbor::getSearchK() const
	{
		return search_k;
	}

	void NearestNeighbor::setSearchRadius(float search_radius)
	{
		this->search_radius = search_radius;
	}

	void NearestNeighbor::setSearchK(int search_k)
	{
		this->search_k = search_k;
	}

	void NearestNeighbor::constructKdTree()
	{
		delete tree->kdt_index;
		tree->kdt_index = new KdTree(3 /*dim*/, tree->point_cloud, { 10 /* max leaf */ });
	}

	void NearestNeighbor::clear()
	{
		//a fresh KdTreeData, not an in-place reset: if this instance previously shared
		//another instance's tree (shareTreeFrom()), resetting the shared_ptr here leaves
		//that other instance (and its tree) completely untouched, rather than clearing
		//data still in use elsewhere
		tree = std::make_shared<KdTreeData>();
	}

	void NearestNeighbor::shareTreeFrom(const NearestNeighbor& source)
	{
		tree = source.tree;
	}

	int NearestNeighbor::radiusSearch(Point3D query_point, std::vector<nanoflann::ResultItem<uint32_t, float>>& matches)
	{
		return radiusSearch(query_point, search_radius, matches);
	}

	int NearestNeighbor::radiusSearch(Point3D query_point, float search_radius, std::vector<nanoflann::ResultItem<uint32_t, float>>& matches)
	{
		matches.clear();
		if (!setQuery(query_point))
		{
			return 0;
		}
		nanoflann::SearchParameters params;
		params.sorted = false;

		tree->kdt_index->radiusSearch(&query_coor[0], search_radius * search_radius, matches, params);
		for (auto& match : matches)
		{
			match.first = queueIndex(match.first);
		}
		return (int)matches.size();
	}

	int NearestNeighbor::knnSearch(Point3D query_point, std::vector<uint32_t>& k_neighbor_idx, std::vector<float>& k_squared_distance)
	{
		return knnSearch(query_point, search_k, k_neighbor_idx, k_squared_distance);
	}

	int NearestNeighbor::knnSearch(Point3D query_point, int search_k, std::vector<uint32_t>& k_neighbor_idx, std::vector<float>& k_squared_distance)
	{
		int num_matches = 0;
		if (search_k > 0 && setQuery(query_point))
		{
			k_neighbor_idx.resize(search_k);
			k_squared_distance.resize(search_k);
			num_matches = (int)tree->kdt_index->knnSearch(&query_coor[0], search_k, &k_neighbor_idx[0], &k_squared_distance[0]);
		}

		//in case of insufficient keypoints in the tree than requested
		k_neighbor_idx.resize(num_matches);
		k_squared_distance.resize(num_matches);
		for (uint32_t& index : k_neighbor_idx)
		{
			index = queueIndex(index);
		}
		return num_matches;
	}

	std::vector<uint32_t> NearestNeighbor::around(Point3D query_point, float radius, int at_least)
	{
		std::vector<nanoflann::ResultItem<uint32_t, float>> matches;
		std::vector<uint32_t> indices;
		if (radiusSearch(query_point, radius, matches) >= at_least)
		{
			indices.reserve(matches.size());
			for (const auto& match : matches)
			{
				indices.push_back(match.first);
			}
			return indices;
		}
		std::vector<float> squared_distance;
		knnSearch(query_point, at_least, indices, squared_distance);
		return indices;
	}

	bool NearestNeighbor::setQuery(const Point3D& point)
	{
		query_coor[0] = point.x;
		query_coor[1] = point.y;
		query_coor[2] = point.z;
		return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
	}

}//namespace opencorr
