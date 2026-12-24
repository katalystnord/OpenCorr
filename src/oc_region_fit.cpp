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
 
 #include "oc_local_fit.h"
#include "oc_region_fit.h"

namespace opencorr
{
	//2D
	std::unique_ptr<NearestNeighbor>& RegionFit2D::getInstance(int tid)
	{
		if (tid >= instance_pool.size())
		{
			throw std::string("CPU thread ID over limit");
		}

		return instance_pool[tid];
	}

	RegionFit2D::RegionFit2D(float neighbor_search_radius, int neighbor_number_min, int thread_number)
	{
		this->neighbor_search_radius = neighbor_search_radius;
		this->neighbor_number_min = neighbor_number_min;
		this->thread_number = thread_number;

		instance_pool.resize(thread_number);
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < thread_number; i++)
		{
			instance_pool[i] = std::make_unique<NearestNeighbor>();
		}
	}

	RegionFit2D::~RegionFit2D()
	{
		for (auto& instance : instance_pool)
		{
			instance.reset();
		}
		std::vector<std::unique_ptr<NearestNeighbor>>().swap(instance_pool);
	}

	float RegionFit2D::getSearchRadius() const
	{
		return neighbor_search_radius;
	}

	int RegionFit2D::getNeighborMin() const
	{
		return neighbor_number_min;
	}

	void RegionFit2D::setSearchRadius(float neighbor_search_radius)
	{
		this->neighbor_search_radius = neighbor_search_radius;
	}

	void RegionFit2D::setNeighborMin(int neighbor_number_min)
	{
		this->neighbor_number_min = neighbor_number_min;
	}

	void RegionFit2D::setNeighbor(std::vector<POI2D>& reliable_pois)
	{
		neighbor_reliable = &reliable_pois;
	}

	void RegionFit2D::prepare()
	{
		//one tree, which every thread reads through a searcher of its own
		instance_pool[0]->clear();
		instance_pool[0]->assignPoints(*neighbor_reliable);
		instance_pool[0]->constructKdTree();
		for (int i = 1; i < thread_number; i++)
		{
			instance_pool[i]->shareTreeFrom(*instance_pool[0]);
		}
	}

	void RegionFit2D::compute(POI2D* poi)
	{
		//get instance of NearestNeighbor according to thread id
		std::unique_ptr<NearestNeighbor>& neighbor_search = getInstance(omp_get_thread_num());

		//3D point for approximation of nearest neighbors
		Point3D current_point(poi->x, poi->y, 0.f);

		//the reliable points near this one
		std::vector<POI2D> pois_fit;
		for (const uint32_t i : neighbor_search->around(current_point, neighbor_search_radius, neighbor_number_min))
		{
			pois_fit.push_back((*neighbor_reliable)[i]);
		}

		//terminate the procedure if the reliable neighbor POIs are not enough
		if ((int)pois_fit.size() >= neighbor_number_min)
		{
			//points all on a line still give a place to start from, so that is not refused
			fitDisplacement(*poi, pois_fit, poi->deformation);

			//reset zncc
			poi->result.zncc = 0;
		}
	}

	void RegionFit2D::compute(std::vector<POI2D>& poi_queue)
	{
		auto queue_length = poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i]);
		}
	}



	//3D
	std::unique_ptr<NearestNeighbor>& RegionFit3D::getInstance(int tid)
	{
		if (tid >= (int)instance_pool.size())
		{
			throw std::string("CPU thread ID over limit");
		}

		return instance_pool[tid];
	}

	RegionFit3D::RegionFit3D(float neighbor_search_radius, int neighbor_number_min, int thread_number)
	{
		this->neighbor_search_radius = neighbor_search_radius;
		this->neighbor_number_min = neighbor_number_min;
		this->thread_number = thread_number;

		instance_pool.resize(thread_number);
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < thread_number; i++)
		{
			instance_pool[i] = std::make_unique<NearestNeighbor>();
		}
	}

	RegionFit3D::~RegionFit3D()
	{
		for (auto& instance : instance_pool)
		{
			instance.reset();
		}
		std::vector<std::unique_ptr<NearestNeighbor>>().swap(instance_pool);
	}

	float RegionFit3D::getSearchRadius() const
	{
		return neighbor_search_radius;
	}

	int RegionFit3D::getNeighborMin() const
	{
		return neighbor_number_min;
	}

	void RegionFit3D::setSearchRadius(float neighbor_search_radius)
	{
		this->neighbor_search_radius = neighbor_search_radius;
	}

	void RegionFit3D::setNeighborMin(int neighbor_number_min)
	{
		this->neighbor_number_min = neighbor_number_min;
	}

	void RegionFit3D::setNeighbor(std::vector<POI3D>& reliable_pois)
	{
		neighbor_reliable = &reliable_pois;
	}

	void RegionFit3D::prepare()
	{
		//one tree, which every thread reads through a searcher of its own
		instance_pool[0]->clear();
		instance_pool[0]->assignPoints(*neighbor_reliable);
		instance_pool[0]->constructKdTree();
		for (int i = 1; i < thread_number; i++)
		{
			instance_pool[i]->shareTreeFrom(*instance_pool[0]);
		}
	}

	void RegionFit3D::compute(POI3D* poi)
	{
		//get instance of NearestNeighbor according to thread id
		std::unique_ptr<NearestNeighbor>& neighbor_search = getInstance(omp_get_thread_num());

		//3D point for approximation of nearest neighbors
		Point3D current_point(poi->x, poi->y, poi->z);

		//the reliable points near this one
		std::vector<POI3D> pois_fit;
		for (const uint32_t i : neighbor_search->around(current_point, neighbor_search_radius, neighbor_number_min))
		{
			pois_fit.push_back((*neighbor_reliable)[i]);
		}

		//terminate the procedure if the reliable neighbor POIs are not enough
		if ((int)pois_fit.size() >= neighbor_number_min)
		{
			//points all on a line still give a place to start from, so that is not refused
			fitDisplacement(*poi, pois_fit, poi->deformation);

			//reset zncc
			poi->result.zncc = 0.f;
		}
	}

	void RegionFit3D::compute(std::vector<POI3D>& poi_queue)
	{
		auto queue_length = poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i]);
		}
	}

}//namespace opencorr