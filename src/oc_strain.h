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

#ifndef _STRAIN_H_
#define _STRAIN_H_

#include "oc_mask.h"
#include "oc_array.h"
#include "oc_nearest_neighbor.h"

namespace opencorr
{
	struct PointIndex //structure for brute force search
	{
		int poi_idx; //index the poi queue
		float distance; //Euclidean distance to the processed POI
	};

	//calculation of Green-Lagrangian strain
	//
	//A neighbor is a POI strictly closer than subregion_radius (nanoflann keeps
	//distance < radius, so a POI exactly on the radius is NOT used), the POI itself
	//included. When fewer than neighbor_number_min of them exist, counted before the
	//ZNCC threshold is applied, the nearest neighbor_number_min POIs are taken instead,
	//however far outside the subregion they lie.
	//
	//Each fit therefore writes, beside the strain, POI::strain_reach: the distance to the
	//farthest POI it used, in the coordinates the neighbors are searched in (for POI2DS,
	//its 2D position in the reference view, in pixels). Where no fit was made it is left
	//untouched, like the strain; after clear() it is 0, which no fit can produce.
	//
	//For POI2DS, a surface seen by two cameras, the strain is that OF THE SURFACE: exx, eyy
	//and exy in the plane that touches it at the POI. Its x axis is the camera's x axis laid
	//down on the surface and its y axis is square to that, so on a surface facing the camera
	//they are the image's own. ezz, eyz and ezx are NaN, because nothing was measured across
	//the surface. A POI without coordinates in space (see Stereovision::reconstruct()) gets
	//no strain and takes no part in its neighbors'.
	class Strain
	{
	private:
		std::vector<NearestNeighbor*> instance_pool;
		NearestNeighbor* getInstance(int tid);
		//those the fit at this place may use, before their ZNCC is looked at
		template <typename POI>
		std::vector<uint32_t> neighborsOf(const POI& poi, const std::vector<POI>& poi_queue);

	protected:
		float subregion_radius; //radius of subregion
		int neighbor_number_min; //minimum number of neighbor POI required by fitting
		float zncc_threshold; //POI with ZNCC above this threshold is regarded available
		int description; //description of strain, 1 for Lagranian and 2 for Eulerian
		const ValidPixelMask2D* valid_pixels = nullptr; //which POIs lie on the same ground
		int approximation; //approximation of strain, 1 for Cauchy strain and 2 for Green strain
		int thread_number; //CPU thread number

	public:

		Strain(float subregion_radius, int neighbor_number_min, int thread_number);
		~Strain();

		float getSubregionRadius() const;
		int getNeighborMin() const;
		float getZnccThreshold() const;

		void setSubregionRadius(float subregion_radius);
		void setNeighborMin(int neighbor_number_min);
		void setZnccThreshold(float zncc_threshold);
		void setDescription(int description); //"1" for Lagrangian, "2" for Eulerian
		void setApproximation(int approximation); //"1" for Cauchy strain, "2" for Green strain

		//⚑ A neighbor counts only if it is connected to the POI over valid pixels, within the
		//square around the subregion: a plane laid across a crack, or from one specimen to
		//another beside it, shows the gap opening as strain. For the POIs that have a place
		//in a picture; nullptr for none. The mask needs no pull-in: a POI beside a cut lies on
		//ground that would be pulled away. Kept by the caller.
		void setValidPixels(const ValidPixelMask2D* mask);

		void prepare(std::vector<POI2D>& poi_queue);
		void prepare(std::vector<POI2DS>& poi_queue);
		void prepare(std::vector<POI3D>& poi_queue);

		void compute(POI2D* poi, std::vector<POI2D>& poi_queue);
		void compute(POI2DS* poi, std::vector<POI2DS>& poi_queue);
		void compute(POI3D* poi, std::vector<POI3D>& poi_queue);

		void compute(std::vector<POI2D>& poi_queue);
		void compute(std::vector<POI2DS>& poi_queue);
		void compute(std::vector<POI3D>& poi_queue);
	};


	bool sortByDistance(const PointIndex& p1, const PointIndex& p2);

}//namespace opencorr

#endif //_STRAIN_H_