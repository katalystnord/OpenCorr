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

#include <cmath>
#include <omp.h>

#include "oc_epipolar_search.h"

namespace opencorr
{
	EpipolarSearch::EpipolarSearch(Calibration& view1_cam, Calibration& view2_cam, int thread_number)
	{
		this->view1_cam = view1_cam;
		this->view2_cam = view2_cam;
		this->thread_number = thread_number;
	}

	EpipolarSearch::~EpipolarSearch()
	{
		destoryICGN();
	}

	int EpipolarSearch::getSearchRadius() const
	{
		return search_radius;
	}

	int EpipolarSearch::getSearchStep() const
	{
		return search_step;
	}

	void EpipolarSearch::setSearch(int search_radius, int search_step)
	{
		if (search_radius < search_step)
		{
			throw std::string("Search radius is less than search step");
			return;
		}
		this->search_radius = search_radius;
		this->search_step = search_step;
	}

	void EpipolarSearch::createICGN(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition)
	{
		icgn1 = std::make_unique<ICGN2D1>(subset_radius_x, subset_radius_y, conv_criterion, stop_condition, thread_number);
	}

	void EpipolarSearch::prepareICGN()
	{
		icgn1->setImages(*ref_img, *tar_img);
		icgn1->setValidPixels(valid_pixels, min_valid_share);
		icgn1->prepare();
	}

	void EpipolarSearch::destoryICGN()
	{
		if (icgn1 != nullptr)
		{
			icgn1.reset();
		}
	}

	void EpipolarSearch::setParallax(Point2D parallax)
	{
		this->parallax = parallax;

		parallax_x[0] = 0;
		parallax_x[1] = 0;
		parallax_x[2] = parallax.x;

		parallax_y[0] = 0;
		parallax_y[1] = 0;
		parallax_y[2] = parallax.y;
	}

	void EpipolarSearch::setParallax(float coefficient_x[3], float coefficient_y[3])
	{
		parallax_x[0] = coefficient_x[0];
		parallax_x[1] = coefficient_x[1];
		parallax_x[2] = coefficient_x[2];

		parallax_y[0] = coefficient_y[0];
		parallax_y[1] = coefficient_y[1];
		parallax_y[2] = coefficient_y[2];
	}

	void EpipolarSearch::updateCameras(Calibration& view1_cam, Calibration& view2_cam)
	{
		this->view1_cam = view1_cam;
		this->view2_cam = view2_cam;
	}

	void EpipolarSearch::updateFundementalMatrix()
	{
		fundamental_matrix = fundamentalMatrix(view1_cam, view2_cam);
	}

	void EpipolarSearch::prepare()
	{
		view1_cam.updateMatrices();
		view2_cam.updateMatrices();

		updateFundementalMatrix();

		prepareICGN();
	}

	void EpipolarSearch::compute(POI2D* poi)
	{
		//estimate parallax
		parallax.x = parallax_x[0] * (poi->x - int(ref_img->width / 2)) + parallax_x[1] * (poi->y - int(ref_img->height / 2)) + parallax_x[2];
		parallax.y = parallax_y[0] * (poi->x - int(ref_img->width / 2)) + parallax_y[1] * (poi->y - int(ref_img->height / 2)) + parallax_y[2];

		//convert locatoin of left POI to a vector
		Eigen::Vector3f view1_vector;
		view1_vector << (poi->x + poi->deformation.u), (poi->y + poi->deformation.v), 1;

		//get the projection of POI in the primary view on the epipolar line in the secondary view
		Eigen::Vector3f view2_epipolar = fundamental_matrix * view1_vector;
		//the trials go along whichever axis the line is nearer to: with one camera above the
		//other it stands upright, and has no slope against x
		const bool upright = std::fabs(view2_epipolar(1)) < std::fabs(view2_epipolar(0));
		const int along = upright ? 1 : 0, across = 1 - along;
		const float line_slope = -view2_epipolar(along) / view2_epipolar(across);
		const float line_intercept = -view2_epipolar(2) / view2_epipolar(across);
		const float near_point[2] = { poi->x + poi->deformation.u + parallax.x, poi->y + poi->deformation.v + parallax.y };
		const int middle = (int)((line_slope * (near_point[across] - line_intercept) + near_point[along]) / (line_slope * line_slope + 1));

		//the center of the searched stretch, then the trials on either side of it
		std::vector<POI2D> poi_candidates;
		auto addTrial = [&](int trial, bool must_fit)
		{
			const int beside = (int)(line_slope * trial + line_intercept);
			const int x = upright ? beside : trial, y = upright ? trial : beside;
			if (must_fit && !(x - icgn1->subset_radius_x > 0 && x + icgn1->subset_radius_x < icgn1->tar_img->width - 1
				&& y - icgn1->subset_radius_y > 0 && y + icgn1->subset_radius_y < icgn1->tar_img->height - 1))
			{
				return;
			}
			POI2D candidate(poi->x, poi->y);
			candidate.deformation.u = x - poi->x;
			candidate.deformation.v = y - poi->y;
			poi_candidates.push_back(candidate);
		};
		addTrial(middle, false);
		for (int i = search_step; i < search_radius; i += search_step)
		{
			addTrial(middle + i, true);
			addTrial(middle - i, true);
		}

		//coarse check using ICGN1
		auto queue_size = poi_candidates.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_size; i++)
		{
			icgn1->compute(&poi_candidates[i]);
		}

		//take the one with the highest ZNCC value
		std::sort(poi_candidates.begin(), poi_candidates.end(), sortByZNCC);

		poi->deformation = poi_candidates[0].deformation;
		poi->result = poi_candidates[0].result;
	}

	void EpipolarSearch::compute(std::vector<POI2D>& poi_queue)
	{
		auto queue_length = poi_queue.size();
		//CAUTION: no need to use OMP parallel for, as the parallelism has been implemented in the processing of each POI
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i]);
		}
	}

}//namespace opencorr