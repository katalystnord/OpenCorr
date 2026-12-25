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

#include "oc_inverse_compositional.h"

#include <omp.h>
#include <string>

namespace opencorr
{
	void InverseCompositionalWork::resize(int columns, int rows, int directions)
	{
		const size_t size = (size_t)columns * rows;
		ref.resize(size);
		tar.resize(size);
		weight.resize(size);
		along.resize(columns);
		for (int d = 0; d < directions; d++) gradient[d].resize(size);
	}

	InverseCompositionalPool::InverseCompositionalPool(int thread_number)
	{
		for (int i = 0; i < thread_number; i++)
		{
			works.push_back(std::make_unique<InverseCompositionalWork>());
		}
	}

	InverseCompositionalWork& InverseCompositionalPool::mine()
	{
		const int thread = omp_get_thread_num();
		if (thread >= (int)works.size())
		{
			throw std::string("CPU thread ID over limit");
		}
		return *works[thread];
	}

	InverseCompositional2D::InverseCompositional2D(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition, int thread_number)
		: conv_criterion(conv_criterion), stop_condition(stop_condition), pool(thread_number)
	{
		this->subset_radius_x = subset_radius_x;
		this->subset_radius_y = subset_radius_y;
		this->thread_number = thread_number;
	}

	void InverseCompositional2D::setIteration(float conv_criterion, float stop_condition)
	{
		this->conv_criterion = conv_criterion;
		this->stop_condition = stop_condition;
	}

	void InverseCompositional2D::setIteration(POI2D* poi)
	{
		conv_criterion = poi->result.convergence;
		stop_condition = (int)poi->result.iteration;
	}

	void InverseCompositional2D::prepareRef()
	{
		ref_gradient = std::make_unique<Gradient2D4>(*ref_img);
		ref_gradient->getGradientX();
		ref_gradient->getGradientY();
	}

	void InverseCompositional2D::prepareTar()
	{
		tar_interp = std::make_unique<BicubicBspline>(*tar_img);
		tar_interp->prepare();
	}

	void InverseCompositional2D::prepare()
	{
		prepareRef();
		prepareTar();
	}

	void InverseCompositional2D::compute(std::vector<POI2D>& poi_queue)
	{
		const int queue_length = (int)poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			compute(&poi_queue[i]);
		}
	}

}//namespace opencorr
