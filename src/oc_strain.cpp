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
#include <limits>
#include <omp.h>

#include "oc_local_fit.h"
#include "oc_strain.h"

namespace opencorr
{
	namespace
	{
		//distance to the farthest of the POIs used in a fit, see POI::strain_reach
		inline float distanceBetween(const Point3D& a, const Point2D& b)
		{
			return std::hypot(b.x - a.x, b.y - a.y);
		}

		inline float distanceBetween(const Point3D& a, const Point3D& b)
		{
			return std::hypot(std::hypot(b.x - a.x, b.y - a.y), b.z - a.z);
		}

		template <typename POI>
		float farthestNeighbor(const Point3D& center, const std::vector<POI>& pois_fit)
		{
			float farthest = 0.f;
			for (const auto& neighbor : pois_fit)
			{
				farthest = std::max(farthest, distanceBetween(center, neighbor));
			}
			return farthest;
		}

		//whether both shapes hold this POI: a match that failed has no coordinates
		bool located(const POI2DS& poi)
		{
			return std::isfinite(poi.ref_coor.x) && std::isfinite(poi.ref_coor.y) && std::isfinite(poi.ref_coor.z)
				&& std::isfinite(poi.deformation.u) && std::isfinite(poi.deformation.v) && std::isfinite(poi.deformation.w);
		}
	}

	NearestNeighbor* Strain::getInstance(int tid)
	{
		if (tid >= (int)instance_pool.size())
		{
			throw std::string("CPU thread ID over limit");
		}

		return instance_pool[tid];
	}

	Strain::Strain(float subregion_radius, int neighbor_number_min, int thread_number)
	{
		setSubregionRadius(subregion_radius);
		setNeighborMin(neighbor_number_min);

		setZnccThreshold(0.9f);
		setDescription(1);
		setApproximation(1);

		this->thread_number = thread_number;
		for (int i = 0; i < thread_number; i++)
		{
			NearestNeighbor* instance = new NearestNeighbor();
			instance_pool.push_back(instance);
		}
	}

	Strain::~Strain()
	{
		for (auto& instance : instance_pool)
		{
			delete instance;
		}
		std::vector<NearestNeighbor*>().swap(instance_pool);
	}

	float Strain::getSubregionRadius() const
	{
		return subregion_radius;
	}

	int Strain::getNeighborMin() const
	{
		return neighbor_number_min;
	}

	float Strain::getZnccThreshold() const
	{
		return zncc_threshold;
	}

	void Strain::setSubregionRadius(float subregion_radius)
	{
		this->subregion_radius = subregion_radius;
	}

	void Strain::setNeighborMin(int neighbor_number_min)
	{
		this->neighbor_number_min = neighbor_number_min;
	}

	void Strain::setZnccThreshold(float zncc_threshold)
	{
		this->zncc_threshold = zncc_threshold;
	}

	void Strain::setDescription(int description)
	{
		this->description = description;
	}

	void Strain::setApproximation(int approximation)
	{
		this->approximation = approximation;
	}

	template <typename POI>
	std::vector<uint32_t> Strain::neighborsOf(const POI& poi, const std::vector<POI>& poi_queue)
	{
		const Point3D place(poi.x, poi.y, 0.f);
		std::vector<uint32_t> found = getInstance(omp_get_thread_num())->around(place, subregion_radius, neighbor_number_min);
		if (valid_pixels == nullptr)
		{
			return found;
		}
		const int reach = (int)std::ceil(subregion_radius), side = 2 * reach + 1;
		const int left = (int)poi.x - reach, top = (int)poi.y - reach;
		Eigen::MatrixXf same_ground;
		if (valid_pixels->fillWeight((int)poi.x, (int)poi.y, reach, reach, same_ground) == side * side)
		{
			return found;
		}
		found.erase(std::remove_if(found.begin(), found.end(), [&](uint32_t i)
			{
				const int c = (int)poi_queue[i].x - left, r = (int)poi_queue[i].y - top;
				return c < 0 || r < 0 || c >= side || r >= side || same_ground(r, c) == 0.f;
			}), found.end());
		return found;
	}

	void Strain::setValidPixels(const ValidPixelMask2D* mask)
	{
		valid_pixels = mask;
	}

	void Strain::prepare(std::vector<POI2D>& poi_queue)
	{
		//one tree, which every thread reads through a searcher of its own
		instance_pool[0]->clear();
		instance_pool[0]->assignPoints(poi_queue);
		instance_pool[0]->constructKdTree();
		for (int i = 1; i < thread_number; i++)
		{
			instance_pool[i]->shareTreeFrom(*instance_pool[0]);
		}
	}

	void Strain::prepare(std::vector<POI2DS>& poi_queue)
	{
		int queue_size = (int)poi_queue.size();
		std::vector<Point2D> pt_queue;
		pt_queue.resize(queue_size);
#pragma omp parallel for
		for (int i = 0; i < queue_size; i++)
		{
			pt_queue[i].x = poi_queue[i].x;
			pt_queue[i].y = poi_queue[i].y;
		}

		//one tree, which every thread reads through a searcher of its own
		instance_pool[0]->clear();
		instance_pool[0]->assignPoints(pt_queue);
		instance_pool[0]->constructKdTree();
		for (int i = 1; i < thread_number; i++)
		{
			instance_pool[i]->shareTreeFrom(*instance_pool[0]);
		}
	}

	void Strain::prepare(std::vector<POI3D>& poi_queue)
	{
		//one tree, which every thread reads through a searcher of its own
		instance_pool[0]->clear();
		instance_pool[0]->assignPoints(poi_queue);
		instance_pool[0]->constructKdTree();
		for (int i = 1; i < thread_number; i++)
		{
			instance_pool[i]->shareTreeFrom(*instance_pool[0]);
		}
	}

	void Strain::compute(POI2D* poi, std::vector<POI2D>& poi_queue)
	{
		const Point3D current_point(poi->x, poi->y, 0.f);

		//the points of the subregion that correlated well enough to fit
		std::vector<POI2D> pois_fit;
		for (const uint32_t i : neighborsOf(*poi, poi_queue))
		{
			if (poi_queue[i].result.zncc >= zncc_threshold)
			{
				pois_fit.push_back(poi_queue[i]);
			}
		}

		//no strain from too few points, or from points that define no plane
		DeformationVector2D fitted;
		if ((int)pois_fit.size() >= neighbor_number_min && fitDisplacement(*poi, pois_fit, fitted))
		{
			const float ux = fitted.ux, uy = fitted.uy;
			const float vx = fitted.vx, vy = fitted.vy;

			poi->strain_reach = farthestNeighbor(current_point, pois_fit);

			if (approximation == 1)
			{
				//calculate the Cauchy strain and save them for output
				poi->strain.exx = ux;
				poi->strain.eyy = vy;
				poi->strain.exy = 0.5f * (uy + vx);
			}
			if (approximation == 2)
			{
				//calculate the Green strain and save them for output
				poi->strain.exx = ux + 0.5f * (ux * ux + vx * vx);
				poi->strain.eyy = vy + 0.5f * (uy * uy + vy * vy);
				poi->strain.exy = 0.5f * (uy + vx + uy * ux + vy * vx);
			}
		}
	}

	void Strain::compute(std::vector<POI2D>& poi_queue)
	{
		int queue_length = (int)poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			if (poi_queue[i].result.zncc >= zncc_threshold)
			{
				compute(&poi_queue[i], poi_queue);
			}
		}
	}

	void Strain::compute(POI2DS* poi, std::vector<POI2DS>& poi_queue)
	{
		//a POI that was not located in space, or not both times, has no surface around it
		if (!located(*poi))
		{
			return;
		}

		const Point3D current_point(poi->x, poi->y, 0.f);

		//POI queue for displacment field fitting
		std::vector<POI2DS> pois_fit;
		for (const uint32_t i : neighborsOf(*poi, poi_queue))
		{
			const POI2DS& neighbor = poi_queue[i];
			if (neighbor.result.r1r2_zncc >= zncc_threshold
				&& neighbor.result.r1t1_zncc >= zncc_threshold
				&& neighbor.result.r1t2_zncc >= zncc_threshold
				&& located(neighbor))
			{
				pois_fit.push_back(neighbor);
			}
		}
		const int neighbor_num = (int)pois_fit.size();

		//terminate the procedure if there are insufficient neighbors for strain calculation
		if (neighbor_num < neighbor_number_min)
		{
			return;
		}

		//The points lie on a surface, so z follows from x and y, and a fit against all three
		//cannot tell them apart: it returns the noise in z, amplified by how far the surface
		//is turned from the camera. So the gradients are taken along the surface, in the
		//plane that touches it here.
		//
		//Double precision: coordinates are hundreds of millimeters from the camera and the
		//differences that matter are micrometers.
		Eigen::MatrixXd position(neighbor_num, 3), displacement(neighbor_num, 3);
		for (int i = 0; i < neighbor_num; i++)
		{
			const POI2DS& neighbor = pois_fit[i];
			position.row(i) << (double)neighbor.ref_coor.x - poi->ref_coor.x,
				(double)neighbor.ref_coor.y - poi->ref_coor.y,
				(double)neighbor.ref_coor.z - poi->ref_coor.z;
			displacement.row(i) << neighbor.deformation.u, neighbor.deformation.v, neighbor.deformation.w;
		}

		//The plane with the least distance SQUARE TO ITSELF from the points. Fitted as
		//z = ax + by + c it would lean toward the camera the steeper the surface is.
		const Eigen::RowVector3d center = position.colwise().mean();
		const Eigen::MatrixXd centered = position.rowwise() - center;
		Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spread(Eigen::Matrix3d(centered.transpose() * centered));
		//eigenvalues ascend: across the surface, then its narrow and its wide direction.
		//Points along a line define no surface.
		if (!(spread.eigenvalues()(1) > 1e-6 * spread.eigenvalues()(2)))
		{
			return;
		}

		//The axes of the strain: z-hat square to the surface and away from the camera (+z),
		//x-hat the x axis laid down on the surface, y-hat completing them. Facing the camera
		//they are the image's own axes, so exx, eyy and exy are those of 2D DIC there.
		Eigen::Vector3d z_hat = spread.eigenvectors().col(0);
		if (z_hat.z() < 0.0)
		{
			z_hat = -z_hat;
		}
		Eigen::Vector3d x_hat = Eigen::Vector3d::UnitX() - z_hat.x() * z_hat;
		if (!(x_hat.norm() > 1e-3))
		{
			return; //seen edge-on, where there is nothing to correlate either
		}
		x_hat.normalize();
		Eigen::Matrix3d axes;
		axes << x_hat, z_hat.cross(x_hat), z_hat;

		//u', v' and w' as linear functions of x' and y'
		Eigen::MatrixXd coefficient_matrix(neighbor_num, 3);
		coefficient_matrix.col(0).setOnes();
		coefficient_matrix.rightCols(2) = position * axes.leftCols(2);
		Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(coefficient_matrix);
		if (qr.rank() < 3)
		{
			return;
		}
		const Eigen::MatrixXd gradient = qr.solve(displacement * axes);
		const double ux = gradient(1, 0), uy = gradient(2, 0);
		const double vx = gradient(1, 1), vy = gradient(2, 1);
		const double wx = gradient(1, 2), wy = gradient(2, 2);

		poi->strain_reach = farthestNeighbor(current_point, pois_fit);

		if (approximation == 1)
		{
			//calculate the Cauchy strain and save them for output
			poi->strain.exx = (float)ux;
			poi->strain.eyy = (float)vy;
			poi->strain.exy = (float)(0.5 * (uy + vx));
		}
		if (approximation == 2)
		{
			poi->strain.exx = (float)(ux + 0.5 * (ux * ux + vx * vx + wx * wx));
			poi->strain.eyy = (float)(vy + 0.5 * (uy * uy + vy * vy + wy * wy));
			poi->strain.exy = (float)(0.5 * (uy + vx + ux * uy + vx * vy + wx * wy));
		}

		//Two cameras see the surface and nothing under it. Not zero, which is a measurement.
		const float unmeasured = std::numeric_limits<float>::quiet_NaN();
		poi->strain.ezz = unmeasured;
		poi->strain.eyz = unmeasured;
		poi->strain.ezx = unmeasured;
	}

	void Strain::compute(std::vector<POI2DS>& poi_queue)
	{
		int queue_length = (int)poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			if (poi_queue[i].result.r1r2_zncc >= zncc_threshold
				&& poi_queue[i].result.r1t1_zncc >= zncc_threshold
				&& poi_queue[i].result.r1t2_zncc >= zncc_threshold)
			{
				compute(&poi_queue[i], poi_queue);
			}
		}
	}

	void Strain::compute(POI3D* poi, std::vector<POI3D>& poi_queue)
	{
		//get instance of NearestNeighbor according to thread id
		NearestNeighbor* neighbor_search = getInstance(omp_get_thread_num());

		//3D point for approximation of nearest neighbors
		Point3D current_point(poi->x, poi->y, poi->z);

		//the points of the subregion that correlated well enough to fit
		std::vector<POI3D> pois_fit;
		for (const uint32_t i : neighbor_search->around(current_point, subregion_radius, neighbor_number_min))
		{
			if (poi_queue[i].result.zncc >= zncc_threshold)
			{
				pois_fit.push_back(poi_queue[i]);
			}
		}

		//no strain from too few points, or from points that define no plane
		DeformationVector3D fitted;
		if ((int)pois_fit.size() >= neighbor_number_min && fitDisplacement(*poi, pois_fit, fitted))
		{
			const float ux = fitted.ux, uy = fitted.uy, uz = fitted.uz;
			const float vx = fitted.vx, vy = fitted.vy, vz = fitted.vz;
			const float wx = fitted.wx, wy = fitted.wy, wz = fitted.wz;

			poi->strain_reach = farthestNeighbor(current_point, pois_fit);

			if (approximation == 1)
			{
				//calculate the Cauchy strain and save them for output
				poi->strain.exx = ux;
				poi->strain.eyy = vy;
				poi->strain.ezz = wz;
				poi->strain.exy = 0.5f * (uy + vx);
				poi->strain.eyz = 0.5f * (vz + wy);
				poi->strain.ezx = 0.5f * (wx + uz);
			}
			if (approximation == 2)
			{
				poi->strain.exx = ux + 0.5f * (ux * ux + vx * vx + wx * wx);
				poi->strain.eyy = vy + 0.5f * (uy * uy + vy * vy + wy * wy);
				poi->strain.ezz = wz + 0.5f * (uz * uz + vz * vz + wz * wz);
				poi->strain.exy = 0.5f * (uy + vx + uy * ux + vy * vx + wy * wx);
				poi->strain.eyz = 0.5f * (vz + wy + uz * uy + vz * vy + wz * wy);
				poi->strain.ezx = 0.5f * (wx + uz + ux * uz + vx * vz + wx * wz);
			}
		}
	}

	void Strain::compute(std::vector<POI3D>& poi_queue)
	{
		int queue_length = (int)poi_queue.size();
#pragma omp parallel for num_threads(thread_number)
		for (int i = 0; i < queue_length; i++)
		{
			if (poi_queue[i].result.zncc >= zncc_threshold)
			{
				compute(&poi_queue[i], poi_queue);
			}
		}
	}


	bool sortByDistance(const PointIndex& p1, const PointIndex& p2)
	{
		return p1.distance < p2.distance;
	}

}//namespace opencorr
