/*
 * This file is part of OpenCorr, an open source C++ library for
 * study and development of 2D, 3D/stereo and volumetric
 * digital image correlation.
 *
 * Copyright (C) 2021-2026, Zhenyu Jiang <zhenyujiang@scut.edu.cn>
 *
 * This Source Code Form is subject to the terms of the Mozilla
 * Public License v. 2.0. If a copy of the MPL was not distributed
 * with this file, You can obtain one from http://mozilla.org/MPL/2.0/.
 *
 * More information about OpenCorr can be found at https://www.opencorr.org/
 */

#include "oc_local_fit.h"

#include <Eigen>

namespace opencorr
{
	namespace
	{
		//one row of `from` per point: 1 and its offset; one of `values`: its displacement
		bool fitLinear(const Eigen::MatrixXf& from, const Eigen::MatrixXf& values, Eigen::MatrixXf& fitted)
		{
			Eigen::ColPivHouseholderQR<Eigen::MatrixXf> qr(from);
			if (qr.rank() < from.cols())
			{
				//about the middle of the points, or the smallest answer would trade the
				//displacement itself against its gradient
				const Eigen::MatrixXd offsets = from.rightCols(from.cols() - 1).cast<double>();
				const Eigen::RowVectorXd middle = offsets.colwise().mean();
				const Eigen::RowVectorXd mean = values.cast<double>().colwise().mean();
				Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> smallest;
				smallest.setThreshold(1e-5); //offsets are whole or float coordinates
				smallest.compute(offsets.rowwise() - middle);
				const Eigen::MatrixXd gradient = smallest.solve(Eigen::MatrixXd(values.cast<double>().rowwise() - mean));
				fitted.resize(from.cols(), values.cols());
				fitted.row(0) = (mean - middle * gradient).cast<float>();
				fitted.bottomRows(from.cols() - 1) = gradient.cast<float>();
				return false;
			}
			fitted.resize(from.cols(), values.cols());
			for (Eigen::Index i = 0; i < values.cols(); i++)
			{
				fitted.col(i) = qr.solve(values.col(i));
			}
			return true;
		}
	}

	bool fitDisplacement(const Point2D& at, const std::vector<POI2D>& points, DeformationVector2D& fitted)
	{
		const Eigen::Index n = (Eigen::Index)points.size();
		if (n == 0)
		{
			return false;
		}
		Eigen::MatrixXf from(n, 3), values(n, 2), plane;
		for (Eigen::Index i = 0; i < n; i++)
		{
			from.row(i) << 1.f, points[i].x - at.x, points[i].y - at.y;
			values.row(i) << points[i].deformation.u, points[i].deformation.v;
		}
		const bool defined = fitLinear(from, values, plane);
		fitted.u = plane(0, 0);
		fitted.ux = plane(1, 0);
		fitted.uy = plane(2, 0);
		fitted.v = plane(0, 1);
		fitted.vx = plane(1, 1);
		fitted.vy = plane(2, 1);
		return defined;
	}

	bool fitDisplacement(const Point3D& at, const std::vector<POI3D>& points, DeformationVector3D& fitted)
	{
		const Eigen::Index n = (Eigen::Index)points.size();
		if (n == 0)
		{
			return false;
		}
		Eigen::MatrixXf from(n, 4), values(n, 3), plane;
		for (Eigen::Index i = 0; i < n; i++)
		{
			from.row(i) << 1.f, points[i].x - at.x, points[i].y - at.y, points[i].z - at.z;
			values.row(i) << points[i].deformation.u, points[i].deformation.v, points[i].deformation.w;
		}
		const bool defined = fitLinear(from, values, plane);
		Eigen::Map<Eigen::Matrix<float, 4, 3>>(fitted.p) = plane; //u ux uy uz v vx ...
		return defined;
	}

}//namespace opencorr
