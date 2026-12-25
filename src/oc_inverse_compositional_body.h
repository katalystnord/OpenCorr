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

#ifndef _INVERSE_COMPOSITIONAL_BODY_H_
#define _INVERSE_COMPOSITIONAL_BODY_H_

//Included by the solvers' own .cpp files only.

#include <algorithm>
#include <cmath>
#include <limits>

#include "oc_deformation.h"
#include "oc_inverse_compositional.h"
#include "oc_subset_kernels.h"

namespace opencorr
{
	//Attempts to invert `hessian` into `inv_hessian`, rejecting (returning false, leaving
	//inv_hessian untouched) a Hessian too ill-conditioned to invert reliably -- can happen
	//for a near-uniform-intensity or otherwise low-texture (e.g. unidirectional-texture)
	//subset.
	//⚑ The conditioning is measured on the EQUILIBRATED Hessian, not the raw one.
	//
	//H is J^T J, and for a second-order shape function the columns of J carry
	//1, x, y, x^2, xy and y^2. Over a 33x33 subset x and y reach +/-16, so the
	//quadratic columns are around 256 times the constant one and H's diagonal
	//spans five orders of magnitude before any question of rank arises. Judging
	//rcond() on that measures the UNITS of the shape function, not whether the
	//subset carries enough information to fit it: ICGN2D2 was rejecting about
	//half of all points as ill-conditioned while ICLM2D2 -- the same twelve
	//parameters on the same images -- solved every one, and the points ICGN2D2
	//did solve it solved accurately.
	//
	//Symmetric Jacobi equilibration, H' = D H D with D = diag(1/sqrt(H_ii)),
	//puts every diagonal entry at 1 and leaves a condition number that reflects
	//genuine linear dependence between the columns. That is the quantity the
	//check wants. The scaling is then undone so the caller still receives the
	//inverse of the ORIGINAL H: (D H D)^-1 = D^-1 H^-1 D^-1, so H^-1 = D H'^-1 D.
	//
	//Still PartialPivLU rather than FullPivLU: this runs once per POI in a
	//per-POI hot loop, rcond() reuses the decomposition the inverse needs
	//anyway, and it is a genuine conditioning measure rather than
	//isInvertible()'s near-exact-rank-deficiency test.
	template<typename MatrixT>
	bool invertHessian(const MatrixT& hessian, MatrixT& inv_hessian)
	{
		const int n = (int)hessian.rows();

		//⚑ Observability first, conditioning second. Equilibration alone is NOT
		//enough, and getting this wrong is silent: scaling divides each row and
		//column by sqrt(H_ii), so a block that is pure floating-point rounding
		//noise gets scaled up to unit magnitude and comes back looking healthy.
		//Measured on the unidirectional-texture case in status_flag_smoke_test,
		//whose y-gradient is zero to within float rounding: rcond is 5.9e-17 on
		//the raw Hessian, correctly singular, and 4.5e-01 after equilibration --
		//well-conditioned, and completely wrong. Left at that, ICGN would have
		//inverted it and reported a y-displacement made of rounding error.
		//
		//So a diagonal entry is first required to be distinguishable from zero
		//GIVEN THE MAGNITUDES BEING SUMMED. H is accumulated over the subset in
		//float, so anything below max(H_ii) * n * epsilon is within the noise of
		//that accumulation and means the parameter is unobservable here. That is
		//a noise floor rather than a tuned constant: the degenerate case sits at
		//a ratio of 7e-17 and a well-textured second-order subset at 7e-3, five
		//orders either side of it.
		float largest_diagonal = 0.f;
		for (int i = 0; i < n; i++)
		{
			largest_diagonal = std::max(largest_diagonal, hessian(i, i));
		}
		if (!(largest_diagonal > 0.f))
		{
			return false;
		}
		const float observable_floor =
			largest_diagonal * (float)n * std::numeric_limits<float>::epsilon();

		//DontAlign here and in ShapeMatrix: with AVX a 12 x 12 matrix wants 32-byte alignment,
		//which neither operator new nor a worker thread's stack promises, and Eigen ends the
		//process where it is not met. It did, on a CI runner and nowhere else.
		typedef Eigen::Matrix<float, MatrixT::RowsAtCompileTime,
			MatrixT::ColsAtCompileTime, Eigen::DontAlign> UnalignedMatrix;
		typedef Eigen::Matrix<float, MatrixT::RowsAtCompileTime, 1,
			Eigen::DontAlign> UnalignedVector;

		UnalignedVector scale(n);
		for (int i = 0; i < n; i++)
		{
			const float diagonal = hessian(i, i);
			if (!(diagonal > observable_floor))
			{
				return false;
			}
			scale(i) = 1.f / std::sqrt(diagonal);
		}

		UnalignedMatrix equilibrated = scale.asDiagonal() * hessian * scale.asDiagonal();

		//The decomposition holds a matrix of its own, so it is built on the
		//unaligned type too rather than reintroducing the same hazard.
		Eigen::PartialPivLU<UnalignedMatrix> lu(equilibrated);
		//not "rcond < threshold": for an exactly singular matrix rcond() is NaN, which no
		//comparison catches
		if (!(lu.rcond() >= 1.0e2f * std::numeric_limits<float>::epsilon()))
		{
			return false;
		}

		inv_hessian = scale.asDiagonal() * lu.inverse() * scale.asDiagonal();
		return true;
	}

	//One x^i y^j z^k of a shape function, as it stands in the engine's deformation: a
	//quadratic term carries the half of its Taylor series.
	struct ShapeTerm
	{
		int x, y, z;
		float scale;
	};

	//What tells the solvers apart: which terms each direction has, how the deformation is
	//written, and how large a step is.
	struct Affine2D
	{
		enum { Directions = 2, Terms = 3, Degree = 1 };
		typedef Deformation2D1 Deformation;
		static const ShapeTerm* terms()
		{
			static const ShapeTerm all[Terms] = { { 0, 0, 0, 1.f }, { 1, 0, 0, 1.f }, { 0, 1, 0, 1.f } };
			return all;
		}
		static void store(const Deformation& p, DeformationVector2D& d)
		{
			d.u = p.u; d.ux = p.ux; d.uy = p.uy;
			d.v = p.v; d.vx = p.vx; d.vy = p.vy;
		}
		static float squaredStep(const Deformation& p, int rx, int ry, int)
		{
			const int rx2 = rx * rx, ry2 = ry * ry;
			return p.u * p.u + p.ux * p.ux * rx2 + p.uy * p.uy * ry2
				+ p.v * p.v + p.vx * p.vx * rx2 + p.vy * p.vy * ry2;
		}
	};

	struct Quadratic2D
	{
		enum { Directions = 2, Terms = 6, Degree = 2 };
		typedef Deformation2D2 Deformation;
		static const ShapeTerm* terms()
		{
			static const ShapeTerm all[Terms] = { { 0, 0, 0, 1.f }, { 1, 0, 0, 1.f }, { 0, 1, 0, 1.f },
				{ 2, 0, 0, .5f }, { 1, 1, 0, 1.f }, { 0, 2, 0, .5f } };
			return all;
		}
		static void store(const Deformation& p, DeformationVector2D& d)
		{
			d.u = p.u; d.ux = p.ux; d.uy = p.uy; d.uxx = p.uxx; d.uxy = p.uxy; d.uyy = p.uyy;
			d.v = p.v; d.vx = p.vx; d.vy = p.vy; d.vxx = p.vxx; d.vxy = p.vxy; d.vyy = p.vyy;
		}
		static float squaredStep(const Deformation& p, int rx, int ry, int)
		{
			const int rx2 = rx * rx, ry2 = ry * ry, rxy2 = rx2 * ry2;
			const int rx4 = rx2 * rx2 * 0.25f, ry4 = ry2 * ry2 * 0.25f;
			return p.u * p.u + p.ux * p.ux * rx2 + p.uy * p.uy * ry2
				+ p.uxx * p.uxx * rx4 + p.uyy * p.uyy * ry4 + p.uxy * p.uxy * rxy2
				+ p.v * p.v + p.vx * p.vx * rx2 + p.vy * p.vy * ry2
				+ p.vxx * p.vxx * rx4 + p.vyy * p.vyy * ry4 + p.vxy * p.vxy * rxy2;
		}
	};

	struct Affine3D
	{
		enum { Directions = 3, Terms = 4, Degree = 1 };
		typedef Deformation3D1 Deformation;
		static const ShapeTerm* terms()
		{
			static const ShapeTerm all[Terms] = { { 0, 0, 0, 1.f }, { 1, 0, 0, 1.f }, { 0, 1, 0, 1.f }, { 0, 0, 1, 1.f } };
			return all;
		}
		//the movement alone, as published
		static float squaredStep(const Deformation& p, int, int, int)
		{
			return p.u * p.u + p.v * p.v + p.w * p.w;
		}
	};

	//The subset around its point. The y and z of a row are counted from the point, as
	//InverseCompositionalWork::along is.
	struct SubsetGrid
	{
		int radius_x, radius_y, radius_z;
		Point3D offset; //from the pixel in the middle to the point

		int columns() const { return 2 * radius_x + 1; }
		int rows() const { return (2 * radius_y + 1) * (2 * radius_z + 1); }
		int size() const { return columns() * rows(); }
		float y(int row) const { return row % (2 * radius_y + 1) - radius_y - offset.y; }
		float z(int row) const { return row / (2 * radius_y + 1) - radius_z - offset.z; }
	};

	struct InverseCompositionalRun
	{
		float status = STATUS_GOOD; //or why there is no answer
		float znssd = 0.f;
		float convergence = 0.f;
		int iterations = 0;
	};

	//One sum for each term: the row's own, by powers of x, times the row's y and z.
	inline float rowFactor(const ShapeTerm& term, float y, float z)
	{
		float factor = term.scale;
		for (int i = 0; i < term.y; i++) factor *= y;
		for (int i = 0; i < term.z; i++) factor *= z;
		return factor;
	}

	template <class Shape>
	using ShapeMatrix = Eigen::Matrix<float, Shape::Directions * Shape::Terms, Shape::Directions * Shape::Terms, Eigen::DontAlign>;

	//The steepest descent image is a gradient times a term of the shape function, so its
	//products are those of the gradients, summed by powers of x, y and z. That is done once
	//for each row and pair of directions rather than for each pixel and pair of parameters.
	template <class Shape>
	ShapeMatrix<Shape> shapeHessian(const InverseCompositionalWork& work, const SubsetGrid& grid)
	{
		const int terms = Shape::Terms, columns = grid.columns();
		const ShapeTerm* term = Shape::terms();
		ShapeMatrix<Shape> hessian = ShapeMatrix<Shape>::Zero();
		for (int row = 0; row < grid.rows(); row++)
		{
			float factor[Shape::Terms];
			for (int m = 0; m < terms; m++) factor[m] = rowFactor(term[m], grid.y(row), grid.z(row));
			for (int a = 0; a < Shape::Directions; a++)
			{
				for (int b = 0; b <= a; b++)
				{
					float sum[2 * Shape::Degree + 1];
					rowMoments(&work.gradient[a][(size_t)row * columns], &work.gradient[b][(size_t)row * columns],
						work.along.data(), columns, 2 * Shape::Degree, sum);
					for (int m = 0; m < terms; m++)
					{
						for (int n = 0; n < terms; n++)
						{
							hessian(a * terms + m, b * terms + n) += factor[m] * factor[n] * sum[term[m].x + term[n].x];
						}
					}
				}
			}
		}
		hessian.template triangularView<Eigen::StrictlyUpper>() = hessian.transpose();
		return hessian;
	}

	template <class Shape>
	void shapeNumerator(const InverseCompositionalWork& work, const SubsetGrid& grid, float numerator[])
	{
		const int terms = Shape::Terms, columns = grid.columns();
		const ShapeTerm* term = Shape::terms();
		std::fill(numerator, numerator + Shape::Directions * terms, 0.f);
		for (int row = 0; row < grid.rows(); row++)
		{
			const float y = grid.y(row), z = grid.z(row);
			for (int a = 0; a < Shape::Directions; a++)
			{
				float sum[Shape::Degree + 1];
				rowMoments(&work.gradient[a][(size_t)row * columns], &work.tar[(size_t)row * columns],
					work.along.data(), columns, Shape::Degree, sum);
				for (int m = 0; m < terms; m++) numerator[a * terms + m] += rowFactor(term[m], y, z) * sum[term[m].x];
			}
		}
	}

	//ICGN: one inverse for all steps, each of them taken.
	template <class Shape>
	struct GaussNewton
	{
		ShapeMatrix<Shape> inverse;

		void look(float) {}
		bool take(float) { return true; }
	};

	//IC-LM: damped, and a step from where the match got worse is not taken.
	template <class Shape>
	struct LevenbergMarquardt
	{
		ShapeMatrix<Shape> hessian, inverse;
		DampingParameter damping;
		float lambda = 0.f, least = 4.f;
		bool first = true;

		void look(float znssd)
		{
			if (first) lambda = powf(damping.lambda, znssd / least) - 1.f;
			first = false;
			inverse = (hessian + lambda * ShapeMatrix<Shape>::Identity()).inverse();
		}
		bool take(float znssd)
		{
			const bool better = znssd < least;
			lambda *= better ? damping.alpha : damping.beta;
			if (better) least = znssd;
			return better;
		}
	};

	//The iteration. `work` holds the reference, less its mean and with norm `ref_norm`, and its
	//gradients; `weight` is null where every sample counts, `valid` how many do. `place` is
	//where the point stands in the target before it moves.
	template <class Shape, class Interpolation, class Point, class Steps>
	InverseCompositionalRun iterate(InverseCompositionalWork& work, const SubsetGrid& grid, const float* weight, int valid, float ref_norm,
		const Interpolation& target, const Point& place, typename Shape::Deformation& current, Steps& steps, float conv_criterion, float stop_condition)
	{
		const int parameters = Shape::Directions * Shape::Terms, size = grid.size(), columns = grid.columns();
		InverseCompositionalRun run;
		typename Shape::Deformation increment;
		do
		{
			run.iterations++;

			for (int row = 0; row < grid.rows(); row++)
			{
				const WarpedRow warped = current.row(place, grid.y(row), grid.z(row));
				if (!target.sampleRow(warped, work.along.data(), columns,
					weight ? weight + (size_t)row * columns : nullptr, &work.tar[(size_t)row * columns]))
				{
					run.status = (float)STATUS_INVALID_SUBSET_OR_GUESS;
					return run;
				}
			}
			const float tar_norm = zeroMeanNorm(work.tar.data(), weight, size, valid);

			//what is left over
			run.znssd = subtractScaled(work.tar.data(), ref_norm / tar_norm, work.ref.data(), size) / (ref_norm * ref_norm);
			steps.look(run.znssd);

			float numerator[Shape::Directions * Shape::Terms];
			shapeNumerator<Shape>(work, grid, numerator);
			float dp[Shape::Directions * Shape::Terms] = { 0.f };
			for (int i = 0; i < parameters; i++)
			{
				for (int j = 0; j < parameters; j++) dp[i] += steps.inverse(i, j) * numerator[j];
			}
			increment.setDeformation(dp);
			if (steps.take(run.znssd))
			{
				current.warp_matrix = current.warp_matrix * increment.warp_matrix.inverse();
				current.setDeformation();
			}
			run.convergence = sqrt(Shape::squaredStep(increment, grid.radius_x, grid.radius_y, grid.radius_z));
		} while (run.iterations < stop_condition && run.convergence >= conv_criterion);

		if (run.convergence >= conv_criterion && run.iterations >= stop_condition)
		{
			run.status = (float)STATUS_MAX_ITERATIONS_REACHED;
		}
		return run;
	}

	//What a point is told of the run.
	template <class Poi>
	void report(Poi* poi, const InverseCompositionalRun& run)
	{
		poi->result.zncc = run.status == STATUS_GOOD ? 0.5f * (2 - run.znssd) : run.status;
		poi->result.iteration = (float)run.iterations;
		poi->result.convergence = run.convergence;
	}

	template <class Shape>
	void InverseCompositional2D::solve(POI2D* poi, const Point2D& center_offset, const DampingParameter* damping)
	{
		InverseCompositionalWork& work = pool.mine();
		SubsetGrid grid;
		grid.radius_x = self_adaptive ? (int)poi->subset_radius.x : subset_radius_x;
		grid.radius_y = self_adaptive ? (int)poi->subset_radius.y : subset_radius_y;
		grid.radius_z = 0;
		grid.offset = Point3D(center_offset.x, center_offset.y, 0.f);
		if (!canStart(poi, grid.radius_x, grid.radius_y))
		{
			return;
		}
		const int columns = grid.columns(), rows = grid.rows();
		const int left = (int)poi->x - grid.radius_x, top = (int)poi->y - grid.radius_y;

		//issue #19: correlate only the pixels the mask keeps, where it reaches this subset
		int valid = grid.size();
		bool masked = false;
		if (valid_pixels != nullptr)
		{
			valid = valid_pixels->validCount((int)poi->x, (int)poi->y, grid.radius_x, grid.radius_y);
			masked = valid < grid.size();
			if (!enoughValid(poi, valid, grid.size()))
			{
				return;
			}
		}

		work.resize(columns, rows, Shape::Directions);
		for (int c = 0; c < columns; c++) work.along[c] = c - grid.radius_x - center_offset.x;
		for (int r = 0; r < rows; r++)
		{
			for (int c = 0; c < columns; c++)
			{
				const size_t i = (size_t)r * columns + c;
				work.ref[i] = ref_img->eg_mat(top + r, left + c);
				work.gradient[0][i] = ref_gradient->gradient_x(top + r, left + c);
				work.gradient[1][i] = ref_gradient->gradient_y(top + r, left + c);
				if (masked)
				{
					//every column of the steepest descent image is a gradient times something, so
					//this takes a masked pixel out of the Hessian and of every numerator
					const float weight = valid_pixels->isValid(left + c, top + r) ? 1.f : 0.f;
					work.weight[i] = weight;
					work.gradient[0][i] *= weight;
					work.gradient[1][i] *= weight;
				}
			}
		}
		const float* weight = masked ? work.weight.data() : nullptr;
		const float ref_norm = zeroMeanNorm(work.ref.data(), weight, grid.size(), valid);

		const Deformation2D1 guess(poi->deformation.u, poi->deformation.ux, poi->deformation.uy,
			poi->deformation.v, poi->deformation.vx, poi->deformation.vy);
		typename Shape::Deformation current;
		current.setDeformation(guess);
		const Point2D place(poi->x + center_offset.x, poi->y + center_offset.y);
		const ShapeMatrix<Shape> hessian = shapeHessian<Shape>(work, grid);
		InverseCompositionalRun run;
		if (damping != nullptr)
		{
			LevenbergMarquardt<Shape> steps;
			steps.hessian = hessian;
			steps.damping = *damping;
			run = iterate<Shape>(work, grid, weight, valid, ref_norm, *tar_interp, place, current, steps, conv_criterion, stop_condition);
		}
		else
		{
			GaussNewton<Shape> steps;
			//refused rather than silently inverted into garbage; IC-LM's damping deals with it
			if (!invertHessian(hessian, steps.inverse))
			{
				poi->subset_radius.x = grid.radius_x;
				poi->subset_radius.y = grid.radius_y;
				poi->result.zncc = (float)STATUS_HESSIAN_SINGULAR;
				return;
			}
			run = iterate<Shape>(work, grid, weight, valid, ref_norm, *tar_interp, place, current, steps, conv_criterion, stop_condition);
		}
		if (run.status == STATUS_INVALID_SUBSET_OR_GUESS)
		{
			poi->result.zncc = run.status;
			return;
		}

		Shape::store(current, poi->deformation);
		poi->result.u0 = guess.u;
		poi->result.v0 = guess.v;
		report(poi, run);
		poi->subset_radius.x = grid.radius_x;
		poi->subset_radius.y = grid.radius_y;
		if (std::isnan(poi->result.zncc) || std::isnan(poi->deformation.u) || std::isnan(poi->deformation.v))
		{
			poi->deformation.u = poi->result.u0;
			poi->deformation.v = poi->result.v0;
			poi->result.zncc = (float)STATUS_NAN_IN_RESULT;
		}
	}

}//namespace opencorr

#endif //_INVERSE_COMPOSITIONAL_BODY_H_
