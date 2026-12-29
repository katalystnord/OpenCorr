/*
 Local build-verification test for the steps every solver and every local fit
 share since 2026-12-24, when their copies were merged. The merge changed no
 answer: 25 runs over all solvers, masked and not, strain, region fit and crack
 residual were the same to the last bit. These are the things that did change.

 1. A point whose place is not a number could send the neighbor tree into endless
    recursion and took the program down (CrackResidual2D, on a run in which points
    were refused for having no starting guess). Such points are left out now, and the
    neighbors found are still the right ones in the caller's queue.
 2. RegionFit2D/3D on points all along one line solved for a gradient across it
    as well, out of rounding. That gradient is now zero, and the displacement
    still follows the line. Strain refuses such points, as before.
 3. The one test of whether a subset lies in its image, at the last pixel it may
    reach on every side and a hundredth beyond, with sides all of different length.
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

#include "opencorr.h"

using namespace opencorr;

namespace
{
	int failures = 0;

	void check(bool ok, const std::string& what)
	{
		printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
		if (!ok) failures++;
	}

	const float nowhere = std::numeric_limits<float>::quiet_NaN();

	Image2D speckle(int width, int height, float shift_x)
	{
		std::mt19937 rng(7);
		std::uniform_real_distribution<float> u(0.f, 1.f);
		Image2D image(width, height);
		image.eg_mat.setZero();
		for (int i = 0; i < width * height / 22; i++)
		{
			const float cx = u(rng) * (width + 80) - 40 + shift_x, cy = u(rng) * height, s = 1.2f + u(rng);
			for (int y = std::max(0, (int)cy - 7); y < std::min(height, (int)cy + 8); y++)
				for (int x = std::max(0, (int)cx - 7); x < std::min(width, (int)cx + 8); x++)
					image.eg_mat(y, x) += 100.f * std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * s * s));
		}
		return image;
	}
}

int main()
{
	{ //1
		std::vector<Point2D> points;
		for (int i = 0; i < 200; i++) points.push_back(Point2D((float)(i % 20), (float)(i / 20)));
		for (int i : { 0, 1, 57, 58, 59, 120, 199 }) points[i].x = nowhere;
		NearestNeighbor search;
		search.assignPoints(points);
		search.constructKdTree();
		bool right = true;
		int found = 0;
		for (int i = 0; i < 200; i++)
		{
			const std::vector<uint32_t> nearest = search.around(Point3D(points[i].x, points[i].y, 0.f), 0.5f, 1);
			if (std::isnan(points[i].x))
			{
				right = right && nearest.empty();
				continue;
			}
			right = right && nearest.size() == 1 && nearest[0] == (uint32_t)i;
			found++;
		}
		check(right && found == 193, "1. points that have a place are found under their own number: " + std::to_string(found));
		const std::vector<uint32_t> five = search.around(Point3D(10.f, 5.f, 0.f), 0.5f, 5);
		check(five.size() == 5, "1. too few in reach: the nearest five instead");
		const std::vector<uint32_t> all = search.around(Point3D(10.f, 5.f, 0.f), 0.5f, 500);
		check(all.size() == 193, "1. and never more than there are: " + std::to_string(all.size()));

		Image2D ref = speckle(120, 100, 0.f), tar = speckle(120, 100, 0.f);
		std::vector<POI2D> queue;
		for (int y = 6; y < 94; y += 3)
			for (int x = 6; x < 114; x += 3)
			{
				queue.push_back(POI2D(x, y));
				queue.back().deformation.u = 0.001f * (queue.size() % 7);
				queue.back().result.zncc = 1.f;
			}
		for (int i = 5; i < (int)queue.size(); i += 370)
		{
			queue[i].deformation.u = nowhere;
			queue[i].result.zncc = (float)STATUS_INVALID_SUBSET_OR_GUESS;
		}
		CrackResidual2D crack(20.f, 6, 4);
		crack.prepare(queue);
		crack.compute(ref, tar, queue);
		check(crack.residualMap()(50, 60) >= 0.f && crack.residualMap()(50, 60) < 0.05f, "1. a residual map with some refused points: " + std::to_string(crack.residualMap()(50, 60)));
	}
	{ //2
		std::vector<POI2D> line;
		for (int i = 0; i < 12; i++)
		{
			POI2D p(10 + 7 * i, 20 + 3 * i);
			p.deformation.u = 1.f + 0.07f * i + 0.001f * (i % 3);
			p.deformation.v = -0.5f;
			p.result.zncc = 1.f;
			line.push_back(p);
		}
		RegionFit2D fit(1000.f, 5, 2);
		fit.setNeighbor(line);
		fit.prepare();
		POI2D between(31 + 3, 29 + 1), beside(31 - 30, 29 + 70);
		fit.compute(&between);
		fit.compute(&beside);
		check(std::fabs(between.deformation.u - 1.243f) < 0.01f && std::fabs(between.deformation.v + 0.5f) < 1e-3f,
			"2. a displacement on the line: " + std::to_string(between.deformation.u));
		const float across = std::fabs(-3 * beside.deformation.ux + 7 * beside.deformation.uy) / std::sqrt(58.f);
		check(across < 1e-5f && std::fabs(beside.deformation.u - 1.21f) < 0.01f, "2. nothing claimed across it: gradient "
			+ std::to_string(across) + ", u " + std::to_string(beside.deformation.u));

		std::vector<POI3D> flat;
		for (int i = 0; i < 25; i++)
		{
			POI3D p(5 * (i % 5), 5 * (i / 5), 10);
			p.deformation.w = 2.f + 0.01f * p.x + 0.001f * (i % 2);
			p.result.zncc = 1.f;
			flat.push_back(p);
		}
		RegionFit3D fit3(1000.f, 5, 2);
		fit3.setNeighbor(flat);
		fit3.prepare();
		POI3D above(10, 10, 30);
		fit3.compute(&above);
		check(std::fabs(above.deformation.wz) < 1e-5f && std::fabs(above.deformation.w - 2.1f) < 0.01f, "2. nor out of a plane, in 3D: gradient "
			+ std::to_string(above.deformation.wz) + ", w " + std::to_string(above.deformation.w));

		Strain strain(1000.f, 5, 2);
		strain.prepare(line);
		POI2D untouched = line[3];
		untouched.strain.exx = 77.f;
		strain.compute(&untouched, line);
		check(untouched.strain.exx == 77.f, "2. and no strain is made of a line");
	}
	{ //3
		auto fits = [](float x, float y) { return subsetFits(Point2D(x, y), 7, 4, 50, 30); };
		check(fits(7, 4) && fits(42, 25) && fits(7, 25) && fits(42, 4) && fits(20.5f, 11.25f), "3. a subset reaching the last pixel of its image fits");
		check(!fits(6.99f, 11) && !fits(42.01f, 11) && !fits(20, 3.99f) && !fits(20, 25.01f), "3. and one reaching beyond it does not");
		check(!fits(nowhere, 11) && !fits(20, nowhere), "3. nor one that has no place");
	}
	printf("%d failure(s)\n", failures);
	return failures == 0 ? 0 : 1;
}
