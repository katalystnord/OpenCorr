/*
 Local build-verification test for single steps that other tests run without looking at
 what they answer. Found 2026-12-27 by changing the engine on purpose in 16 files and
 seeing which changes no test noticed. Each case fails with the change named beside it.

 1. The matrix a second-order deformation is composed with, against the polynomials
    multiplied out (a sign in warp_matrix(1, 1) or (2, 2)).
 2. TricubicBspline::compute(), at the voxels and from either side (a sign).
 3. FFTCC2D and FFTCC3D from a start that is not zero (the start subtracted), and a start
    that leaves the image (its sign in the check).
 4. EpipolarSearch along a slanted line, with a parallax that changes over the image
    (a sign in the parallax along x or in the foot on the line; one in parallax_y[1] is not
    noticed, because the foot on a line that lies this flat hardly depends on it).
 5. Stereovision::reconstruct() (a sign in its equations).
 6. CrackResidual2D on a field that is moved and stretched (the place of a neighbor).
 7. Every map IO2D writes (a loop that writes nothing).
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>

#include "opencorr.h"

using namespace opencorr;

namespace
{
	int failures = 0;

	void check(bool ok, const std::string& what, double value = 0)
	{
		printf("%s  %s  (%g)\n", ok ? "PASS" : "FAIL", what.c_str(), value);
		if (!ok) failures++;
	}

	struct Blob { float x, y, s; };

	std::vector<Blob> blobs(int width, int height, int seed)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<float> u(0.f, 1.f);
		std::vector<Blob> all;
		for (int i = 0; i < width * height / 25; i++)
		{
			const float x = u(rng) * (width + 80) - 40, y = u(rng) * (height + 80) - 40;
			all.push_back({ x, y, 1.3f + u(rng) });
		}
		return all;
	}

	//every blob drawn where `to` puts it
	template <typename Moved> Image2D draw(const std::vector<Blob>& all, int width, int height, const Moved& to)
	{
		Image2D image(width, height);
		image.eg_mat.setZero();
		for (const Blob& b : all)
		{
			const Point2D at = to(b.x, b.y);
			for (int y = std::max(0, (int)at.y - 9); y < std::min(height, (int)at.y + 10); y++)
				for (int x = std::max(0, (int)at.x - 9); x < std::min(width, (int)at.x + 10); x++)
					image.eg_mat(y, x) += 100.f * std::exp(-((x - at.x) * (x - at.x) + (y - at.y) * (y - at.y)) / (2 * b.s * b.s));
		}
		return image;
	}

	Point2D stay(float x, float y) { return Point2D(x, y); }

	Calibration camera(float f, float cx, float cy, float tx, float ty, float tz, float rx, float ry, float rz)
	{
		CameraIntrinsics in{};
		in.fx = f; in.fy = f + 3; in.cx = cx; in.cy = cy;
		CameraExtrinsics ex{};
		ex.tx = tx; ex.ty = ty; ex.tz = tz; ex.rx = rx; ex.ry = ry; ex.rz = rz;
		Calibration c(in, ex);
		c.updateMatrices();
		return c;
	}

	Point2D seen(const Calibration& c, const Point3D& at)
	{
		const Eigen::Vector3f p = c.projection_matrix * Eigen::Vector4f(at.x, at.y, at.z, 1.f);
		return Point2D(p(0) / p(2), p(1) / p(2));
	}

	template <typename Fill> void fill(Image3D& volume, const Fill& value)
	{
		for (int z = 0; z < volume.dim_z; z++)
			for (int y = 0; y < volume.dim_y; y++)
				for (int x = 0; x < volume.dim_x; x++)
					volume.vol_mat[z][y][x] = value(x, y, z);
	}
}

int main()
{
	{ //1
		float p[12] = { 0.7f, 0.11f, -0.13f, 0.017f, 0.019f, -0.023f, -1.3f, 0.29f, 0.31f, -0.037f, 0.041f, 0.043f };
		Deformation2D2 d(p);
		d.setWarp();
		//the coefficients of x^2, xy, y^2, x, y, 1 in x' and y', and products cut off after the second order
		typedef Eigen::Matrix<double, 6, 1> Six;
		Six x, y;
		x << 0.5 * p[3], p[4], 0.5 * p[5], 1. + p[1], p[2], p[0];
		y << 0.5 * p[9], p[10], 0.5 * p[11], p[7], 1. + p[8], p[6];
		const auto times = [](const Six& a, const Six& b)
		{
			Six c;
			c << a[5] * b[0] + a[0] * b[5] + a[3] * b[3], a[5] * b[1] + a[1] * b[5] + a[3] * b[4] + a[4] * b[3],
				a[5] * b[2] + a[2] * b[5] + a[4] * b[4], a[5] * b[3] + a[3] * b[5], a[5] * b[4] + a[4] * b[5], a[5] * b[5];
			return c;
		};
		Eigen::Matrix<double, 6, 6> right;
		right.row(0) = times(x, x).transpose();
		right.row(1) = times(x, y).transpose();
		right.row(2) = times(y, y).transpose();
		right.row(3) = x.transpose();
		right.row(4) = y.transpose();
		right.row(5) << 0, 0, 0, 0, 0, 1;
		const double off = (d.warp_matrix.cast<double>() - right).cwiseAbs().maxCoeff();
		check(off < 1e-6, "a second-order deformation is composed as its polynomials multiply", off);
	}

	{ //2
		std::mt19937 rng(3);
		std::uniform_real_distribution<float> u(0.f, 1.f);
		Image3D volume(24, 22, 20), mirrored(24, 22, 20);
		fill(volume, [&](int, int, int) { return 100.f * u(rng); });
		fill(mirrored, [&](int x, int y, int z) { return volume.vol_mat[19 - z][21 - y][23 - x]; });
		TricubicBspline spline(volume), other(mirrored);
		spline.prepare();
		other.prepare();
		double at_voxels = 0, mirror = 0;
		for (int i = 0; i < 200; i++)
		{
			const int x = 7 + i % 9, y = 7 + (i / 9) % 7, z = 7 + (i / 63) % 5;
			Point3D whole((float)x, (float)y, (float)z), part(x + 0.3f, y + 0.6f, z + 0.2f), back(23 - part.x, 21 - part.y, 19 - part.z);
			at_voxels = std::max(at_voxels, (double)std::fabs(spline.compute(whole) - volume.vol_mat[z][y][x]));
			mirror = std::max(mirror, (double)std::fabs(spline.compute(part) - other.compute(back)));
		}
		check(at_voxels < 0.5, "a volume read at a voxel is that voxel", at_voxels);
		check(mirror < 0.01, "and in between, the same from either side", mirror);
	}

	{ //3
		const std::vector<Blob> all = blobs(220, 180, 5);
		Image2D before = draw(all, 220, 180, stay);
		Image2D after = draw(all, 220, 180, [](float x, float y) { return Point2D(x + 31.f, y - 23.f); });
		FFTCC2D search(12, 12, 2);
		search.setImages(before, after);
		search.prepare();
		POI2D poi(90, 90);
		poi.deformation.u = 27.f;
		poi.deformation.v = -20.f;
		search.compute(&poi);
		check(poi.deformation.u == 31.f && poi.deformation.v == -23.f && poi.result.zncc > 0.5f, "a search that starts elsewhere adds up both ways", poi.deformation.u);
		//the start leads to pixels that do not exist, while the subset itself lies well inside
		for (const Point2D& start : { Point2D(-80.f, 0.f), Point2D(120.f, 0.f), Point2D(0.f, -80.f), Point2D(0.f, 80.f) })
		{
			POI2D lost(90, 90);
			lost.deformation.u = start.x;
			lost.deformation.v = start.y;
			search.compute(&lost);
			check(lost.deformation.u == start.x && lost.deformation.v == start.y && lost.result.zncc <= 0.f, "a start outside the image is not searched from", lost.result.zncc);
		}

		std::mt19937 rng(9);
		std::uniform_real_distribution<float> u(0.f, 1.f);
		Image3D from(50, 48, 46), to(50, 48, 46);
		fill(from, [&](int, int, int) { return u(rng); });
		fill(to, [&](int x, int y, int z) { return x >= 11 && y + 9 < 48 && z >= 7 ? from.vol_mat[z - 7][y + 9][x - 11] : 0.5f; });
		FFTCC3D deep(6, 6, 6, 2);
		deep.setImages(from, to);
		deep.prepare();
		POI3D cube(22, 25, 22);
		cube.deformation.u = 9.f;
		cube.deformation.v = -7.f;
		cube.deformation.w = 5.f;
		deep.compute(&cube);
		check(cube.deformation.u == 11.f && cube.deformation.v == -9.f && cube.deformation.w == 7.f, "and in a volume", cube.deformation.u);
	}

	{ //4 and 5
		//the second camera beside and below the first, and a plate that leans both ways
		Calibration one = camera(900.f, 160.f, 120.f, 0, 0, 0, 0, 0, 0);
		Calibration two = camera(910.f, 165.f, 142.f, -40.f, -17.f, 6.f, 0.03f, -0.09f, 0.02f);
		const auto on_plate = [&](float px, float py)
		{
			const float a = (px - one.intrinsics.cx) / one.intrinsics.fx, b = (py - one.intrinsics.cy) / one.intrinsics.fy;
			const float z = 400.f / (1.f - 0.5f * a + 0.4f * b); //z = 400 + 0.5 x - 0.4 y
			return Point3D(a * z, b * z, z);
		};
		const auto across = [&](float px, float py) { return seen(two, on_plate(px, py)); };
		const std::vector<Blob> all = blobs(320, 240, 6);
		Image2D left = draw(all, 320, 240, stay);
		Image2D right = draw(all, 320, 240, across);

		//the parallax as a plane through three places, as a user would fit it
		const Point2D o = across(160, 120), e = across(260, 120), s = across(160, 200);
		float px[3] = { (e.x - o.x - 100) / 100, (s.x - o.x) / 80, o.x - 160 }, py[3] = { (e.y - o.y) / 100, (s.y - o.y - 80) / 80, o.y - 120 };
		std::vector<POI2D> queue;
		for (int y = 40; y <= 200; y += 20)
			for (int x = 40; x <= 280; x += 20)
			{
				const Point2D truth = across((float)x, (float)y);
				if (truth.x > 20 && truth.y > 20 && truth.x < 300 && truth.y < 220) queue.push_back(POI2D(x, y));
			}
		EpipolarSearch search(one, two, 2);
		search.setImages(left, right);
		search.createICGN(13, 13, 0.001f, 15);
		const auto found = [&](float* along_x, int radius, int step)
		{
			search.setParallax(along_x, py);
			search.setSearch(radius, step);
			search.prepare();
			std::vector<POI2D> asked = queue;
			search.compute(asked);
			int right_ones = 0;
			for (POI2D& poi : asked)
			{
				const Point2D truth = across(poi.x, poi.y);
				right_ones += std::hypot(poi.x + poi.deformation.u - truth.x, poi.y + poi.deformation.v - truth.y) < 0.1 && poi.result.zncc > 0.9f;
			}
			return right_ones;
		};
		const int foot = found(px, 1, 1);
		check(foot == (int)queue.size(), "the foot on the line, from a parallax that is right, is near enough by itself", foot);
		const int near = found(px, 9, 3);
		check(queue.size() > 30 && near == (int)queue.size(), "a search along the line finds every point of a leaning plate", near);
		//only the trials reach these
		float shifted[3] = { px[0], px[1], px[2] + 24 };
		const int far = found(shifted, 40, 4);
		check(far == (int)queue.size(), "and from a parallax 24 px off along it", far);

		one.prepare(240, 320);
		two.prepare(240, 320);
		Stereovision stereo(&one, &two, 2);
		stereo.prepare();
		double apart = 0;
		for (const POI2D& poi : queue) //those both photographs show: undistort() moves others to the edge
		{
			const Point3D truth = on_plate(poi.x, poi.y);
			Point2D l(poi.x, poi.y), r = across(poi.x, poi.y);
			const Point3D is = stereo.reconstruct(l, r);
			apart = std::max(apart, std::sqrt(std::pow(is.x - truth.x, 2.) + std::pow(is.y - truth.y, 2.) + std::pow(is.z - truth.z, 2.)));
		}
		check(apart < 0.2, "two sights give back the place, 400 away", apart);
	}

	{ //6
		const std::vector<Blob> all = blobs(200, 160, 8);
		const auto to = [](float x, float y) { return Point2D(x + 12.f + 0.05f * x, y - 9.f - 0.04f * y); };
		Image2D before = draw(all, 200, 160, stay), after = draw(all, 200, 160, to);
		std::vector<POI2D> queue;
		for (int y = 20; y <= 140; y += 8)
			for (int x = 20; x <= 180; x += 8)
			{
				POI2D poi(x, y);
				poi.deformation.u = to((float)x, (float)y).x - x;
				poi.deformation.v = to((float)x, (float)y).y - y;
				poi.result.zncc = 1.f;
				queue.push_back(poi);
			}
		CrackResidual2D crack(20.f, 5, 2);
		crack.prepare(queue);
		crack.compute(before, after, queue);
		double sum = 0, level = 0;
		int n = 0;
		for (int y = 40; y < 110; y++)
			for (int x = 60; x < 150; x++)
				if (crack.residualMap()(y, x) >= 0.f)
				{
					sum += crack.residualMap()(y, x);
					level += after.eg_mat(y, x);
					n++;
				}
		check(n == 70 * 90 && sum < 0.05 * level, "a stretched field without a crack leaves nothing over", sum / level);
	}

	{ //7
		std::vector<POI2D> queue;
		for (int i = 0; i < 6; i++)
		{
			POI2D poi(2 + 3 * i, 1 + 2 * i);
			for (int k = 0; k < 12; k++) poi.deformation.p[k] = 1.f + i + 0.01f * k;
			poi.result.zncc = 0.5f + 0.05f * i;
			poi.strain.exx = 20.f + i;
			poi.strain.eyy = 30.f + i;
			poi.strain.exy = 40.f + i;
			queue.push_back(poi);
		}
		const std::string path = "/tmp/oc_single_steps_map.csv";
		IO2D io;
		io.setPath(path);
		io.setDelimiter(",");
		io.setWidth(20);
		io.setHeight(14);
		struct Wanted { OutputVariable what; const char* name; float (*of)(const POI2D&); };
		const Wanted all[] = {
			{ u, "u", [](const POI2D& p) { return p.deformation.u; } }, { v, "v", [](const POI2D& p) { return p.deformation.v; } },
			{ u_x, "du/dx", [](const POI2D& p) { return p.deformation.ux; } }, { u_y, "du/dy", [](const POI2D& p) { return p.deformation.uy; } },
			{ v_x, "dv/dx", [](const POI2D& p) { return p.deformation.vx; } }, { v_y, "dv/dy", [](const POI2D& p) { return p.deformation.vy; } },
			{ e_xx, "exx", [](const POI2D& p) { return p.strain.exx; } }, { e_yy, "eyy", [](const POI2D& p) { return p.strain.eyy; } },
			{ e_xy, "exy", [](const POI2D& p) { return p.strain.exy; } }, { zncc, "zncc", [](const POI2D& p) { return p.result.zncc; } },
		};
		for (const Wanted& w : all)
		{
			std::remove(path.c_str());
			io.saveMap2D(queue, w.what);
			std::ifstream file(path);
			std::vector<std::vector<float>> rows;
			std::string line, cell;
			while (std::getline(file, line))
			{
				rows.emplace_back();
				std::stringstream cells(line);
				while (std::getline(cells, cell, ',')) if (!cell.empty()) rows.back().push_back(std::stof(cell));
			}
			bool right = rows.size() == 14;
			for (const POI2D& poi : queue)
				right = right && rows[(int)poi.y].size() == 20 && std::fabs(rows[(int)poi.y][(int)poi.x] - w.of(poi)) < 1e-3f;
			check(right, std::string("the map of ") + w.name + " holds it at every point");
		}
		std::remove(path.c_str());
	}

	printf("%d failures\n", failures);
	return failures == 0 ? 0 : 1;
}
