/*
 Local build-verification test for what a review of the file, feature and volume code
 found (2026-12-24). Each case failed, or crashed, on the engine before it. Give a case's
 number to run it alone.

  1. FFTCC2D/3D were right only with the same subset radius along every axis.
  2. FFTCC3D had no check that its subsets lie in the volume.
  3. ICGN3D1 was wrong by the fraction at a point between voxels.
  4. Points were refused where a volume holds -1, the mark for "off the image" then.
  5. The speckle quality maps were sums in float: far from the first corner they were
     noise, and sums of squares below zero. Along every edge of the picture the mean
     gradient counted the outermost pixels in its sum and not in its number.
  6. FeatureAffine2D/3D solved from features all in a line (in 3D, a plane), and from
     pairs that have nothing to do with each other.
  7. CrackResidual2D reported cracks where nothing had been measured.
  8. SIFT3D crashed on volumes of common sizes and on empty ones, and returned no match
     at all when every feature had one.
  9. The last frame of a 16-bit .cine was its second row over and over; a file cut short
     read as whole, and one stored first row first came out upside down.
 10. A volume file cut short read as zeros, and one that is not there crashed.
 11. In a table, a blank field moved the rest of its row one place, a Windows line end
     threw, and a computer set to a decimal comma read 12.5 as 12.
 12. A point outside a map was written into another place in it.
 13. Gradient2D4 went on using the last image's gradient; PhaseCorrelation2D was fully
     confident about two blank images; a small volume crashed.

 The last three were right already, and nothing tested them; changing the code
 showed it. 14: the six strains of a volume. 15: how near its sides a
 subset may come.
 16: a stereo point with one poor match.
 Case 15 does not notice ICGN3D1's own check of a far side being dropped: the spline
 refuses the same points, only later.
*/

#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <locale>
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

	bool refuses(const std::function<void()>& call)
	{
		try { call(); }
		catch (const std::string&) { return true; }
		return false;
	}

	struct Blob { float x, y, z, s; };

	std::vector<Blob> blobs(int count, float w, float h, float d, unsigned seed, float smallest = 1.3f)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<float> u(0.f, 1.f);
		std::vector<Blob> all;
		for (int i = 0; i < count; i++)
		{
			const float x = u(rng) * w, y = u(rng) * h, z = u(rng) * d;
			all.push_back({ x, y, z, smallest + u(rng) });
		}
		return all;
	}

	Image2D picture(int w, int h, const std::vector<Blob>& all, float dx, float dy)
	{
		Image2D image(w, h);
		image.eg_mat.setZero();
		for (const Blob& b : all)
			for (int y = std::max(0, (int)(b.y + dy) - 9); y < std::min(h, (int)(b.y + dy) + 10); y++)
				for (int x = std::max(0, (int)(b.x + dx) - 9); x < std::min(w, (int)(b.x + dx) + 10); x++)
					image.eg_mat(y, x) += 90.f * std::exp(-((x - b.x - dx) * (x - b.x - dx) + (y - b.y - dy) * (y - b.y - dy)) / (2 * b.s * b.s));
		return image;
	}

	Image3D volume(int w, int h, int d, const std::vector<Blob>& all, float dx, float dy, float dz, float base = 0.f)
	{
		Image3D image(w, h, d);
		for (int z = 0; z < d; z++)
			for (int y = 0; y < h; y++)
				for (int x = 0; x < w; x++) image.vol_mat[z][y][x] = base;
		for (const Blob& b : all)
		{
			const float cx = b.x + dx, cy = b.y + dy, cz = b.z + dz;
			const int r = (int)(4 * b.s) + 1;
			for (int z = std::max(0, (int)cz - r); z < std::min(d, (int)cz + r + 1); z++)
				for (int y = std::max(0, (int)cy - r); y < std::min(h, (int)cy + r + 1); y++)
					for (int x = std::max(0, (int)cx - r); x < std::min(w, (int)cx + r + 1); x++)
						image.vol_mat[z][y][x] += 90.f * std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz)) / (2 * b.s * b.s));
		}
		return image;
	}

	std::string bytesOf(const std::string& path)
	{
		std::ifstream in(path, std::ios::binary);
		return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
	}

	void write(const std::string& path, const std::string& bytes)
	{
		std::ofstream(path, std::ios::binary) << bytes;
	}

	struct Comma : std::numpunct<char>
	{
		char do_decimal_point() const override { return ','; }
	};

	void fftRadii()
	{
		const std::vector<Blob> dots = blobs(5000, 300, 200, 1, 3, 0.6f);
		Image2D ref = picture(300, 200, dots, 0, 0), tar = picture(300, 200, dots, 3, -2);
		for (const auto& r : { std::make_pair(20, 12), std::make_pair(12, 20) })
		{
			FFTCC2D fft(r.first, r.second, 2);
			fft.setImages(ref, tar);
			std::vector<POI2D> q;
			for (int y = 40; y < 160; y += 15)
				for (int x = 40; x < 260; x += 15) q.push_back(POI2D(x, y));
			fft.compute(q);
			int right = 0;
			for (const POI2D& p : q) right += p.deformation.u == 3.f && p.deformation.v == -2.f;
			check(right > (int)q.size() * 0.95, "1. FFTCC2D, radii " + std::to_string(r.first) + " and " + std::to_string(r.second) + ": "
				+ std::to_string(right) + " of " + std::to_string(q.size()));
		}
		const std::vector<Blob> specks = blobs(6000, 80, 70, 60, 4, 0.6f);
		Image3D ref3 = volume(80, 70, 60, specks, 0, 0, 0), tar3 = volume(80, 70, 60, specks, 3, -2, 1);
		FFTCC3D fft3(16, 12, 9, 2);
		fft3.setImages(ref3, tar3);
		POI3D p(40, 35, 30);
		fft3.compute(&p);
		check(p.deformation.u == 3.f && p.deformation.v == -2.f && p.deformation.w == 1.f, "1. FFTCC3D, radii 16, 12 and 9: " + std::to_string(p.deformation.u) + ", "
			+ std::to_string(p.deformation.v) + ", " + std::to_string(p.deformation.w));
		ref3.release();
		tar3.release();
	}

	void fftBounds()
	{
		Image3D ref = volume(60, 60, 60, blobs(800, 60, 60, 60, 4), 0, 0, 0);
		FFTCC3D fft(12, 12, 12, 2);
		fft.setImages(ref, ref);
		POI3D inside(30, 30, 30), side(5, 30, 30), low(30, 30, 2), guessed(30, 30, 30);
		guessed.deformation.u = 25.f;
		for (POI3D* p : { &inside, &side, &low, &guessed }) fft.compute(p);
		check(inside.result.zncc > 0.99f && side.result.zncc == (float)STATUS_INVALID_SUBSET_OR_GUESS
			&& low.result.zncc == (float)STATUS_INVALID_SUBSET_OR_GUESS && guessed.result.zncc == (float)STATUS_INVALID_SUBSET_OR_GUESS,
			"2. a subset that leaves its volume is refused");
		ref.release();
	}

	void betweenVoxels()
	{
		//stretched, so that the gradient that carries the answer matters
		const std::vector<Blob> specks = blobs(1100, 60, 60, 60, 6, 1.6f);
		std::vector<Blob> moved = specks;
		for (Blob& b : moved) b.x += 0.4f + 0.02f * (b.x - 30);
		Image3D ref = volume(60, 60, 60, specks, 0, 0, 0), tar = volume(60, 60, 60, moved, 0, 0, 0);
		ICGN3D1 icgn(10, 10, 10, 0.001f, 20, 2);
		icgn.setImages(ref, tar);
		icgn.prepare();
		float worst = 0.f;
		for (float x : { 25.f, 25.6f, 34.6f })
		{
			POI3D p(x, 30.3f, 29.7f);
			p.deformation.u = 0.3f;
			icgn.compute(&p);
			worst = std::max(worst, p.result.zncc < 0.9f ? 9.f : std::fabs(p.deformation.u - 0.4f - 0.02f * (x - 30)));
			worst = std::max(worst, std::max(std::fabs(p.deformation.v), std::fabs(p.deformation.w)));
		}
		check(worst < 0.02f, "3. ICGN3D1 between voxels: worst " + std::to_string(worst));
		ref.release();
		tar.release();
	}

	void minusOne()
	{
		//one with an empty half that holds -1 exactly
		Image3D ref = volume(60, 60, 60, blobs(500, 60, 60, 24, 6), 0, 0, 0, -1.f);
		ICGN3D1 icgn(10, 10, 10, 0.001f, 20, 2);
		icgn.setImages(ref, ref);
		icgn.prepare();
		POI3D p(30, 30, 26);
		icgn.compute(&p);
		check(p.result.zncc > 0.99f, "4. a point beside voxels that hold -1: " + std::to_string(p.result.zncc));
		ref.release();
	}

	void speckleSums()
	{
		//strong pattern, and a faint patch in the last corner
		Image2D image(1600, 1000);
		std::mt19937 rng(2);
		for (int y = 0; y < 1000; y++)
			for (int x = 0; x < 1600; x++)
				image.cv_mat.at<uchar>(y, x) = x > 1500 && y > 900 ? uchar(100 + (rng() % 40 == 0)) : uchar(rng() % 256);
		cv::cv2eigen(image.cv_mat, image.eg_mat);
		SpeckleQualityMap quality(10);
		quality.computeGradientMaps(image);
		Gradient2D4 gradient(image);
		gradient.getGradientX();
		gradient.getGradientY();
		double worst = 0.0;
		for (int y = 920; y < 985; y += 7)
			for (int x = 1520; x < 1585; x += 7)
			{
				double sum = 0.0;
				for (int r = y - 10; r <= y + 10; r++)
					for (int c = x - 10; c <= x + 10; c++)
						sum += std::pow((double)gradient.gradient_x(r, c), 2) + std::pow((double)gradient.gradient_y(r, c), 2);
				worst = std::max(worst, std::fabs(quality.sssigMap()(y, x) - sum) / sum);
			}
		check(worst < 1e-3, "5. a faint patch far from the first corner: worst " + std::to_string(worst) + " of its own value");

		//an even slope has one mean gradient, in the corners as in the middle
		Image2D slope(60, 50);
		for (int y = 0; y < 50; y++)
			for (int x = 0; x < 60; x++) slope.cv_mat.at<uchar>(y, x) = uchar(x + 2 * y);
		cv::cv2eigen(slope.cv_mat, slope.eg_mat);
		quality.computeGradientMaps(slope);
		const float least = quality.migMap().minCoeff(), most = quality.migMap().maxCoeff();
		check(std::fabs(least - std::sqrt(5.f)) < 1e-3f && std::fabs(most - std::sqrt(5.f)) < 1e-3f,
			"5. the mean gradient of an even slope is the same everywhere: " + std::to_string(least) + " to " + std::to_string(most));
	}

	void features()
	{
		auto affine = [](const std::vector<Point2D>& ref, const std::vector<Point2D>& tar, Point2D at) {
			FeatureAffine2D fit(16, 16, 1);
			fit.setRandomSeed(5);
			Image2D blank(200, 200);
			fit.setImages(blank, blank);
			std::vector<Point2D> r = ref, t = tar;
			fit.setKeypointPair(r, t);
			fit.prepare();
			POI2D p(at.x, at.y);
			fit.compute(&p);
			return p;
		};
		std::mt19937 rng(3);
		std::uniform_real_distribution<float> u(0.f, 1.f);
		std::normal_distribution<float> noise(0.f, 0.05f);
		std::vector<Point2D> spread, spread_moved, line, line_moved, any, other;
		for (int i = 0; i < 24; i++)
		{
			const Point2D s(35 + 30 * u(rng), 35 + 30 * u(rng)), l(50.f + noise(rng), 38.f + i);
			spread.push_back(s);
			spread_moved.push_back(Point2D(s.x + 2.f + noise(rng), s.y - 1.f + noise(rng)));
			line.push_back(l);
			line_moved.push_back(Point2D(l.x + 2.f + noise(rng), l.y - 1.f + noise(rng)));
		}
		const POI2D good = affine(spread, spread_moved, Point2D(50, 50));
		check(good.result.zncc == 0.f && std::fabs(good.deformation.u - 2.f) < 0.1f && std::fabs(good.deformation.v + 1.f) < 0.1f,
			"6. features all round a point give it a start");
		check(affine(line, line_moved, Point2D(61, 50)).result.zncc < 0.f, "6. features along a line beside it do not");
		int accepted = 0;
		for (int trial = 0; trial < 50; trial++)
		{
			any.clear();
			other.clear();
			for (int i = 0; i < 10; i++)
			{
				any.push_back(Point2D(40 + 20 * u(rng), 40 + 20 * u(rng)));
				other.push_back(Point2D(200 * u(rng), 200 * u(rng)));
			}
			accepted += affine(any, other, Point2D(50, 50)).result.zncc >= 0.f;
		}
		check(accepted <= 2, "6. nor do pairs picked at random: " + std::to_string(accepted) + " of 50");

		//Away from the origin, every term its own, and a fifth of the pairs wrong. A run over
		//a queue, which is how they are used.
		std::vector<Point3D> from, to;
		for (int i = 0; i < 300; i++)
		{
			const Point3D p(40 + 20 * u(rng), 60 + 20 * u(rng), 80 + 20 * u(rng));
			const float x = p.x - 50, y = p.y - 70, z = p.z - 90;
			from.push_back(p);
			to.push_back(Point3D(p.x + 1.5f + 0.01f * x + 0.02f * y - 0.03f * z, p.y - 2.5f + 0.04f * x - 0.05f * y + 0.06f * z,
				p.z + 3.5f - 0.07f * x + 0.08f * y + 0.09f * z));
			if (i % 5 == 0) to.back() = Point3D(100 * u(rng), 100 * u(rng), 100 * u(rng));
		}
		FeatureAffine3D fit3(8, 8, 8, 2);
		fit3.setRandomSeed(5);
		fit3.setKeypointPair(from, to);
		fit3.prepare();
		std::vector<POI3D> q3 = { POI3D(50, 70, 90), POI3D(52, 70, 90), POI3D(150, 170, 190) };
		fit3.compute(q3);
		const DeformationVector3D& d = q3[0].deformation;
		const float expected[12] = { 1.5f, 0.01f, 0.02f, -0.03f, -2.5f, 0.04f, -0.05f, 0.06f, 3.5f, -0.07f, 0.08f, 0.09f };
		const float found[12] = { d.u, d.ux, d.uy, d.uz, d.v, d.vx, d.vy, d.vz, d.w, d.wx, d.wy, d.wz };
		float worst = std::max(std::fabs(q3[1].deformation.u - 1.52f), std::fabs(q3[1].deformation.w - 3.36f));
		for (int i = 0; i < 12; i++) worst = std::max(worst, std::fabs(found[i] - expected[i]));
		check(worst < 1e-2f && q3[0].result.zncc == 0.f, "6. all twelve terms in 3D: worst " + std::to_string(worst));

		//a subset that takes its size from the features: they reach 9 left, 14 right, 6 up
		//and 11 down
		std::vector<Point2D> r, t;
		for (const Point2D& o : { Point2D(-9, 2), Point2D(14, -3), Point2D(4, -6), Point2D(-2, 11), Point2D(5, 5), Point2D(-5, -4), Point2D(8, 3), Point2D(-3, 1) })
		{
			r.push_back(Point2D(100 + o.x, 80 + o.y));
			t.push_back(Point2D(102 + o.x, 79 + o.y));
		}
		Image2D blank(200, 160);
		FeatureAffine2D own(16, 16, 2);
		own.setRandomSeed(5);
		own.setImages(blank, blank);
		own.setSelfAdaptive(true);
		own.setSubsetAdjustment(8, 5);
		own.setKeypointPair(r, t);
		own.prepare();
		std::vector<POI2D> q2 = { POI2D(100, 80), POI2D(120, 80) };
		own.compute(q2);
		check(q2[0].subset_radius.x == 14 && q2[0].subset_radius.y == 11 && std::fabs(q2[0].deformation.u - 2.f) < 1e-3f,
			"6. a subset that takes its size from its features");
		check(q2[1].x == 102 && q2[1].y == 82 && q2[1].subset_radius.x == 11 && q2[1].subset_radius.y == 8,
			"6. and is moved onto them where they lie to one side");
	}

	void cracks()
	{
		Image2D ref(200, 160), tar(200, 160);
		for (int y = 0; y < 160; y++)
			for (int x = 0; x < 200; x++)
			{
				ref.eg_mat(y, x) = 120 + 60 * std::sin(x * 0.4f) * std::cos(y * 0.3f);
				const float sx = x - 0.0006f * (x - 60) * (x - 60);
				tar.eg_mat(y, x) = 120 + 60 * std::sin(sx * 0.4f) * std::cos(y * 0.3f);
			}
		std::vector<POI2D> q;
		for (int y = 10; y < 150; y += 5)
			for (int x = 10; x <= 100; x += 5)
			{
				q.push_back(POI2D(x, y));
				q.back().deformation.u = 0.0006f * (x - 60) * (x - 60);
				q.back().result.zncc = 1.f;
			}
		CrackResidual2D crack(12.f, 6, 2);
		crack.prepare(q);
		crack.compute(ref, tar, q);
		int beyond = 0, inside = 0;
		for (int y = 20; y < 140; y++)
		{
			for (int x = 125; x < 190; x++) beyond += crack.residualMap()(y, x) >= 0.f;
			for (int x = 20; x < 90; x++) inside += crack.residualMap()(y, x) >= 0.f;
		}
		check(beyond == 0 && inside == 120 * 70, "7. a residual only where points are near: " + std::to_string(beyond) + " pixels beyond them");
	}

	void features3D()
	{
		auto matches = [](int w, int h, int d, int count) {
			const std::vector<Blob> specks = blobs(count, (float)w, (float)h, (float)d, 7, 1.5f);
			Image3D a = volume(w, h, d, specks, 0, 0, 0), b = volume(w, h, d, specks, 0, 0, 0);
			SIFT3D sift;
			sift.setImages(a, b);
			sift.prepare();
			sift.compute();
			a.release();
			b.release();
			return (int)sift.ref_matched_kp.size();
		};
		check(matches(64, 64, 64, 60) > 5, "8. SIFT3D on 64 x 64 x 64, every feature matched to itself");
		check(matches(80, 72, 64, 60) > 5, "8. and on 80 x 72 x 64");
		check(matches(48, 48, 48, 0) == 0, "8. and none in an empty volume");
	}

	void cines()
	{
		const std::string deep = "examples/cine/phantom_v7_raw_16bpp.cine", flat = "examples/cine/example_8bpp.cine", copy = "oc_test.cine";
		{
			Cine2D cine(deep);
			Image2D last = cine.getFrame(cine.firstFrameId() + cine.frameCount() - 1);
			int same = 0;
			for (int y = 1; y < last.height; y++) same += last.eg_mat.row(y) == last.eg_mat.row(y - 1);
			check(same == 0, "9. the last frame of a 16-bit file: " + std::to_string(same) + " rows are the row above");
		}
		const std::string whole = bytesOf(flat);
		Cine2D cine(flat);
		const int last = cine.firstFrameId() + cine.frameCount() - 1;
		const Image2D frame = cine.getFrame(last);
		{
			write(copy, whole.substr(0, whole.size() - frame.width * frame.height / 2));
			check(refuses([&] { Cine2D(copy).getFrame(last); }), "9. a file that ends in the middle of a frame is refused");
		}
		{
			//the offset of the bitmap header is at byte 24, its height 8 bytes in
			std::string turned = whole;
			uint32_t at = 0;
			std::memcpy(&at, &turned[24], 4);
			const int32_t height = -frame.height;
			std::memcpy(&turned[at + 8], &height, 4);
			write(copy, turned);
			const Image2D top_down = Cine2D(copy).getFrame(last);
			check(top_down.eg_mat == frame.eg_mat.colwise().reverse(), "9. a negative height: the first row stored is the first shown");
		}
		std::remove(copy.c_str());
	}

	void volumes()
	{
		const std::string path = "oc_test.bin";
		const int32_t dims[3] = { 6, 5, 4 };
		std::string bytes((const char*)dims, sizeof dims);
		for (int i = 0; i < 120; i++)
		{
			const float v = (float)i;
			bytes.append((const char*)&v, 4);
		}
		write(path, bytes);
		Image3D good(path);
		check(good.dim_x == 6 && good.dim_z == 4 && good.vol_mat[3][4][5] == 119.f, "10. a volume file is read");
		good.release();
		write(path, bytes.substr(0, bytes.size() / 2));
		check(refuses([&] { Image3D half(path); }), "10. half of one is refused");
		std::remove(path.c_str());
		check(refuses([&] { Image3D none(path); }), "10. and so is one that is not there");
	}

	void tables()
	{
		const std::string path = "oc_test.csv";
		IO2D io;
		io.setPath(path);
		std::vector<POI2D> saved;
		for (int i = 0; i < 3; i++)
		{
			POI2D p(12.5f + i, 40.25f);
			p.deformation.u = 1.75f;
			p.result.zncc = 0.98f;
			p.strain.exx = 0.0025f;
			p.strain.eyy = i == 1 ? std::numeric_limits<float>::quiet_NaN() : 0.5f;
			saved.push_back(p);
		}
		auto right = [&](const std::vector<POI2D>& q) {
			return q.size() == 3 && q[0].x == 12.5f && q[2].y == 40.25f && q[2].deformation.u == 1.75f && q[0].result.zncc == 0.98f
				&& q[0].strain.exx == 0.0025f && std::isnan(q[1].strain.eyy) && q[2].strain.eyy == 0.5f;
		};
		io.saveTable2D(saved);
		check(right(io.loadTable2D()), "11. a table read back");

		std::string text = bytesOf(path);
		std::string windows;
		for (char c : text) windows += c == '\n' ? std::string("\r\n") : std::string(1, c);
		write(path, windows);
		check(right(io.loadTable2D()), "11. with Windows line ends");

		//blank the u of the second row
		size_t row = text.find('\n', text.find('\n') + 1) + 1, field = text.find(',', text.find(',', row) + 1) + 1;
		text.erase(field, text.find(',', field) - field);
		write(path, text);
		check(io.loadTable2D().size() == 2, "11. a row with a blank field is left out, not moved along");

		const std::locale before = std::locale::global(std::locale(std::locale::classic(), new Comma));
		io.saveTable2D(saved);
		check(right(io.loadTable2D()), "11. in a program that writes a decimal comma");
		std::locale::global(before);
		bool set = false;
		for (const char* name : { "de_DE.UTF-8", "sv_SE.UTF-8", "en_DK.UTF-8", "fr_FR.UTF-8" }) set = set || std::setlocale(LC_NUMERIC, name) != nullptr;
		if (set)
		{
			check(right(io.loadTable2D()), "11. on a computer set to one");
			std::setlocale(LC_NUMERIC, "C");
		}
		std::remove(path.c_str());
	}

	void maps()
	{
		const std::string path = "oc_test_map.csv";
		IO3D io;
		io.setPath(path);
		io.setDimX(20);
		io.setDimY(6);
		io.setDimZ(2);
		std::vector<POI3D> q = { POI3D(3, 2, 1), POI3D(25, 3, 0) };
		q[0].deformation.u = 7.f;
		q[1].deformation.u = 9.f;
		io.saveMap3D(q, OutputVariable::u);
		const std::string text = bytesOf(path);
		check(text.find("7.0") != std::string::npos && text.find("9.0") == std::string::npos, "12. a point outside a map is not in it");
		check(text.find(',') != std::string::npos, "12. and its columns are apart without being asked");
		std::remove(path.c_str());
	}

	void strains3D()
	{
		//every gradient its own, so that no two terms can stand in for each other
		const float g[3][3] = { { 0.011f, 0.002f, -0.003f }, { 0.005f, -0.013f, 0.007f }, { -0.017f, 0.019f, 0.023f } };
		std::vector<POI3D> q;
		for (int z = 0; z < 5; z++)
			for (int y = 0; y < 5; y++)
				for (int x = 0; x < 5; x++)
				{
					POI3D p(10 * x, 10 * y, 10 * z);
					p.deformation.u = g[0][0] * p.x + g[0][1] * p.y + g[0][2] * p.z;
					p.deformation.v = g[1][0] * p.x + g[1][1] * p.y + g[1][2] * p.z;
					p.deformation.w = g[2][0] * p.x + g[2][1] * p.y + g[2][2] * p.z;
					p.result.zncc = 1.f;
					q.push_back(p);
				}
		for (int form : { 1, 2 })
		{
			Strain strain(25.f, 10, 2);
			strain.setApproximation(form);
			strain.prepare(q);
			strain.compute(q);
			const StrainVector3D& e = q[62].strain;
			const float found[6] = { e.exx, e.eyy, e.ezz, e.exy, e.eyz, e.ezx };
			const int of[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 1, 2 }, { 2, 0 } };
			float worst = 0.f;
			for (int k = 0; k < 6; k++)
			{
				const int i = of[k][0], j = of[k][1];
				float expected = 0.5f * (g[i][j] + g[j][i]);
				if (form == 2)
					for (int m = 0; m < 3; m++) expected += 0.5f * g[m][i] * g[m][j];
				worst = std::max(worst, std::fabs(found[k] - expected));
			}
			check(worst < 2e-6f, "14. all six strains of a volume, " + std::string(form == 1 ? "linear" : "Green-Lagrange") + ": worst " + std::to_string(worst));
		}
	}

	void volumeSides()
	{
		//Sides and radii all different. The spline needs a voxel beyond the subset at the
		//near sides and two at the far ones; from there on, out past the volume itself,
		//every place is refused.
		Image3D ref = volume(50, 46, 42, blobs(900, 50, 46, 42, 8), 0, 0, 0);
		ICGN3D1 icgn(8, 7, 6, 0.001f, 20, 2);
		icgn.setImages(ref, ref);
		icgn.prepare();
		const float low[3] = { 9, 8, 7 }, high[3] = { 39, 36, 33 };
		bool fits = true, refused = true;
		for (int axis = 0; axis < 3; axis++)
			for (int end = 0; end < 2; end++)
				for (int beyond = 0; beyond < 14; beyond++)
				{
					float at[3] = { 25, 23, 21 };
					at[axis] = end ? high[axis] + beyond : low[axis] - beyond;
					POI3D p(at[0], at[1], at[2]);
					icgn.compute(&p);
					const bool out = p.result.zncc == (float)STATUS_INVALID_SUBSET_OR_GUESS;
					if (beyond) refused = refused && out;
					else fits = fits && !out;
				}
		check(fits && refused, "15. a subset fits up to the last voxels the spline can use, and nowhere beyond, on all six sides");
		ref.release();
	}

	void stereoMatches()
	{
		std::vector<POI2DS> q;
		for (int i = 0; i < 25; i++)
		{
			POI2DS p(10 * (i % 5), 10 * (i / 5));
			p.ref_coor = Point3D(p.x, p.y, 0.f);
			p.deformation.u = 0.01f * p.x;
			p.result.r1r2_zncc = p.result.r1t1_zncc = p.result.r1t2_zncc = 1.f;
			p.strain.exx = 77.f;
			q.push_back(p);
		}
		q[11].result.r1r2_zncc = 0.5f;
		q[12].result.r1t1_zncc = 0.5f;
		q[13].result.r1t2_zncc = 0.5f;
		Strain strain(25.f, 5, 2);
		strain.prepare(q);
		strain.compute(q);
		check(std::fabs(q[7].strain.exx - 0.01f) < 1e-5f && q[11].strain.exx == 77.f && q[12].strain.exx == 77.f && q[13].strain.exx == 77.f,
			"16. no strain where any one of a stereo point's three matches is poor");
	}

	void rest()
	{
		Image2D a(40, 40), b(40, 40);
		for (int y = 0; y < 40; y++)
			for (int x = 0; x < 40; x++)
			{
				a.eg_mat(y, x) = (float)(x * y);
				b.eg_mat(y, x) = -3.f * x * y;
			}
		Gradient2D4 gradient(a);
		gradient.getGradientXY();
		gradient.setImage(b);
		gradient.getGradientXY();
		check(std::fabs(gradient.gradient_xy(20, 20) + 3.f) < 1e-2f, "13. a second image's own gradient: " + std::to_string(gradient.gradient_xy(20, 20)));

		a.eg_mat.setConstant(128.f);
		b.eg_mat.setConstant(131.f);
		PhaseCorrelation2D phase(40, 40);
		float u = 0.f, v = 0.f;
		const float confidence = phase.compute(a, b, u, v);
		check(confidence < 0.1f, "13. two blank images: confidence " + std::to_string(confidence));

		Image3D small(12, 40, 40);
		check(refuses([&] { TricubicBspline spline(small); spline.prepare(); }), "13. a volume too small to interpolate is refused");
		small.release();
	}
}

int main(int argc, char** argv)
{
	const std::vector<std::function<void()>> cases = { fftRadii, fftBounds, betweenVoxels, minusOne, speckleSums, features, cracks,
		features3D, cines, volumes, tables, maps, rest, strains3D, volumeSides, stereoMatches };
	const int only = argc > 1 ? std::atoi(argv[1]) : 0;
	for (int i = 0; i < (int)cases.size(); i++)
	{
		if (only == 0 || only == i + 1) cases[i]();
	}
	printf("%d failure(s)\n", failures);
	return failures == 0 ? 0 : 1;
}
