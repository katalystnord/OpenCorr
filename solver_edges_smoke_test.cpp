/*
 Local build-verification test for what the 2D solvers do where an image, a
 mask or a guess ends: the cases found by the review of 2026-12-24. Each was
 seen to fail on the engine as it was.

 1. SimplexMatch2D on dots over black. A bicubic B-spline undershoots below zero
    beside a bright dot, and "is it negative" read that as off the image: 121 of
    121 points up to 0.56 px wrong, none flagged. ICGN had lost the same test.
 2. A subset partly off the target is refused by every solver. IC-LM and NR
    blended the sentinel in as intensity: 18 of 24 points wrong and unflagged.
 3. FFTCC2D on a target smaller than the reference read outside the target.
 4. A displacement larger than the reference is no fault: the two images need
    not be the same size, nor the camera in the same place. Every solver, and
    SessionAlignment2D, which lost all 361 of its subsets at a shift of 420 px.
 5. EpipolarSearch on more ambient threads than it was made for ended the
    process, and it took a mask and ignored it.
 6. SequenceTracker2D does not re-anchor under a mask: the mask describes the
    first reference, and on the next was up to 0.71 px wrong round a hole.
 7. Strain and RegionFit2D settings changed after prepare() are the ones used.
 8. A refused SessionAlignment2D hands back no camera move.

 And, added the same day:

 9. SessionAlignment2D from points it is given: ground with no speckle, only four
    square marks at the corners of the picture. SIFT cannot align it. Given the
    corners of the marks, read 0.6 px wrong, the camera move is right to 0.05 px
    all over the picture, tilt included.

 And on 2026-12-26:

10. A center between pixels. The cleanup of 2026-12-24 left the offset out of where
    the target is sampled, and every answer was wrong by the offset itself; the
    tests of that path all had an offset of zero.
11. A solver switched back from a subset for each point to one for all went on in
    buffers of the last point's size, and crashed.
12. Cubes that touch the faces of their volume. The volume solver works out the
    slopes of each cube itself, and a slope needs two voxels on either side.

 And on 2026-12-28:

13. How sharp a match is (beta), after a second-order solve. The curvature was dropped
    where it was probed, so it was asked beside the answer: ten times too large for a
    bend of 0.0012 a pixel.
14. A solver given another subset radius after it was made. The buffers kept their first
    size and were written past, or the transform kept its first shape.
15. The simplex search from a guess off the picture. It answered with a correlation of
    minus five billion, which no reason belongs to.
16. An error that repeats with every pixel of movement. The solvers read photographs
    with four samples along each direction, and were off by up to 0.014 px, all the same way, without any noise.
    On a pattern of its own: the dots above have edges a quarter of a pixel wide, finer
    than pixels can hold, and no way of reading them is right.
17. EpipolarSearch with one camera above the other. The epipolar line stands upright, and
    its slope against x was divided by zero: no point was found.
*/

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <vector>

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

	struct Dot { double x, y, r; };

	std::vector<Dot> dots(int w, int h, double density, int seed = 7)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<double> u(0, 1);
		std::vector<Dot> d;
		for (int i = 0; i < w * h * density; i++) d.push_back({ u(rng) * w, u(rng) * h, 1.6 + 1.2 * u(rng) });
		return d;
	}

	//where(x, y) says which place of the scene the pixel sees; outside w x h it is bare
	typedef std::function<Point2D(double, double)> Where;

	Image2D render(int width, int height, const std::vector<Dot>& scene, int w, int h, const Where& where, float ground = 10.f)
	{
		const int cell = 8, nx = w / cell + 1, ny = h / cell + 1;
		std::vector<std::vector<int>> grid(nx * ny);
		for (size_t i = 0; i < scene.size(); i++)
			grid[(int)(scene[i].y / cell) * nx + (int)(scene[i].x / cell)].push_back((int)i);
		Image2D img(width, height);
		for (int y = 0; y < height; y++)
			for (int x = 0; x < width; x++)
			{
				const Point2D p = where(x, y);
				double v = 0;
				const int cx = (int)std::floor(p.x / cell), cy = (int)std::floor(p.y / cell);
				for (int j = std::max(0, cy - 1); j <= std::min(ny - 1, cy + 1); j++)
					for (int i = std::max(0, cx - 1); i <= std::min(nx - 1, cx + 1); i++)
						for (int k : grid[j * nx + i])
						{
							const double d = std::hypot(p.x - scene[k].x, p.y - scene[k].y);
							v = std::max(v, 1.0 / (1.0 + std::exp((d - scene[k].r) * 4)));
						}
				img.eg_mat(y, x) = (float)(ground + (230 - ground) * v);
				img.cv_mat.at<uchar>(y, x) = (uchar)std::lround(img.eg_mat(y, x)); //what SIFT reads
			}
		return img;
	}

	Where shifted(double u, double v)
	{
		return [=](double x, double y) { return Point2D(float(x - u), float(y - v)); };
	}

	struct Tally { int right = 0, wrong = 0, flagged = 0; };

	Tally tally(const std::vector<POI2D>& queue, double u, double v)
	{
		Tally t;
		for (const POI2D& p : queue)
		{
			if (p.result.zncc < 0) t.flagged++;
			else if (std::hypot(p.deformation.u - u, p.deformation.v - v) < 0.1) t.right++;
			else t.wrong++;
		}
		return t;
	}

	std::string text(const char* name, const Tally& t)
	{
		return std::string(name) + ": " + std::to_string(t.right) + " right, " + std::to_string(t.wrong)
			+ " wrong and unflagged, " + std::to_string(t.flagged) + " flagged";
	}

	//every solver on the same points
	std::vector<std::pair<const char*, Tally>> solveAll(Image2D& ref, Image2D& tar, const std::vector<POI2D>& queue, double u, double v)
	{
		std::vector<std::pair<const char*, Tally>> out;
		auto run = [&](const char* name, DIC& solver) {
			std::vector<POI2D> q = queue;
			solver.setImages(ref, tar);
			solver.prepare();
			solver.compute(q);
			out.push_back({ name, tally(q, u, v) });
		};
		ICGN2D1 a(12, 12, 0.001f, 30, 4);
		ICGN2D2 b(12, 12, 0.001f, 30, 4);
		ICLM2D1 c(12, 12, 0.001f, 30, 4);
		ICLM2D2 d(12, 12, 0.001f, 30, 4);
		NR2D1 e(12, 12, 0.001f, 30, 4);
		SimplexMatch2D f(12, 12, 4);
		f.setIteration(300, 0.00001f);
		run("ICGN2D1", a);
		run("ICGN2D2", b);
		run("ICLM2D1", c);
		run("ICLM2D2", d);
		run("NR2D1", e);
		run("Simplex", f);
		return out;
	}
}

int main()
{
	setvbuf(stdout, nullptr, _IONBF, 0); //what passed before a crash is still said
	omp_set_num_threads(4);
	const int W = 300, H = 300;
	const std::vector<Dot> scene = dots(W, H, 0.02);

	{ //1
		Image2D ref = render(W, H, scene, W, H, shifted(0, 0), 0.f), tar = render(W, H, scene, W, H, shifted(2.37, -1.42), 0.f);
		std::vector<POI2D> q;
		for (int y = 40; y < 260; y += 20)
			for (int x = 40; x < 260; x += 20)
			{
				POI2D p(x, y);
				p.deformation.u = 2;
				p.deformation.v = -1;
				q.push_back(p);
			}
		SimplexMatch2D simplex(16, 16, 4);
		simplex.setIteration(300, 0.00001f);
		simplex.setImages(ref, tar);
		simplex.prepare();
		simplex.compute(q);
		const Tally t = tally(q, 2.37, -1.42);
		check(t.wrong == 0 && t.right > 110, "1. dots over black, " + text("Simplex", t));
	}

	Image2D ref = render(W, H, scene, W, H, shifted(0, 0));

	{ //2: the target shows the same movement, and the subset hangs 3 to 6 px over its edge
		Image2D tar = render(W, H, scene, W, H, shifted(9.4, 0.3));
		std::vector<POI2D> q;
		for (int x : { 281, 284 })
			for (int y = 30; y < 270; y += 20)
			{
				POI2D p(x, y);
				p.deformation.u = 9;
				q.push_back(p);
			}
		for (const auto& r : solveAll(ref, tar, q, 9.4, 0.3))
			check(r.second.flagged == (int)q.size(), "2. partly off the target, " + text(r.first, r.second));
	}

	{ //3
		Image2D small = render(200, 200, scene, W, H, shifted(0, 0));
		FFTCC2D fftcc(16, 16, 4);
		fftcc.setImages(ref, small);
		fftcc.prepare();
		POI2D off(230, 230), on(120, 120);
		fftcc.compute(&off);
		fftcc.compute(&on);
		check(off.deformation.u == 0 && off.deformation.v == 0 && off.result.zncc == 0, "3. a point off a smaller target is left alone by FFTCC2D");
		check(on.result.zncc > 0.99f, "3. and one on it is found");
		//and a target larger than the reference is searched past the reference's own size
		Image2D large = render(700, 700, scene, W, H, shifted(380, 350));
		fftcc.setImages(ref, large);
		fftcc.prepare();
		POI2D far(150, 150);
		far.deformation.u = 377;
		far.deformation.v = 352;
		fftcc.compute(&far);
		check(far.deformation.u == 380 && far.deformation.v == 350, "3. a point beyond the reference's size is found on a larger target");
	}

	{ //4
		Image2D tar = render(800, 760, scene, W, H, shifted(420.3, 390.6));
		std::vector<POI2D> q;
		for (int y = 40; y < 260; y += 40)
			for (int x = 40; x < 260; x += 40)
			{
				POI2D p(x, y);
				p.deformation.u = 420;
				p.deformation.v = 391;
				q.push_back(p);
			}
		for (const auto& r : solveAll(ref, tar, q, 420.3, 390.6))
			//that it is attempted, and nothing wrong passed off as right: how many of the 36 a
			//solver then settles is its own affair (Simplex 33 to 36, by compiler), and it
			//was none of them while the displacement itself was refused
			check(r.second.right >= 30 && r.second.right + r.second.flagged == (int)q.size(), "4. moved further than the reference is wide, " + text(r.first, r.second));
		POI2D wild(150, 150);
		wild.deformation.u = std::numeric_limits<float>::infinity();
		for (const auto& r : solveAll(ref, tar, { wild }, 0, 0))
			check(r.second.flagged == 1, std::string("4. an infinite guess is refused, ") + r.first);

		SessionAlignment2D align(16, 20, 4);
		align.setImages(ref, tar);
		const AlignmentResult a = align.compute();
		check(a.status == AlignmentStatus::ok && std::fabs(a.transform.tx - 420.3) < 0.01 && std::fabs(a.transform.ty - 390.6) < 0.01,
			"4. SessionAlignment2D follows a camera that moved as far (used " + std::to_string(a.refined_used) + " of " + std::to_string(a.refined_points) + ")");

		//8
		align.setMinimums(8, a.refined_points);
		Image2D uneven = render(800, 760, scene, W, H, [](double x, double y) { return Point2D(float(x - 420.3), float(y - 390.6 - (x > 650 ? 3 : 0))); });
		align.setImages(ref, uneven);
		const AlignmentResult refused = align.compute();
		check(refused.status == AlignmentStatus::too_few_ground_points && refused.transform.tx == 0 && refused.transform.scale == 1,
			"8. a refused alignment hands back no camera move");
	}

	{ //9
		//four marks, each a dark square with a light patch lopsided in it, on plain gray
		const std::vector<Point2D> marks = { Point2D(60, 50), Point2D(420, 70), Point2D(50, 330), Point2D(430, 340) };
		const float half = 17;
		auto scene_at = [&](double x, double y) {
			for (const Point2D& m : marks)
			{
				const double dx = x - m.x, dy = y - m.y;
				if (std::fabs(dx) > half + 9 || std::fabs(dy) > half + 9) continue;
				if (std::fabs(dx) > half || std::fabs(dy) > half) return 230.0;
				return dx > -8 && dx < 3 && dy > 0 && dy < 9 ? 230.0 : 30.0;
			}
			return 140.0;
		};
		auto picture = [&](const Homography2D& camera, int seed) {
			std::mt19937 rng(seed);
			std::normal_distribution<double> noise(0, 2);
			Image2D img(480, 400);
			for (int y = 0; y < 400; y++)
				for (int x = 0; x < 480; x++)
				{
					double v = 0;
					for (int j = 0; j < 4; j++)
						for (int i = 0; i < 4; i++)
						{
							const Point2D at = camera.unmap(Point2D(float(x + (i - 1.5) / 4), float(y + (j - 1.5) / 4)));
							v += scene_at(at.x, at.y) / 16;
						}
					img.eg_mat(y, x) = (float)std::lround(std::max(0.0, std::min(255.0, v + noise(rng))));
					img.cv_mat.at<uchar>(y, x) = (uchar)img.eg_mat(y, x);
				}
			return img;
		};
		Similarity2D move;
		move.scale = 0.96;
		move.angle = 0.05;
		move.tx = 21.3;
		move.ty = -6.8;
		Homography2D level = Homography2D::from(move), tilted = level;
		tilted.h[6] = 6e-5;
		tilted.h[7] = -4e-5;
		Image2D before = picture(Homography2D(), 1);
		for (const bool tilt : { false, true })
		{
			const Homography2D& camera = tilt ? tilted : level;
			Image2D after = picture(camera, 2);
			std::vector<Point2D> from, to;
			for (size_t m = 0; m < marks.size(); m++)
				for (int c = 0; c < 4; c++)
				{
					const Point2D p(marks[m].x + (c == 0 || c == 3 ? -half : half), marks[m].y + (c < 2 ? -half : half));
					const Point2D q = camera.map(p);
					from.push_back(p);
					to.push_back(Point2D(q.x + (c % 2 ? 0.6f : -0.6f), q.y + (m % 2 ? 0.6f : -0.6f)));
				}
			SessionAlignment2D align(10, 20, 4);
			align.setImages(before, after);
			align.setPerspective(tilt);
			const AlignmentResult bare = align.compute();
			align.setMatches(from, to);
			const AlignmentResult a = align.compute();
			const Homography2D got = tilt ? a.projective : Homography2D::from(a.transform);
			double worst = 0;
			for (int y = 0; y < 400; y += 40)
				for (int x = 0; x < 480; x += 40)
				{
					const Point2D g = got.map(Point2D(x, y)), t = camera.map(Point2D(x, y));
					worst = std::max(worst, (double)std::hypot(g.x - t.x, g.y - t.y));
				}
			check(a.status == AlignmentStatus::ok && worst < 0.05, std::string("9. four marks on a bare bench, ") + (tilt ? "tilted" : "level")
				+ ": " + std::to_string(worst) + " px at worst, " + std::to_string(a.refined_used) + " of " + std::to_string(a.refined_points) + " subsets (without them: status "
				+ std::to_string((int)bare.status) + ")");
		}
	}

	{ //5
		Image2D tar = render(W, H, scene, W, H, shifted(-5, 0));
		CameraIntrinsics in{};
		in.fx = in.fy = 1000;
		in.cx = in.cy = 150;
		CameraExtrinsics here{}, there{};
		there.tx = -50;
		Calibration left(in, here), right(in, there);
		left.prepare(H, W);
		right.prepare(H, W);
		EpipolarSearch search(left, right, 2);
		search.setImages(ref, tar);
		search.setSearch(10, 2);
		search.setParallax(Point2D(-5.f, 0.f));
		search.createICGN(12, 12, 0.05f, 5);
		search.prepare();
		omp_set_num_threads(6);
		POI2D p(150, 150);
		search.compute(&p);
		omp_set_num_threads(4);
		check(std::fabs(p.deformation.u + 5) < 0.1 && p.result.zncc > 0.9f, "5. EpipolarSearch made for 2 threads runs where 6 are to be had");

		OrderedRegion2D nothing;
		ValidPixelMask2D none(nothing, W, H, 0);
		search.setValidPixels(&none);
		search.prepare();
		POI2D masked(150, 150);
		search.compute(&masked);
		check(masked.result.zncc == (float)STATUS_TOO_FEW_VALID_PIXELS, "5. and keeps to the mask it is given");
	}

	{ //6
		const std::vector<Dot> behind = dots(W, H, 0.02, 99);
		std::vector<Image2D> frames;
		for (int k = 0; k < 6; k++)
		{
			const double s = 1.3 * k;
			Image2D frame = render(W, H, scene, W, H, shifted(s, 0)), back = render(W, H, behind, W, H, shifted(0, 0));
			for (int y = 0; y < H; y++)
				for (int x = 0; x < W; x++)
					if (std::hypot(x - s - 150, y - 150.0) <= 20) frame.eg_mat(y, x) = back.eg_mat(y, x);
			frames.push_back(frame);
		}
		OrderedRegion2D region;
		region.add(std::make_unique<Polygon2D>(std::vector<int>{ 0, W - 1, W - 1, 0 }, std::vector<int>{ 0, 0, H - 1, H - 1 }));
		region.cut(std::make_unique<Circle2D>(150, 150, 20.f));
		ValidPixelMask2D mask(region, W, H, 2);
		ICGN2D1 icgn(12, 12, 0.001f, 30, 4);
		icgn.setValidPixels(&mask);
		SequenceTracker2D tracker;
		tracker.setReferenceUpdateEnabled(true);
		tracker.setUpdateZnccThreshold(1.1f); //every frame, if it may
		tracker.setJumpTolerance(50);
		std::vector<POI2D> q;
		for (int a = 0; a < 360; a += 10)
			q.push_back(POI2D((int)(150 + 30 * std::cos(a * 0.0174533)), (int)(150 + 30 * std::sin(a * 0.0174533))));
		tracker.compute(frames, q, icgn);
		const Tally t = tally(q, 6.5, 0);
		check(t.right == (int)q.size(), "6. a masked sequence keeps its reference, " + text("tracker", t));
	}

	{ //7: a sheared field, so no plane but the right one fits it, on a 10 px grid
		std::vector<POI2D> field;
		for (int y = 0; y < 20; y++)
			for (int x = 0; x < 20; x++)
			{
				POI2D p(x * 10, y * 10);
				p.deformation.u = 1e-5f * x * x * 100;
				p.result.zncc = 1.f;
				field.push_back(p);
			}
		Strain changed(15.f, 5, 4), fresh(60.f, 5, 4);
		std::vector<POI2D> a = field, b = field;
		changed.prepare(a);
		changed.setSubregionRadius(60.f);
		changed.compute(a);
		fresh.prepare(b);
		fresh.compute(b);
		check(a[210].strain_reach == b[210].strain_reach && b[210].strain_reach > 50, "7. a strain radius set after prepare() is the one used");
		Strain few(12.f, 3, 4);
		std::vector<POI2D> c = field;
		few.prepare(c);
		few.setNeighborMin(9);
		c[210].strain.exx = -7.f;
		few.compute(c);
		check(c[210].strain.exx != -7.f, "7. and so is the fewest neighbors");
	}

	{ //10: a stretch, so that the answer belongs to one place only
		const auto u = [](double x) { return 0.05 * x - 7; };
		Image2D tar = render(W, H, scene, W, H, [](double x, double y) { return Point2D(float((x + 7) / 1.05), float(y - 1.25)); });
		std::vector<POI2D> q;
		std::vector<Point2D> offsets;
		for (int y = 40; y < 260; y += 20)
			for (int x = 60; x < 240; x += 20)
			{
				POI2D p(x, y);
				p.deformation.u = (float)std::round(u(x));
				p.deformation.v = 1;
				q.push_back(p);
				offsets.push_back(Point2D(0.7f, -0.4f));
			}
		const auto worst = [&](std::vector<POI2D> points, std::function<void(std::vector<POI2D>&)> solve)
		{
			solve(points);
			double off = 0;
			for (const POI2D& p : points)
				off = std::max(off, p.result.zncc < 0 ? 99. : std::hypot(p.deformation.u - u(p.x + 0.7), p.deformation.v - 1.25));
			return off;
		};
		ICGN2D1 first(14, 14, 0.001f, 30, 4);
		ICGN2D2 second(14, 14, 0.001f, 30, 4);
		first.setImages(ref, tar);
		first.prepare();
		second.setImages(ref, tar);
		second.prepare();
		const double a = worst(q, [&](std::vector<POI2D>& p) { first.compute(p, offsets); });
		const double b = worst(q, [&](std::vector<POI2D>& p) { second.compute(p, offsets); });
		check(a < 0.05 && b < 0.05, "10. a center between pixels, at worst " + std::to_string(a) + " and " + std::to_string(b) + " px off");
	}

	{ //11
		Image2D tar = render(W, H, scene, W, H, shifted(2.37, -1.42));
		std::vector<POI2D> q;
		for (int y = 40; y < 260; y += 20)
			for (int x = 40; x < 260; x += 20)
			{
				POI2D p(x, y);
				p.deformation.u = 2;
				p.deformation.v = -1;
				p.subset_radius.x = p.subset_radius.y = 9.f;
				q.push_back(p);
			}
		const auto switched = [&](DIC& solver)
		{
			solver.setImages(ref, tar);
			solver.prepare();
			solver.setSelfAdaptive(true);
			std::vector<POI2D> small = q, large = q;
			solver.compute(small);
			solver.setSelfAdaptive(false);
			solver.compute(large);
			const Tally t = tally(large, 2.37, -1.42);
			return t.right == (int)q.size() && small[0].subset_radius.x == 9.f && large[0].subset_radius.x == 16.f;
		};
		ICGN2D1 a(16, 16, 0.001f, 30, 4);
		ICGN2D2 b(16, 16, 0.001f, 30, 4);
		ICLM2D1 c(16, 16, 0.001f, 30, 4);
		check(switched(a) && switched(b) && switched(c), "11. one size for all again, after a size for each point");
	}

	{ //12
		const int X = 44, Y = 40, Z = 36, r = 8;
		std::mt19937 random(5);
		std::uniform_real_distribution<double> any(0., 1.);
		std::vector<std::array<double, 4>> blobs;
		for (int i = 0; i < 900; i++)
		{
			blobs.push_back({ any(random) * (X + 12) - 6, any(random) * (Y + 12) - 6, any(random) * (Z + 12) - 6, 40 + 60 * any(random) });
		}
		const auto fill = [&](Image3D& volume, double dx, double dy, double dz)
		{
			for (int z = 0; z < Z; z++)
				for (int y = 0; y < Y; y++)
					for (int x = 0; x < X; x++)
					{
						double sum = 0;
						for (const auto& b : blobs)
						{
							const double a = x - dx - b[0], c = y - dy - b[1], d = z - dz - b[2], q = a * a + c * c + d * d;
							if (q < 60) sum += b[3] * std::exp(-q / 6.);
						}
						volume.vol_mat[z][y][x] = (float)sum;
					}
		};
		int solved = 0, tried = 0;
		double off = 0;
		//moved inward from three faces, then from the three opposite
		for (int way = -1; way < 2; way += 2)
		{
			const double u = way * 2.2, v = way * 2.1, w = way * 2.3;
			Image3D before(X, Y, Z), after(X, Y, Z);
			fill(before, 0, 0, 0);
			fill(after, u, v, w);
			std::vector<POI3D> q;
			for (int i = 0; i < 8; i++)
			{
				const int in = 6;
				POI3D p(way > 0 ? r + (i & 1) * in : X - 1 - r - (i & 1) * in, way > 0 ? r + (i >> 1 & 1) * in : Y - 1 - r - (i >> 1 & 1) * in,
					way > 0 ? r + (i >> 2) * in : Z - 1 - r - (i >> 2) * in);
				p.deformation.u = way * 2.f;
				p.deformation.v = way * 2.f;
				p.deformation.w = way * 2.f;
				q.push_back(p);
			}
			ICGN3D1 solver(r, r, r, 0.001f, 30, 4);
			solver.setImages(before, after);
			solver.prepare();
			solver.compute(q);
			for (const POI3D& p : q)
			{
				tried++;
				if (p.result.zncc < 0.99) continue;
				solved++;
				off = std::max({ off, std::fabs(p.deformation.u - u), std::fabs(p.deformation.v - v), std::fabs(p.deformation.w - w) });
			}
		}
		check(solved == tried && off < 0.02, "12. " + std::to_string(solved) + " of " + std::to_string(tried)
			+ " cubes against the faces of a volume, at worst " + std::to_string(off) + " voxels off");
	}

	//--- 13. beta after a second-order solve ---
	{
		const int n = 120, c = 60;
		const std::vector<Dot> scene = dots(n, n, 0.06);
		Image2D ref = render(n, n, scene, n, n, shifted(0, 0));
		auto beta = [&](float bend) {
			//where a pixel of the target came from: x + bend / 2 (x - c)^2 undone
			Image2D tar = render(n, n, scene, n, n, [&](double x, double y) {
				double from = x;
				for (int i = 0; i < 20; i++) from = x - 0.5 * bend * (from - c) * (from - c);
				return Point2D((float)from, (float)y);
			});
			POI2D p(Point2D((float)c, (float)c));
			p.deformation.uxx = bend;
			p.result.zncc = 0.99f;
			Uncertainty2D sharp(16, 16, 1);
			sharp.setImages(ref, tar);
			sharp.prepare();
			sharp.compute(&p);
			return p.result.beta;
		};
		const float flat = beta(0.f);
		bool ok = flat > 0;
		std::string said = "13. beta " + std::to_string(flat) + " without a bend, with one";
		for (float bend : { 0.0005f, 0.0012f, 0.002f, -0.0015f })
		{
			const float b = beta(bend);
			ok = ok && std::fabs(b / flat - 1) < 0.2f;
			said += " " + std::to_string(b);
		}
		check(ok, said);
	}

	//--- 14. another radius after a solver was made ---
	{
		const int n = 160;
		const std::vector<Dot> scene = dots(n, n, 0.06);
		Image2D ref = render(n, n, scene, n, n, shifted(0, 0)), tar = render(n, n, scene, n, n, shifted(3.3, -2.2));
		auto solve = [&](DIC& solver, bool started) {
			POI2D p(Point2D(80.f, 80.f));
			if (started) { p.deformation.u = 3; p.deformation.v = -2; }
			solver.setImages(ref, tar);
			solver.prepare();
			solver.compute(&p);
			return p;
		};
		//beta and sigma, of an answer that is given
		auto judge = [&](Uncertainty2D& u) {
			POI2D p(Point2D(80.f, 80.f));
			p.deformation.u = 3.3f; p.deformation.v = -2.2f; p.result.zncc = 0.99f;
			u.setImages(ref, tar);
			u.prepare();
			u.compute(&p);
			return p;
		};
		bool ok = true;
		for (int r : { 20, 7 })
		{
			auto same = [&](const POI2D& a, const POI2D& b) {
				return a.deformation.u == b.deformation.u && a.deformation.v == b.deformation.v && a.result.zncc == b.result.zncc
					&& a.result.sigma == b.result.sigma && a.result.beta == b.result.beta;
			};
			FFTCC2D f(12, 12, 1), f2(r, r, 1);
			NR2D1 g(12, 12, 0.001f, 30, 1), g2(r, r, 0.001f, 30, 1);
			SimplexMatch2D s(12, 12, 1), s2(r, r, 1);
			Uncertainty2D u(12, 12, 1), u2(r, r, 1);
			f.setSubset(r, r); g.setSubset(r, r); s.setSubset(r, r); u.setSubset(r, r);
			ok = ok && same(solve(f, false), solve(f2, false)) && same(solve(g, true), solve(g2, true))
				&& same(solve(s, true), solve(s2, true)) && same(judge(u), judge(u2));
		}
		Image3D before(40, 40, 40), after(40, 40, 40);
		std::mt19937 rng(5);
		std::uniform_real_distribution<float> any(0, 200);
		for (int z = 0; z < 40; z++) for (int y = 0; y < 40; y++) for (int x = 0; x < 40; x++) before.vol_mat[z][y][x] = any(rng);
		for (int z = 0; z < 40; z++) for (int y = 0; y < 40; y++) for (int x = 0; x < 40; x++) after.vol_mat[z][y][x] = before.vol_mat[z][y][std::max(0, x - 2)];
		FFTCC3D v(5, 5, 5, 1), v2(8, 8, 8, 1);
		v.setSubset(8, 8, 8);
		POI3D a(20, 20, 20), b(20, 20, 20);
		v.setImages(before, after); v2.setImages(before, after);
		v.compute(&a); v2.compute(&b);
		ok = ok && a.deformation.u == 2 && a.deformation.u == b.deformation.u && a.result.zncc == b.result.zncc;
		check(ok, "14. a radius set later gives the answers of one set from the start");
	}

	//--- 15. the simplex search from a guess off the picture ---
	{
		const std::vector<Dot> scene = dots(100, 100, 0.06);
		Image2D ref = render(100, 100, scene, 100, 100, shifted(0, 0));
		SimplexMatch2D solver(12, 12, 1);
		solver.setImages(ref, ref);
		solver.prepare();
		POI2D p(Point2D(50.f, 50.f));
		p.deformation.u = 5000.f;
		solver.compute(&p);
		check(p.result.zncc == (float)STATUS_INVALID_SUBSET_OR_GUESS, "15. a guess off the picture: " + std::to_string(p.result.zncc));
	}

	//--- 16. movements by a part of a pixel ---
	{
		const int n = 200;
		//spots of a sharp photograph: a standard deviation of 0.75 px
		std::mt19937 rng(11);
		std::uniform_real_distribution<double> any(0, 1);
		std::vector<Dot> spots;
		for (int i = 0; i < 3200; i++) spots.push_back({ any(rng) * n, any(rng) * n, 20 + 60 * any(rng) });
		auto photo = [&](double u, double v) {
			Image2D img(n, n);
			img.eg_mat.setConstant(40.f);
			for (const Dot& d : spots)
				for (int y = std::max(0, (int)(d.y + v) - 8); y <= std::min(n - 1, (int)(d.y + v) + 9); y++)
					for (int x = std::max(0, (int)(d.x + u) - 8); x <= std::min(n - 1, (int)(d.x + u) + 9); x++)
						img.eg_mat(y, x) += (float)(d.r * std::exp(-(std::pow(x - d.x - u, 2) + std::pow(y - d.y - v, 2)) / (2 * 0.75 * 0.75)));
			return img;
		};
		Image2D ref = photo(0, 0);
		std::vector<POI2D> grid;
		for (int y = 30; y < n - 30; y += 10)
			for (int x = 30; x < n - 30; x += 10) grid.push_back(POI2D(Point2D((float)x, (float)y)));
		double worst = 0;
		for (double u : { 0.25, 0.5, 0.75 })
		{
			Image2D tar = photo(u, -u);
			std::vector<POI2D> q = grid;
			ICGN2D1 solver(14, 14, 0.0002f, 40, 4);
			solver.setImages(ref, tar);
			solver.prepare();
			solver.compute(q);
			double x = 0, y = 0;
			for (const POI2D& p : q) { x += p.deformation.u - u; y += p.deformation.v + u; }
			worst = std::max({ worst, std::fabs(x / q.size()), std::fabs(y / q.size()) });
		}
		check(worst < 0.004, "16. moved by a part of a pixel, on average at worst " + std::to_string(worst) + " px off");
	}

	//--- 17. one camera above the other, straight and a little to the side ---
	for (float side : { 0.f, -4.f })
	{
		Image2D tar = render(W, H, scene, W, H, shifted(0.1 * side, -5));
		CameraIntrinsics in{};
		in.fx = in.fy = 1000;
		in.cx = in.cy = 150;
		CameraExtrinsics here{}, there{};
		there.tx = side;
		there.ty = -50;
		Calibration upper(in, here), lower(in, there);
		upper.prepare(H, W);
		lower.prepare(H, W);
		EpipolarSearch search(upper, lower, 2);
		search.setImages(ref, tar);
		search.setSearch(10, 2);
		search.setParallax(Point2D(0.f, -11.f)); //6 px wrong, which the search is for
		search.createICGN(12, 12, 0.05f, 5);
		search.prepare();
		POI2D p(150, 150);
		search.compute(&p);
		check(std::fabs(p.deformation.u - 0.1 * side) < 0.1 && std::fabs(p.deformation.v + 5) < 0.1 && p.result.zncc > 0.9f,
			"17. one camera above the other: " + std::to_string(p.deformation.u) + ", " + std::to_string(p.deformation.v));
	}

	printf("%d failure(s)\n", failures);
	return failures == 0 ? 0 : 1;
}
