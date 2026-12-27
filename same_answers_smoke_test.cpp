/*
 Holds every solver to the answers it gave on 2026-12-26, before its code was
 restructured: same_answers.csv, written by this program from commit c4fa742.

 Recorded anew on 2026-12-28, when photographs came to be read with QuinticBspline: every
 answer in the plane moved, by 0.007 px (rms) for first-order subsets on this photograph.

 WHY THIS EXISTS. The other solver tests ask whether an answer is right to within
 what the fixture allows. A change of shape inside a solver can pass all of them
 and still move every measurement by a little, or refuse other points than before.
 This asks for the same points solved, for the same reasons refused, and the same
 answers to a thousandth of a pixel (ten for the simplex search, which scatters by a few).

 It covers what the solvers share and what sets them apart: subsets of unequal
 radii, a mask, subsets sized for each point, centres between pixels, points too
 near an edge, bad starting guesses, and too few iterations to arrive.

   same_answers_smoke_test                    compares with same_answers.csv
   same_answers_smoke_test --write FILE [N]   records; N is the grid step
   same_answers_smoke_test --with FILE [N]    compares with FILE

 If an answer is MEANT to change, record again and say so in the commit.
*/

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "opencorr.h"

using namespace opencorr;

struct Answer
{
	std::vector<float> start; //what the solver was given: place, radii, guess
	float zncc, iteration;
	std::vector<float> reach; //by how much each term moves the edge of the subset, px
	std::vector<float> extra; //sigma and beta, where that is what was asked
};
typedef std::map<std::string, std::vector<Answer>> Answers;

static const int R = 16, RX = 12, RY = 17; //one square subset and one that is not

static Answer answerOf(const POI2D& p, const std::vector<float>& start)
{
	const DeformationVector2D& d = p.deformation;
	const float x = p.subset_radius.x, y = p.subset_radius.y;
	return { start, p.result.zncc, p.result.iteration,
		{ d.u, d.ux * x, d.uy * y, d.uxx * x * x / 2, d.uxy * x * y, d.uyy * y * y / 2,
		d.v, d.vx * x, d.vy * y, d.vxx * x * x / 2, d.vxy * x * y, d.vyy * y * y / 2 }, {} };
}

static std::vector<POI2D> grid(const Image2D& image, int step)
{
	std::vector<POI2D> points;
	int n = 0;
	for (int y = 11; y < image.height; y += step)
	{
		for (int x = 13; x < image.width; x += step, n++)
		{
			POI2D p((float)x, (float)y);
			p.subset_radius.x = (float)(11 + n % 9);
			p.subset_radius.y = (float)(11 + n * 7 % 10);
			points.push_back(p);
		}
	}
	return points;
}

static void solve2D(Answers& all, int step)
{
	Image2D ref("examples/2d_dic/oht_cfrp_0.bmp"), tar("examples/2d_dic/oht_cfrp_4.bmp");
	if (ref.width < 50 || tar.width != ref.width)
	{
		std::cerr << "the example pair could not be read" << std::endl;
		std::exit(2);
	}
	std::vector<POI2D> guess = grid(ref, step);
	FFTCC2D first(R, R, 4);
	first.setImages(ref, tar);
	first.setSelfAdaptive(false);
	first.prepare();
	first.compute(guess);
	for (size_t i = 0; i < guess.size(); i++)
	{
		//every guess whole and every start at a clean slate, whatever the first pass said
		guess[i].deformation.u = std::round(guess[i].deformation.u);
		guess[i].deformation.v = std::round(guess[i].deformation.v);
		if (i % 23 == 5) guess[i].deformation.u += 3.f; //and some of them poor
		if (i % 31 == 7) guess[i].deformation.v = NAN;
		guess[i].result.zncc = 0.f;
	}

	OrderedRegion2D region; //a hole in the middle of a circle that holds the whole picture
	region.add(std::make_unique<Circle2D>(ref.width / 2, ref.height / 2, 10000.f));
	region.cut(std::make_unique<Circle2D>(ref.width / 2, ref.height / 2, 40.f));
	const ValidPixelMask2D mask(region, ref.width, ref.height, 2);

	const auto keep = [&](const std::string& name, const std::vector<POI2D>& solved)
	{
		for (size_t i = 0; i < solved.size(); i++)
		{
			const POI2D& g = guess[i];
			all[name].push_back(answerOf(solved[i], { g.x, g.y, g.subset_radius.x, g.subset_radius.y, g.deformation.u, g.deformation.v }));
		}
	};
	const auto run = [&](const std::string& name, DIC& solver)
	{
		solver.setImages(ref, tar);
		solver.setSelfAdaptive(false);
		solver.prepare();
		std::vector<POI2D> q = guess;
		solver.compute(q);
		keep(name, q);
		solver.setValidPixels(&mask);
		q = guess;
		solver.compute(q);
		keep(name + " masked", q);
		solver.setValidPixels(nullptr);
	};
	std::vector<Point2D> offsets;
	for (size_t i = 0; i < guess.size(); i++)
	{
		offsets.emplace_back((i % 7) / 7.f, (i % 5) / 5.f);
	}

	{
		ICGN2D1 s(RX, RY, 0.001f, 10.f, 4);
		run("ICGN2D1", s);
		std::vector<POI2D> q = guess;
		s.compute(q, offsets);
		keep("ICGN2D1 offset", q);
		q = guess;
		s.setSelfAdaptive(true);
		s.compute(q);
		keep("ICGN2D1 adaptive", q);
	}
	{
		ICGN2D1 s(RX, RY, 0.001f, 5.f, 4);
		s.setImages(ref, tar);
		s.setSelfAdaptive(false);
		s.prepare();
		std::vector<POI2D> q = guess;
		s.compute(q);
		keep("ICGN2D1 five iterations", q);
	}
	{
		ICGN2D2 s(R, R, 0.001f, 10.f, 4);
		run("ICGN2D2", s);
		std::vector<POI2D> q = guess;
		s.compute(q, offsets);
		keep("ICGN2D2 offset", q);
		q = guess;
		s.setSelfAdaptive(true);
		s.compute(q);
		keep("ICGN2D2 adaptive", q);
	}
	{
		ICLM2D1 s(RX, RY, 0.001f, 10.f, 4);
		run("ICLM2D1", s);
		std::vector<POI2D> q = guess;
		s.setSelfAdaptive(true);
		s.compute(q);
		keep("ICLM2D1 adaptive", q);
	}
	{
		ICLM2D2 s(R, R, 0.001f, 10.f, 4);
		run("ICLM2D2", s);
	}
	{
		NR2D1 s(RX, RY, 0.001f, 10.f, 4);
		run("NR2D1", s);
	}
	{
		//its own cap was 200 steps, just before most points settle, where rounding decides
		SimplexMatch2D s(RX, RY, 4);
		s.setIteration(1000, 1e-6f);
		run("SimplexMatch2D", s);
	}
	{
		ICGN2D1 s(R, R, 0.001f, 10.f, 4);
		s.setImages(ref, tar);
		s.setSelfAdaptive(false);
		s.prepare();
		std::vector<POI2D> q = guess;
		s.compute(q);
		Uncertainty2D reliability(R, R, 4);
		reliability.setImages(ref, tar);
		reliability.setSelfAdaptive(false);
		reliability.prepare();
		reliability.compute(q);
		keep("Uncertainty2D", q);
		for (size_t i = 0; i < q.size(); i++)
		{
			all["Uncertainty2D"][i].extra = { q[i].result.sigma, q[i].result.beta };
		}
	}
}

//smooth, with no direction like another, and moved by a stretch and a turn
static float ground(double x, double y, double z)
{
	double sum = 0;
	for (int i = 1; i < 9; i++)
	{
		sum += std::sin(x * .11 * i + y * .29 * (i % 3) + z * .06 * i * i * .4 + i) * std::cos(y * .12 * i + z * .21 * (i % 4) + i * i);
	}
	return (float)(900 + 100 * sum);
}

static void solve3D(Answers& all, int step)
{
	const int nx = 58, ny = 52, nz = 47;
	Image3D ref(nx, ny, nz), tar(nx, ny, nz);
	for (int z = 0; z < nz; z++)
	{
		for (int y = 0; y < ny; y++)
		{
			for (int x = 0; x < nx; x++)
			{
				ref.vol_mat[z][y][x] = ground(x, y, z);
				tar.vol_mat[z][y][x] = ground(x - .4 - .004 * y, y + .3 + .003 * x - .002 * z, z - .2 + .005 * y);
			}
		}
	}
	ICGN3D1 s(6, 8, 7, 0.001f, 10.f, 4);
	s.setImages(ref, tar);
	s.prepare();
	std::vector<POI3D> q;
	int n = 0;
	for (int z = 5; z < nz; z += step)
	{
		for (int y = 6; y < ny; y += step)
		{
			for (int x = 4; x < nx; x += step, n++)
			{
				//some between voxels, some with a gradient to start from
				const float part = n % 3 ? 0.f : 0.4f;
				POI3D p(x + part, y + part / 2, z + part / 4);
				p.deformation.u = n % 5 ? 0.f : 1.f;
				p.deformation.uy = n % 4 ? 0.f : .004f;
				p.deformation.w = n % 41 ? 0.f : NAN;
				q.push_back(p);
			}
		}
	}
	const std::vector<POI3D> guess = q;
	s.compute(q);
	for (size_t i = 0; i < q.size(); i++)
	{
		const DeformationVector3D& d = q[i].deformation;
		all["ICGN3D1"].push_back({ { guess[i].x, guess[i].y, guess[i].z, guess[i].deformation.u, guess[i].deformation.w }, q[i].result.zncc, q[i].result.iteration,
			{ d.u, d.ux * 6, d.uy * 8, d.uz * 7, d.v, d.vx * 6, d.vy * 8, d.vz * 7, d.w, d.wx * 6, d.wy * 8, d.wz * 7 }, {} });
	}
}

static std::string written(const Answers& all)
{
	std::string text;
	char number[40];
	for (const auto& group : all)
	{
		for (const Answer& a : group.second)
		{
			text += group.first;
			const std::vector<float> scores = { a.zncc, a.iteration };
			for (const std::vector<float>* part : { &a.start, &scores, &a.reach, &a.extra })
			{
				text += ';';
				for (float value : *part)
				{
					std::snprintf(number, sizeof number, "%.7g ", value);
					text += number;
				}
			}
			text += '\n';
		}
	}
	return text;
}

static Answers readFrom(const std::string& path)
{
	Answers all;
	std::ifstream file(path);
	std::string line;
	while (std::getline(file, line))
	{
		std::istringstream parts(line);
		std::string name, part;
		std::getline(parts, name, ';');
		std::vector<std::vector<float>> values;
		while (std::getline(parts, part, ';'))
		{
			values.emplace_back();
			std::istringstream numbers(part);
			for (std::string number; numbers >> number;) values.back().push_back(std::strtof(number.c_str(), nullptr));
		}
		values.resize(4);
		all[name].push_back({ values[0], values[1].at(0), values[1].at(1), values[2], values[3] });
	}
	return all;
}

static bool same(float a, float b, float within)
{
	return (std::isnan(a) && std::isnan(b)) || std::fabs(a - b) <= within;
}

int main(int argc, char** argv)
{
	const std::string mode = argc > 2 ? argv[1] : "";
	const int step = argc > 3 ? std::atoi(argv[3]) : 0;
	Answers now;
	solve2D(now, step ? step : 45);
	solve3D(now, step ? step : 7);

	if (mode == "--write")
	{
		std::ofstream(argv[2], std::ios::binary) << written(now);
		return 0;
	}

	const Answers before = readFrom(mode == "--with" ? argv[2] : "same_answers.csv");
	if (before.size() != now.size())
	{
		std::cerr << "FAIL: " << before.size() << " sets recorded, " << now.size() << " solved" << std::endl;
		return 1;
	}
	bool good = true;
	for (const auto& group : before)
	{
		const std::vector<Answer>& old = group.second;
		const std::vector<Answer>& fresh = now[group.first];
		int solved = 0, status = 0, moved = 0, scored = 0, guessed = 0, capped = 0;
		double sum = 0, worst = 0;
		//The simplex search stops where the cost is flat, which is not at one place, and now
		//and then it settles in another hollow: rounding decides which. Mostly at the left
		//edge of this picture, where it wanders for hundreds of steps.
		//Another compiler is enough: 9 of 120 end elsewhere on the one it was recorded on, 13 on GitHub's computers.
		const bool searches = group.first.compare(0, 7, "Simplex") == 0;
		const double within = searches ? 1e-2 : 1e-3;
		if (old.size() != fresh.size())
		{
			std::cerr << "FAIL: " << group.first << " has another number of points" << std::endl;
			good = false;
			continue;
		}
		for (size_t i = 0; i < old.size(); i++)
		{
			const Answer &a = old[i], &b = fresh[i];
			bool alike = a.start.size() == b.start.size();
			for (size_t k = 0; alike && k < a.start.size(); k++) alike = same(a.start[k], b.start[k], 1e-3f);
			guessed += !alike;
			if (a.zncc < 0 || b.zncc < 0)
			{
				if (a.zncc == b.zncc) continue;
				const bool cap = a.zncc == STATUS_MAX_ITERATIONS_REACHED || b.zncc == STATUS_MAX_ITERATIONS_REACHED;
				(cap ? capped : status)++;
				continue;
			}
			solved++;
			double off = 0;
			for (size_t k = 0; k < a.reach.size(); k++) off = std::max(off, (double)std::fabs(a.reach[k] - b.reach[k]));
			if (searches && (off > within || !same(a.zncc, b.zncc, 1e-4f)))
			{
				capped++;
				continue;
			}
			sum += off * off;
			worst = std::max(worst, off);
			moved += !(off <= within);
			scored += !same(a.zncc, b.zncc, 1e-4f);
			for (size_t k = 0; k < a.extra.size(); k++) scored += !same(a.extra[k], b.extra.at(k), 1e-2f * std::fabs(a.extra[k]) + 1e-6f);
		}
		//Arriving at the last step allowed, or one later, or leaving the picture first, is a
		//matter of rounding too.
		const bool ok = capped * 100 <= (int)old.size() * (searches ? 15 : 1) && !status && !moved && !scored && !guessed && solved > 0;
		good = good && ok;
		std::printf("%-6s %-26s %5d solved of %5zu, rms %.1e px, worst %.1e", ok ? "ok" : "FAIL", group.first.c_str(), solved, old.size(), std::sqrt(sum / std::max(1, solved)), worst);
		if (!ok) std::printf("; %d by rounding, %d refused otherwise, %d moved, %d scored otherwise, %d started otherwise", capped, status, moved, scored, guessed);
		std::printf("\n");
	}
	return good ? 0 : 1;
}
