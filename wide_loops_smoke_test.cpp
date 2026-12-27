//The loops of oc_subset_kernels.h and the row samplers, against plain ones in double, at every
//length from 1 to 130: eight at a time leaves a different rest at each. And whether this
//computer gets the eight at a time that it can do, which nothing else would show but the time.
//
//Negative checks (2026-12-27), three, each red: the last sample of a row left out; the weights of
//a masked subset not used; never eight at a time.
#include "oc_cubic_bspline.h"
#include "oc_image.h"
#include "oc_subset_kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace opencorr;

static int failures = 0;
static void check(bool right, const std::string& what)
{
	if (right) return;
	failures++;
	std::printf("FAIL: %s\n", what.c_str());
}

int main()
{
	std::mt19937 random(7);
	const auto draw = [&random](float from, float to) { return from + (to - from) * (float)(random() / 4294967296.0); };
	const auto near = [](double a, double b, double size) { return std::fabs(a - b) <= 2e-5 * (size + 1.0); };

#if defined(__linux__) && defined(__x86_64__)
	std::ifstream cpu("/proc/cpuinfo");
	std::string line;
	while (std::getline(cpu, line) && line.compare(0, 5, "flags") != 0);
	const bool can = line.find(" avx2 ") != std::string::npos && line.find(" fma ") != std::string::npos;
	check(wideLoops() == can, "this processor's AVX2 and FMA are not used, or not there and used");
#endif
	std::printf("eight at a time: %s\n", wideLoops() ? "yes" : "no");

	for (int n = 1; n <= 130; n++)
	{
		std::vector<float> p(n), q(n), x(n), weight(n), work(n);
		int valid = 0;
		for (int i = 0; i < n; i++)
		{
			p[i] = draw(-3.f, 3.f), q[i] = draw(-3.f, 3.f), x[i] = draw(-1.f, 1.f);
			weight[i] = i == 0 || random() % 4 ? 1.f : 0.f;
			valid += weight[i] != 0.f;
		}
		const std::string at = " at length " + std::to_string(n);
		for (int degree : { 1, 2, 4 })
		{
			float sum[5];
			rowMoments(p.data(), q.data(), x.data(), n, degree, sum);
			for (int k = 0; k <= degree; k++)
			{
				double plain = 0;
				for (int i = 0; i < n; i++) plain += (double)p[i] * q[i] * std::pow((double)x[i], k);
				check(near(sum[k], plain, 9.0 * n), "rowMoments, power " + std::to_string(k) + at);
			}
		}
		for (const float* w : { (const float*)nullptr, (const float*)weight.data() })
		{
			double mean = 0, squares = 0;
			for (int i = 0; i < n; i++) mean += (double)p[i] * (w ? w[i] : 1.f);
			mean /= w ? valid : n;
			for (int i = 0; i < n; i++) squares += (w && w[i] == 0.f) ? 0.0 : (p[i] - mean) * (p[i] - mean);
			work = p;
			check(near(zeroMeanNorm(work.data(), w, n, valid), std::sqrt(squares), n), std::string("zeroMeanNorm") + (w ? ", masked" : "") + at);
			for (int i = 0; i < n; i++)
				check(near(work[i], w && w[i] == 0.f ? 0.0 : p[i] - mean, 3), "a sample without its mean" + at);
		}
		double squares = 0;
		for (int i = 0; i < n; i++) squares += std::pow((double)p[i] * 1.7f - q[i], 2);
		work = p;
		check(near(subtractScaled(work.data(), 1.7f, q.data(), n), squares, 70.0 * n), "subtractScaled" + at);
	}

	//A row of a stretched and turned subset, against the same points one at a time.
	Image2D picture(200, 180);
	for (int r = 0; r < 180; r++)
		for (int c = 0; c < 200; c++) picture.eg_mat(r, c) = 120.f + 90.f * std::sin(0.31f * c + 0.2f) * std::cos(0.27f * r);
	BicubicBspline four(picture);
	QuinticBspline six(picture);
	four.prepare();
	six.prepare();
	const auto rows = [&](auto& spline) {
	for (int n = 1; n <= 130; n++)
	{
		WarpedRow row;
		row.x[0] = 90.3f, row.x[1] = 1.04f, row.x[2] = 0.0003f;
		row.y[0] = 80.6f, row.y[1] = 0.05f, row.y[2] = 0.0002f;
		std::vector<float> along(n), out(n);
		for (int i = 0; i < n; i++) along[i] = (float)(i - n / 2);
		check(spline.sampleRow(row, along.data(), n, nullptr, out.data()), "a row inside the picture is refused");
		for (int i = 0; i < n; i++)
		{
			Point2D point(row.x[0] + along[i] * (row.x[1] + along[i] * row.x[2]), row.y[0] + along[i] * (row.y[1] + along[i] * row.y[2]));
			check(std::fabs(out[i] - spline.compute(point)) < 2e-2f, "sample " + std::to_string(i) + " of a row of " + std::to_string(n));
		}
	}
	};
	rows(four);
	rows(six);

	//The six go through the picture's own values, to its very edges, and between them follow it closer.
	double through = 0, worst_four = 0, worst_six = 0;
	for (int r = 1; r < 178; r++)
		for (int c = 1; c < 198; c++)
		{
			Point2D at((float)c, (float)r), between(c + 0.5f, r + 0.3f);
			through = std::max(through, (double)std::fabs(six.compute(at) - picture.eg_mat(r, c)));
			if (c < 12 || r < 12 || c > 186 || r > 166) continue;
			const double real = 120 + 90 * std::sin(0.31 * between.x + 0.2) * std::cos(0.27 * between.y);
			worst_four = std::max(worst_four, std::fabs(four.compute(between) - real));
			worst_six = std::max(worst_six, std::fabs(six.compute(between) - real));
		}
	std::printf("through the samples to %.1e; between them %.4f with four, %.5f with six\n", through, worst_four, worst_six);
	check(through < 1e-3, "the six do not go through the samples");
	check(worst_six < worst_four / 10, "the six are no closer than the four");

	std::vector<float> along(33), out(33);
	for (int i = 0; i < 33; i++) along[i] = (float)(i - 16);
	WarpedRow row;
	row.x[0] = 90.3f, row.x[1] = 1.004f, row.x[2] = 0.f;
	row.y[0] = 80.6f, row.y[1] = 0.003f, row.y[2] = 0.f;
	const auto from = std::chrono::steady_clock::now();
	float used = 0.f;
	for (int k = 0; k < 400000; k++)
	{
		row.x[0] = 90.f + 1e-6f * k;
		six.sampleRow(row, along.data(), 33, nullptr, out.data());
		used += zeroMeanNorm(out.data(), nullptr, 33, 33);
	}
	std::printf("a row of 33: %.0f ns (%g)\n", std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - from).count() / 400000, used);

	if (failures == 0) std::printf("PASS\n");
	return failures == 0 ? 0 : 1;
}
