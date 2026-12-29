/*
 * Runs icgn2d1.wgsl or icgn3d1.wgsl from C++ on the points icgn_reference or icgn3d_reference wrote, and says how
 * far the answers are from the CPU engine's. The two programs in Python ask more of the shaders; this asks whether
 * C++ gets the same from a device.
 *
 *   icgn_webgpu folder shader.wgsl [device] [library] [points]
 *
 * device: "software" unless named. points: as many of them, picked at random; all unless given.
 */
#include "device.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>

using namespace opencorr;

static std::string contents(const std::string& path)
{
	std::ifstream file(path, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

static std::vector<float> floats(const std::string& path)
{
	const std::string bytes = contents(path);
	std::vector<float> values(bytes.size() / sizeof(float));
	std::copy_n(bytes.data(), values.size() * sizeof(float), reinterpret_cast<char*>(values.data()));
	return values;
}

static double number(const std::string& json, const std::string& key)
{
	const size_t at = json.find("\"" + key + "\":");
	return at == std::string::npos ? 0.0 : std::stod(json.substr(at + key.size() + 3));
}

struct Params //of icgn2d1.wgsl
{
	int32_t width, height, rx, ry;
	uint32_t first, count, iterations, reliability;
	float criterion, noise, perturbation, pad;
};

struct VolumeParams //of icgn3d1.wgsl
{
	int32_t nx, ny, nz;
	uint32_t iterations;
	int32_t rx, ry, rz;
	float criterion;
	uint32_t first, count, pad0, pad1;
};

int main(int argc, char** argv)
{
	if (argc < 3)
	{
		std::fprintf(stderr, "icgn_webgpu folder shader.wgsl [device] [library] [points]\n");
		return 2;
	}
	const std::string folder = std::string(argv[1]) + "/", json = contents(folder + "run.json");
	const bool volume = number(json, "nz") > 0;
	const size_t each = volume ? 18 : 16, zncc = volume ? 15 : 8, step = zncc + 1; //numbers to a point, and where
	const std::vector<size_t> moves = volume ? std::vector<size_t>{ 3, 7, 11 } : std::vector<size_t>{ 2, 5 };
	const std::vector<float> reference = floats(folder + "reference.f32"), target = floats(folder + "target.f32"),
		all = floats(folder + "guess.f32"), want = floats(folder + "answer.f32");
	const size_t points = size_t(number(json, "points"));
	if (points == 0 || all.size() != each * points || want.size() != all.size())
	{
		std::fprintf(stderr, "%s holds no run of icgn_reference or icgn3d_reference\n", argv[1]);
		return 2;
	}
	//Shuffled: a refused point costs next to nothing, and after a stretch of them the next piece would be far too long.
	//But 64 neighbors at a time, since they read the same pixels: shuffled one by one, photographs took a card ten
	//times as long.
	const size_t lot = 64;
	std::vector<uint32_t> lots((points + lot - 1) / lot), order;
	std::iota(lots.begin(), lots.end(), 0u);
	std::shuffle(lots.begin(), lots.end(), std::mt19937(1));
	for (uint32_t l : lots)
		for (size_t i = l * lot; i < std::min(points, (l + 1) * lot); i++)
			order.push_back(uint32_t(i));
	if (argc > 5)
		order.resize(std::max<size_t>(1, std::min(points, size_t(std::atol(argv[5])))));
	const uint32_t count = uint32_t(order.size());
	std::vector<float> guess(each * count);
	for (uint32_t i = 0; i < count; i++)
		std::copy_n(&all[each * order[i]], each, &guess[each * i]);

	Params flat{};
	flat.width = int(number(json, "width"));
	flat.height = int(number(json, "height"));
	flat.rx = flat.ry = int(number(json, "radius"));
	flat.iterations = uint32_t(number(json, "iterations"));
	flat.reliability = 1;
	flat.criterion = float(number(json, "criterion"));
	flat.noise = float(number(json, "noise"));
	flat.perturbation = float(number(json, "perturbation"));
	VolumeParams solid{};
	solid.nx = int(number(json, "nx"));
	solid.ny = int(number(json, "ny"));
	solid.nz = int(number(json, "nz"));
	solid.rx = solid.ry = solid.rz = flat.rx;
	solid.iterations = flat.iterations;
	solid.criterion = flat.criterion;
	const auto params_for = [&](uint32_t first, uint32_t n) -> const void* {
		flat.first = solid.first = first;
		flat.count = solid.count = n;
		return volume ? static_cast<const void*>(&solid) : &flat;
	};

	std::string why;
	const auto device = ComputeDevice::open(argc > 3 ? argv[3] : "software", why, argc > 4 ? argv[4] : "");
	if (!device || !device->prepare(contents(argv[2]), volume ? sizeof solid : sizeof flat, why))
	{
		std::fprintf(stderr, "%s\n", why.c_str());
		return 1;
	}
	const auto bytes = [](const std::vector<float>& v) { return ComputeDevice::Buffer{ v.data(), v.size() * sizeof(float) }; };
	std::vector<float> got(guess.size());
	double best = 1e9;
	for (int i = 0; i < 2; i++) //the first also compiles
	{
		const auto start = std::chrono::steady_clock::now();
		//photographs: a point to an invocation, 64 to a workgroup; volumes: a workgroup to a point
		if (!device->run({ bytes(reference), bytes(target), bytes(guess) }, got.data(), count, volume ? 1 : 64,
			volume ? 16 : 1024, params_for, why))
		{
			std::fprintf(stderr, "%s\n", why.c_str());
			return 1;
		}
		best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
	}

	uint32_t differ = 0, good = 0, steps = 0;
	double move = 0, step_move = 0, correlation = 0;
	for (uint32_t i = 0; i < count; i++)
	{
		const float* g = &got[each * i], * w = &want[each * order[i]];
		if (std::min(g[zncc], 0.f) != std::min(w[zncc], 0.f))
			differ++;
		else if (w[zncc] >= 0.9f)
		{
			good++;
			double squares = 0;
			for (size_t at : moves)
				squares += (double(g[at]) - w[at]) * (double(g[at]) - w[at]);
			//a step that rounding puts on the other side of the stopping rule is one more or one less, and is
			//no longer than the rule
			if (g[step] != w[step])
			{
				steps++;
				step_move = std::max(step_move, std::sqrt(squares));
				continue;
			}
			move = std::max(move, std::sqrt(squares));
			correlation = std::max(correlation, std::abs(double(g[zncc]) - w[zncc]));
		}
	}
	std::printf("%s: %u of %zu points, status differs at %u\n", device->name().c_str(), count, points, differ);
	std::printf("%u above 0.9, of which %u took another number of steps and differ by %.1e at most; the others' movement differs by %.1e %s at "
		"most, the correlation by %.1e\n", good, steps, step_move, move, volume ? "voxels" : "px", correlation);
	std::printf("%.3f s, copying included; longest piece %.0f ms", best, 1000 * device->longestPiece());
	if (count == points)
		std::printf("; the CPU engine %.3f s", number(json, "solve_s") + number(json, "reliability_s"));
	const bool agrees = good > 0 && differ <= count / 1000 && move < 1e-3 && correlation < 1e-4
		&& step_move < 1.5 * flat.criterion;
	std::puts(agrees ? "\nAGREES with the CPU engine" : "\nDOES NOT AGREE with the CPU engine");
	return agrees ? 0 : 1;
}
