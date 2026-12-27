/*
 * Runs icgn2d1.wgsl from C++ on the points icgn_reference wrote, and says how far its answers are from the CPU
 * engine's. icgn_webgpu.py asks more of the shader; this asks whether C++ can reach a device at all.
 *
 *   icgn_webgpu folder icgn2d1.wgsl [device] [library]     device: "software" unless named
 */
#include "device.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>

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

struct Params
{
	int32_t width, height, rx, ry;
	uint32_t first, count, iterations, reliability;
	float criterion, noise, perturbation, pad;
};

int main(int argc, char** argv)
{
	if (argc < 3)
	{
		std::fprintf(stderr, "icgn_webgpu folder icgn2d1.wgsl [device] [library]\n");
		return 2;
	}
	const std::string folder = std::string(argv[1]) + "/", json = contents(folder + "run.json");
	const std::vector<float> reference = floats(folder + "reference.f32"), target = floats(folder + "target.f32"),
		guess = floats(folder + "guess.f32"), want = floats(folder + "answer.f32");
	const uint32_t count = uint32_t(number(json, "points"));
	if (count == 0 || guess.size() != 16u * count || want.size() != guess.size())
	{
		std::fprintf(stderr, "%s holds no run of icgn_reference\n", argv[1]);
		return 2;
	}

	std::string why;
	const auto device = ComputeDevice::open(argc > 3 ? argv[3] : "software", why, argc > 4 ? argv[4] : "");
	if (!device || !device->prepare(contents(argv[2]), sizeof(Params), why))
	{
		std::fprintf(stderr, "%s\n", why.c_str());
		return 1;
	}
	Params params{};
	params.width = int(number(json, "width"));
	params.height = int(number(json, "height"));
	params.rx = params.ry = int(number(json, "radius"));
	params.iterations = uint32_t(number(json, "iterations"));
	params.reliability = 1;
	params.criterion = float(number(json, "criterion"));
	params.noise = float(number(json, "noise"));
	params.perturbation = float(number(json, "perturbation"));
	const auto bytes = [](const std::vector<float>& v) { return ComputeDevice::Buffer{ v.data(), v.size() * sizeof(float) }; };

	std::vector<float> got(guess.size());
	double best = 1e9;
	for (int i = 0; i < 4; i++) //the first also compiles
	{
		const auto start = std::chrono::steady_clock::now();
		if (!device->run({ bytes(reference), bytes(target), bytes(guess) }, got.data(), count, 64, 1024,
			[&](uint32_t first, uint32_t n) { params.first = first; params.count = n; return &params; }, why))
		{
			std::fprintf(stderr, "%s\n", why.c_str());
			return 1;
		}
		best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
	}

	int differ = 0, good = 0;
	double move = 0, correlation = 0;
	for (uint32_t i = 0; i < count; i++)
	{
		const float* g = &got[16 * i], * w = &want[16 * i];
		if (std::min(g[8], 0.f) != std::min(w[8], 0.f))
			differ++;
		else if (w[8] >= 0.9f)
		{
			good++;
			move = std::max(move, std::hypot(double(g[2]) - w[2], double(g[5]) - w[5]));
			correlation = std::max(correlation, std::abs(double(g[8]) - w[8]));
		}
	}
	std::printf("%s: %u points, status differs at %d; of %d above 0.9 the movement differs by %.1e px at most, "
		"the correlation by %.1e\n", device->name().c_str(), count, differ, good, move, correlation);
	std::printf("%.3f s, copying included; the CPU engine %.3f s; longest piece %.0f ms\n", best,
		number(json, "solve_s") + number(json, "reliability_s"), 1000 * device->longestPiece());
	const bool agrees = good > 0 && differ <= int(count / 1000) && move < 1e-3 && correlation < 1e-4;
	std::puts(agrees ? "AGREES with the CPU engine" : "DOES NOT AGREE with the CPU engine");
	return agrees ? 0 : 1;
}
