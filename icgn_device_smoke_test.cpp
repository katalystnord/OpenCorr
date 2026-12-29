//ICGN3D1 on a graphics device against ICGN3D1 on the CPU, which is the reference.
//
//Runs on Mesa's software driver and never opens a card, unless a card is named:
//  icgn_device_smoke_test [device] [library]
//The library is taken from OPENCORR_WGPU_NATIVE where it is not given. Without it, or without a device,
//nothing can be asked and the test says so and ends with 77, which CTest counts as skipped.
//
//The volumes are made here, of three different sizes along x, y and z and the target larger than the
//reference, so that no two of them can be taken for each other unnoticed.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "opencorr.h"
#include "oc_icgn_device.h"

using namespace opencorr;

namespace
{
	int failures = 0;

	void check(bool ok, const char* what, const std::string& more = "")
	{
		std::printf("%s: %s%s%s\n", ok ? "ok" : "FAILED", what, more.empty() ? "" : ": ", more.c_str());
		if (!ok) failures++;
	}

	struct Blob
	{
		double x, y, z, size, bright;
	};

	double gray(const std::vector<Blob>& blobs, double x, double y, double z)
	{
		double sum = 100;
		for (const Blob& b : blobs)
		{
			const double far = (x - b.x) * (x - b.x) + (y - b.y) * (y - b.y) + (z - b.z) * (z - b.z);
			if (far < 20 * b.size * b.size) sum += b.bright * std::exp(-far / (2 * b.size * b.size));
		}
		return sum;
	}

	const int NX = 52, NY = 46, NZ = 40; //of the reference
	const int TX = 57, TY = 49, TZ = 44; //of the target

	//Where a place of the reference went: stretched along x, sheared, and carried along.
	void moved(double x, double y, double z, double& a, double& b, double& c)
	{
		a = x + 1.3 + 0.02 * (x - 25) + 0.010 * (y - 20);
		b = y + 0.6 - 0.01 * (y - 20) + 0.015 * (z - 20);
		c = z + 1.7 + 0.005 * (x - 25);
	}

	struct Apart
	{
		int status = 0, solved = 0, steps = 0, told = 0, refused[10] = {};
		double most = 0, zncc = 0;
	};

	bool same(float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); }

	//What a point is told besides its answer: where it began, its cube, and all a refused one keeps.
	bool toldTheSame(const POI3D& a, const POI3D& b)
	{
		bool is = same(a.result.u0, b.result.u0) && same(a.result.v0, b.result.v0) && same(a.result.w0, b.result.w0)
			&& same(a.subset_radius.x, b.subset_radius.x) && same(a.subset_radius.y, b.subset_radius.y) && same(a.subset_radius.z, b.subset_radius.z);
		if (a.result.zncc < 0 && a.result.zncc != STATUS_MAX_ITERATIONS_REACHED)
		{
			for (int k = 0; k < 12; k++) is = is && same(a.deformation.p[k], b.deformation.p[k]);
			is = is && same(a.result.iteration, b.result.iteration) && same(a.result.convergence, b.result.convergence);
		}
		return is;
	}

	Apart compare(const std::vector<POI3D>& cpu, const std::vector<POI3D>& device)
	{
		Apart far;
		for (size_t i = 0; i < cpu.size(); i++)
		{
			const float a = cpu[i].result.zncc, b = device[i].result.zncc;
			if (std::min(a, 0.f) != std::min(b, 0.f))
			{
				far.status++;
				continue;
			}
			far.told += !toldTheSame(cpu[i], device[i]);
			if (a < 0)
			{
				far.refused[-(int)a]++;
				continue;
			}
			far.solved++;
			if (cpu[i].result.iteration != device[i].result.iteration)
			{
				far.steps++;
				continue;
			}
			for (int k = 0; k < 12; k++)
			{
				//a slope counts as what it does at the cube's edge
				const double reach = k % 4 ? 8 : 1;
				far.most = std::max(far.most, reach * std::abs((double)cpu[i].deformation.p[k] - device[i].deformation.p[k]));
			}
			far.zncc = std::max(far.zncc, std::abs((double)a - b));
		}
		return far;
	}

	std::string said(const Apart& far)
	{
		char text[200];
		std::snprintf(text, sizeof text, "%d solved, %d of another status, %d of other steps, at most %.1e voxels and %.1e of correlation apart",
			far.solved, far.status, far.steps, far.most, far.zncc);
		return text;
	}
}

int main(int argc, char** argv)
{
	const char* named = std::getenv("OPENCORR_WGPU_NATIVE");
	std::string why;
	const std::shared_ptr<ComputeDevice> device = ComputeDevice::open(argc > 1 ? argv[1] : "software", why, argc > 2 ? argv[2] : named ? named : "");
	if (!device)
	{
		std::printf("skipped: %s\n", why.c_str());
		return 77;
	}
	std::printf("on %s\n", device->name().c_str());

	std::mt19937 random(5);
	const auto any = [&] { return random() / 4294967295.0; };
	std::vector<Blob> blobs;
	for (int i = 0; i < 1500; i++)
	{
		blobs.push_back({ -4 + 62 * any(), -4 + 56 * any(), -4 + 50 * any(), 1.0 + 0.8 * any(), 60 * any() - 20 });
	}
	Image3D ref(NX, NY, NZ), tar(TX, TY, TZ);
	for (int z = 0; z < NZ; z++)
		for (int y = 0; y < NY; y++)
			for (int x = 0; x < NX; x++) ref.vol_mat[z][y][x] = (float)gray(blobs, x, y, z);
	//what lies where: back through the movement, by going round a few times
#pragma omp parallel for
	for (int z = 0; z < TZ; z++)
		for (int y = 0; y < TY; y++)
			for (int x = 0; x < TX; x++)
			{
				double a = x, b = y, c = z;
				for (int k = 0; k < 30; k++)
				{
					double p, q, r;
					moved(a, b, c, p, q, r);
					a += x - p, b += y - q, c += z - r;
				}
				tar.vol_mat[z][y][x] = (float)(1.1 * gray(blobs, a, b, c) + 7);
			}
	//a corner of plain gray, where no cube can be solved
	for (int z = 0; z < 18; z++)
		for (int y = 0; y < 18; y++)
			for (int x = 0; x < 18; x++) ref.vol_mat[z][y][x] = 80.f;

	//out to the faces, and some between voxels
	const int R = 6;
	std::vector<POI3D> guess;
	for (int z = 3; z < NZ; z += 4)
		for (int y = 3; y < NY; y += 4)
			for (int x = 3; x < NX; x += 4)
			{
				const float off = (x + y) % 8 == 6 ? 0.37f : 0.f;
				POI3D poi(x + off, y + 0.5f * off, (float)z);
				double a, b, c;
				moved(poi.x, poi.y, poi.z, a, b, c);
				poi.deformation.u = (float)std::round(a - poi.x);
				poi.deformation.v = (float)std::round(b - poi.y);
				poi.deformation.w = (float)std::round(c - poi.z);
				if (guess.size() % 97 == 5) poi.deformation.v = NAN;
				if (guess.size() % 97 == 6) poi.result.zncc = -3.f;
				guess.push_back(poi);
			}

	//half of a slanting plate is not the specimen
	std::vector<uint8_t> is((size_t)NX * NY * NZ, 1);
	for (int z = 0; z < NZ; z++)
		for (int y = 0; y < NY; y++)
			for (int x = 0; x < NX; x++) is[((size_t)z * NY + y) * NX + x] = x + 0.4 * y - 0.2 * z < 48;
	const ValidVoxelMask3D mask(is, NX, NY, NZ, 1);

	Apart plain;
	for (const ValidVoxelMask3D* valid : { (const ValidVoxelMask3D*)nullptr, &mask })
	{
		ICGN3D1 cpu(R, R - 1, R + 1, 0.001f, 20, 4);
		cpu.setImages(ref, tar);
		cpu.setValidVoxels(valid, 0.4f);
		cpu.prepare();
		ICGN3D1Device card(device, R, R - 1, R + 1, 0.001f, 20, 4);
		card.setImages(ref, tar);
		card.setValidVoxels(valid, 0.4f);
		std::vector<POI3D> a = guess, b = guess;
		try
		{
			card.prepare();
			cpu.compute(a);
			card.compute(b);
		}
		catch (const std::string& problem)
		{
			check(false, "the device does the work", problem);
			return 1;
		}
		const Apart far = compare(a, b);
		const std::string which = valid ? "with a mask" : "without a mask";
		check(far.solved > 300 && far.status == 0 && far.steps <= far.solved / 100 && far.most < 5e-4 && far.zncc < 2e-5,
			("the same answers " + which).c_str(), said(far));
		check(far.refused[3] > 50 && far.refused[8] > 3, "cubes that reach outside and cubes of plain gray are refused for the same reason",
			std::to_string(far.refused[3]) + " and " + std::to_string(far.refused[8]));
		check(far.told == 0, "and the points are told the same besides", std::to_string(far.told) + " are not");
		if (!valid)
		{
			plain = far;
		}
		else
		{
			check(far.refused[9] > 20, "too little of the specimen in a cube is refused", std::to_string(far.refused[9]));
			check(far.solved != plain.solved, "the mask was looked at");
		}
		double off = 0;
		int counted = 0;
		for (const POI3D& poi : b)
		{
			double x, y, z;
			moved(poi.x, poi.y, poi.z, x, y, z);
			if (poi.result.zncc > 0.95f)
			{
				off += std::hypot(std::hypot(poi.x + poi.deformation.u - x, poi.y + poi.deformation.v - y), poi.z + poi.deformation.w - z);
				counted++;
			}
		}
		check(counted > 300 && off / counted < 0.02, ("and right " + which).c_str(), std::to_string(off / counted) + " voxels off on average");

		std::vector<POI3D> few(b.begin(), b.begin()), one{ guess[guess.size() / 2] };
		card.compute(few);
		card.compute(&one[0]);
		check(one[0].result.zncc == b[guess.size() / 2].result.zncc, "one point alone is the same as among all");
	}

	//Too large a volume, or a shader it does not know, is said and nothing is changed.
	std::string problem;
	check(!device->prepare("not a shader", 16, problem) && !problem.empty(), "a shader that does not compile is said", problem.substr(0, 60));
	std::vector<float> four(4, 1.f);
	check(!device->run(four.data(), 16, 1, 1, [](uint32_t, uint32_t) -> const void* { return nullptr; }, problem) && four[0] == 1.f,
		"and nothing is run with it", problem);

	std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
	return failures ? 1 : 0;
}
