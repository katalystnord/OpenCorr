/*
 * The CPU side of the comparison of icgn3d1.wgsl: solves a grid of points with the engine
 * and saves the volumes, the starting points, the answers and the times.
 *
 *   icgn3d_reference before.bin after.bin out-folder radius grid-step threads
 *   icgn3d_reference made - out-folder radius grid-step threads
 *
 * "made" is a volume of blobs that is pressed together, so that cubes at its faces stay in it, with an even block in
 * it and points between voxels: what a real pair does not hold.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <omp.h>

#include "opencorr.h"

using namespace opencorr;

namespace
{
	void write(const std::string& path, const float* values, size_t n)
	{
		FILE* file = std::fopen(path.c_str(), "wb");
		if (file == nullptr || std::fwrite(values, 4, n, file) != n || std::fclose(file) != 0)
		{
			std::fprintf(stderr, "cannot write %s\n", path.c_str());
			std::exit(1);
		}
	}

	//the layout of Point in icgn3d1.wgsl
	void writePoints(const std::string& path, const std::vector<POI3D>& queue)
	{
		std::vector<float> out;
		for (const POI3D& p : queue)
		{
			const DeformationVector3D& d = p.deformation;
			const float row[18] = { p.x, p.y, p.z, d.u, d.ux, d.uy, d.uz, d.v, d.vx, d.vy, d.vz, d.w, d.wx, d.wy, d.wz,
				p.result.zncc, p.result.iteration, p.result.convergence };
			out.insert(out.end(), row, row + 18);
		}
		write(path, out.data(), out.size());
	}

	void make(Image3D& before, Image3D& after)
	{
		const int n = before.dim_x;
		std::mt19937 random(3);
		std::uniform_real_distribution<double> any(0., 1.);
		struct Blob { double x, y, z, r, a; };
		std::vector<Blob> blobs;
		for (int i = 0; i < n * n * n / 60; i++)
		{
			blobs.push_back({ any(random) * n, any(random) * n, any(random) * n, 1.2 + any(random), 30 + 70 * any(random) });
		}
		const auto fill = [&](Image3D& volume, bool moved)
		{
			std::fill_n(volume.vol_mat[0][0], (size_t)n * n * n, 100.f);
			for (Blob b : blobs)
			{
				//an even block in one corner
				if (b.x > .6 * n && b.y > .6 * n && b.z > .6 * n) continue;
				if (moved)
				{
					const double x = b.x - n / 2., y = b.y - n / 2., z = b.z - n / 2.;
					b.x += .3 - .06 * x - .012 * y + .006 * z;
					b.y += -.2 + .012 * x - .055 * y + .008 * z;
					b.z += .25 - .006 * x - .008 * y - .06 * z;
				}
				const int reach = 7;
				for (int z = std::max(0, (int)b.z - reach); z < std::min(n, (int)b.z + reach); z++)
					for (int y = std::max(0, (int)b.y - reach); y < std::min(n, (int)b.y + reach); y++)
						for (int x = std::max(0, (int)b.x - reach); x < std::min(n, (int)b.x + reach); x++)
						{
							const double q = (x - b.x) * (x - b.x) + (y - b.y) * (y - b.y) + (z - b.z) * (z - b.z);
							volume.vol_mat[z][y][x] += (float)(b.a * std::exp(-q / (b.r * b.r)));
						}
			}
		};
		fill(before, false);
		fill(after, true);
	}
}

int main(int argc, char** argv)
{
	if (argc != 7)
	{
		std::fprintf(stderr, "usage: icgn3d_reference before after out-folder radius grid-step threads\n");
		return 1;
	}
	const bool made = std::string(argv[1]) == "made";
	const std::string out = std::string(argv[3]) + "/";
	const int radius = std::atoi(argv[4]), step = std::atoi(argv[5]), threads = std::atoi(argv[6]);
	const float criterion = 0.001f;
	const int iterations = 20;
	omp_set_num_threads(threads);

	Image3D before = made ? Image3D(96, 96, 96) : Image3D(std::string(argv[1]));
	Image3D after = made ? Image3D(96, 96, 96) : Image3D(std::string(argv[2]));
	if (made) make(before, after);

	//out to the very edge, so that the refusals are compared as well
	std::vector<POI3D> queue;
	for (int z = radius / 2; z < before.dim_z; z += step)
		for (int y = radius / 2; y < before.dim_y; y += step)
			for (int x = radius / 2; x < before.dim_x; x += step)
			{
				queue.push_back(POI3D(x, y, z));
				if (made && x % 2) queue.back().x += .37f;
				if (made && y % 2) queue.back().z += .81f;
			}

	//cubes that touch the faces, where a slope lacks its neighbors
	if (made)
	{
		const int at[3] = { radius, before.dim_x / 2, before.dim_x - 1 - radius };
		for (int i = 0; i < 27; i++) queue.push_back(POI3D(at[i % 3], at[i / 3 % 3], at[i / 9]));
	}

	double start = omp_get_wtime();
	FFTCC3D fftcc(radius, radius, radius, threads);
	fftcc.setImages(before, after);
	fftcc.prepare();
	fftcc.compute(queue);
	const double guessing = omp_get_wtime() - start;
	writePoints(out + "guess.f32", queue);
	const std::vector<POI3D> guess = queue;

	ICGN3D1 icgn(radius, radius, radius, criterion, (float)iterations, threads);
	icgn.setImages(before, after);
	icgn.prepare();
	double solve = 1e9;
	for (int run = 0; run < 2; run++)
	{
		queue = guess;
		start = omp_get_wtime();
		icgn.compute(queue);
		solve = std::min(solve, omp_get_wtime() - start);
	}
	writePoints(out + "answer.f32", queue);

	const size_t size = (size_t)before.dim_x * before.dim_y * before.dim_z;
	write(out + "reference.f32", before.vol_mat[0][0], size);
	TricubicBspline target(after);
	target.prepare();
	write(out + "target.f32", target.coefficients(), size);

	FILE* file = std::fopen((out + "run.json").c_str(), "w");
	std::fprintf(file, "{\"nx\": %d, \"ny\": %d, \"nz\": %d, \"radius\": %d, \"points\": %zu, \"threads\": %d,\n"
		" \"criterion\": %g, \"iterations\": %d, \"guess_s\": %.6f, \"solve_s\": %.6f}\n",
		before.dim_x, before.dim_y, before.dim_z, radius, queue.size(), threads, criterion, iterations, guessing, solve);
	std::fclose(file);
	return 0;
}
