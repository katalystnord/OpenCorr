/*
 The CPU engine's own answers and times, for icgn_webgpu.py to compare with.

 usage: icgn_reference reference target out-folder radius grid-step threads [tile-x tile-y]

 tile-x and tile-y repeat both images side by side, for a large image with real
 texture and movement. Points across a seam have no answer, on either side.
*/

#include "opencorr.h"

#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace opencorr;

namespace
{
	void write(const std::string& path, const std::vector<float>& values)
	{
		FILE* file = std::fopen(path.c_str(), "wb");
		if (file == nullptr || std::fwrite(values.data(), 4, values.size(), file) != values.size()
			|| std::fclose(file) != 0)
		{
			std::fprintf(stderr, "cannot write %s\n", path.c_str());
			std::exit(1);
		}
	}

	//the layout of Point in icgn2d1.wgsl
	std::vector<float> table(const std::vector<POI2D>& queue)
	{
		std::vector<float> out;
		out.reserve(queue.size() * 16);
		for (const POI2D& poi : queue)
		{
			const float row[16] = { poi.x, poi.y,
				poi.deformation.u, poi.deformation.ux, poi.deformation.uy,
				poi.deformation.v, poi.deformation.vx, poi.deformation.vy,
				poi.result.zncc, poi.result.iteration, poi.result.convergence,
				poi.result.sigma, poi.result.beta };
			out.insert(out.end(), row, row + 16);
		}
		return out;
	}

	std::string tiled(const std::string& path, const std::string& out, int nx, int ny)
	{
		cv::Mat image = cv::imread(path, cv::IMREAD_GRAYSCALE);
		cv::Mat all;
		cv::repeat(image, ny, nx, all);
		cv::imwrite(out, all);
		return out;
	}
}

int main(int argc, char** argv)
{
	if (argc < 7)
	{
		std::fprintf(stderr, "usage: icgn_reference reference target out-folder radius grid-step threads [tile-x tile-y]\n");
		return 1;
	}
	const std::string out = std::string(argv[3]) + "/";
	const int radius = std::atoi(argv[4]);
	const int step = std::atoi(argv[5]);
	const int threads = std::atoi(argv[6]);
	const float criterion = 0.001f;
	const int iterations = 10;
	omp_set_num_threads(threads);

	std::string ref_path = argv[1], tar_path = argv[2];
	if (argc > 8)
	{
		ref_path = tiled(ref_path, out + "reference.png", std::atoi(argv[7]), std::atoi(argv[8]));
		tar_path = tiled(tar_path, out + "target.png", std::atoi(argv[7]), std::atoi(argv[8]));
	}
	Image2D ref_img(ref_path), tar_img(tar_path);
	const int width = ref_img.width, height = ref_img.height;

	std::vector<POI2D> queue;
	//out to the very edge, so that the refusals are compared as well
	for (int y = radius / 2; y < height; y += step)
	{
		for (int x = radius / 2; x < width; x += step)
		{
			queue.push_back(POI2D(x, y));
		}
	}

	FFTCC2D fftcc(radius, radius, threads);
	fftcc.setImages(ref_img, tar_img);
	fftcc.compute(queue);
	write(out + "guess.f32", table(queue));
	const std::vector<POI2D> guess = queue;

	ICGN2D1 icgn(radius, radius, criterion, (float)iterations, threads);
	icgn.setImages(ref_img, tar_img);
	Uncertainty2D reliability(radius, radius, threads);
	reliability.setImages(ref_img, tar_img);

	double solve = 1e9, check = 1e9, prepare = 1e9;
	for (int run = 0; run < 3; run++)
	{
		queue = guess;
		double start = omp_get_wtime();
		icgn.prepare();
		prepare = std::min(prepare, omp_get_wtime() - start);
		start = omp_get_wtime();
		icgn.compute(queue);
		solve = std::min(solve, omp_get_wtime() - start);
		if (run == 0)
		{
			reliability.prepare();
		}
		start = omp_get_wtime();
		reliability.compute(queue);
		check = std::min(check, omp_get_wtime() - start);
	}
	write(out + "answer.f32", table(queue));

	Gradient2D4 gradient(ref_img);
	gradient.getGradientX();
	gradient.getGradientY();
	std::vector<float> reference, target;
	reference.reserve((size_t)width * height * 4);
	target.reserve((size_t)width * height);
	for (int r = 0; r < height; r++)
	{
		for (int c = 0; c < width; c++)
		{
			const float pixel[4] = { ref_img.eg_mat(r, c), gradient.gradient_x(r, c), gradient.gradient_y(r, c), 0.f };
			reference.insert(reference.end(), pixel, pixel + 4);
			target.push_back(tar_img.eg_mat(r, c));
		}
	}
	write(out + "reference.f32", reference);
	write(out + "target.f32", target);

	FILE* file = std::fopen((out + "run.json").c_str(), "w");
	std::fprintf(file, "{\"width\": %d, \"height\": %d, \"radius\": %d, \"points\": %zu, \"threads\": %d,\n"
		" \"criterion\": %g, \"iterations\": %d, \"noise\": %.9g, \"perturbation\": %.9g,\n"
		" \"prepare_s\": %.6f, \"solve_s\": %.6f, \"reliability_s\": %.6f}\n",
		width, height, radius, queue.size(), threads, criterion, iterations,
		Uncertainty2D::noiseStdDev(ref_img), reliability.getPerturbation(), prepare, solve, check);
	std::fclose(file);
	return 0;
}
