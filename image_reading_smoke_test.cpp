/*
 Local build-verification test for how photographs are read (2026-12-24). On the
 engine as it was:

 1. Every image was cut down to 8 bits. 12 bits of camera data in a 16-bit file
    kept 14 gray levels, and a movement read from it was off by up to 0.024 px
    where the levels recorded give 0.011.
 2. SIFT and the calibration read the same darkened picture. They get 8 bits, as
    OpenCV asks, but stretched to what the picture holds.
 3. An orientation tag was obeyed: the picture came in turned, and its pixels were
    no longer where the file has them. What a camera writes there is a guess at how
    it was held, and pointing straight down it changes from one shot to the next.
 4. Pages of a volume were cut down to 8 bits too, and a volume that could not be
    read was read from anyway.
 5. The solvers do not care how large the numbers are: the same images a hundred
    times as bright give the same movement and noise floor.
*/

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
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

	const float move_x = 1.37f, move_y = -0.62f;

	//speckle of 0 to 200, moved, with a camera's noise
	cv::Mat speckle(int width, int height, double dx, double dy, int noise_seed)
	{
		std::mt19937 place(5), rng(noise_seed);
		std::uniform_real_distribution<double> u(0, 1);
		std::normal_distribution<double> noise(0, 0.5);
		cv::Mat sum = cv::Mat::zeros(height, width, CV_64F);
		for (int i = 0; i < width * height / 22; i++)
		{
			const double cx = u(place) * (width + 20) - 10 + dx, cy = u(place) * (height + 20) - 10 + dy, s = 1.2 + u(place);
			for (int y = std::max(0, (int)(cy - 8)); y < std::min(height, (int)(cy + 9)); y++)
				for (int x = std::max(0, (int)(cx - 8)); x < std::min(width, (int)(cx + 9)); x++)
					sum.at<double>(y, x) += std::exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * s * s));
		}
		cv::Mat out(height, width, CV_64F);
		for (int y = 0; y < height; y++)
			for (int x = 0; x < width; x++)
				out.at<double>(y, x) = std::max(0.0, 205 - 180 * std::min(1.0, sum.at<double>(y, x)) + noise(rng));
		return out;
	}

	struct Read { double worst = 0, sigma = 0; int solved = 0; };

	template <class Solver>
	Read measure(Image2D& ref, Image2D& tar, Solver& solver)
	{
		std::vector<POI2D> q;
		for (int y = 40; y < ref.height - 40; y += 20)
			for (int x = 40; x < ref.width - 40; x += 20)
			{
				POI2D p(x, y);
				p.deformation.u = 1.2f;
				p.deformation.v = -0.5f;
				q.push_back(p);
			}
		solver.setImages(ref, tar);
		solver.prepare();
		solver.compute(q);
		Uncertainty2D noise(15, 15, 4);
		noise.setImages(ref, tar);
		noise.prepare();
		noise.compute(q);
		Read r;
		for (const POI2D& p : q)
		{
			if (p.result.zncc < 0.5f) continue;
			r.solved++;
			r.worst = std::max(r.worst, (double)std::hypot(p.deformation.u - move_x, p.deformation.v - move_y));
			r.sigma = std::max(r.sigma, (double)p.result.sigma);
		}
		return r;
	}

	//an uncompressed 8-bit TIFF with an orientation tag, in either byte order
	void writeTiff(const std::string& path, const cv::Mat& m, int orientation, bool big_endian)
	{
		std::string out;
		auto put = [&](uint32_t v, int bytes) {
			for (int i = 0; i < bytes; i++) out += char((v >> (8 * (big_endian ? bytes - 1 - i : i))) & 255);
		};
		out += big_endian ? "MM" : "II";
		put(42, 2);
		put(8, 4);
		const uint32_t tags[][3] = { { 256, 4, (uint32_t)m.cols }, { 257, 4, (uint32_t)m.rows }, { 258, 3, 8 }, { 259, 3, 1 }, { 262, 3, 1 },
			{ 273, 4, 8 + 2 + 10 * 12 + 4 }, { 274, 3, (uint32_t)orientation }, { 277, 3, 1 }, { 278, 4, (uint32_t)m.rows }, { 279, 4, (uint32_t)m.total() } };
		put(10, 2);
		for (const auto& t : tags)
		{
			put(t[0], 2);
			put(t[1], 2);
			put(1, 4);
			if (t[1] == 3) { put(t[2], 2); put(0, 2); }
			else put(t[2], 4);
		}
		put(0, 4);
		out.append((const char*)m.data, m.total());
		std::ofstream(path, std::ios::binary) << out;
	}

	//a JPEG with an EXIF orientation spliced in after its first marker
	void writeJpeg(const std::string& path, const cv::Mat& m, int orientation)
	{
		std::vector<uchar> bytes;
		cv::imencode(".jpg", m, bytes, { cv::IMWRITE_JPEG_QUALITY, 100 });
		const unsigned char exif[] = { 0xFF, 0xE1, 0, 34, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0, 1, 0,
			0x12, 0x01, 3, 0, 1, 0, 0, 0, (unsigned char)orientation, 0, 0, 0, 0, 0, 0, 0 };
		bytes.insert(bytes.begin() + 2, exif, exif + sizeof exif);
		std::ofstream(path, std::ios::binary).write((const char*)bytes.data(), bytes.size());
	}
}

int main()
{
	const std::string a = "oc_read_a.tif", b = "oc_read_b.tif", j = "oc_read.jpg";
	const cv::Mat first = speckle(300, 260, 0, 0, 1), second = speckle(300, 260, move_x, move_y, 2);

	Read deep;
	{ //1
		cv::Mat x, y;
		first.convertTo(x, CV_16U, 16);
		second.convertTo(y, CV_16U, 16);
		cv::imwrite(a, x);
		cv::imwrite(b, y);
		Image2D ref(a), tar(b);
		bool same = true;
		for (int r = 0; r < x.rows; r++)
			for (int c = 0; c < x.cols; c++) same = same && ref.eg_mat(r, c) == x.at<uint16_t>(r, c);
		check(same, "1. every level of a 16-bit file is there");
		ICGN2D1 icgn(15, 15, 0.001f, 20, 4);
		deep = measure(ref, tar, icgn);
		check(deep.solved > 80 && deep.worst < 0.012, "1. 12 bits in a 16-bit file: worst " + std::to_string(deep.worst) + " px, noise floor "
			+ std::to_string(deep.sigma) + " px");

		//2
		SIFT2D sift;
		sift.setImages(ref, tar);
		sift.prepare();
		sift.compute();
		check(sift.ref_matched_kp.size() > 200, "2. SIFT matches on it: " + std::to_string(sift.ref_matched_kp.size()));
		check(ref.cv_mat.type() == CV_8UC1, "2. on 8 bits, as OpenCV asks");
		//a hot pixel or two must not darken the rest
		x.at<uint16_t>(7, 9) = 65535;
		cv::imwrite(a, x);
		Image2D hot(a);
		check(cv::mean(hot.cv_mat)[0] > 60, "2. one hot pixel does not darken the picture: mean " + std::to_string(cv::mean(hot.cv_mat)[0]));
	}
	{ //8 bits stay exactly what they were
		cv::Mat x;
		first.convertTo(x, CV_8U);
		cv::imwrite(a, x);
		Image2D img(a);
		check(cv::norm(img.cv_mat, x, cv::NORM_INF) == 0 && img.eg_mat(11, 13) == x.at<uchar>(11, 13), "1. an 8-bit file is unchanged");
	}
	{ //3
		cv::Mat x;
		first(cv::Rect(0, 0, 90, 60)).convertTo(x, CV_8U);
		x = x.clone();
		writeJpeg(j, x, 1);
		const Image2D upright(j);
		int tiff = 0, jpeg = 0;
		for (int o = 1; o <= 8; o++)
		{
			for (const bool big : { false, true })
			{
				writeTiff(a, x, o, big);
				const Image2D img(a);
				tiff += img.width == 90 && img.height == 60 && cv::norm(img.cv_mat, x, cv::NORM_INF) == 0;
			}
			writeJpeg(j, x, o);
			const Image2D img(j);
			jpeg += img.width == 90 && img.height == 60 && cv::norm(img.cv_mat, upright.cv_mat, cv::NORM_INF) == 0;
		}
		check(tiff == 16, "3. TIFF pixels are where the file has them, whatever its orientation tag: " + std::to_string(tiff) + " of 16");
		check(jpeg == 8, "3. and JPEG: " + std::to_string(jpeg) + " of 8");
	}
	{ //4
		std::vector<cv::Mat> pages;
		for (int z = 0; z < 4; z++)
		{
			cv::Mat p(5, 7, CV_16U);
			for (int y = 0; y < 5; y++)
				for (int x = 0; x < 7; x++) p.at<uint16_t>(y, x) = uint16_t(1000 * z + 100 * y + x);
			pages.push_back(p);
		}
		cv::imwritemulti(b, pages);
		Image3D volume(b);
		check(volume.dim_x == 7 && volume.dim_y == 5 && volume.dim_z == 4 && volume.vol_mat[3][4][6] == 3406.f && volume.vol_mat[1][0][5] == 1005.f,
			"4. every level of a 16-bit volume is there");
		volume.release();
		bool refused = false;
		try { Image3D none("oc_no_such_volume.tif"); }
		catch (const std::string&) { refused = true; }
		check(refused, "4. a volume that cannot be read is refused");
	}
	{ //5
		Image2D ref(300, 260), tar(300, 260);
		cv::cv2eigen(first, ref.eg_mat);
		cv::cv2eigen(second, tar.eg_mat);
		Image2D ref_bright = ref, tar_bright = tar;
		ref_bright.eg_mat *= 100.f;
		tar_bright.eg_mat *= 100.f;
		auto both = [&](auto&& solver, const std::string& name) {
			const Read plain = measure(ref, tar, solver), bright = measure(ref_bright, tar_bright, solver);
			check(plain.solved > 80 && plain.solved == bright.solved && std::fabs(plain.worst - bright.worst) < 5e-4
				&& std::fabs(plain.sigma - bright.sigma) < 1e-3 * plain.sigma, "5. " + name + ", a hundred times as bright: worst "
				+ std::to_string(plain.worst) + " and " + std::to_string(bright.worst) + " px");
		};
		both(ICGN2D1(15, 15, 0.001f, 20, 4), "ICGN2D1");
		both(ICGN2D2(15, 15, 0.001f, 20, 4), "ICGN2D2");
		both(ICLM2D1(15, 15, 0.001f, 20, 4), "ICLM2D1");
		both(ICLM2D2(15, 15, 0.001f, 20, 4), "ICLM2D2");
		both(NR2D1(15, 15, 0.001f, 20, 4), "NR2D1");
	}
	for (const std::string& f : { a, b, j }) std::remove(f.c_str());
	printf("%d failure(s)\n", failures);
	return failures == 0 ? 0 : 1;
}
