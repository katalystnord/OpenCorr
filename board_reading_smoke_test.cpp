/*
 Local build-verification test for two faults the review of 2026-12-24 found in
 CameraCalibrator, each seen to fail on the engine as it was.

 1. A photograph that is refused leaves nothing behind. The size of the first
    picture was fixed before the board was looked for in it, so one wrong file
    given first had every good photograph after it refused for its size.
 2. A square board with its rings equally far from the origin along both edges
    reads the same with rows and columns swapped: 7 x 7, turned in its plane, was
    numbered transposed in 12 of 24 poses, and in some the left and the right
    picture differently, dots up to 267 px from where they belong.
*/

#include <cmath>
#include <cstdio>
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

	const cv::Mat K = (cv::Mat_<double>(3, 3) << 900, 0, 400, 0, 900, 300, 0, 0, 1);

	//columns x rows dots 25 mm apart, rings at the first corner and at the ends of its edges
	cv::Mat photo(int columns, int rows, const cv::Mat& r, const cv::Mat& t)
	{
		const int cell = 120;
		cv::Mat board((rows + 2) * cell, (columns + 2) * cell, CV_8U, cv::Scalar(255));
		for (int y = 0; y < rows; y++)
			for (int x = 0; x < columns; x++)
			{
				const cv::Point c((x + 1) * cell + cell / 2, (y + 1) * cell + cell / 2);
				cv::circle(board, c, 36, 0, -1);
				if ((x == 0 && (y == 0 || y == rows - 1)) || (x == columns - 1 && y == 0)) cv::circle(board, c, 15, 255, -1);
			}
		const float e = 37.5f, w = (columns - 1) * 25.f + e, h = (rows - 1) * 25.f + e;
		std::vector<cv::Point3f> corner = { { -e, -e, 0 }, { w, -e, 0 }, { w, h, 0 }, { -e, h, 0 } };
		std::vector<cv::Point2f> from = { { 0, 0 }, { (float)board.cols, 0 }, { (float)board.cols, (float)board.rows }, { 0, (float)board.rows } }, to;
		cv::projectPoints(corner, r, t, K, cv::Mat(), to);
		for (cv::Point2f& p : to) p = p * 4 + cv::Point2f(1.5f, 1.5f);
		cv::Mat large, out;
		cv::warpPerspective(board, large, cv::getPerspectiveTransform(from, to), cv::Size(3200, 2400), cv::INTER_LINEAR, 0, cv::Scalar(180));
		cv::resize(large, out, cv::Size(800, 600), 0, 0, cv::INTER_AREA);
		return out;
	}

	cv::Mat turn(double x, double y, double z)
	{
		cv::Mat R;
		cv::Rodrigues((cv::Mat)(cv::Mat_<double>(3, 1) << x, y, z), R);
		return R;
	}

	//how far the worst dot read is from where the dot of that number was put
	double worst(const std::vector<cv::Point2f>& read, const std::vector<int>& number, int columns, const cv::Mat& r, const cv::Mat& t)
	{
		std::vector<cv::Point3f> put;
		for (int n : number) put.push_back({ (n % columns) * 25.f, (n / columns) * 25.f, 0 });
		std::vector<cv::Point2f> seen;
		cv::projectPoints(put, r, t, K, cv::Mat(), seen);
		double w = 0;
		for (size_t i = 0; i < seen.size(); i++) w = std::max(w, cv::norm(seen[i] - read[i]));
		return w;
	}
}

int main()
{
	const std::string wrong = "oc_board_wrong.png", good = "oc_board_good.png", left = "oc_board_l.png", right = "oc_board_r.png";
	{
		cv::imwrite(wrong, cv::Mat(100, 150, CV_8U, cv::Scalar(128)));
		cv::imwrite(good, photo(7, 5, (cv::Mat_<double>(3, 1) << .1, .2, 0), (cv::Mat_<double>(3, 1) << -75, -50, 600)));
		CameraCalibrator c(7, 5, 25, 0, 0, 7, 5);
		check(!c.addImagePair(wrong, wrong) && c.leftImageSize().area() == 0, "1. a pair without a board is refused, and says no size");
		check(!c.addImagePair(good, wrong) && c.leftImageSize().area() == 0, "1. nor does the good half of a refused pair");
		check(c.addImagePair(good, good) && c.leftImageSize() == cv::Size(800, 600) && c.rightImageSize() == cv::Size(800, 600),
			"1. the good pair after them is taken");
		cv::imwrite(wrong, photo(7, 5, (cv::Mat_<double>(3, 1) << .1, .2, 0), (cv::Mat_<double>(3, 1) << -75, -50, 600))(cv::Rect(0, 0, 798, 600)));
		check(!c.addImagePair(wrong, good) && c.pairCount() == 1, "1. and a good photograph of another size still refused");
		cv::imwrite(wrong, cv::Mat(100, 150, CV_8U, cv::Scalar(128)));
		CameraCalibrator one(7, 5, 25, 0, 0, 7, 5);
		check(!one.addImage(wrong) && one.addImage(good), "1. the same for one camera");
	}
	{
		int read = 0, off = 0;
		double most = 0;
		//all round in 15 degree steps, and finely where left and right used to differ
		std::vector<double> angles;
		for (int i = 0; i < 24; i++) angles.push_back(i * 15);
		for (int i = 0; i < 20; i++) angles.push_back(40 + i * 0.5);
		for (double angle : angles)
		{
			const cv::Mat Rl = turn(.15, .2, 0) * turn(0, 0, angle * CV_PI / 180), Rb = turn(0, .2, .05), Rr = Rb * Rl;
			const cv::Mat tl = -Rl * (cv::Mat_<double>(3, 1) << 75, 75, 0) + (cv::Mat_<double>(3, 1) << 0, 0, 700);
			const cv::Mat tr = Rb * tl + (cv::Mat_<double>(3, 1) << -140, 0, 10);
			cv::Mat rl, rr;
			cv::Rodrigues(Rl, rl);
			cv::Rodrigues(Rr, rr);
			cv::imwrite(left, photo(7, 7, rl, tl));
			cv::imwrite(right, photo(7, 7, rr, tr));
			CameraCalibrator c(7, 7, 25, 0, 0, 7, 7);
			if (!c.addImagePair(left, right)) continue;
			read++;
			const double w = std::max(worst(c.leftPoints(0), c.pairGridIndices(0), 7, rl, tl), worst(c.rightPoints(0), c.pairGridIndices(0), 7, rr, tr));
			most = std::max(most, w);
			if (w > 5) off++;
		}
		check(read == (int)angles.size() && off == 0, "2. a square board, " + std::to_string(read) + " of " + std::to_string(angles.size())
			+ " poses read, " + std::to_string(off) + " numbered wrongly, worst dot " + std::to_string(most) + " px off");
	}
	for (const std::string& f : { wrong, good, left, right }) std::remove(f.c_str());
	printf("%d failure(s)\n", failures);
	return failures == 0 ? 0 : 1;
}
