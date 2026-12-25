/*
 Local build-verification test for SIFT2D's two halves, find() and match().

 The search of match() runs in blocks on every core, and compute() detects and
 describes in one call. Neither may change a match, so the reference here is the
 plain way: detect(), compute(), cv::FlannBasedMatcher and the ratio test.

 Broken on purpose (2026-12-24), each one noticed: the ratio left out, squared
 distances compared, the second nearest taken, and either guard for an image
 with nothing to match removed, which aborts.
*/

#include <iostream>

#include <opencv2/features2d.hpp>

#include "opencorr.h"

using namespace opencorr;
using namespace std;

static int failures = 0;

static void check(bool ok, const string& what)
{
	cout << "  " << (ok ? "PASS" : "FAIL") << ": " << what << endl;
	if (!ok) failures++;
}

static bool same(const vector<Point2D>& a, const vector<Point2D>& b)
{
	if (a.size() != b.size()) return false;
	for (size_t i = 0; i < a.size(); i++)
		if (a[i].x != b[i].x || a[i].y != b[i].y) return false;
	return true;
}

int main()
{
	omp_set_num_threads(4);
	Image2D ref_img("examples/2d_dic/oht_cfrp_0.bmp");
	Image2D tar_img("examples/2d_dic/oht_cfrp_4.bmp");

	//the plain way
	vector<cv::KeyPoint> ref_kp, tar_kp;
	cv::Mat ref_descriptor, tar_descriptor;
	cv::Ptr<cv::SIFT> sift = cv::SIFT::create(0, 3, 0.04f, 10.f, 1.6f);
	sift->detect(ref_img.cv_mat, ref_kp);
	sift->compute(ref_img.cv_mat, ref_kp, ref_descriptor);
	sift->detect(tar_img.cv_mat, tar_kp);
	sift->compute(tar_img.cv_mat, tar_kp, tar_descriptor);
	vector<vector<cv::DMatch>> pairs;
	cv::setRNGSeed(1);
	cv::FlannBasedMatcher().knnMatch(ref_descriptor, tar_descriptor, pairs, 2);
	vector<Point2D> ref_plain, tar_plain;
	for (size_t i = 0; i < pairs.size(); i++)
	{
		if (pairs[i].size() != 2 || !(pairs[i][0].distance < 0.8f * pairs[i][1].distance)) continue;
		ref_plain.push_back(Point2D(ref_kp[i].pt.x, ref_kp[i].pt.y));
		tar_plain.push_back(Point2D(tar_kp[pairs[i][0].trainIdx].pt.x, tar_kp[pairs[i][0].trainIdx].pt.y));
	}
	cout << "  " << ref_kp.size() << " features, " << ref_plain.size() << " matched the plain way" << endl;
	check(ref_plain.size() > 1000, "there is something to compare");

	SIFT2D whole;
	whole.setImages(ref_img, tar_img);
	whole.prepare();
	cv::setRNGSeed(1);
	whole.compute();
	check(same(whole.ref_matched_kp, ref_plain) && same(whole.tar_matched_kp, tar_plain),
		"compute() gives every match of the plain way, in its order");

	SIFT2D halves;
	SiftFeatures2D ref, tar;
	halves.find(ref_img.cv_mat, ref);
	halves.find(tar_img.cv_mat, tar);
	halves.match(ref, ref); //another use of the same features first
	cv::setRNGSeed(1);
	halves.match(ref, tar);
	check(same(halves.ref_matched_kp, ref_plain) && same(halves.tar_matched_kp, tar_plain),
		"features found once and used twice give the same matches");

	//nothing to match is no matches, not an abort
	SiftFeatures2D none, single;
	halves.find(cv::Mat(), none);
	halves.match(ref, none);
	check(halves.ref_matched_kp.empty(), "no matches in an empty image");
	halves.match(none, tar);
	check(halves.ref_matched_kp.empty(), "no matches from an empty image");
	single.keypoints.assign(1, tar.keypoints[0]);
	single.descriptors = tar.descriptors.rowRange(0, 1).clone();
	halves.match(ref, single);
	check(halves.ref_matched_kp.empty() && halves.tar_matched_kp.empty(), "no matches in an image with one feature");

	cout << (failures == 0 ? "ALL PASS" : "FAILED") << endl;
	return failures;
}
