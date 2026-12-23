/*
 Local build-verification test for CameraCalibrator's dot-target detection,
 fork issues #3/#10.

 Generates synthetic dot-target images from a KNOWN ground-truth camera
 model (multiple poses, perspective-warped from a flat dot-grid texture
 with 3 donut-shaped marker dots) and verifies:
   1. detectDots() (exercised indirectly through addImage/addImagePair)
      recovers the correct number of grid points and correctly locates the
      3 donut markers (checked by the calibration converging at all --
      wrong marker identification scrambles the origin/axis assignment and
      produces an obviously-wrong or non-converging solve).
   2. calibrate()/calibrateStereo() recover the ground-truth camera
      parameters within the same tolerance calibration_smoke_test.cpp uses
      for the checkerboard path.

 Same scope note as calibration_smoke_test.cpp: pure perspective warp, zero
 lens distortion in the ground truth.
*/

#include <iostream>
#include <random>

#include "opencorr.h"

using namespace opencorr;
using namespace std;

//renders a synthetic dot-target image as seen by a pinhole camera: a
//num_fiducials_x x num_fiducials_y grid of filled black dots on white,
//dot_spacing units apart, with 3 dots replaced by donut markers (outer
//filled circle + inner hole) at the origin/x-axis-marker/y-axis-marker
//grid positions
static cv::Mat renderDotTarget(int num_fiducials_x, int num_fiducials_y, float dot_spacing,
	int origin_x, int origin_y, int origin_to_x_marker, int origin_to_y_marker,
	const cv::Mat& camera_matrix, const cv::Mat& rvec, const cv::Mat& tvec,
	int image_width, int image_height, bool lettering = false,
	cv::Point speck = cv::Point(-1, -1), cv::Point covered = cv::Point(-1, -1), bool wholly = false)
{
	const int px_per_dot = 200;
	const int margin_dots = 1;
	const int dot_radius = (int)(px_per_dot * 0.30f);
	const int hole_radius = (int)(px_per_dot * 0.13f);

	cv::Mat texture((num_fiducials_y + 2 * margin_dots) * px_per_dot, (num_fiducials_x + 2 * margin_dots) * px_per_dot,
		CV_8UC1, cv::Scalar(255));

	for (int r = 0; r < num_fiducials_y; r++)
	{
		for (int c = 0; c < num_fiducials_x; c++)
		{
			cv::Point center((c + margin_dots) * px_per_dot + px_per_dot / 2, (r + margin_dots) * px_per_dot + px_per_dot / 2);
			cv::circle(texture, center, dot_radius, cv::Scalar(0), cv::FILLED);

			bool is_origin = (c == origin_x && r == origin_y);
			bool is_x_marker = (c == origin_x + origin_to_x_marker - 1 && r == origin_y);
			bool is_y_marker = (c == origin_x && r == origin_y + origin_to_y_marker - 1);
			if (is_origin || is_x_marker || is_y_marker)
			{
				cv::circle(texture, center, hole_radius, cv::Scalar(255), cv::FILLED);
			}
		}
	}

	if (lettering)
	{
		//sixty strokes in the margin below the last row, clear of the dots
		const int top = (num_fiducials_y + margin_dots) * px_per_dot + px_per_dot / 2;
		for (int i = 0; i < 60; i++)
		{
			cv::Rect stroke(px_per_dot + (i % 30) * 40, top + (i / 30) * 60, 15, 40);
			cv::rectangle(texture, stroke, cv::Scalar(0), cv::FILLED);
		}
		//and forty-eight printed zeros above the first row: hollow, as the rings are
		for (int i = 0; i < 48; i++)
		{
			cv::rectangle(texture, cv::Rect(30 + (i % 24) * 72, 20 + (i / 24) * 95, 40, 70), cv::Scalar(0), 10);
		}
	}

	if (speck.x >= 0)
	{
		//a dot rubbed out, and a speck of dirt a fifth of a step from where it was
		cv::Point center((speck.x + margin_dots) * px_per_dot + px_per_dot / 2, (speck.y + margin_dots) * px_per_dot + px_per_dot / 2);
		cv::circle(texture, center, dot_radius + 2, cv::Scalar(255), cv::FILLED);
		cv::circle(texture, center + cv::Point(px_per_dot / 5, 0), dot_radius / 2, cv::Scalar(0), cv::FILLED);
	}

	if (covered.x >= 0)
	{
		//something light lies over a third of a dot, or all of it: a clip or a fingertip
		int from = wholly ? -dot_radius - 2 : dot_radius / 3;
		cv::Point corner((covered.x + margin_dots) * px_per_dot + px_per_dot / 2 + from, (covered.y + margin_dots) * px_per_dot);
		cv::rectangle(texture, cv::Rect(corner, cv::Size(dot_radius + 2 - from, px_per_dot)), cv::Scalar(255), cv::FILLED);
	}

	//map the ENTIRE texture onto the exact physical region it represents (same
	//full-bbox-mapping approach as calibration_smoke_test.cpp's renderCheckerboard():
	//a dot at grid (c,r) sits at texture pixel ((c+margin_dots)*px_per_dot + px_per_dot/2, ...)
	//and must map to world (c*dot_spacing, r*dot_spacing, 0)
	float edge = (margin_dots + 0.5f) * dot_spacing;
	vector<cv::Point3f> world_corners = {
		{-edge, -edge, 0.f},
		{(num_fiducials_x - 1) * dot_spacing + edge, -edge, 0.f},
		{(num_fiducials_x - 1) * dot_spacing + edge, (num_fiducials_y - 1) * dot_spacing + edge, 0.f},
		{-edge, (num_fiducials_y - 1) * dot_spacing + edge, 0.f}
	};
	vector<cv::Point2f> texture_corners = {
		{0.f, 0.f}, {(float)texture.cols, 0.f},
		{(float)texture.cols, (float)texture.rows}, {0.f, (float)texture.rows}
	};

	vector<cv::Point2f> projected;
	cv::Mat dist_zero = cv::Mat::zeros(1, 5, CV_64F);
	cv::projectPoints(world_corners, rvec, tvec, camera_matrix, dist_zero, projected);

	//Photographed at five times the size and averaged down, as each pixel of a camera
	//averages the light that falls on it. Sampled once per pixel the edges come out jagged,
	//which alone put the centers off by 0.06 px and hid what the finder can do.
	const int fine = 5;
	for (auto& p : projected)
	{
		p = p * (float)fine + cv::Point2f(0.5f * (fine - 1), 0.5f * (fine - 1));
	}
	cv::Mat homography = cv::getPerspectiveTransform(texture_corners, projected);
	cv::Mat large, image;
	cv::warpPerspective(texture, large, homography, cv::Size(image_width * fine, image_height * fine),
		cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(180));
	cv::resize(large, image, cv::Size(image_width, image_height), 0, 0, cv::INTER_AREA);

	return image;
}

int main()
{
	int failures = 0;

	int num_fiducials_x = 7, num_fiducials_y = 5;
	float dot_spacing = 25.f;
	int origin_x = 0, origin_y = 0;
	int origin_to_x_marker = num_fiducials_x; //x-axis marker at the far end of the row
	int origin_to_y_marker = num_fiducials_y; //y-axis marker at the far end of the column

	double gt_fx = 900.0, gt_fy = 900.0, gt_cx = 320.0, gt_cy = 240.0;
	cv::Mat gt_camera_matrix = (cv::Mat_<double>(3, 3) << gt_fx, 0, gt_cx, 0, gt_fy, gt_cy, 0, 0, 1);
	int image_width = 640, image_height = 480;

	std::mt19937 rng(7);
	std::uniform_real_distribution<float> tilt(-0.4f, 0.4f);
	std::uniform_real_distribution<float> in_plane_shift(-60.f, 60.f);

	//--- single-camera calibration ---
	cout << "=== Single-camera dot-target calibration ===" << endl;
	CameraCalibrator mono_calibrator(num_fiducials_x, num_fiducials_y, dot_spacing,
		origin_x, origin_y, origin_to_x_marker, origin_to_y_marker);

	int n_poses = 16;
	for (int i = 0; i < n_poses; i++)
	{
		float tx = in_plane_shift(rng), ty = in_plane_shift(rng), tz = 550.f + (i % 4) * 100.f;
		float rx = tilt(rng), ry = tilt(rng), rz = tilt(rng) * 0.5f;
		cv::Mat rvec = (cv::Mat_<double>(3, 1) << rx, ry, rz);
		cv::Mat tvec = (cv::Mat_<double>(3, 1) << tx - num_fiducials_x * dot_spacing / 2, ty - num_fiducials_y * dot_spacing / 2, tz);

		cv::Mat img = renderDotTarget(num_fiducials_x, num_fiducials_y, dot_spacing,
			origin_x, origin_y, origin_to_x_marker, origin_to_y_marker,
			gt_camera_matrix, rvec, tvec, image_width, image_height);
		string path = "/tmp/oc_dot_mono_" + to_string(i) + ".png";
		cv::imwrite(path, img);
		if (!mono_calibrator.addImage(path))
		{
			cout << "  warning: pose " << i << " not detected" << endl;
		}
	}

	cout << "  " << mono_calibrator.imageCount() << " / " << n_poses << " images used" << endl;

	Calibration mono_camera;
	bool mono_ok = false;
	float mono_rms = 0.f;
	try
	{
		mono_rms = mono_calibrator.calibrate(mono_camera);
		cout << "  RMS reprojection error: " << mono_rms << " px" << endl;
		cout << "  recovered fx=" << mono_camera.intrinsics.fx << " fy=" << mono_camera.intrinsics.fy
			<< " cx=" << mono_camera.intrinsics.cx << " cy=" << mono_camera.intrinsics.cy << endl;
		cout << "  ground truth fx=" << gt_fx << " fy=" << gt_fy << " cx=" << gt_cx << " cy=" << gt_cy << endl;

		mono_ok = mono_calibrator.imageCount() == n_poses
			&& mono_rms < 0.02f
			&& fabs(mono_camera.intrinsics.fx - gt_fx) < 1.0
			&& fabs(mono_camera.intrinsics.fy - gt_fy) < 1.0
			&& fabs(mono_camera.intrinsics.cx - gt_cx) < 1.0
			&& fabs(mono_camera.intrinsics.cy - gt_cy) < 1.0;
	}
	catch (const std::string& e)
	{
		cout << "  exception: " << e << endl;
	}
	cout << "  " << (mono_ok ? "PASS" : "FAIL") << endl;
	if (!mono_ok) failures++;

	//--- stereo calibration ---
	cout << endl << "=== Stereo dot-target calibration ===" << endl;
	CameraCalibrator stereo_calibrator(num_fiducials_x, num_fiducials_y, dot_spacing,
		origin_x, origin_y, origin_to_x_marker, origin_to_y_marker);

	cv::Mat r_rel = cv::Mat::eye(3, 3, CV_64F);
	cv::Mat t_rel = (cv::Mat_<double>(3, 1) << 120.0, 0.0, 0.0);

	for (int i = 0; i < n_poses; i++)
	{
		float tx = in_plane_shift(rng), ty = in_plane_shift(rng), tz = 550.f + (i % 4) * 100.f;
		float rx = tilt(rng), ry = tilt(rng), rz = tilt(rng) * 0.5f;
		cv::Mat rvec_l = (cv::Mat_<double>(3, 1) << rx, ry, rz);
		cv::Mat tvec_l = (cv::Mat_<double>(3, 1) << tx - num_fiducials_x * dot_spacing / 2, ty - num_fiducials_y * dot_spacing / 2, tz);

		cv::Mat R_l;
		cv::Rodrigues(rvec_l, R_l);
		cv::Mat R_r = r_rel * R_l;
		cv::Mat T_r = r_rel * tvec_l + t_rel;
		cv::Mat rvec_r;
		cv::Rodrigues(R_r, rvec_r);

		cv::Mat img_l = renderDotTarget(num_fiducials_x, num_fiducials_y, dot_spacing,
			origin_x, origin_y, origin_to_x_marker, origin_to_y_marker,
			gt_camera_matrix, rvec_l, tvec_l, image_width, image_height);
		cv::Mat img_r = renderDotTarget(num_fiducials_x, num_fiducials_y, dot_spacing,
			origin_x, origin_y, origin_to_x_marker, origin_to_y_marker,
			gt_camera_matrix, rvec_r, T_r, image_width, image_height);

		string path_l = "/tmp/oc_dot_stereo_l_" + to_string(i) + ".png";
		string path_r = "/tmp/oc_dot_stereo_r_" + to_string(i) + ".png";
		cv::imwrite(path_l, img_l);
		cv::imwrite(path_r, img_r);

		if (!stereo_calibrator.addImagePair(path_l, path_r))
		{
			cout << "  warning: pose " << i << " not detected in both views" << endl;
		}
	}

	cout << "  " << stereo_calibrator.pairCount() << " / " << n_poses << " pairs used" << endl;

	bool stereo_ok = false;
	try
	{
		Calibration left_camera, right_camera;
		CameraExtrinsics right_extrinsics;
		float stereo_rms = stereo_calibrator.calibrateStereo(left_camera, right_camera, right_extrinsics);
		cout << "  RMS reprojection error: " << stereo_rms << " px" << endl;
		cout << "  recovered baseline: tx=" << right_extrinsics.tx << " ty=" << right_extrinsics.ty << " tz=" << right_extrinsics.tz
			<< " (ground truth tx=120, ty=0, tz=0)" << endl;

		//two of the sixteen have a ring outside the right camera's picture
		stereo_ok = stereo_calibrator.pairCount() == n_poses - 2
			&& stereo_rms < 0.02f
			&& fabs(right_extrinsics.tx - 120.0) < 0.1
			&& fabs(right_extrinsics.ty) < 0.1
			&& fabs(right_extrinsics.tz) < 0.3;
	}
	catch (const std::string& e)
	{
		cout << "  exception: " << e << endl;
	}
	cout << "  " << (stereo_ok ? "PASS" : "FAIL") << endl;
	if (!stereo_ok) failures++;

	//--- a board with lettering on it ---
	//
	//A board carries its name and its lengths, and the strokes of those are dark marks too,
	//small and many. The finder ported from DICe took the mean size of all dark marks for the
	//size of a dot, so the strokes threw the dots out: 9 of 108 left on a real board drawing.
	cout << endl << "=== A board with lettering ===" << endl;
	for (float distance : { 1000.f, 1300.f })
	{
		cv::Mat rvec = (cv::Mat_<double>(3, 1) << 0.2, -0.25, 0.1);
		cv::Mat tvec = (cv::Mat_<double>(3, 1) << -75.0, -50.0, distance);
		cv::Mat img = renderDotTarget(num_fiducials_x, num_fiducials_y, dot_spacing,
			origin_x, origin_y, origin_to_x_marker, origin_to_y_marker,
			(cv::Mat_<double>(3, 3) << 1800, 0, 320, 0, 1800, 240, 0, 0, 1), rvec, tvec, image_width, image_height, true);
		string path = "/tmp/oc_dot_lettered.png";
		cv::imwrite(path, img);
		CameraCalibrator lettered(num_fiducials_x, num_fiducials_y, dot_spacing,
			origin_x, origin_y, origin_to_x_marker, origin_to_y_marker);
		bool ok = lettered.addImage(path);
		cout << "  " << (ok ? "PASS" : "FAIL") << ": found from " << distance << " away" << endl;
		if (!ok) failures++;
	}

	//--- every dot against where it truly is ---
	//
	//NEGATIVE CHECKS (2026-12-23), each a change to oc_camera_calibrator.cpp that turns a
	//check here or above red: the slant correction left out; a ring corrected as a solid dot;
	//the center taken of the outline, not of the darkness; counting along a row not required
	//to arrive at its ring; no half step where the first dot is missing; the walk's leftovers
	//not looked for; its steps not carried on from dot to dot; a dot of the wrong size kept.
	//NOT caught: the last look at where the other two rings ended up,
	//which the counting has settled by then.
	cout << endl << "=== Every dot against the truth ===" << endl;
	struct View
	{
		const char* what;
		cv::Vec3d turn, shift;
		double focal;
		cv::Point speck, covered;
		int dots; //to be found
		double within; //px
		bool wholly = false; //covered
	};
	const cv::Point nothing(-1, -1);
	for (const View& view : {
		View{ "seen square on", { 0, 0, 0 }, { -75, -50, 300 }, 900, nothing, nothing, 35, 0.01 },
		View{ "close and steep, steps halving across the board", { 0, 1.05, 0 }, { -37, -50, 285 }, 600, nothing, nothing, 35, 0.03 },
		View{ "close and steep, seen at a corner", { 0.6, -0.6, 0.8 }, { -10, -60, 260 }, 600, nothing, nothing, 35, 0.02 },
		View{ "a speck of dirt where a dot was", { 0.1, 0.1, 0.1 }, { -75, -50, 300 }, 900, cv::Point(3, 2), nothing, 34, 0.02 },
		View{ "a dot a third covered", { 0.1, 0.1, 0.1 }, { -75, -50, 300 }, 900, nothing, cv::Point(3, 2), 34, 0.02 },
		View{ "the dot beside the origin ring covered", { 0.1, 0.5, 0.1 }, { -70, -58, 340 }, 900, nothing, cv::Point(1, 0), 34, 0.02, true } })
	{
		cv::Mat camera = (cv::Mat_<double>(3, 3) << view.focal, 0, 320, 0, view.focal, 240, 0, 0, 1);
		string path = "/tmp/oc_dot_truth_" + to_string((int)view.focal) + to_string(view.dots) + (view.turn[0] > 0.5 ? "corner" : view.covered.x >= 0 ? "covered" : "") + ".png";
		cv::imwrite(path, renderDotTarget(num_fiducials_x, num_fiducials_y, dot_spacing, origin_x, origin_y,
			origin_to_x_marker, origin_to_y_marker, camera, cv::Mat(view.turn), cv::Mat(view.shift), image_width, image_height, false, view.speck, view.covered, view.wholly));
		CameraCalibrator one(num_fiducials_x, num_fiducials_y, dot_spacing, origin_x, origin_y, origin_to_x_marker, origin_to_y_marker);
		int found = 0;
		double worst = 0.0;
		if (one.addImage(path))
		{
			vector<cv::Point3f> board;
			for (int index : one.gridIndices(0))
			{
				board.push_back({ (index % num_fiducials_x) * dot_spacing, (index / num_fiducials_x) * dot_spacing, 0.f });
			}
			vector<cv::Point2f> truth;
			cv::projectPoints(board, view.turn, view.shift, camera, cv::Mat(), truth);
			found = (int)truth.size();
			for (int i = 0; i < found; i++)
			{
				worst = max(worst, cv::norm(truth[i] - one.imagePoints(0)[i]));
			}
		}
		bool ok = found == view.dots && worst < view.within;
		cout << "  " << (ok ? "PASS" : "FAIL") << ": " << view.what << ", " << found << " dots, worst " << worst << " px off" << endl;
		if (!ok) failures++;
	}

	//--- another board than the one described ---
	{
		//its third ring is a row further down than the description says
		CameraCalibrator other(num_fiducials_x, num_fiducials_y, dot_spacing, origin_x, origin_y, origin_to_x_marker, origin_to_y_marker - 1);
		cv::imwrite("/tmp/oc_dot_other.png", renderDotTarget(num_fiducials_x, num_fiducials_y, dot_spacing, origin_x, origin_y,
			origin_to_x_marker, origin_to_y_marker, gt_camera_matrix, cv::Mat(cv::Vec3d(0.1, 0.1, 0.1)),
			cv::Mat(cv::Vec3d(-75, -50, 300)), image_width, image_height));
		bool ok = !other.addImage("/tmp/oc_dot_other.png");
		cout << "  " << (ok ? "PASS" : "FAIL") << ": a board that is not the one described is refused" << endl;
		if (!ok) failures++;
	}

	cout << endl << (failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED") << " (" << failures << " failure(s))" << endl;

	return failures == 0 ? 0 : 1;
}
