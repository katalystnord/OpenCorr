//Smoke test for what CameraCalibrator says ABOUT a stereo calibration: the error of each
//photograph, a photograph left out, the check on one the calculation never saw, and how
//far each number can be trusted.
//
//Works on dot positions calculated from two known cameras with noise added, so that what
//is tested is the calculation and not the finding of the dots (dot_target_smoke_test.cpp).
//
//Why it matters: the overall error does not tell a bad calibration from a good one. Eight
//photographs of a board held flat gave the same 0.006 px as twelve tilted ones, and focal
//lengths 2 per cent wrong. The uncertainties do tell, and the first check here holds them
//to the spread that really occurs.
//
//NEGATIVE CHECKS: listed at the end of this file.

#include "opencorr.h"

#include <cmath>
#include <future>
#include <iostream>
#include <random>

using namespace opencorr;
using namespace std;

namespace
{
	const int columns = 12, rows = 9;
	const cv::Size size_left(1224, 1024), size_right(1280, 960);

	struct Rig
	{
		cv::Matx33d left{ 2400, 0, 618.3, 0, 2395, 505.1, 0, 0, 1 };
		cv::Matx33d right{ 2430, 0, 640.7, 0, 2433, 470.4, 0, 0, 1 };
		cv::Vec<double, 5> lens_left{ -0.12, 0.08, 0.0004, -0.0003, 0 };
		cv::Vec<double, 5> lens_right{ -0.10, 0.05, -0.0002, 0.0005, 0 };
		cv::Vec3d turn{ 0.004, 0.29, -0.006 }, shift{ -118, 1.5, 14 };
	} rig;

	struct Photos
	{
		int pairs = 12;
		double tilt = 0.6; //radians, the most in each direction
		double noise = 0.02; //px
		double spacing_x = 10, spacing_y = 10; //of the board that was photographed
		int spoiled = -1; //pair whose dots are pushed 1 px apart in the right picture
		int seed = 1;
		int poses = 7; //how the board was held
	};

	void photograph(CameraCalibrator& calibrator, const Photos& photos)
	{
		mt19937 poses(photos.poses), noise(photos.seed);
		uniform_real_distribution<double> any(-1, 1);
		normal_distribution<double> off(0, photos.noise);
		cv::Matx33d R;
		cv::Rodrigues(rig.turn, R);
		for (int p = 0; p < photos.pairs; p++)
		{
			const cv::Vec3d turn(photos.tilt * any(poses), photos.tilt * any(poses), 0.35 * any(poses));
			const cv::Vec3d place(25 * any(poses), 20 * any(poses), 400 + 40 * any(poses));
			cv::Matx33d board;
			cv::Rodrigues(turn, board);
			const cv::Vec3d shift = place - board * cv::Vec3d(55, 40, 0);
			vector<cv::Point3f> dots;
			vector<int> indices;
			for (int i = 0; i < columns * rows; i++)
			{
				dots.push_back(cv::Point3f(float(i % columns * photos.spacing_x), float(i / columns * photos.spacing_y), 0));
				indices.push_back(i);
			}
			cv::Vec3d turn_right;
			cv::Rodrigues(R * board, turn_right);
			vector<cv::Point2f> left, right;
			cv::projectPoints(dots, turn, shift, rig.left, rig.lens_left, left);
			cv::projectPoints(dots, turn_right, R * shift + rig.shift, rig.right, rig.lens_right, right);
			for (int i = 0; i < columns * rows; i++)
			{
				left[i] += cv::Point2f(float(off(noise)), float(off(noise)));
				right[i] += cv::Point2f(float(off(noise)), float(off(noise)));
				if (p == photos.spoiled)
				{
					right[i].x += i % 2 ? 1.f : -1.f;
				}
			}
			calibrator.addPairPoints(left, right, indices, size_left, size_right);
		}
	}

	CameraCalibrator make()
	{
		return CameraCalibrator(columns, rows, 10.f, 1, 1, 10, 7);
	}

	int failures = 0;
	void check(bool ok, const string& what)
	{
		cout << "  " << (ok ? "PASS" : "FAIL") << ": " << what << endl;
		failures += ok ? 0 : 1;
	}
}

int main()
{
	cout << "=== The stated uncertainty is the spread that occurs ===" << endl;
	double focal_said[2];
	for (int flat = 0; flat < 2; flat++)
	{
		const int repeats = 40;
		//left focal length, left center, right focal length, baseline, turn about y
		vector<vector<double>> got(6), said(6);
		vector<future<vector<pair<double, double>>>> runs;
		for (int k = 0; k < repeats; k++)
		{
			runs.push_back(async(launch::async, [flat, k]
			{
				CameraCalibrator calibrator = make();
				Photos photos;
				photos.tilt = flat ? 0.08 : 0.6;
				photos.seed = 100 + k;
				photograph(calibrator, photos);
				Calibration l, r;
				CameraExtrinsics between;
				calibrator.calibrateStereo(l, r, between);
				const StereoUncertainty& u = calibrator.uncertainty();
				return vector<pair<double, double>>{ { l.intrinsics.fx, u.left.fx }, { l.intrinsics.cx, u.left.cx },
					{ r.intrinsics.fy, u.right.fy }, { between.tx, u.right_extrinsics.tx },
					{ between.tz, u.right_extrinsics.tz }, { between.ry, u.right_extrinsics.ry } };
			}));
			if (k % 5 == 4) //five at a time
			{
				for (int i = k - 4; i < k; i++)
				{
					runs[i].wait();
				}
			}
		}
		for (auto& run : runs)
		{
			const auto numbers = run.get();
			for (int i = 0; i < 6; i++)
			{
				got[i].push_back(numbers[i].first);
				said[i].push_back(numbers[i].second);
			}
		}
		const char* names[] = { "left fx", "left cx", "right fy", "right tx", "right tz", "right ry" };
		for (int i = 0; i < 6; i++)
		{
			cv::Scalar mean, spread;
			cv::meanStdDev(got[i], mean, spread);
			const double stated = cv::mean(said[i])[0];
			if (i == 0)
			{
				focal_said[flat] = stated;
			}
			//forty repeats give the spread to about 11 per cent
			check(stated > 0.65 * spread[0] && stated < 1.5 * spread[0], string(flat ? "flat board, " : "tilted board, ") + names[i]
				+ ": stated " + to_string(stated) + ", spread " + to_string(spread[0]));
		}
	}
	check(focal_said[1] > 10 * focal_said[0], "a board held flat states a much larger uncertainty");

	//cv::stereoCalibrate() gives up on these long before the end: a left focal length of 2447
	//to 2810 for a true 2400, with an error too small to raise a doubt.
	cout << endl << "=== The calculation goes on until it has arrived ===" << endl;
	for (double tilt : { 0.05, 0.026 })
	{
		CameraCalibrator calibrator = make();
		Photos photos;
		photos.pairs = 8;
		photos.tilt = tilt;
		photos.noise = 0;
		photograph(calibrator, photos);
		Calibration l, r;
		CameraExtrinsics between;
		const float rms = calibrator.calibrateStereo(l, r, between);
		check(fabs(l.intrinsics.fx - 2400) < 0.5 && fabs(between.tz - 14) < 0.01, "exact points of a board within "
			+ to_string(tilt) + " of flat give the exact cameras: " + to_string(l.intrinsics.fx) + ", " + to_string(rms) + " px");
	}

	//Never wrong and sure of it at once. A weaker rule for having arrived (a step that gains
	//almost nothing) gave 2875 +- 14 here.
	for (int poses = 7; poses < 11; poses++)
	{
		CameraCalibrator calibrator = make();
		Photos photos;
		photos.pairs = 8;
		photos.tilt = 0.01;
		photos.noise = 0.0045;
		photos.poses = poses;
		photograph(calibrator, photos);
		Calibration l, r;
		CameraExtrinsics between;
		calibrator.calibrateStereo(l, r, between);
		const float said = calibrator.uncertainty().left.fx;
		check(fabs(l.intrinsics.fx - 2400) < 4 * said && said > 3, "a board within 0.6 degrees of flat, " + to_string(l.intrinsics.fx) + " +- " + to_string(said));
	}

	cout << endl << "=== One bad photograph ===" << endl;
	{
		CameraCalibrator calibrator = make();
		Photos photos;
		photos.spoiled = 4;
		photograph(calibrator, photos);
		Calibration l, r;
		CameraExtrinsics between;
		calibrator.calibrateStereo(l, r, between);
		int worst = 0;
		for (int p = 0; p < calibrator.pairCount(); p++)
		{
			const PairResult& now = calibrator.pairResult(p);
			const PairResult& most = calibrator.pairResult(worst);
			if (hypot(now.left_error, now.right_error) > hypot(most.left_error, most.right_error))
			{
				worst = p;
			}
		}
		check(worst == 4, "has the largest error of all pairs");

		calibrator.usePair(4, false);
		const float rms = calibrator.calibrateStereo(l, r, between);
		check(rms < 0.03, "left out, the others agree again: " + to_string(rms) + " px");
		check(calibrator.pairResult(4).right_error > 0.5 && !calibrator.pairResult(4).used, "and it is still reported as the one that does not fit");
		check(calibrator.pairResult(3).right_error < 0.04 && calibrator.pairResult(3).used, "while the others are reported as fitting");
		check(calibrator.epipolarResiduals().size() == 12, "every pair keeps its place in the list");
	}

	cout << endl << "=== A photograph the calculation never saw ===" << endl;
	{
		CameraCalibrator calibrator = make();
		photograph(calibrator, Photos());
		calibrator.usePair(11, false);
		Calibration l, r;
		CameraExtrinsics between;
		calibrator.calibrateStereo(l, r, between);
		const PairResult& unseen = calibrator.pairResult(11);
		check(unseen.points == columns * rows, "is measured");
		check(fabs(unseen.board_scale - 1) < 2e-4, "gives the board its size: " + to_string(unseen.board_scale));
		check(unseen.board_error > 0 && unseen.board_error < 0.05, "and its shape, in the board's own units: " + to_string(unseen.board_error));
		check(unseen.left_error < 0.03 && unseen.right_error < 0.04, "and fits both pictures");

		//a board one per cent larger, shown to cameras that know the first one
		Photos larger;
		larger.pairs = 1;
		larger.spacing_x = larger.spacing_y = 10.1;
		photograph(calibrator, larger);
		calibrator.usePair(12, false);
		calibrator.calibrateStereo(l, r, between);
		check(fabs(calibrator.pairResult(12).board_scale - 1.01) < 2e-4, "tells a board of another size: "
			+ to_string(calibrator.pairResult(12).board_scale));
	}

	cout << endl << "=== A board that came out longer one way ===" << endl;
	{
		Photos photos;
		photos.spacing_x = 10.05; //a printer's half per cent
		CameraCalibrator told = make(), not_told = make();
		photograph(told, photos);
		photograph(not_told, photos);
		told.setSpacing(10.05f, 10.f);
		Calibration l, r;
		CameraExtrinsics between;
		const float good = told.calibrateStereo(l, r, between);
		check(fabs(between.tx + 118) < 0.05, "measured and said, the cameras come out right: " + to_string(between.tx));
		const float bad = not_told.calibrateStereo(l, r, between);
		check(bad > 1.5 * good, "not said, the photographs do not fit: " + to_string(bad) + " against " + to_string(good) + " px");
	}

	cout << endl << "=== What cannot be done is said ===" << endl;
	{
		CameraCalibrator calibrator = make();
		Photos photos;
		photos.pairs = 3;
		photograph(calibrator, photos);
		calibrator.usePair(0, false);
		calibrator.usePair(1, false);
		Calibration l, r;
		CameraExtrinsics between;
		bool refused = false;
		try
		{
			calibrator.calibrateStereo(l, r, between);
		}
		catch (const string&)
		{
			refused = true;
		}
		check(refused, "one pair left in use is refused");
		const bool added = calibrator.addImagePair("/no/such/left.png", "/no/such/right.png");
		check(!added && calibrator.lastProblem().find("left.png") != string::npos,
			"a picture that cannot be read is named: " + calibrator.lastProblem());
	}

	cout << endl << (failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED") << " (" << failures << " failure(s))" << endl;
	return failures == 0 ? 0 : 1;
}

//NEGATIVE CHECKS (2026-12-23), each a change to oc_camera_calibrator.cpp that turned a check
//above red: no refinement after cv::stereoCalibrate(); the positions not left to settle after
//a step; arrived as soon as a step gains almost nothing; a pair left out used all the same;
//one spacing for both directions; the freedom of the board's own position not taken out of
//the uncertainty; the size of the board not measured; the left picture's problem lost behind
//the right one's. NOT caught: the uncertainty of a fit that ran out of rounds stated as if
//it had arrived, for want of photographs that do this whichever way the numbers are rounded.
