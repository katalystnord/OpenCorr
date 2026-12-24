/*
 * This file is part of OpenCorr, an open source C++ library for
 * study and development of 2D, 3D/stereo and volumetric
 * digital image correlation.
 *
 * Copyright (C) 2021-2025, Zhenyu Jiang <zhenyujiang@scut.edu.cn>
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one from http://mozilla.org/MPL/2.0/.
 *
 * More information about OpenCorr can be found at https://www.opencorr.org/
 */

/*
 * Portions of this file are ported from DICe (dicengine/dice), BSD-3-Clause.
 * See THIRD-PARTY-LICENSES.md for the required copyright notice, list of
 * conditions, and disclaimer.
 */

#pragma once

#ifndef _CAMERA_CALIBRATOR_H_
#define _CAMERA_CALIBRATOR_H_

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "oc_calibration.h"
#include "oc_image.h"

namespace opencorr
{
	//Solves for camera intrinsics/extrinsics from checkerboard target images
	//and populates OpenCorr's existing Calibration class -- OpenCorr's own
	//Calibration only consumes already-known parameters (matrix construction,
	//distort/undistort), it has no solve step at all. This wraps cv::
	//calibrateCamera/stereoCalibrate (both already reachable through
	//OpenCorr's existing OpenCV dependency) plus the stereo calibration-
	//quality metric from DICe::Calibration::calibrate() (dicengine/dice,
	//DICe_Calibration.cpp, BSD-3-Clause): the epipolar-constraint residual
	//m2^T*F*m1 averaged per image pair, which is a genuinely different
	//failure-mode signal than the overall RMS reprojection error -- a pair
	//can have a low RMS while still being poorly conditioned for triangulation
	//in one region of the image, and the per-pair epipolar residual surfaces
	//that where a single aggregate RMS number does not.
	//
	//Scope note: covers checkerboard targets (cv::findChessboardCorners) and
	//dot targets with 3 "donut" marker dots for axis/origin determination. The target is
	//DICe's (DICe::Calibration::extract_dot_target_points(), dicengine/dice, BSD-3-Clause);
	//how it is found was ported from there too, and replaced 2026-12-23: that finder lost the
	//board to its own lettering and to noise, and put the dots 0.07 px off where this one
	//puts them within 0.01 (dot_target_smoke_test.cpp). Unlike checkerboard detection (all-or-nothing: every internal
	//corner or none), dot-target detection is inherently partial -- individual
	//dots can be missed to lighting/occlusion -- so each detected image/pair
	//carries its own subset of object_points_template rather than assuming the
	//full grid, mirroring DICe's own per-image "common point" handling.
	//
	//Known limitation -- checkerboard corner-order ambiguity: cv::findChessboardCorners
	//locates the internal-corner GRID GEOMETRY only; it has no notion of which physical
	//corner of the board is "first," so its returned order can be consistent with either
	//of the board's two 180-degree-rotated readings, board-pose-dependently, with no
	//signal in the returned data to tell which one actually happened. A plain checkerboard
	//provides no marking to resolve this (this is exactly why dot targets carry the 3
	//donut markers -- axis/origin determination a plain checkerboard structurally cannot
	//do). DICe's own equivalent code (opencv_checkerboard_targets(),
	//DICe_OpenCVServerUtils.cpp) has this same gap, unaddressed. A heuristic "assume the
	//board is held upright" correction was considered and rejected: this class's own
	//calibration quality depends on genuine POSE DIVERSITY across images (tilted, not just
	//frontal, views -- see calibration_smoke_test.cpp's own tilt distribution), which is
	//exactly the condition under which an "upright" assumption is least reliable, so a
	//heuristic here would trade a known, visible gap for an occasional silent wrong-flip
	//that's much harder to diagnose after the fact. If this becomes a real blocker,
	//the fix is a target-level one (an asymmetric marking on the checkerboard itself, or
	//preferring the dot-target path, which already solves this), not a per-frame guess.

	enum class CalibrationTargetType
	{
		CHECKER_BOARD,
		DOT_TARGET //black dots on white background, 3 donut markers mark origin/x-axis/y-axis
	};

	//One photographed pair against a stereo calibration, whether the calibration used it or not.
	//For a pair left out this is a check the calculation could not have fitted itself to.
	struct PairResult
	{
		bool used = true;
		int points = 0; //dots or corners found in both pictures
		float left_error = 0.f, right_error = 0.f; //rms distance, in px, from where the calibration puts them
		cv::Vec3d turn, shift; //of the board against the left camera (Rodrigues vector, translation)
		float board_scale = 0.f; //size of the board as measured by the two cameras, over its true size
		float board_error = 0.f; //rms distance of its points from where they are on the board, in the board's unit
	};

	//One standard deviation of every number of a stereo calibration, from how well the
	//photographs determine it and how far they disagree. Of what the photographs cannot show
	//it says nothing: a board that is bent or of another size than stated. Infinite where the
	//photographs do not determine a number at all.
	struct StereoUncertainty
	{
		CameraIntrinsics left{}, right{};
		CameraExtrinsics right_extrinsics{};
	};

	class CameraCalibrator
	{
	public:
		CameraCalibrator(int board_width, int board_height, float square_size);

		//dot-target constructor. origin_x/origin_y is the grid index (0-based) of the
		//origin marker dot; num_fiducials_origin_to_x/y_marker is the number of grid
		//points (inclusive) from the origin marker to the x-axis/y-axis marker dot along
		//each axis -- mirrors DICe's origin_loc_x_/origin_loc_y_/
		//num_fiducials_origin_to_x_marker_/num_fiducials_origin_to_y_marker_
		CameraCalibrator(int num_fiducials_x, int num_fiducials_y, float dot_spacing,
			int origin_x, int origin_y, int num_fiducials_origin_to_x_marker, int num_fiducials_origin_to_y_marker);

		~CameraCalibrator();

		//for a board that came out larger or smaller than drawn, and not by the same amount
		//in both directions, as printers do. Counts for everything calculated from here on.
		void setSpacing(float spacing_x, float spacing_y);

		//why the last image or pair was not added; empty when it was
		const std::string& lastProblem() const;

		//detect the calibration target in a single image; returns true on success.
		//failed images are simply not added (not counted as an error) -- mirrors
		//DICe's own "exclude the image and continue" behavior in extract_checkerboard_intersections()
		//and extract_dot_target_points()
		bool addImage(const std::string& image_path);
		int imageCount() const;

		//what was found in an added image: where each point is in the picture, and which point
		//of the target it is (= row*board_width + col), in the same order. For showing a
		//user what was read. Throws for an image that was never added.
		const std::vector<cv::Point2f>& imagePoints(int image) const;
		const std::vector<int>& gridIndices(int image) const;

		//run single-camera calibration on all successfully-added images;
		//fills camera.intrinsics and updates its matrices; returns the RMS reprojection error
		float calibrate(Calibration& camera);

		//detect the calibration target in a left/right image pair; returns true only if
		//found in both, and (for dot targets) at least one point is common to both images
		//
		//Left and right each find the board on their own. The numbering of a dot target is
		//accepted only where counting dot by dot from the origin ring arrives at the other
		//two rings in the places the board has them, so the two views cannot number the
		//same dot differently.
		bool addImagePair(const std::string& left_image_path, const std::string& right_image_path);
		int pairCount() const;

		//a pair whose points were found some other way: the same points, in the same order, in
		//both pictures, with their grid indices (= row*board_width + col)
		bool addPairPoints(const std::vector<cv::Point2f>& left_points, const std::vector<cv::Point2f>& right_points,
			const std::vector<int>& grid_indices, cv::Size left_size, cv::Size right_size);

		//leaves a pair out of the next calibration, or takes it back in. It is still reported
		//on by pairResult(), which is how a calibration is checked.
		void usePair(int pair, bool use);

		//what was found in both pictures of an added pair, all three in the same order
		const std::vector<cv::Point2f>& leftPoints(int pair) const;
		const std::vector<cv::Point2f>& rightPoints(int pair) const;
		const std::vector<int>& pairGridIndices(int pair) const;

		//of the pictures in the pairs; empty before the first
		cv::Size leftImageSize() const { return left_image_size; }
		cv::Size rightImageSize() const { return right_image_size; }

		//run stereo calibration on all successfully-added pairs; fills left/right camera
		//intrinsics (left_camera's extrinsics are left at the identity/origin -- the world
		//origin is defined at the left camera, matching the convention right_extrinsics
		//is expressed relative to) and right_extrinsics (right camera's pose relative to
		//the left camera); also computes the per-pair epipolar residuals (see below);
		//returns the overall RMS reprojection error
		float calibrateStereo(Calibration& left_camera, Calibration& right_camera, CameraExtrinsics& right_extrinsics);

		//one entry per successfully-added stereo pair (same order as addImagePair calls),
		//average |m2^T F m1| over that pair's corner correspondences -- only populated
		//after calibrateStereo() has been called
		const std::vector<float>& epipolarResiduals() const;

		//both after calibrateStereo()
		const PairResult& pairResult(int pair) const;
		const StereoUncertainty& uncertainty() const;

	private:
		CalibrationTargetType target_type = CalibrationTargetType::CHECKER_BOARD;

		int board_width, board_height; //checkerboard: internal corners along each dimension; dot target: fiducials along each dimension
		float square_size; //checkerboard: square size; dot target: dot spacing -- physical units, whatever unit the caller wants results expressed in
		std::vector<cv::Point3f> object_points_template; //3D target points in target coordinates (z=0), row-major (index = row*board_width + col)

		//dot-target-only parameters, mirroring DICe's origin_loc_x_/origin_loc_y_/
		//num_fiducials_origin_to_x_marker_/num_fiducials_origin_to_y_marker_
		int dot_origin_x = 0, dot_origin_y = 0;
		int dot_origin_to_x_marker = 0, dot_origin_to_y_marker = 0;

		//tracked per detection context, not one shared size: addImage() (mono) and the
		//left/right sides of addImagePair() (stereo) can each legitimately have their own
		//resolution (a genuinely mismatched-resolution stereo rig is a real setup, e.g. a
		//high-res color + lower-res IR pair) -- a single shared size previously rejected
		//every image on whichever side didn't happen to match the very first image seen
		//across ALL of them, mono or stereo, left or right
		cv::Size mono_image_size, left_image_size, right_image_size;
		bool mono_image_size_set = false, left_image_size_set = false, right_image_size_set = false;

		//each image/pair keeps its own subset of object_points_template (grid_indices
		//identify which template entries a detection's points correspond to) -- for
		//checkerboard this subset is always the full grid in order, for dot targets
		//it is whatever subset was actually detected
		std::vector<std::vector<cv::Point2f>> mono_image_points;
		std::vector<std::vector<int>> mono_grid_indices;
		std::vector<std::vector<cv::Point2f>> stereo_left_points;
		std::vector<std::vector<cv::Point2f>> stereo_right_points;
		std::vector<std::vector<int>> stereo_grid_indices;

		std::vector<char> pair_used;

		std::vector<float> epipolar_residuals;
		std::vector<PairResult> pair_results;
		StereoUncertainty stereo_uncertainty;
		std::string last_problem;

		//keeps the reason, prints it as this class always has, and returns false
		bool refuse(const std::string& why);

		//size/size_set: the caller's own per-context size state (mono/left/right above),
		//passed by reference so this can check/update whichever one applies
		bool detectCorners(const std::string& image_path, std::vector<cv::Point2f>& corners, cv::Size& size, bool& size_set);

		//detects a dot target; dots[k] is the image position of the grid point at
		//flattened index grid_indices[k] (= row*board_width + col) in object_points_template,
		//including the 3 donut marker dots at their known grid indices. Returns false
		//(without throwing) if the target, or the 3 donut markers specifically, aren't found.
		bool detectDots(const std::string& image_path, std::vector<cv::Point2f>& dots, std::vector<int>& grid_indices, cv::Size& size, bool& size_set);

		//loads image_path (grayscale) and checks/sets size; shared by detectCorners/detectDots
		bool loadAndCheckSize(const std::string& image_path, cv::Mat& img, cv::Size& size, bool& size_set);

		//fills pair_results, for the pairs left out as well
		void comparePairs(const cv::Mat& matrix_l, const cv::Mat& dist_l, const cv::Mat& matrix_r, const cv::Mat& dist_r,
			const cv::Mat& turn_between, const cv::Mat& shift_between, const std::vector<cv::Mat>& turns, const std::vector<cv::Mat>& shifts);

		//takes a stereo calibration to the best fit there is, and says how well it is determined;
		//returns the rms error
		static double refineStereo(const std::vector<std::vector<cv::Point3f>>& object_points,
			const std::vector<std::vector<cv::Point2f>>& left_points, const std::vector<std::vector<cv::Point2f>>& right_points,
			cv::Mat& matrix_l, cv::Mat& dist_l, cv::Mat& matrix_r, cv::Mat& dist_r,
			cv::Mat& turn_between, cv::Mat& shift_between, std::vector<cv::Mat>& turns, std::vector<cv::Mat>& shifts, StereoUncertainty& uncertainty);

		static void fillIntrinsics(const cv::Mat& camera_matrix, const cv::Mat& dist_coeffs, CameraIntrinsics& intrinsics);

		//builds the object-point subset for a detection given its grid_indices
		std::vector<cv::Point3f> objectPointsFor(const std::vector<int>& grid_indices) const;
	};

}//namespace opencorr

#endif //_CAMERA_CALIBRATOR_H_
