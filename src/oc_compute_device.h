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

#pragma once

#ifndef _COMPUTE_DEVICE_H_
#define _COMPUTE_DEVICE_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace opencorr
{
	//A graphics card, or another device that WebGPU reaches, and work handed to it in pieces.
	//
	//The library, wgpu-native (MIT or Apache-2.0), is looked for when a device is asked for and never
	//linked: a computer without it, or without a card, says why and goes on with the CPU. Nothing
	//here is touched unless open() is called.
	//
	//For one thread at a time.
	class ComputeDevice
	{
	public:
		//`name`: a part of the device's own; empty for the best card there is; "software" for Mesa's
		//software driver, which leaves every card shut. ⚑ That one sets the environment of the whole
		//program, so it is for tests. `library`: where wgpu-native is; empty for wherever
		//the system looks. Empty if there is none, with the reason in `why`.
		static std::unique_ptr<ComputeDevice> open(const std::string& name, std::string& why, const std::string& library = "");
		~ComputeDevice();

		std::string name() const;
		uint64_t largestBuffer() const;

		//One shader whose first binding is its parameters, then what hold() was given, then the points.
		//Asked for the one it has, it does nothing.
		bool prepare(const std::string& wgsl, size_t params_size, std::string& why);

		struct Buffer
		{
			const void* data;
			size_t size; //a multiple of 4
		};

		//What the shader only reads, kept on the device until the next time.
		bool hold(const std::vector<Buffer>& buffers, std::string& why);

		//Runs `count` points, `per_group` to a workgroup, in pieces of about 0.1 s so that a desktop on the
		//same card is not held up; how large a piece may be is remembered. `params_for` gives the
		//parameters of points first .. first + n. `points` is replaced by the answers, or left alone on false.
		bool run(void* points, size_t size, uint32_t count, uint32_t per_group,
			const std::function<const void* (uint32_t first, uint32_t n)>& params_for, std::string& why);

		double longestPiece() const; //seconds, of the last run

	private:
		ComputeDevice();
		struct Parts;
		std::unique_ptr<Parts> parts;
	};

}//namespace opencorr

#endif //_COMPUTE_DEVICE_H_
