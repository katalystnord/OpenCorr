/*
 * Opening a graphics device from C++ and handing it work in pieces: what device.py does, without Python.
 *
 * The library (wgpu-native, MIT or Apache-2.0) is looked for when a device is asked for, never linked: a
 * computer without it, or without a device, says why and goes on with the CPU engine.
 */
#ifndef _WEBGPU_DEVICE_H_
#define _WEBGPU_DEVICE_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace opencorr
{
	class ComputeDevice
	{
	public:
		//"software" opens Mesa's software driver and leaves every card shut; otherwise the first device whose
		//name holds `name`. Empty if there is none, with the reason in `why`.
		static std::unique_ptr<ComputeDevice> open(const std::string& name, std::string& why, const std::string& library = "");
		~ComputeDevice();

		std::string name() const;
		uint64_t largestBuffer() const;

		//One shader whose first binding is its parameters, the last buffer read and written, those between read.
		//false with `why` if the shader does not compile or a buffer is too large.
		bool prepare(const std::string& wgsl, size_t params_size, std::string& why);

		struct Buffer
		{
			const void* data;
			size_t size;
		};

		//Runs `count` points, `per_group` to a workgroup, in pieces of about 0.1 s that start at `batch`.
		//`params_for` writes the parameters for points first .. first + n. The last buffer comes back in `out`.
		bool run(const std::vector<Buffer>& buffers, void* out, uint32_t count, uint32_t per_group, uint32_t batch,
			const std::function<const void* (uint32_t first, uint32_t n)>& params_for, std::string& why);

		double longestPiece() const; //seconds, of the last run

	private:
		ComputeDevice();
		struct Parts;
		std::unique_ptr<Parts> parts;
	};
}

#endif //_WEBGPU_DEVICE_H_
