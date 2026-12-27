#include "device.h"

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace opencorr
{
	namespace
	{
//Every function used, by its name in the library.
#define WEBGPU_FUNCTIONS(F) \
	F(CreateInstance) F(InstanceRelease) F(InstanceEnumerateAdapters) F(AdapterGetInfo) F(AdapterInfoFreeMembers) \
	F(AdapterGetLimits) F(AdapterRequestDevice) F(AdapterRelease) F(DeviceGetQueue) F(DeviceRelease) F(DevicePoll) \
	F(DeviceCreateShaderModule) F(DeviceCreateComputePipeline) F(DeviceCreateBuffer) F(DeviceCreateBindGroup) \
	F(DeviceCreateCommandEncoder) F(ShaderModuleRelease) F(ComputePipelineGetBindGroupLayout) F(ComputePipelineRelease) \
	F(BindGroupLayoutRelease) F(BindGroupRelease) F(QueueWriteBuffer) F(QueueSubmit) F(QueueRelease) \
	F(CommandEncoderBeginComputePass) F(CommandEncoderCopyBufferToBuffer) F(CommandEncoderFinish) F(CommandEncoderRelease) \
	F(CommandBufferRelease) F(ComputePassEncoderSetPipeline) F(ComputePassEncoderSetBindGroup) \
	F(ComputePassEncoderDispatchWorkgroups) F(ComputePassEncoderEnd) F(ComputePassEncoderRelease) \
	F(BufferMapAsync) F(BufferGetConstMappedRange) F(BufferUnmap) F(BufferRelease)

		struct Functions
		{
#define MEMBER(name) decltype(&wgpu##name) name = nullptr;
			WEBGPU_FUNCTIONS(MEMBER)
#undef MEMBER
		};

		void* findIn(void* library, const char* name)
		{
#ifdef _WIN32
			return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
			return dlsym(library, name);
#endif
		}

		//Loaded once and kept: a graphics driver does not like being taken out again.
		const Functions* load(const std::string& path, std::string& why)
		{
			static Functions f;
			static bool loaded = false;
			if (loaded)
				return &f;
#if defined(_WIN32)
			const std::string file = path.empty() ? "wgpu_native.dll" : path;
			void* library = LoadLibraryA(file.c_str());
#else
#if defined(__APPLE__)
			const std::string file = path.empty() ? "libwgpu_native.dylib" : path;
#else
			const std::string file = path.empty() ? "libwgpu_native.so" : path;
#endif
			void* library = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
			if (!library)
			{
				why = "The graphics library " + file + " is not there.";
				return nullptr;
			}
#define FIND(name) \
			f.name = reinterpret_cast<decltype(f.name)>(findIn(library, "wgpu" #name)); \
			if (!f.name) { why = file + " has no wgpu" #name "; it is of another version."; return nullptr; }
			WEBGPU_FUNCTIONS(FIND)
#undef FIND
			loaded = true;
			return &f;
		}

		std::string text(WGPUStringView view)
		{
			if (!view.data)
				return "";
			return view.length == WGPU_STRLEN ? std::string(view.data) : std::string(view.data, view.length);
		}

		std::string lower(std::string s)
		{
			std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
			return s;
		}

		void keepCardShut()
		{
#ifdef __linux__
			setenv("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.json", 1);
			setenv("LIBGL_ALWAYS_SOFTWARE", "1", 1);
#endif
		}

		const double TARGET_PIECE_S = 0.1; //some systems reset a card that is held for about 2 s
	}

	struct ComputeDevice::Parts
	{
		const Functions* f = nullptr;
		WGPUInstance instance = nullptr;
		WGPUAdapter adapter = nullptr;
		WGPUDevice device = nullptr;
		WGPUQueue queue = nullptr;
		WGPUComputePipeline pipeline = nullptr;
		size_t params_size = 0;
		uint64_t largest = 0;
		double longest = 0;
		std::string name, error;

		~Parts()
		{
			if (pipeline) f->ComputePipelineRelease(pipeline);
			if (queue) f->QueueRelease(queue);
			if (device) f->DeviceRelease(device);
			if (adapter) f->AdapterRelease(adapter);
			if (instance) f->InstanceRelease(instance);
		}

		WGPUBuffer buffer(size_t size, WGPUBufferUsage usage)
		{
			WGPUBufferDescriptor d{};
			d.size = size;
			d.usage = usage;
			return f->DeviceCreateBuffer(device, &d);
		}

		void submit(WGPUCommandEncoder encoder)
		{
			WGPUCommandBuffer commands = f->CommandEncoderFinish(encoder, nullptr);
			f->CommandEncoderRelease(encoder);
			f->QueueSubmit(queue, 1, &commands);
			f->CommandBufferRelease(commands);
			f->DevicePoll(device, true, nullptr);
		}
	};

	ComputeDevice::ComputeDevice() : parts(new Parts) {}
	ComputeDevice::~ComputeDevice() = default;
	std::string ComputeDevice::name() const { return parts->name; }
	uint64_t ComputeDevice::largestBuffer() const { return parts->largest; }
	double ComputeDevice::longestPiece() const { return parts->longest; }

	std::unique_ptr<ComputeDevice> ComputeDevice::open(const std::string& name, std::string& why, const std::string& library)
	{
		const bool software = name == "software";
		if (software)
			keepCardShut(); //before the library is loaded
		const Functions* f = load(library, why);
		if (!f)
			return nullptr;

		std::unique_ptr<ComputeDevice> opened(new ComputeDevice);
		Parts& p = *opened->parts;
		p.f = f;
		WGPUInstanceExtras extras{};
		extras.chain.sType = static_cast<WGPUSType>(WGPUSType_InstanceExtras);
		extras.backends = WGPUInstanceBackend_Vulkan | WGPUInstanceBackend_Metal | WGPUInstanceBackend_DX12;
		WGPUInstanceDescriptor asked{};
		asked.nextInChain = &extras.chain;
		p.instance = f->CreateInstance(&asked);
		if (!p.instance)
		{
			why = "The graphics library would not start.";
			return nullptr;
		}

		std::vector<WGPUAdapter> adapters(f->InstanceEnumerateAdapters(p.instance, nullptr, nullptr));
		if (!adapters.empty())
			f->InstanceEnumerateAdapters(p.instance, nullptr, adapters.data());
		std::string found;
		for (WGPUAdapter adapter : adapters)
		{
			WGPUAdapterInfo info{};
			f->AdapterGetInfo(adapter, &info);
			const std::string its_name = text(info.device);
			const bool fits = software ? info.adapterType == WGPUAdapterType_CPU
				: lower(its_name).find(lower(name)) != std::string::npos;
			f->AdapterInfoFreeMembers(info);
			found += (found.empty() ? "" : ", ") + its_name;
			if (fits && !p.adapter)
			{
				p.adapter = adapter;
				p.name = its_name;
			}
			else
				f->AdapterRelease(adapter);
		}
		if (!p.adapter)
		{
			why = "No graphics device matches \"" + name + "\". Found: " + (found.empty() ? "none" : found) + ".";
			return nullptr;
		}

		WGPULimits limits{};
		f->AdapterGetLimits(p.adapter, &limits);
		p.largest = std::min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
		WGPUDeviceDescriptor wanted{};
		wanted.requiredLimits = &limits;
		wanted.uncapturedErrorCallbackInfo.callback =
			[](WGPUDevice const*, WGPUErrorType, WGPUStringView message, void* parts, void*) {
				std::string& error = static_cast<Parts*>(parts)->error;
				if (error.empty())
					error = text(message);
			};
		wanted.uncapturedErrorCallbackInfo.userdata1 = &p;
		WGPURequestDeviceCallbackInfo answer{};
		answer.mode = WGPUCallbackMode_AllowSpontaneous;
		answer.callback = [](WGPURequestDeviceStatus, WGPUDevice device, WGPUStringView message, void* parts, void*) {
			static_cast<Parts*>(parts)->device = device;
			if (!device)
				static_cast<Parts*>(parts)->error = text(message);
		};
		answer.userdata1 = &p;
		f->AdapterRequestDevice(p.adapter, &wanted, answer); //wgpu-native answers before it returns
		if (!p.device)
		{
			why = p.name + " could not be opened: " + p.error;
			return nullptr;
		}
		p.queue = f->DeviceGetQueue(p.device);
		return opened;
	}

	bool ComputeDevice::prepare(const std::string& wgsl, size_t params_size, std::string& why)
	{
		Parts& p = *parts;
		p.error.clear();
		if (p.pipeline)
			p.f->ComputePipelineRelease(p.pipeline);
		p.pipeline = nullptr;
		p.params_size = params_size;
		WGPUShaderSourceWGSL source{};
		source.chain.sType = WGPUSType_ShaderSourceWGSL;
		source.code = { wgsl.data(), wgsl.size() };
		WGPUShaderModuleDescriptor described{};
		described.nextInChain = &source.chain;
		WGPUShaderModule shader = p.f->DeviceCreateShaderModule(p.device, &described);
		if (p.error.empty())
		{
			WGPUComputePipelineDescriptor pipeline{};
			pipeline.compute.module = shader;
			pipeline.compute.entryPoint = { "main", 4 };
			p.pipeline = p.f->DeviceCreateComputePipeline(p.device, &pipeline);
		}
		if (shader)
			p.f->ShaderModuleRelease(shader);
		why = p.error;
		return p.pipeline && p.error.empty();
	}

	bool ComputeDevice::run(const std::vector<Buffer>& buffers, void* out, uint32_t count, uint32_t per_group, uint32_t batch,
		const std::function<const void* (uint32_t first, uint32_t n)>& params_for, std::string& why)
	{
		Parts& p = *parts;
		const Functions& f = *p.f;
		p.error.clear();
		p.longest = 0;
		if (!p.pipeline || buffers.empty())
		{
			why = "Nothing to run.";
			return false;
		}
		for (const Buffer& b : buffers)
			if (b.size > p.largest)
			{
				why = p.name + " takes no more than " + std::to_string(p.largest >> 20) + " MiB at once; "
					+ std::to_string(b.size >> 20) + " are needed.";
				return false;
			}

		std::vector<WGPUBuffer> held{ p.buffer(p.params_size, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst) };
		for (const Buffer& b : buffers)
		{
			held.push_back(p.buffer(b.size, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc));
			if (held.back())
				f.QueueWriteBuffer(p.queue, held.back(), 0, b.data, b.size);
		}
		const size_t back_size = buffers.back().size;
		held.push_back(p.buffer(back_size, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst));
		WGPUBindGroup group = nullptr;
		if (p.error.empty())
		{
			std::vector<WGPUBindGroupEntry> entries(buffers.size() + 1);
			for (size_t i = 0; i < entries.size(); i++)
			{
				entries[i] = WGPUBindGroupEntry{};
				entries[i].binding = uint32_t(i);
				entries[i].buffer = held[i];
				entries[i].size = i ? buffers[i - 1].size : p.params_size;
			}
			WGPUBindGroupDescriptor d{};
			d.layout = f.ComputePipelineGetBindGroupLayout(p.pipeline, 0);
			d.entryCount = entries.size();
			d.entries = entries.data();
			group = f.DeviceCreateBindGroup(p.device, &d);
			f.BindGroupLayoutRelease(d.layout);
		}

		for (uint32_t first = 0; first < count && p.error.empty();)
		{
			const uint32_t n = std::min(batch, count - first);
			const auto start = std::chrono::steady_clock::now();
			f.QueueWriteBuffer(p.queue, held[0], 0, params_for(first, n), p.params_size);
			WGPUCommandEncoder encoder = f.DeviceCreateCommandEncoder(p.device, nullptr);
			WGPUComputePassEncoder pass = f.CommandEncoderBeginComputePass(encoder, nullptr);
			f.ComputePassEncoderSetPipeline(pass, p.pipeline);
			f.ComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
			f.ComputePassEncoderDispatchWorkgroups(pass, (n + per_group - 1) / per_group, 1, 1);
			f.ComputePassEncoderEnd(pass);
			f.ComputePassEncoderRelease(pass);
			p.submit(encoder);
			const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
			p.longest = std::max(p.longest, took);
			first += n;
			//grown by at most four at a time, so that no device is handed more than it has shown it can do in time
			const double next = batch * std::min(4.0, TARGET_PIECE_S / std::max(took, 1e-9));
			batch = uint32_t(std::max<double>(per_group, std::min(next, 65535.0 * per_group)));
		}

		if (p.error.empty())
		{
			WGPUCommandEncoder encoder = f.DeviceCreateCommandEncoder(p.device, nullptr);
			f.CommandEncoderCopyBufferToBuffer(encoder, held[held.size() - 2], 0, held.back(), 0, back_size);
			p.submit(encoder);
			bool mapped = false;
			WGPUBufferMapCallbackInfo answer{};
			answer.mode = WGPUCallbackMode_AllowSpontaneous;
			answer.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* mapped, void*) {
				*static_cast<bool*>(mapped) = status == WGPUMapAsyncStatus_Success;
			};
			answer.userdata1 = &mapped;
			f.BufferMapAsync(held.back(), WGPUMapMode_Read, 0, back_size, answer);
			f.DevicePoll(p.device, true, nullptr);
			const void* data = mapped ? f.BufferGetConstMappedRange(held.back(), 0, back_size) : nullptr;
			if (data)
				std::memcpy(out, data, back_size);
			else if (p.error.empty())
				p.error = "The answers could not be read back.";
			if (mapped)
				f.BufferUnmap(held.back());
		}
		if (group)
			f.BindGroupRelease(group);
		for (WGPUBuffer b : held)
			if (b)
				f.BufferRelease(b);
		why = p.error;
		return p.error.empty();
	}
}
