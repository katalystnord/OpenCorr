# WebGPU ICGN2D1 spike for OpenCorr

## Context

SurView's roadmap (`SurView/CLAUDE.md`, "Roadmap: cross-vendor GPU
acceleration", d8e1696, 2026-07-18) commits to GPU solvers through WebGPU
via VTK instead of upstream's GPU ICGN. Upstream's version is a closed
Windows/NVIDIA binary (`gpu_lib/opencorr_gpu.h` + `OpenCorrGPU.lib`) with no
source and no verifiable license. The roadmap requires a prototype spike
first, because WebGPU compute is unproven for numerics this heavy.

The spike answers one question with evidence: can one WGSL reimplementation
of `ICGN2D1` reproduce the CPU solver's results (deformation and status
flags) and beat it on speed, on every vendor and OS? Out of scope: the
shipping module, ICGN2D2/3D, the GUI, and deciding where the final module
lives (the spike's results feed that decision).

## Targets

- Vendors: NVIDIA, AMD, Intel, Apple. OS: Linux (Vulkan), Windows (DX12),
  macOS (Metal). One codebase, no vendor-specific paths.
- No adapter found: fall back to CPU `ICGN2D1` and log why. GPU is optional.
- David's workstation (Radeon RX 9070, Mesa RADV, Ubuntu, kernel 7.0) is a
  mandatory real-hardware target, not the design reference.

## Facts the design rests on (checked 2026-10-24)

- VTK's compute API (`vtkWebGPUComputePipeline` / `Pass` / `Buffer`) exists
  since 9.4, runs headless (`Rendering/WebGPU/Testing/Cxx/TestComputePass.cxx`),
  but building with Dawn is labelled "Highly Experimental". Latest is 9.7.1,
  which needs Dawn v20260421.125655 found through `Dawn_DIR`. Distro VTK
  (Debian/Ubuntu) does not enable WebGPU; we must build it.
- VTK raises storage/buffer limits to the adapter max but requests no
  subgroups, f16 or timestamp queries. So the kernel must not use subgroups.
- WGSL: f32 storage buffers and workgroup memory (16 KiB default) yes; no
  f64. The CPU solver is already float (`USE_FLOAT_STORAGE=1`), so f32 is
  not a precision downgrade, but reduction order will differ.
- Default `maxStorageBufferBindingSize` is 128 MiB. Bicubic B-spline
  coefficients are 64 B/px (`src/oc_cubic_bspline.cpp:90`, contiguous via
  `src/oc_array.h:89-111`), so about 2 Mpx fits by default; larger needs the
  adapter limit or tiling.
- amdgpu `lockup_timeout` defaults to 2000 ms; a long submission gives
  device lost. Other vendors have similar watchdogs (Windows TDR, 2 s).

## Approach

Write the kernel once in WGSL and host it through the standard C
`webgpu.h` on Dawn, pinned to the exact tag VTK 9.7.1 uses. Then, as the
last stage, run the identical WGSL through `vtkWebGPUComputePass` on VTK
9.7.1 built against that same Dawn. This keeps iteration and CI cheap (no
VTK build per run) while still proving the roadmap's real path, VTK, works.

### Code layout (branch `webgpu-spike` on the fork, nothing in `src/` changes)

- `webgpu/oc_icgn_webgpu.h/.cpp`: `ICGN2D1WebGPU`, mirroring `ICGN2D1`
  (`src/oc_icgn.h:75-93`): constructor `(rx, ry, conv_criterion,
  stop_condition)`, `setImages`, `prepare()`, `compute(std::vector<POI2D>&)`,
  plus `isAvailable()` and the CPU fallback.
- `webgpu/webgpu_context.h/.cpp`: thin `webgpu.h` wrapper: adapter
  selection, requesting adapter-max limits, buffer upload/readback, error
  and device-lost callbacks, adapter info logging (vendor, backend, limits).
- `webgpu/icgn2d1.wgsl`: embedded at build time.
- `webgpu/vtk_harness.cpp` (last stage): same WGSL via VTK.
- `tools/webgpu/fetch_dawn.sh`: build or download Dawn at the pinned tag
  (VTK's `.gitlab/ci/download_dawn.cmake` route for prebuilt Linux).
- `CMakeLists.txt`: `OPENCORR_BUILD_WEBGPU` (OFF by default) finds Dawn via
  `Dawn_DIR`, builds a separate target linking `opencorr`.

### Kernel design

- Host side reuses the CPU preparation exactly: `Gradient2D4`
  (`src/oc_gradient.cpp`) for reference gradients and `BicubicBspline`
  (`src/oc_cubic_bspline.cpp`) for target coefficients, uploaded as flat
  row-major arrays. One source of truth for preprocessing.
- One workgroup per POI (64 to 256 invocations, striding over the subset).
  Per POI: guard checks, reference subset and zero-mean norm, steepest
  descent and Hessian (21 unique entries reduced in workgroup memory), one
  invocation does the equilibrated inversion with the same observability and
  `rcond` checks as `invertHessian` (`src/oc_icgn.cpp:64-137`), then the
  iteration loop with bicubic evaluation, error image, `W * W(dp)^-1` and
  the same `dp_norm` convergence test.
- Port every fork guard and status code (`src/oc_dic.h:42-54`): invalid
  subset/guess, exact-equality out-of-bounds sentinel (not `< 0`), singular
  Hessian, max iterations, NaN restore. Masked subsets (#19) in stage 3.
- POIs dispatched in batches sized to stay well under 2 s per submission.

### Stages (each ends with a go/no-go note)

1. Dawn pinned and building on Linux; trivial compute shader runs on RADV
   and in CI on software adapters (below).
2. Unmasked `ICGN2D1WebGPU` at parity with CPU on the solver smoke fixtures.
3. Masks, partial out-of-bounds and singular-Hessian parity.
4. Benchmark and limits: real image pairs, large images, batch sizing.
5. Same WGSL through VTK 9.7.1; results identical to the Dawn path.
6. Write-up: numbers per backend, recommendation recorded in
   `SurView/CLAUDE.md`'s roadmap section.

## Verification

- **Parity test** `webgpu_icgn_smoke_test.cpp`, reusing the fixtures in
  `solver_smoke_test.cpp` (`renderSpeckle`, `warpBy`, `measure` with FFTCC2D
  seeding): per POI, GPU and CPU must give the same status flag, and u, v
  within 1e-3 px and zncc within 1e-4 (tolerances to be tightened once
  measured). Equivalent cases from `masked_subset_smoke_test.cpp`,
  `partial_oob_smoke_test.cpp`, `status_flag_smoke_test.cpp`. Returns a
  CTest skip code when no adapter exists, so it never fails falsely.
- **CI** (GitHub runners have no real GPUs), new job in
  `.github/workflows/smoke-tests.yml`: Linux on Mesa lavapipe (software
  Vulkan), Windows on WARP (software DX12), macOS arm64 runner on Metal
  (whether the runner VM exposes Metal compute is unverified; checked in
  stage 1). This proves correctness per backend, not speed.
- **Real hardware**: RX 9070 (RADV) is mandatory. NVIDIA, Intel and Apple
  silicon each need a real machine run; until one is done the write-up marks
  that vendor as unverified rather than assumed.
- **Benchmark**: `oht_cfrp_0.bmp`/`oht_cfrp_4.bmp`, 30000 POIs, r16, against
  the CPU baseline in `examples/2d_dic/oht_cfrp_4_fftcc_icgn1_r16_time.csv`
  (ICGN 0.552 s) re-measured on the same machine with all threads. Report
  upload, compute and readback separately.

## Status

Plan only, approved 2026-10-24. No code written, no branch exists yet.
Local toolchain already checked: cmake 4.2, ninja, clang-21 (Dawn needs
C++20), Vulkan and X11 dev packages present.

## Open questions

- Does the GitHub macOS arm64 runner expose Metal compute? (stage 1)
- Who has NVIDIA, Intel and Apple silicon machines for real-hardware runs?
- Actual RADV adapter limits (storage binding, buffer size) on the RX 9070.
- Does amdgpu on kernel 7.0 use a separate watchdog default for compute?
- Where the final module lives (SurView or separate library): after write-up.

## Sources (checked 2026-10-24)

- https://docs.vtk.org/en/latest/modules/vtk-modules/Rendering/WebGPU/doc/webgpu-compute-api-user.html
- https://github.com/Kitware/VTK/blob/master/Rendering/WebGPU/README.md
- https://github.com/Kitware/VTK/blob/master/Rendering/WebGPU/Testing/Cxx/TestComputePass.cxx
- https://salsa.debian.org/science-team/vtk9/-/raw/master/debian/rules
- https://github.com/google/dawn, https://github.com/gfx-rs/wgpu-native
- https://www.w3.org/TR/webgpu/, https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits
- https://docs.kernel.org/gpu/amdgpu/module-parameters.html
