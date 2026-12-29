# WebGPU prototype of ICGN2D1 and ICGN3D1

A prototype, not part of the library. It answers the question in
`docs/plans/webgpu-icgn-spike.md`: can one shader give the CPU solver's answers,
and give them faster, on any GPU? Nothing in `src/` depends on it.

- `icgn2d1.wgsl`: the solver, and the two reliability figures of `Uncertainty2D`.
- `icgn_reference.cpp`: runs the CPU engine and saves its answers and times.
- `icgn_webgpu.py`: runs the shader on the same points and compares.
- `icgn3d1.wgsl`, `icgn3d_reference.cpp`, `icgn3d_webgpu.py`: the same for volumes
  (*Volumes* below).
- `device.py`: opening a device and handing it work in pieces.
- `device.h`, `device.cpp`, `icgn_webgpu.cpp`: the same from C++ (*From C++* below).
- `compare.sh`: all of it. `webgpu/compare.sh` uses Mesa's software driver and
  never opens the graphics card; `webgpu/compare.sh radeon` uses the device whose
  name holds that.

Work is handed over in pieces that start small and are sized to about 0.1 s, so
that a card shared with a desktop is never held for long.

## What departs from the plan, and why

- For photographs, one point per invocation, not one per workgroup. There are tens of
  thousands of points, so there is no shortage of parallel work, and it needs no shared
  memory and no barriers. For volumes it is one per workgroup (*Volumes* below).
- No table of coefficients for each pixel. The filtered image of `QuinticBspline` is
  sampled, one value a pixel (until 2026-12-29 the plain image, with the bicubic
  spline the engine used then).
- `wgpu` from Python, not Dawn from C++. What is being judged is the shader, and
  it is the same text in either.

## Checked so far (2026-12-23, software driver only)

Same status as the CPU at every point, or all but 6 of 7056 on a pair turned by
so much that no point solves. Where both solve with a correlation above 0.9, the
movement agrees within 3e-5 px, the correlation within 1e-6 and beta within 5 per
cent, on: the carbon-fiber pair with subsets of 33 and 61 px, a hole, a target
with a flat patch, a flat reference, and stripes along x and along the diagonal.

Broken on purpose, and noticed: the sample point moved by 0.002 px, the gradient
sum off by 1 per cent, a beta factor doubled, the noise off by 5 per cent, the
observability check and the flat-patch limit removed. Not noticed: the check on
the condition number removed, because the factorization already refuses every
singular case above.

Not honored yet: masks, per-point subset sizes, second-order shape functions.

## On a graphics card (2026-12-25)

Radeon RX 9070 (RADV) against the CPU engine on 24 threads, three runs, subset
33 px. Other work was using the processor (load 17 before the first run), so the
CPU times, and with them the ratios, are not those of an idle machine.

| | 9845 points | 210749 points |
|---|---|---|
| solve, CPU | 0.094 to 0.123 s | 2.08 to 2.39 s |
| solve, card | 0.012 s | 0.065 to 0.068 s |
| solve and reliability, CPU | 0.23 to 0.27 s | 4.7 to 5.3 s |
| solve and reliability, card | 0.016 to 0.017 s | 0.098 to 0.100 s |

Copying to the card and back is in the card's times; reading the images and
finding the starting guesses is in neither.

Movement agrees within 2e-4 px at every point both solve. Status differs at 0 of
9845 points and at 4 of 210749: all four stopped at the limit of 10 iterations, at
a correlation of 0.787, solved on one side and not converged on the other. The
longest single piece of work held the card for 38 ms.

## Volumes (2026-12-26, software driver only)

`icgn3d1.wgsl` is ICGN3D1: twelve parameters, points between voxels, the same
refusals. It needs two buffers, the reference volume and the target's coefficients,
each the size of a volume. The slopes of the reference are worked out where they are
used; stored, they would be three volumes more.

Against the CPU engine: the same status at every point and the same number of steps.

| | points | solved | movement apart, at most | correlation apart, at most |
|---|---|---|---|---|
| made: pressed together, an even block, cubes at the faces, points between voxels | 1358 | 528 | 5.5e-5 voxels | 3.6e-7 |
| the published aluminum foam, cubes of 33 voxels | 800 | 85 | 2.2e-5 voxels | 8.9e-7 |

Few points of the foam solve because the grid runs out to the edge of a narrow volume
and the starting guess is a plain one.

Broken on purpose, and noticed: the sample point moved by 0.002 voxels, the slopes off by
0.25 per cent, their outer term left out, their rule at the near and at the far face off by a
voxel, the norm off by 1 part in 10,000, the stopping rule off by 5 per cent, the answer
not carried from the voxel to the point, the check that a sample is in the volume left
out. Not noticed: either check on the Hessian removed, because the factorization
already refuses the even block.

wgpu 0.33 does not start a variable inside a loop at zero each time round, as the
language says it should: it kept the last value, and every answer was wrong. Give every
one its value.

### On a graphics card (2026-12-26)

Radeon RX 9070 (RADV) against the CPU engine on 24 threads, copying included. Other programs
were using the processor, so the CPU times, and with them the ratios, are not those of an
idle machine.

| | points | CPU | card |
|---|---|---|---|
| made, cubes of 21 voxels | 2,224 | 0.11 s | 0.03 s |
| the aluminum foam, cubes of 33 voxels | 50,540, of which 6,951 solve | 19.8 to 22.0 s | 6.2 to 7.0 s |

**The first way was five times slower than the CPU.** It gave each point to one invocation, as
for photographs. A cube is 36,000 samples, so one point took 0.3 s, and a piece of work
short enough for a desktop held 16 points: a hundredth of the card. Now 64 invocations share a
point; with 32 the foam took 10.5 s.

Same status at every point. Where both take the same number of steps the movement agrees
within 8e-5 voxels. Seven of 6,951 points on the foam take one step more or less, because their
step is within rounding of the stopping rule (0.000999 against 0.001), and differ by up to 8e-4.

Broken on purpose, on the card, and noticed: one invocation's sums lost, a moment of the
Hessian in another's place, the last row left out, a sample outside the volume kept.

Points are handed over shuffled (since 2026-12-29 in lots of 64 neighbors), so that a stretch of refused points cannot make
the next piece too long for a card that also draws a desktop.

## From C++ (2026-12-27, software driver only)

A C++ program reaches a device through **wgpu-native** (v29.0.1.1, MIT or Apache-2.0): one library of 9 MB
that needs nothing but the C library, published ready-built for Linux, Windows and macOS. `device.cpp` looks
for it when a device is asked for and does not link to it, so a program without it, or on a computer without
a device, says why and uses the CPU engine.

Both shaders, unchanged, against the CPU engine, where the correlation is above 0.9:

| | points | status differs | movement apart, at most |
|---|---|---|---|
| photographs | 9845 | 0 | 3.6e-5 px |
| photographs, large | 210,749 | 4 | 2.6e-4 px |
| volume, made | 1500 | 0 | 5.7e-5 voxels |
| volume, the foam | 1000 | 0 | 2.8e-5 voxels |

That is where both took the same number of steps. One step more or less, at 1114 of the 210,749, differs by up to 3.3e-4 px.
A sample point moved by 0.002 voxels, on purpose, is noticed.

The software driver against the CPU engine, both on the same 24 threads and one after the other, the computer
having other work (210,749 points, solving and reliability): 4.8 to 5.0 s against 1.2 to 1.4. The shader's safety
checks turned off changed nothing. Without the engine's AVX2 loops, as on Windows today, the engine takes 1.5 to
1.6 s. The same sums written in plain numpy, on one core, are about a hundred times slower than the software driver:
where numpy is what one has, that driver is the better way, and here it is not, the engine being compiled,
threaded and taking a row at a time already.

    cmake -S . -B build/webgpu -DWGPU_NATIVE_INCLUDE_DIR=<unpacked>/include
    build/webgpu/icgn_webgpu build/webgpu/small webgpu/icgn2d1.wgsl software <unpacked>/lib/libwgpu_native.so

### On a graphics card (2026-12-29)

Radeon RX 9070 (RADV) from C++, against the CPU engine on 24 threads of an otherwise quiet computer. Copying
included. Photographs are read with the quintic spline on both sides, solving and reliability.

| | points | CPU | card | status differs | movement apart, at most |
|---|---|---|---|---|---|
| photographs | 9845 | 0.067 s | 0.02 s | 0 | 3.7e-5 px |
| photographs, large | 210,749 | 1.28 s | 0.13 to 0.14 s | 37 | 2.8e-4 px |
| volume, the foam | 50,540 | 14.4 s | 3.3 s | 0 | 7.5e-5 voxels |

Where one side took another step the photographs differ by up to 3.9e-4 px, the foam by 8e-4 voxels. Those of the
37 looked at had all used their 10 steps, one side just under the stopping rule and the other just over.

**Shuffled one by one, photographs took ten times as long**, 0.8 s where 0.08 was enough: points worked on together
must read the same pixels. The software driver could not show it. In lots of 64 the foam went from 5.8 s to 3.3 too.

Broken on purpose, on the card, and noticed: the sample point moved by 0.002 px, one factor of the quintic weights
off by a six-hundredth. The bicubic shader against today's engine is noticed as well, up to 0.05 px apart.

Not tried: a graphics card of another maker, Windows and macOS.
