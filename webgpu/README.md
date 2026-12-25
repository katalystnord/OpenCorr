# WebGPU prototype of ICGN2D1

A prototype, not part of the library. It answers the question in
`docs/plans/webgpu-icgn-spike.md`: can one shader give the CPU solver's answers,
and give them faster, on any GPU? Nothing in `src/` depends on it.

- `icgn2d1.wgsl`: the solver, and the two reliability figures of `Uncertainty2D`.
- `icgn_reference.cpp`: runs the CPU engine and saves its answers and times.
- `icgn_webgpu.py`: runs the shader on the same points and compares.
- `compare.sh`: all of it. `webgpu/compare.sh` uses Mesa's software driver and
  never opens the graphics card; `webgpu/compare.sh radeon` uses the device whose
  name holds that.

Work is handed over in pieces that start small and are sized to about 0.1 s, so
that a card shared with a desktop is never held for long.

## What departs from the plan, and why

- One point per invocation, not one per workgroup. There are tens of thousands of
  points, so there is no shortage of parallel work, and it needs no shared memory
  and no barriers.
- The plain image is sampled, not a table of 16 coefficients per pixel. They hold
  the same information; the image takes a sixteenth of the memory, so the default
  128 MiB buffer limit no longer stops at 2 megapixels.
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
