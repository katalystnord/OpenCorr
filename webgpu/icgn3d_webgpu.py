#!/usr/bin/env python3
"""Runs icgn3d1.wgsl on the points icgn3d_reference wrote, and says how far its
answers are from the CPU engine's and how the times compare.

    icgn3d_webgpu.py folder                    on the software driver (Linux)
    icgn3d_webgpu.py folder --device radeon    on a device whose name holds that
"""

import argparse
import json
import pathlib
import sys
import time

import device as gpu

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder', type=pathlib.Path)
parser.add_argument('--device', default='software')
parser.add_argument('--repeat', type=int, default=2)
args = parser.parse_args()
gpu.keep_card_shut(args.device)

import numpy as np  # noqa: E402
import wgpu  # noqa: E402

run = json.loads((args.folder / 'run.json').read_text())
arrays = {name: np.fromfile(args.folder / f'{name}.f32', np.float32)
          for name in ('reference', 'target', 'guess', 'answer')}
count = run['points']
# Shuffled. A refused point costs next to nothing, so after a stretch of them the next piece
# would be sized far too large; mixed, every piece costs the same. But 64 neighbors at a time,
# since they read the same voxels.
lots = np.random.default_rng(1).permutation((count + 63) // 64)
order = (lots[:, None] * 64 + np.arange(64)).ravel()
order = order[order < count]
arrays['guess'] = arrays['guess'].reshape(-1, 18)[order]
adapter, device = gpu.open_device(args.device, max(a.nbytes for a in arrays.values()))
shader = device.create_shader_module(
    code=(pathlib.Path(__file__).parent / 'icgn3d1.wgsl').read_text())
pipeline = device.create_compute_pipeline(
    layout='auto', compute={'module': shader, 'entry_point': 'main'})
USE = wgpu.BufferUsage
PARAMS = np.dtype([(n, 'i4') for n in ('nx', 'ny', 'nz', 'iterations', 'rx', 'ry', 'rz')]
                  + [('criterion', 'f4')]
                  + [(n, 'u4') for n in ('first', 'count', 'pad0', 'pad1')])


def solve():
    """All points; the result, seconds for upload, compute and readback, longest piece."""
    t0 = time.perf_counter()
    reference, target, points = (
        device.create_buffer_with_data(data=arrays[n], usage=USE.STORAGE | USE.COPY_SRC)
        for n in ('reference', 'target', 'guess'))
    params = device.create_buffer(size=PARAMS.itemsize, usage=USE.UNIFORM | USE.COPY_DST)
    group = device.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=[
        {'binding': i, 'resource': {'buffer': b}}
        for i, b in enumerate((params, reference, target, points))])
    device.queue.on_submitted_work_done_sync()
    t1 = time.perf_counter()
    r = run['radius']
    longest = gpu.in_pieces(device, pipeline, group, params, count, 1, 16, lambda first, n: np.array(
        [(run['nx'], run['ny'], run['nz'], run['iterations'], r, r, r, run['criterion'],
          first, n, 0, 0)], PARAMS))
    t2 = time.perf_counter()
    out = np.empty((count, 18), np.float32)
    out[order] = np.frombuffer(device.queue.read_buffer(points), np.float32).reshape(-1, 18)
    return out, (t1 - t0, t2 - t1, time.perf_counter() - t2), longest


print(f"{adapter.info['device']} ({adapter.info['backend_type']})")
print(f"{run['nx']} x {run['ny']} x {run['nz']} voxels, {count} points, "
      f"cube {2 * run['radius'] + 1} voxels")
got, times, longest = min((solve() for _ in range(args.repeat)), key=lambda r: sum(r[1]))
want = arrays['answer'].reshape(-1, 18)

ZNCC, ITERATION = 15, 16
status_g, status_w = (np.where(a[:, ZNCC] < 0, a[:, ZNCC], 0) for a in (got, want))
differ = np.flatnonzero(status_g != status_w)
print(f'  status differs at {differ.size} of {count} points')
for i in differ[:8]:
    print(f'    {want[i, :3]}: CPU {want[i, ZNCC]:.4f} after {want[i, ITERATION]:.0f}, '
          f'GPU {got[i, ZNCC]:.4f} after {got[i, ITERATION]:.0f}')
codes, n = np.unique(status_w, return_counts=True)
print('  CPU status:', ', '.join(f'{c:.0f}: {k}' for c, k in zip(codes, n)))
solved = (status_g == 0) & (status_w == 0)
if not solved.any():
    sys.exit('nothing solved, so nothing is shown')
good = solved & (want[:, ZNCC] >= 0.9)
agrees = differ.size <= 1e-3 * count and good.any()
for name, mask in (('solved', solved), ('correlating above 0.9', good)):
    if not mask.any():
        continue
    move = np.linalg.norm((got - want)[mask][:, (3, 7, 11)], axis=1)
    slope = np.abs((got - want)[mask][:, (4, 5, 6, 8, 9, 10, 12, 13, 14)]).max(axis=1)
    print(f'  {name}, {mask.sum()} points: movement differs by {np.median(move):.1e} voxels median, '
          f'{move.max():.1e} at most; its slopes by {slope.max():.1e} at most')
    if mask is good:
        # A step that rounding puts on the other side of the stopping rule is one step more or
        # less, and that step is no longer than the rule.
        even = (got[:, ITERATION] == want[:, ITERATION])[mask]
        print(f'  of those, {(~even).sum()} took another number of steps; the others differ by '
              f'{move[even].max():.1e} at most')
        agrees &= bool((move[even] < 1.5e-4).all() and (slope[even] < 5e-5).all()
                       and (move[~even] < 1.5 * run['criterion']).all())
even = good & (got[:, ITERATION] == want[:, ITERATION])
fit = np.abs(got - want)[even, ZNCC].max() if even.any() else 0
same = (got[solved, ITERATION] == want[solved, ITERATION]).mean()
agrees &= bool(fit < 5e-6 and same > 0.995)
print(f'  with the same number of steps the correlation differs by {fit:.1e} at most; same number of steps at '
      f'{100 * same:.2f} %')
total = sum(times)
print(f"  CPU ({run['threads']} threads) {run['solve_s']:.3f} s, this device {total:.3f} s = "
      f"{times[0]:.3f} up + {times[1]:.3f} + {times[2]:.3f} back; "
      f"{run['solve_s'] / total:.1f} times as fast; longest piece {1000 * longest:.0f} ms")
print('AGREES with the CPU engine' if agrees else 'DOES NOT AGREE with the CPU engine')
sys.exit(not agrees)
