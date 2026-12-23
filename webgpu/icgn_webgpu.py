#!/usr/bin/env python3
"""Runs icgn2d1.wgsl on the points icgn_reference wrote, and says how far its
answers are from the CPU engine's and how the times compare.

    icgn_webgpu.py folder                    on the software driver (Linux)
    icgn_webgpu.py folder --device radeon    on a device whose name holds that

The software driver is the default on purpose: a graphics card is only used when
it is named, and is not even opened otherwise.
"""

import argparse
import json
import os
import pathlib
import sys
import time

LAVAPIPE = '/usr/share/vulkan/icd.d/lvp_icd.json'
# Some systems reset the card when one piece of work runs for about 2 s, and
# the desktop stands still meanwhile.
TARGET_DISPATCH_S = 0.1

FIELDS = ['x', 'y', 'u', 'ux', 'uy', 'v', 'vx', 'vy', 'zncc', 'iteration',
          'convergence', 'sigma', 'beta', 'pad0', 'pad1', 'pad2']

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder', type=pathlib.Path)
parser.add_argument('--device', default='software')
parser.add_argument('--repeat', type=int, default=3)
args = parser.parse_args()

if args.device == 'software':
    if sys.platform == 'linux':
        # Before wgpu is loaded: this keeps the card's own driver out of it.
        os.environ['VK_DRIVER_FILES'] = LAVAPIPE
        os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'

import numpy as np  # noqa: E402
import wgpu  # noqa: E402

run = json.loads((args.folder / 'run.json').read_text())
arrays = {name: np.fromfile(args.folder / f'{name}.f32', np.float32)
          for name in ('reference', 'target', 'guess', 'answer')}
count = run['points']
size = 2 * run['radius'] + 1


def pick():
    adapters = [a for a in wgpu.gpu.enumerate_adapters_sync()
                if a.info['backend_type'] != 'OpenGL']
    for a in adapters:
        if (a.info['adapter_type'] == 'CPU' if args.device == 'software'
                else args.device.lower() in a.info['device'].lower()):
            return a
    sys.exit(f"no device matches {args.device!r}; found: "
             + (', '.join(a.info['device'] for a in adapters) or 'none'))


adapter = pick()
need = max(a.nbytes for a in arrays.values())
have = min(adapter.limits['max-storage-buffer-binding-size'],
           adapter.limits['max-buffer-size'])
if need > have:
    sys.exit(f'needs a buffer of {need >> 20} MiB; this device allows {have >> 20}')
device = adapter.request_device_sync(required_limits={
    'max-storage-buffer-binding-size': adapter.limits['max-storage-buffer-binding-size'],
    'max-buffer-size': adapter.limits['max-buffer-size']})
shader = device.create_shader_module(
    code=(pathlib.Path(__file__).parent / 'icgn2d1.wgsl').read_text())
pipeline = device.create_compute_pipeline(
    layout='auto', compute={'module': shader, 'entry_point': 'main'})
USE = wgpu.BufferUsage
PARAMS = np.dtype([(n, 'i4') for n in ('width', 'height', 'rx', 'ry')]
                  + [(n, 'u4') for n in ('first', 'count', 'iterations', 'reliability')]
                  + [(n, 'f4') for n in ('criterion', 'noise', 'perturbation', 'pad')])
wait = device.queue.on_submitted_work_done_sync


def solve(reliability):
    """All points; the result, and seconds for upload, compute and readback."""
    t0 = time.perf_counter()
    reference, target, points = (
        device.create_buffer_with_data(data=arrays[n], usage=USE.STORAGE | USE.COPY_SRC)
        for n in ('reference', 'target', 'guess'))
    params = device.create_buffer(size=PARAMS.itemsize, usage=USE.UNIFORM | USE.COPY_DST)
    group = device.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=[
        {'binding': i, 'resource': {'buffer': b}}
        for i, b in enumerate((params, reference, target, points))])
    wait()
    t1 = time.perf_counter()
    first, batch, longest = 0, 1024, 0.0
    while first < count:
        n = min(batch, count - first)
        start = time.perf_counter()
        device.queue.write_buffer(params, 0, np.array(
            [(run['width'], run['height'], run['radius'], run['radius'],
              first, n, run['iterations'], reliability,
              run['criterion'], run['noise'], run['perturbation'], 0)], PARAMS))
        encoder = device.create_command_encoder()
        work = encoder.begin_compute_pass()
        work.set_pipeline(pipeline)
        work.set_bind_group(0, group)
        work.dispatch_workgroups((n + 63) // 64)
        work.end()
        device.queue.submit([encoder.finish()])
        wait()
        took = time.perf_counter() - start
        longest = max(longest, took)
        first += n
        # Grown by at most four at a time from a small start, so that no device
        # is handed more than it has shown it can do in time.
        batch = int(np.clip(batch * min(4.0, TARGET_DISPATCH_S / took), 64, 65535 * 64))
    t2 = time.perf_counter()
    out = np.frombuffer(device.queue.read_buffer(points), np.float32).reshape(-1, 16)
    t3 = time.perf_counter()
    return out, (t1 - t0, t2 - t1, t3 - t2), longest


print(f"{adapter.info['device']} ({adapter.info['backend_type']})")
print(f"{run['width']} x {run['height']} px, {count} points, subset {size} px")
solve(1)  # the first run also compiles
best = {}
for reliability in (0, 1):
    runs = [solve(reliability) for _ in range(args.repeat)]
    best[reliability] = min(runs, key=lambda r: sum(r[1]))
got = best[1][0]
want = arrays['answer'].reshape(-1, 16)
g, w = ({f: a[:, i] for i, f in enumerate(FIELDS)} for a in (got, want))

print('\nAnswers')
status_g = np.where(g['zncc'] < 0, g['zncc'], 0)
status_w = np.where(w['zncc'] < 0, w['zncc'], 0)
differ = np.flatnonzero(status_g != status_w)
print(f'  status differs at {differ.size} of {count} points')
for i in differ[:8]:
    print(f"    ({w['x'][i]:.0f}, {w['y'][i]:.0f}): CPU {w['zncc'][i]:.4f} after "
          f"{w['iteration'][i]:.0f}, GPU {g['zncc'][i]:.4f} after {g['iteration'][i]:.0f}")
codes, n = np.unique(status_w, return_counts=True)
print('  CPU status:', ', '.join(f'{c:.0f}: {k}' for c, k in zip(codes, n)))
solved = (w['zncc'] >= 0) & (g['zncc'] >= 0)
good = solved & (w['zncc'] >= 0.9)
move = np.hypot(g['u'] - w['u'], g['v'] - w['v'])
for name, mask in (('solved', solved), ('correlating above 0.9', good)):
    if not mask.any():
        print(f'  {name}: none')
        continue
    print(f'  {name}, {mask.sum()} points: movement differs by '
          f'{np.median(move[mask]):.1e} px median, {np.percentile(move[mask], 99.9):.1e} at 99.9 %, '
          f'{move[mask].max():.1e} at most')
agrees = (differ.size <= 1e-3 * count and (move[good] < 1e-3).all()
          and (np.abs(g['zncc'] - w['zncc'])[good] < 1e-4).all())
if good.any():
    print(f"  correlation differs by {np.abs(g['zncc'] - w['zncc'])[good].max():.1e} at most")
    same = (g['iteration'] == w['iteration'])[good].mean()
    print(f'  same number of iterations at {100 * same:.2f} %')
for name, allowed in (('sigma', 1e-4), ('beta', 0.05)):
    a, b = g[name][good], w[name][good]
    known = (a > 0) & (b > 0)
    agrees &= bool(((a > 0) == (b > 0)).mean() > 0.999) if good.any() else True
    if not known.any():
        continue
    ratio = np.abs(a[known] / b[known] - 1)
    print(f'  {name}: known on one side only at {((a > 0) != (b > 0)).sum()}, otherwise '
          f'within {np.percentile(ratio, 99.9):.1e} at 99.9 %, {ratio.max():.1e} at most')
    agrees &= bool(np.percentile(ratio, 99.9) < allowed)

print('\nTimes, best of', args.repeat)
cpu = {0: run['solve_s'], 1: run['solve_s'] + run['reliability_s']}
for reliability, label in ((0, 'solve'), (1, 'solve and reliability')):
    up, compute, back = best[reliability][1]
    total = up + compute + back
    print(f'  {label}: CPU ({run["threads"]} threads) {cpu[reliability]:.3f} s, '
          f'this device {total:.3f} s = {up:.3f} up + {compute:.3f} + {back:.3f} back; '
          f'{cpu[reliability] / total:.1f} times as fast')
print(f'  longest single piece of work: {1000 * max(best[0][2], best[1][2]):.0f} ms')

print('\nAGREES with the CPU engine' if agrees else '\nDOES NOT AGREE with the CPU engine')
sys.exit(not agrees)
