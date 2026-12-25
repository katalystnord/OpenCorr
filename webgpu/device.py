"""Opening a device and handing it work in pieces; shared by icgn_webgpu.py and
icgn3d_webgpu.py.

The software driver is the default on purpose: a graphics card is only used when it
is named, and is not even opened otherwise.
"""

import os
import sys
import time

LAVAPIPE = '/usr/share/vulkan/icd.d/lvp_icd.json'
# Some systems reset the card when one piece of work runs for about 2 s, and
# the desktop stands still meanwhile.
TARGET_DISPATCH_S = 0.1


def keep_card_shut(name):
    """To be called before wgpu is loaded: the card's own driver stays out of it."""
    if name == 'software' and sys.platform == 'linux':
        os.environ['VK_DRIVER_FILES'] = LAVAPIPE
        os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'


def open_device(name, need):
    """The adapter and device whose name holds `name`, with buffers of `need` bytes."""
    import wgpu
    adapters = [a for a in wgpu.gpu.enumerate_adapters_sync()
                if a.info['backend_type'] != 'OpenGL']
    for adapter in adapters:
        if (adapter.info['adapter_type'] == 'CPU' if name == 'software'
                else name.lower() in adapter.info['device'].lower()):
            break
    else:
        sys.exit(f"no device matches {name!r}; found: "
                 + (', '.join(a.info['device'] for a in adapters) or 'none'))
    limits = ('max-storage-buffer-binding-size', 'max-buffer-size')
    have = min(adapter.limits[k] for k in limits)
    if need > have:
        sys.exit(f'needs a buffer of {need >> 20} MiB; this device allows {have >> 20}')
    return adapter, adapter.request_device_sync(
        required_limits={k: adapter.limits[k] for k in limits})


def in_pieces(device, pipeline, group, params, count, per_group, batch, params_for):
    """Runs all `count` points; returns the time of the longest piece in seconds."""
    first, longest = 0, 0.0
    while first < count:
        n = min(batch, count - first)
        start = time.perf_counter()
        device.queue.write_buffer(params, 0, params_for(first, n))
        encoder = device.create_command_encoder()
        work = encoder.begin_compute_pass()
        work.set_pipeline(pipeline)
        work.set_bind_group(0, group)
        work.dispatch_workgroups((n + per_group - 1) // per_group)
        work.end()
        device.queue.submit([encoder.finish()])
        device.queue.on_submitted_work_done_sync()
        took = time.perf_counter() - start
        longest = max(longest, took)
        first += n
        # Grown by at most four at a time from a small start, so that no device
        # is handed more than it has shown it can do in time.
        batch = max(per_group, min(int(batch * min(4.0, TARGET_DISPATCH_S / took)),
                                   65535 * per_group))
    return longest
