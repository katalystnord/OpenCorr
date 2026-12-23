#!/bin/sh
# The CPU engine against the shader, on real images: small, then 5 megapixels.
#
#   webgpu/compare.sh            on the software driver: the card is not opened
#   webgpu/compare.sh radeon     on the device whose name holds "radeon"
#
# Everything it makes goes into build/webgpu, which git ignores.
set -eu
cd "$(dirname "$0")/.."
device=${1:-software}
out=build/webgpu
threads=$(nproc)

if [ ! -x $out/icgn_reference ]; then
    cmake -S . -B $out -DOPENCORR_BUILD_WEBGPU_REFERENCE=ON ${CMAKE_ARGS:-} >/dev/null
    cmake --build $out --target icgn_reference -j "$((threads / 2))"
fi
if [ ! -x build/webgpu-venv/bin/python ]; then
    python3 -m venv build/webgpu-venv
    build/webgpu-venv/bin/pip install -q wgpu numpy
fi

pair="examples/2d_dic/oht_cfrp_0.bmp examples/2d_dic/oht_cfrp_4.bmp"
mkdir -p $out/small $out/large
echo "CPU engine, $threads threads ..."
$out/icgn_reference $pair $out/small 16 5 "$threads"
$out/icgn_reference $pair $out/large 16 5 "$threads" 7 3

status=0
for set in small large; do
    echo ""
    echo "=== $set ==="
    build/webgpu-venv/bin/python webgpu/icgn_webgpu.py $out/$set --device "$device" || status=1
done
exit $status
