#!/bin/sh
# The CPU engine against the shaders: photographs, small and of 5 megapixels, then volumes,
# one made and one real.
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

if [ ! -x $out/icgn3d_reference ]; then
    cmake -S . -B $out -DOPENCORR_BUILD_WEBGPU_REFERENCE=ON ${CMAKE_ARGS:-} >/dev/null
    cmake --build $out --target icgn_reference icgn3d_reference -j "$((threads / 2))"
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

mkdir -p $out/made $out/foam
# the software driver takes 40 ms a point here
if [ "$device" = software ]; then step=22; else step=5; fi
$out/icgn3d_reference made - $out/made 10 7 "$threads"
$out/icgn3d_reference examples/dvc/al_foam4_0.bin examples/dvc/al_foam4_1.bin $out/foam 16 $step "$threads"
for set in made foam; do
    echo ""
    echo "=== $set ==="
    build/webgpu-venv/bin/python webgpu/icgn3d_webgpu.py $out/$set --device "$device" || status=1
done
exit $status
