#!/usr/bin/env bash
# build.sh RUNTIME [TENSORRT_INCLUDE] : the VEGAM 2 engine and its two graphics-card steps -> dist/vegam-2.0
# RUNTIME = folder with ONNX Runtime, TensorRT and CUDA 13 libraries (../tools/install_runtime.py --destination DIR --gpu makes DIR/lib).
# TENSORRT_INCLUDE = the headers of TensorRT 10.16 (folder "include" of github.com/NVIDIA/TensorRT); without it the card steps are not built.
# Put model.onnx, model.trt.engine and model.trt.onnx from vegam-2.0-linux-rtx30.tar.gz (v2.0.0 release) into models/ first.
set -euo pipefail; cd "$(dirname "$(readlink -f "$0")")"; RT=$(readlink -f "$1"); INC=${2:+$(readlink -f "$2")}; J=${JOBS:-4}; O=dist/vegam-2.0
mkdir -p build; rm -rf build/source; cp -r ../engine build/source; cp -r engine/. build/source/      # VEGAM 1's engine with the nine files that changed
mkdir -p build/link; ln -sfn "$(readlink -f "$RT/libonnxruntime.so.1")" build/link/libonnxruntime.so
[ -f build/lc0/build.ninja ] || meson setup build/lc0 build/source --buildtype=release --wrap-mode=nodownload --prefix=/usr/local -Dbuild_backends=false -Ddefault_backend=next-ort -Dgtest=false -Dnative_arch=false -Db_lto=false \
  -Dnext_ort_include="$PWD/../third_party/onnxruntime/include" -Dnext_ort_libdir="$PWD/build/link" > build/meson.log || { tail build/meson.log; exit 1; }
nice ninja -C build/lc0 -j "$J" lc0 | tail -1; rm -rf build/install; meson install -C build/lc0 --no-rebuild --destdir "$PWD/build/install" > /dev/null   # installing removes the library path of this machine
mkdir -p $O; cp build/install/usr/local/bin/lc0 $O/next-chess; readelf -d $O/next-chess | grep -q 'RUNPATH.*\[$ORIGIN/lib\]' || { echo "the program still points at this machine's folders"; exit 1; }
if [ -n "$INC" ]; then ln -sfn "$RT" build/rt; ${CUDA:-/usr/local/cuda}/bin/nvcc -std=c++17 -O3 -shared -Xcompiler -fPIC -arch=sm_86 -cudart shared -allow-unsupported-compiler -Xcompiler -Wno-deprecated-declarations -I"$INC" native/vegam_attention.cu -o $O/libvegam.so -Lbuild/rt -l:libnvinfer.so.10; fi
for f in model.onnx model.trt.engine model.trt.onnx; do [ -f models/$f ] && cp models/$f $O/ || echo "missing models/$f"; done
cp vegam.config README.md ../COPYING ../LICENSE-MODEL.md ../THIRD_PARTY.md $O/; cp vegam.in $O/vegam-2.0; chmod +x $O/vegam-2.0; echo "ready: $O (it still needs the libraries in $O/lib)"
