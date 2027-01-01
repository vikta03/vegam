#!/usr/bin/env bash
# export.sh NET.pt RUNTIME TENSORRT_INCLUDE : trained network -> prepared network for this graphics card (models/model.trt.engine + wrapper).
# Needs ../build.sh to have run (for libvegam.so), Python with torch and onnx, and the card itself. Every build differs a little in speed: build a few and keep the fastest (bench8.py).
set -euo pipefail; cd "$(dirname "$(readlink -f "$0")")"; RT=$(readlink -f "$2"); INC=$(readlink -f "$3"); CUDA=${CUDA:-/usr/local/cuda}; CUDART=${CUDART:-$CUDA/lib64}; B=../build; mkdir -p $B ../models; ln -sfn "$RT" $B/rt
g++ -std=c++17 -O2 -Wno-deprecated-declarations -I"$INC" -I"$CUDA/include" ../native/trt_build.cc -o $B/trt_build -L$B/rt -l:libnvinfer.so.10 -l:libnvonnxparser.so.10 -L"$CUDART" -l:libcudart.so.13
python3 -W ignore variants.py "$1" $B/card.onnx att,see
LD_PRELOAD=$(readlink -f ../dist/vegam-2.0/libvegam.so) LD_LIBRARY_PATH="$RT:$CUDART" $B/trt_build $B/card.onnx ../models/model.trt.engine --strongly-typed --no-tf32 --min 8 --opt 8 --max 8 | tail -2
python3 ../../tools/wrap_trt_engine.py ../models/model.onnx ../models/model.trt.engine ../models/model.trt.onnx
