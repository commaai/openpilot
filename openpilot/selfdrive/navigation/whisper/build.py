#!/usr/bin/env python3
"""Makes libwhisper_voice.so on the device: whisper.cpp for the CPU with voice_whisper.cc.

usage: build.py WHISPER_CPP_DIR libwhisper_voice.so -march=armv8.2-a+fp16

source: github.com/ggml-org/whisper.cpp v1.9.6
  v1.9.6.tar.gz sha256 7ab15dc88022d2425ad94dcffd8abbf1b6d7018089b4e48d6b40780738e0b445
model: huggingface.co/ggerganov/whisper.cpp at 5359861c739e955e79d9a303bcbc70fb988958b1
  ggml-base.en-q8_0.bin sha256 a4d4a0768075e13cfd7e19df3ae2dbc4a68d37d36a7dad45e8410c9a34f8c87e
"""
import glob
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARCH = {'aarch64': 'arm', 'x86_64': 'x86'}


def main():
  src, out, *flags = sys.argv[1:]
  ggml = f"{src}/ggml/src"
  cpu = f"{ggml}/ggml-cpu"
  objects = f"{out}.objects"
  os.makedirs(objects, exist_ok=True)
  with open(f"{objects}/ggml-version.h", "w") as f:  # cmake makes it otherwise
    f.write('#pragma once\n#define GGML_VERSION "1"\n#define GGML_COMMIT "1"\n')

  flags += ["-O3", "-fPIC", "-fvisibility=hidden", "-ffunction-sections", "-fdata-sections", "-pthread", "-w", "-D_GNU_SOURCE", "-DNDEBUG",
            "-DGGML_USE_CPU", "-DGGML_USE_LLAMAFILE", "-DGGML_USE_CPU_REPACK", '-DWHISPER_VERSION="1.9.6"', f"-I{objects}",
            *(f"-I{src}/{d}" for d in ("include", "src", "ggml/include", "ggml/src", "ggml/src/ggml-cpu"))]
  folders = (ggml, cpu, f"{cpu}/arch/{ARCH[platform.machine()]}", f"{cpu}/llamafile", f"{cpu}/tiled")
  sources = [path for folder in folders for ext in ("c", "cpp") for path in glob.glob(f"{folder}/*.{ext}")]
  sources += [f"{src}/src/whisper.cpp", f"{src}/src/aneforge/whisper-aneforge.cpp", str(Path(__file__).resolve().parent / "voice_whisper.cc")]

  def build(path):
    obj = f"{objects}/{path.replace('/', '_')}.o"
    compiler = ["clang", "-std=c11"] if path.endswith(".c") else ["clang++", "-std=c++17"]
    subprocess.run([*compiler, *flags, "-c", path, "-o", obj], check=True)
    return obj

  with ThreadPoolExecutor() as pool:
    objs = list(pool.map(build, sources))
  subprocess.run(["clang++", "-shared", "-o", out, *objs, "-pthread", "-ldl", "-Wl,--gc-sections,-s,-z,defs,--wrap=pthread_create"], check=True)


if __name__ == "__main__":
  main()
