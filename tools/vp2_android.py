#!/usr/bin/env python3
"""Build, package and install the Android runner (android/), and copy the player's own game data to a device.

Needs a finished desktop build first (vp2_bozo.py --stage build): the Android build reuses its generated game code
and IOP sources. Nothing here downloads or packages game data; `push` copies the files the PC pipeline made from the
player's own disc to the player's own device over adb.

  python tools/vp2_android.py build   [--abi arm64-v8a|x86_64 ...]   NDK configure + build of libmain.so
  python tools/vp2_android.py apk     [--abi ...]                    strip into android/app/jniLibs, Gradle assembleDebug
  python tools/vp2_android.py install [--serial S]                   adb install the debug APK
  python tools/vp2_android.py push    --iso FILE [--serial S]        the disc image and build_usa data to the app folder
  python tools/vp2_android.py run     [--serial S]                   start the game and follow its log

Environment: ANDROID_HOME (default C:/Android/Sdk), VP2S_BUILD (default build_usa), JAVA_HOME for Gradle.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "com.vp2s.silmeria"
DEVICE_DATA = f"/sdcard/Android/data/{PACKAGE}/files"
NDK_VERSION = "30.0.16248370"
CMAKE_VERSION = "4.1.2"
EXE = ".exe" if os.name == "nt" else ""


def sdk() -> Path:
    return Path(os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or "C:/Android/Sdk")


def build_dir() -> Path:
    return ROOT / os.environ.get("VP2S_BUILD", "build_usa")


def run(cmd: list[str], **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def adb(serial: str | None) -> list[str]:
    base = [str(sdk() / "platform-tools" / f"adb{EXE}")]
    return base + (["-s", serial] if serial else [])


def build(abis: list[str]) -> None:
    ndk = sdk() / "ndk" / NDK_VERSION
    cmake_bin = sdk() / "cmake" / CMAKE_VERSION / "bin"
    for abi in abis:
        out = build_dir() / f"android-{abi}"
        if not (out / "CMakeCache.txt").exists():
            run([cmake_bin / f"cmake{EXE}", "-S", ROOT / "android/native", "-B", out, "-G", "Ninja",
                 f"-DCMAKE_MAKE_PROGRAM={(cmake_bin / f'ninja{EXE}').as_posix()}",
                 f"-DCMAKE_TOOLCHAIN_FILE={(ndk / 'build/cmake/android.toolchain.cmake').as_posix()}",
                 f"-DANDROID_ABI={abi}", "-DANDROID_PLATFORM=android-29", "-DANDROID_STL=c++_static",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DVP2S_BUILD={build_dir().as_posix()}"])
        run([cmake_bin / f"cmake{EXE}", "--build", out, "--target", "main"])


def apk(abis: list[str]) -> None:
    strip = sdk() / "ndk" / NDK_VERSION / "toolchains/llvm/prebuilt" / ("windows-x86_64" if os.name == "nt" else "linux-x86_64") / "bin" / f"llvm-strip{EXE}"
    for abi in abis:
        built = build_dir() / f"android-{abi}" / "libmain.so"
        target = ROOT / "android/app/jniLibs" / abi / "libmain.so"
        target.parent.mkdir(parents=True, exist_ok=True)
        run([strip, "--strip-debug", "-o", target, built])
    gradle = ROOT / "android" / ("gradlew.bat" if os.name == "nt" else "gradlew")
    run([gradle, "assembleDebug", "-q"], cwd=ROOT / "android")


def install(serial: str | None) -> None:
    run(adb(serial) + ["install", "-r", ROOT / "android/app/build/outputs/apk/debug/app-debug.apk"])


# What the runner reads at run time (bozo/main.cpp, relative to build_usa/): the packs where there are packs.
DATA = [
    "bozo/images", "bozo/glyphs", "bozo/textures.manifest", "bozo/item_names.txt",
    "bozo/particle_materials.pack", "bozo/meshes.pack", "vp2_textures.pack", "native_music", "extract/iop",
]


def push(iso: Path, serial: str | None) -> None:
    b = build_dir()
    remote = f"{DEVICE_DATA}/build_usa"
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    for rel in DATA:
        source = b / rel
        if not source.exists():
            sys.exit(f"{source} is missing: finish the desktop build first")
        parent = f"{remote}/{Path(rel).parent.as_posix()}".rstrip("/.")
        run(adb(serial) + ["shell", "mkdir", "-p", parent], env=env)
        run(adb(serial) + ["push", source, parent + "/"], env=env)
    run(adb(serial) + ["push", iso, f"{DEVICE_DATA}/silmeria.iso"], env=env)


def start(serial: str | None) -> None:
    run(adb(serial) + ["logcat", "-c"])
    run(adb(serial) + ["shell", "am", "start", "-n", f"{PACKAGE}/.SilmeriaActivity"])
    run(adb(serial) + ["logcat", "-s", "vp2s:*", "SDL:*", "AndroidRuntime:E", "DEBUG:*", "libc:*"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["build", "apk", "install", "push", "run"])
    p.add_argument("--abi", action="append", choices=["arm64-v8a", "x86_64"])
    p.add_argument("--serial")
    p.add_argument("--iso", type=Path)
    a = p.parse_args()
    abis = a.abi or ["arm64-v8a"]
    if a.step == "build":
        build(abis)
    elif a.step == "apk":
        apk(abis)
    elif a.step == "install":
        install(a.serial)
    elif a.step == "push":
        if not a.iso:
            p.error("push needs --iso (your own USA disc image)")
        push(a.iso, a.serial)
    else:
        start(a.serial)


if __name__ == "__main__":
    main()
