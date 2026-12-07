# Android port (work in progress)

The PC runner (`bozo/main.cpp`, BozoEngine's window mode) built for Android with the NDK and wrapped in SDL3's
activity. Rendering goes through BozoEngine's OpenGL table on an OpenGL ES 3.0 context (shaders rewritten to GLSL ES at
compile time); the x86 SSE code of the native sites runs on arm64 through SIMDe (`bozo/native_simd.h`).

Nothing of the game is in this folder or in the APK. The game code is recompiled on your PC from your own disc, and
the app reads your disc image and the PC build's data from its own folder on the device.

## Layout

- `native/CMakeLists.txt`: `libmain.so` (engine + game code + runner). Reuses the desktop build's generated sources.
- `app/`: the Gradle app. `org/libsdl/app` is SDL 3.4.20's Java glue, unchanged (zlib licence, `LICENSE-SDL.txt`).
  `SilmeriaActivity` passes `--window --iso <file>` and points the runner at its data folder.
- Engine changes live in `patches/bozo_engine/0.7.31-android.patch` (apply after the display-pacing patch).

## Build and run

Prerequisites: a finished desktop build (`vp2_bozo.py --stage build`), the Android SDK with NDK 30.0.16248370 and
CMake 4.1.2, JDK 17+.

```
bash tools/android_ffmpeg.sh arm64-v8a                # once per ABI: static FFmpeg 9.1 (MPEG-2 only) for the movies
python tools/vp2_android.py build --abi arm64-v8a      # or x86_64 for the emulator
python tools/vp2_android.py apk   --abi arm64-v8a
python tools/vp2_android.py install
python tools/vp2_android.py push  --iso "<your USA disc image>.iso"
python tools/vp2_android.py run
```

`push` copies about 3 GB of PC build output plus the 4.7 GB disc image to
`/sdcard/Android/data/com.vp2s.silmeria/files/`.

## Not done yet

- Touch controls (a Bluetooth or USB controller works through SDL's gamepad support).
- On-device setup from the disc alone (the data still comes from the PC pipeline).

## Status (2026-12-07)

On an AYN Odin 3 (Android 15, Adreno 830) the game boots, plays its movies and music at 60 fps and takes an
Xbox controller. Logcat on that device drops info-level app logs; put `PS2X_LOG_FILE=<path>` in `files/env.txt`
to get the runner's log as a file.

Both ABIs boot to the first screen (screen-size prompt) at 60 fps with sound on the Android 15 emulator: x86_64
natively, arm64-v8a through the emulator's ARM translation. Not yet tried on a phone.

Debug switches: `files/args.txt` replaces the default `--window` (for example `--frames 600` for a headless run),
and `files/env.txt` holds extra `NAME=VALUE` lines for the runner's environment.

Off x86 the native kernel is built with `-frounding-math`: SIMDe turns `_mm_setcsr` into `fesetround()`, and
without the flag clang moves the vector ops out of the natives' rounding guards (the boot key came out wrong and
the first game module stayed empty, a jump to 0 at frame 56).
