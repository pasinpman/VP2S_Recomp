#!/bin/bash
# Static FFmpeg for the Android port: libavcodec (mpeg2video decoder, mpegvideo parser) and libavutil only.
#   tools/android_ffmpeg.sh <arm64-v8a|x86_64> [ffmpeg source dir]
# Source: the signed release tarball https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz (the PC build's version).
# Needs Git Bash, the NDK (its GNU make and cmp) and MSYS2 UCRT64 gcc as the host compiler. Output goes to
# C:/Android/ffmpeg/<abi>, where android/native/CMakeLists.txt looks for it (VP2S_FFMPEG_ROOT overrides).
# The NDK's make is a native Windows program, so paths are given as C:/... and the generated makefiles are fixed up.
set -e
ABI=${1:?abi}; SRC=${2:-C:/Android/dl/ffmpeg/ffmpeg-9.1}
NDK=${ANDROID_NDK:-/c/Android/Sdk/ndk/30.0.16248370}; T=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin  # PATH entries in /c/ form
export PATH="/c/msys64/ucrt64/bin:$NDK/prebuilt/windows-x86_64/bin:$T:$PATH"
mkdir -p C:/Android/ffmpeg-build/tmp; export TMPDIR=C:/Android/ffmpeg-build/tmp TEMP=C:/Android/ffmpeg-build/tmp TMP=C:/Android/ffmpeg-build/tmp
case $ABI in
  arm64-v8a) ARCH=aarch64; TRIPLE=aarch64-linux-android29; EXTRA="";;
  x86_64) ARCH=x86_64; TRIPLE=x86_64-linux-android29; EXTRA="--disable-x86asm";;
  *) echo "unknown abi $ABI"; exit 1;;
esac
B=C:/Android/ffmpeg-build/$ABI; P=C:/Android/ffmpeg/$ABI
rm -rf $B; mkdir -p $B; cd $B
$SRC/configure --prefix=$P --target-os=android --arch=$ARCH --enable-cross-compile \
  --cc=clang.exe --host-cc=gcc.exe --cxx=clang++.exe --ld=clang.exe --ar=llvm-ar.exe --ranlib=llvm-ranlib.exe \
  --nm=llvm-nm.exe --strip=llvm-strip.exe \
  --extra-cflags="--target=$TRIPLE -fPIC -O2" --extra-ldflags="--target=$TRIPLE" \
  --enable-static --disable-shared --enable-pic --disable-programs --disable-doc --disable-network --disable-autodetect \
  --disable-everything --disable-avformat --disable-avdevice --disable-avfilter --disable-swscale --disable-swresample \
  --enable-decoder=mpeg2video --enable-parser=mpegvideo $EXTRA > configure.out 2>&1 || { tail -30 configure.out; exit 1; }
S=$(cd "$SRC" && pwd); sed -i "s#$S#$SRC#g; s#/c/Android/#C:/Android/#g" Makefile ffbuild/config.mak
make -j"$(nproc)" > make.out 2>&1 || { tail -30 make.out; exit 1; }
# make install needs tools this shell lacks; copy the libraries and headers instead.
rm -rf $P; mkdir -p $P/lib $P/include/libavcodec $P/include/libavutil
cp libavcodec/libavcodec.a libavutil/libavutil.a $P/lib/
for l in libavcodec libavutil; do cp $SRC/$l/*.h $P/include/$l/; done
cp libavutil/avconfig.h libavutil/ffversion.h $P/include/libavutil/
echo "FFmpeg for $ABI in $P"
