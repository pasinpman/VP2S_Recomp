# The Android runner: libmain.so, loaded by the app's SDLActivity (android/app), which calls SDL_main (bozo/main.cpp).
#
# Cross-compiled with the NDK's toolchain file (tools/vp2_android.py does the configure and build). It does not build
# the desktop tree's checks: it takes the game code and the generated IOP sources a finished desktop build left
# (build_usa/bozo/sources.cmake, build_usa/bozo_port/*-reference/), so build the PC runner first.
cmake_minimum_required(VERSION 3.21)
project(VP2S_Android LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
if(NOT ANDROID)
  message(FATAL_ERROR "android/native is for the NDK: configure with its android.toolchain.cmake")
endif()

get_filename_component(VP2S_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(VP2S_BUILD "${VP2S_ROOT}/build_usa" CACHE PATH "The desktop build folder (VP2S_BUILD)")
set(VP2S_BOZO_DATA "${VP2S_BUILD}/bozo")
set(VP2S_DESKTOP_RUNNER "${VP2S_BUILD}/bozo_port" CACHE PATH "The desktop runner's build tree (its generated IOP sources)")
set(BOZO_DIR "${VP2S_ROOT}/bozo")
foreach(required "${VP2S_BOZO_DATA}/sources.cmake" "${VP2S_DESKTOP_RUNNER}/dbc-native-reference/dbc_manager_iop.cpp")
  if(NOT EXISTS "${required}")
    message(FATAL_ERROR "${required} is missing: build the desktop runner first (vp2_bozo.py --stage build)")
  endif()
endforeach()

# char is signed on the PC (x86) and unsigned on arm64 by default: keep the PC's, which the code was written for.
add_compile_options(-fsigned-char)

# BozoEngine (the pinned release in external/BozoEngine, with patches/bozo_engine applied): the runtime and its SDL3 /
# OpenGL ES platform layer. No FFmpeg yet: movies are answered without pictures.
include("${VP2S_ROOT}/cmake/bozo_engine_fetch.cmake")
set(BOZO_APP ON CACHE BOOL "" FORCE)
set(BOZO_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
# Movies: a static FFmpeg (libavcodec + libavutil with the mpeg2video decoder) per ABI, made by
# tools/android_ffmpeg.sh into C:/Android/ffmpeg/<abi> (VP2S_FFMPEG_ROOT overrides). Without it the game
# stops at its first movie. The paths are set directly because the NDK toolchain confines find_library
# to its sysroot.
set(VP2S_FFMPEG_ROOT "C:/Android/ffmpeg/${ANDROID_ABI}" CACHE PATH "Android FFmpeg (include/, lib/) for this ABI")
if(EXISTS "${VP2S_FFMPEG_ROOT}/lib/libavcodec.a" AND EXISTS "${VP2S_FFMPEG_ROOT}/lib/libavutil.a")
  set(BOZO_FFMPEG_ROOT "${VP2S_FFMPEG_ROOT}" CACHE PATH "" FORCE)
  set(BOZO_AVCODEC "${VP2S_FFMPEG_ROOT}/lib/libavcodec.a" CACHE FILEPATH "" FORCE)
  set(BOZO_AVUTIL "${VP2S_FFMPEG_ROOT}/lib/libavutil.a" CACHE FILEPATH "" FORCE)
  set(BOZO_REQUIRE_FFMPEG ON CACHE BOOL "" FORCE)
else()
  message(WARNING "No Android FFmpeg in ${VP2S_FFMPEG_ROOT}: the game will stop at its first movie")
  set(BOZO_REQUIRE_FFMPEG OFF CACHE BOOL "" FORCE)
endif()
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory("${bozo_engine_tree}" engine EXCLUDE_FROM_ALL)

# SIMDe: the x86 intrinsics of the native sites over NEON (bozo/native_simd.h). Header-only.
include(FetchContent)
FetchContent_Declare(simde
  URL https://github.com/simd-everywhere/simde/archive/refs/tags/v0.8.2.tar.gz
  URL_HASH SHA256=ed2a3268658f2f2a9b5367628a85ccd4cf9516460ed8604eed369653d49b25fb
  DOWNLOAD_EXTRACT_TIMESTAMP ON)
FetchContent_MakeAvailable(simde)
add_library(vp2s_simde INTERFACE)
target_include_directories(vp2s_simde SYSTEM INTERFACE "${simde_SOURCE_DIR}")

# x86_64 (the emulator) keeps the desktop build's SSE/AVX2 paths (the music codec uses AVX2): the emulator passes the host CPU through.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(VP2S_SIMD_OPTIONS -mavx2)
else()
  set(VP2S_SIMD_OPTIONS)
endif()

# The game's own native code (the same list as bozo/CMakeLists.txt's vp2s_bozo_kernel).
set(KERNEL_SOURCES native_kernel.cpp native_timer.cpp native_settings.cpp native_seed.cpp native_modules.cpp
  native_controller.cpp native_frame.cpp native_bootstrap.cpp native_random.cpp native_math.cpp native_object_math.cpp
  native_trig.cpp native_frustum.cpp native_textures.cpp native_scene.cpp native_assets.cpp native_debug_font.cpp
  native_state_setup.cpp native_screen_rect.cpp native_battle_sprites.cpp native_capture_fade.cpp native_spr_writer.cpp
  native_screen_zoom.cpp native_flare.cpp native_occlusion.cpp native_depth_blur.cpp native_depth_probe.cpp
  native_glyphs.cpp native_ui_text.cpp native_warp.cpp native_entry_capture.cpp native_trail.cpp
  native_column_capture.cpp native_conditional_sites.cpp native_cheats.cpp native_camp_cheats.cpp
  native_settings_tabs.cpp native_button_prompts.cpp native_asset_pack.cpp
  native_publication.cpp native_widescreen.cpp native_ui_anchor.cpp native_ui_sprites.cpp native_state_ui.cpp
  native_media_buffer.cpp native_movie_video.cpp native_models.cpp native_frame_filter.cpp native_frame_copy.cpp
  native_dof.cpp native_haze.cpp native_scene_clip.cpp native_map_panel.cpp native_feedback.cpp
  native_particles.cpp native_particle_draws.cpp native_procedural.cpp native_procedural_draws.cpp
  native_ui_windows.cpp native_load_progress.cpp native_music.cpp)
list(TRANSFORM KERNEL_SOURCES PREPEND "${BOZO_DIR}/")
add_library(vp2s_bozo_kernel STATIC ${KERNEL_SOURCES} "${VP2S_BUILD}/native_music/codec.cpp")
# Off x86, SIMDe turns _mm_setcsr into fesetround(). The natives switch rounding around
# single vector ops (for example the bootstrap key), and without -frounding-math clang may
# move those ops across the call, which yields a wrong key and an empty module at frame 56.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|i686|AMD64")
  target_compile_options(vp2s_bozo_kernel PRIVATE -frounding-math)
endif()
target_include_directories(vp2s_bozo_kernel PUBLIC "${BOZO_DIR}" PRIVATE "${VP2S_ROOT}/port")
target_link_libraries(vp2s_bozo_kernel PUBLIC bozo_port vp2s_simde)
target_compile_options(vp2s_bozo_kernel PRIVATE ${VP2S_SIMD_OPTIONS} -Wno-unused-command-line-argument)
set_source_files_properties("${BOZO_DIR}/native_trig.cpp" "${BOZO_DIR}/native_frustum.cpp" "${BOZO_DIR}/native_music.cpp"
  "${VP2S_BUILD}/native_music/codec.cpp" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties("${BOZO_DIR}/native_math.cpp" PROPERTIES COMPILE_OPTIONS "-frounding-math;-ffp-contract=off")

# The recompiled game (build_usa/bozo/generated: 1,800 files).
include("${VP2S_BOZO_DATA}/sources.cmake")
add_library(vp2s_bozo_game STATIC ${VP2S_BOZO_SOURCES})
target_link_libraries(vp2s_bozo_game PUBLIC bozo_runtime_headers)
target_include_directories(vp2s_bozo_game PUBLIC "${VP2S_BOZO_DATA}/generated")
target_compile_options(vp2s_bozo_game PRIVATE -O1 -w -ffp-contract=off ${VP2S_SIMD_OPTIONS})

# The runner, with the IOP modules the desktop build recompiled.
set(REFS dbc-native-reference controller-reference sound-native-reference csm-native-reference csd-native-reference
  csi-native-reference)
list(TRANSFORM REFS PREPEND "${VP2S_DESKTOP_RUNNER}/")
add_library(main SHARED "${BOZO_DIR}/main.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/android_log.cpp"
  "${VP2S_DESKTOP_RUNNER}/dbc-native-reference/dbc_manager_iop.cpp"
  "${VP2S_DESKTOP_RUNNER}/controller-reference/ds2o_d_iop.cpp"
  "${VP2S_DESKTOP_RUNNER}/sound-native-reference/sound_device_library_iop.cpp"
  "${VP2S_DESKTOP_RUNNER}/csm-native-reference/csm__iop.cpp"
  "${VP2S_DESKTOP_RUNNER}/csd-native-reference/csd__iop.cpp"
  "${VP2S_DESKTOP_RUNNER}/csi-native-reference/csi__iop.cpp")
target_include_directories(main PRIVATE ${REFS})
target_link_libraries(main PRIVATE vp2s_bozo_game vp2s_bozo_kernel bozo_host bozo_app log android GLESv3 EGL)
target_compile_definitions(main PRIVATE VP2S_BOZO_WINDOW=1)
target_compile_options(main PRIVATE ${VP2S_SIMD_OPTIONS})
# SDL's JNI_OnLoad (it registers SDLActivity's native methods) lives in the static SDL3: keep it.
target_link_options(main PRIVATE "-Wl,--undefined=JNI_OnLoad" "-Wl,-z,max-page-size=16384")
