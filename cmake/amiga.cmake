# The Amiga implements the SDL2 display/input subset directly. Only the SDL
# headers (the shared API used by display.c and input.c) are needed.
include(FetchContent)
FetchContent_Declare(SDL2 GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
  GIT_TAG release-2.30.11 GIT_SHALLOW TRUE)
FetchContent_GetProperties(SDL2)
if(NOT sdl2_POPULATED)
  FetchContent_Populate(SDL2)
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/game_sources.cmake")
list(REMOVE_ITEM SOURCES src/audio.c)
add_executable(ab3d1 ${SOURCES}
  src/platform/amiga/amiga_platform.c src/platform/amiga/amiga_video.c
  src/platform/amiga/amiga_audio.c src/platform/amiga/amiga_cd_music.c
  src/platform/amiga/amiga_wav.c src/platform/amiga/amiga_wav_stream.c
  src/platform/amiga/amiga_raster.c)
set(AB3D_AMIGA_WAV_BLOCK_BYTES 4096 CACHE STRING "Bytes per WAV refill (2048, 4096 or 8192)")
set(AB3D_AMIGA_WAV_DMA_FRAMES 1024 CACHE STRING "Frames per WAV DMA slot (512, 1024 or 2048)")
if(NOT AB3D_AMIGA_WAV_BLOCK_BYTES MATCHES "^(2048|4096|8192)$" OR
   NOT AB3D_AMIGA_WAV_DMA_FRAMES MATCHES "^(512|1024|2048)$")
  message(FATAL_ERROR "Invalid Amiga WAV block size or DMA slot length")
endif()
target_include_directories(ab3d1 PRIVATE src src/platform/amiga third_party "${sdl2_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(ab3d1 PRIVATE AB3D_AMIGA AB3D_NATIVE_RGB565 AB3D_NO_THREADS AB3D_RELEASE
  AB3D_AMIGA_WAV_BLOCK_BYTES=${AB3D_AMIGA_WAV_BLOCK_BYTES} AB3D_AMIGA_WAV_DMA_FRAMES=${AB3D_AMIGA_WAV_DMA_FRAMES}
  SDL_MAIN_HANDLED AB3D_CW_COL_MAJOR=0 SKY_BILINEAR_FILTER=0 AB3D_ENABLE_FLOOR_COL_FAST=1)
target_compile_options(ab3d1 PRIVATE "-m${AB3D_AMIGA_CPU}" -O3 -fomit-frame-pointer -fno-strict-aliasing)
target_link_options(ab3d1 PRIVATE "-m${AB3D_AMIGA_CPU}")
target_link_libraries(ab3d1 PRIVATE m)
if(AB3D_WITH_AMIGA_AGA)
  set(amiga_display AGA)
  get_filename_component(compiler_dir "${CMAKE_C_COMPILER}" DIRECTORY)
  find_program(AB3D_AMIGA_VASM vasmm68k_mot HINTS "${compiler_dir}" REQUIRED)
  set(kalms_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/kalms")
  set(c2p_source "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/amiga/aga_c2p.s")
  set(c2p_object "${CMAKE_CURRENT_BINARY_DIR}/aga_c2p.o")
  add_custom_command(OUTPUT "${c2p_object}"
    COMMAND "${AB3D_AMIGA_VASM}" -quiet -Fhunk "-m${AB3D_AMIGA_CPU}"
      "-I${kalms_dir}" -o "${c2p_object}" "${c2p_source}"
    DEPENDS "${c2p_source}" "${kalms_dir}/c2p1x1_8_c3_sc_stride.s" VERBATIM)
  set_source_files_properties("${c2p_object}" PROPERTIES EXTERNAL_OBJECT TRUE)
  set(aga_palette "${CMAKE_CURRENT_BINARY_DIR}/generated/aga_base_palette.h")
  file(GLOB aga_sprite_palettes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/amiga/data/pal/*.pal")
  set(aga_palette_inputs ${aga_sprite_palettes})
  foreach(name FloorPalScaled BumpPalScaled SmoothBumpPalScaled)
    list(APPEND aga_palette_inputs "${CMAKE_CURRENT_SOURCE_DIR}/amiga/data/pal/${name}")
  endforeach()
  add_custom_command(OUTPUT "${aga_palette}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/aga_palette.py" "${aga_palette}" ${aga_palette_inputs}
    DEPENDS tools/aga_palette.py tools/dos_palette.py ${aga_palette_inputs} VERBATIM)
  target_sources(ab3d1 PRIVATE src/platform/amiga/amiga_aga.c src/platform/amiga/aga_palette.c "${aga_palette}" "${c2p_object}")
  target_compile_definitions(ab3d1 PRIVATE AB3D_AMIGA_AGA)
  add_executable(ab3d_aga_pixels EXCLUDE_FROM_ALL tests/amiga_aga_pixels.c
    src/platform/amiga/aga_palette.c "${aga_palette}" "${c2p_object}")
  target_include_directories(ab3d_aga_pixels PRIVATE src src/platform/amiga "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(ab3d_aga_pixels PRIVATE AB3D_AMIGA AB3D_NATIVE_RGB565)
  set_target_properties(ab3d_aga_pixels PROPERTIES OUTPUT_NAME AGA-Pixels SUFFIX "")
else()
  set(amiga_display RTG)
endif()
set_target_properties(ab3d1 PROPERTIES OUTPUT_NAME "AB3D-${amiga_display}" SUFFIX "")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
execute_process(COMMAND ${Python3_EXECUTABLE} -c
  "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from dos_math import write_math_tables; write_math_tables(Path(sys.argv[2]))"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools" "${CMAKE_CURRENT_BINARY_DIR}/generated"
  RESULT_VARIABLE math_result)
if(NOT math_result EQUAL 0)
  message(FATAL_ERROR "Failed to generate integer mixer constants")
endif()
set(AB3D_AMIGA_FFMPEG "ffmpeg" CACHE STRING "FFmpeg with libopenmpt for packaging")
# Decompress the original =SB= assets with the existing host-side decoder.
# Keep slow startup decompression off the Amiga CPU.
set(AB3D_AMIGA_ASSET_TOOLS "${CMAKE_CURRENT_BINARY_DIR}/asset-tools")
set(AB3D_AMIGA_SB_UNPACK "${AB3D_AMIGA_ASSET_TOOLS}/bin/sb_unpack")
if(CMAKE_HOST_WIN32)
  string(APPEND AB3D_AMIGA_SB_UNPACK ".exe")
endif()
add_custom_target(ab3d_amiga_package
  COMMAND ${CMAKE_COMMAND} -S "${CMAKE_CURRENT_SOURCE_DIR}/tools/dos-assets" -B "${AB3D_AMIGA_ASSET_TOOLS}"
    -G Ninja -DCMAKE_BUILD_TYPE=Release
  COMMAND ${CMAKE_COMMAND} --build "${AB3D_AMIGA_ASSET_TOOLS}" --config Release
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/package_amiga.py"
    --source "${CMAKE_CURRENT_SOURCE_DIR}" --exe "$<TARGET_FILE:ab3d1>"
    --output "${CMAKE_CURRENT_BINARY_DIR}/package/AB3D-${amiga_display}" --display "${amiga_display}"
    --ffmpeg "${AB3D_AMIGA_FFMPEG}" --unpacker "${AB3D_AMIGA_SB_UNPACK}"
    --cpu "${AB3D_AMIGA_CPU}"
  DEPENDS ab3d1 VERBATIM)
