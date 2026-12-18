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
  src/platform/amiga/amiga_audio.c src/platform/amiga/amiga_raster.c)
target_include_directories(ab3d1 PRIVATE src src/platform/amiga third_party "${sdl2_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(ab3d1 PRIVATE AB3D_AMIGA AB3D_NATIVE_RGB565 AB3D_NO_THREADS AB3D_RELEASE
  SDL_MAIN_HANDLED AB3D_CW_COL_MAJOR=0 SKY_BILINEAR_FILTER=0 AB3D_ENABLE_FLOOR_COL_FAST=1)
target_compile_options(ab3d1 PRIVATE -O3 -fomit-frame-pointer -fno-strict-aliasing)
target_link_libraries(ab3d1 PRIVATE m)
set_target_properties(ab3d1 PROPERTIES OUTPUT_NAME AB3D-RTG SUFFIX "")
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
    --output "${CMAKE_CURRENT_BINARY_DIR}/package/AB3D-RTG"
    --ffmpeg "${AB3D_AMIGA_FFMPEG}" --unpacker "${AB3D_AMIGA_SB_UNPACK}"
    --cpu "${AB3D_AMIGA_CPU}"
  COMMAND ${CMAKE_COMMAND} -E chdir "${CMAKE_CURRENT_BINARY_DIR}/package"
    ${CMAKE_COMMAND} -E tar cf "AB3D-RTG-${AB3D_AMIGA_CPU}.zip" --format=zip -- AB3D-RTG
  DEPENDS ab3d1 VERBATIM)
