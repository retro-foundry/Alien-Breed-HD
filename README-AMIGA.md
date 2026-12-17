# Alien Breed 3D I - Amiga RTG

The native Amiga build uses the original levels, textures, sprites, weapon
graphics, sound effects and title artwork. The renderer stores textures and
its working data in accelerator Fast RAM. On compatible linear RGB565 PC
screens it draws directly into the hidden RTG bitmap and flips it when complete.
Other formats use a Fast RAM framebuffer and Picasso96 or CyberGraphX uploads.
Paula plays up to four original signed 8-bit sound effects from Chip RAM via
`audio.device` at period 443. The package includes stereo PCM recordings of the
original tracker modules, also played through Paula. Music is loaded in
small Fast RAM blocks so it can use fragmented memory.
At the water surface and underwater, the game enables the original Amiga
hardware audio low-pass filter through CIA-A PA1. Above water it bypasses
that filter, and on exit it restores the previous system setting.

## Playing

- AmigaOS 3.1 or later with a working RTG driver and a 68060-compatible CPU.
- Fast RAM is required. The 320x240 performance tests use 40 MB of accelerator
  Fast RAM for the measurements below. With less memory the game can
  use smaller or disabled optional caches. If a required allocation cannot fit, the game
  reports the requested allocation size, available Fast RAM and largest free block
  in an AmigaOS requester and in `ab3d.log`. More memory allows higher
  resolutions on modern accelerators. A 24 MB test reached the title menu,
  played Level 1 and exited cleanly with reduced wall caches. The 16 MB test
  displayed a clear Fast RAM error when the title recording could not fit.
- Extract the entire `AB3D-RTG` directory. Double-click the game icon in
  Workbench or run `AB3D-RTG` from the Amiga shell. If necessary, use
  `Protect AB3D-RTG +e`.
- Choose an available RTG resolution and color depth in the AmigaOS screen
  mode requester, then select **Play**. A 16-bit mode has the lowest video
  bandwidth requirement. The game renders at the chosen resolution.
- The title screen and in-game menus use a minimum RTG resolution of 640x480,
  temporarily switching screens if the chosen gameplay mode is smaller.
- Level briefings temporarily open a larger RTG screen when the gameplay mode
  cannot fit all the text at its native font size. Dismissing the briefing
  returns to the selected gameplay resolution.
- The normal title menu, keyboard/mouse controls, gamepad controls, options
  and saved games use the shared Alien Breed HD game code. Press Escape to
  open the in-game menu.

The executable reads `ab3d.ini` and writes its log and saved preferences in
its own directory. For automated testing, `--width 640 --height 480` selects
an available resolution directly, optionally with `--depth 16` or
`--depth 32`. `--nosound` disables audio, and
`--benchmark 120 --level 1 --profile-render` runs and profiles 120 frames
of the first level. Add `--turn` to rotate at the starting position. Use
`--benchmark 360 --level 1 --walk --turn` to walk forward for 3.6 seconds,
then rotate in the next part of the level. `--profile-coarse` also reports
rendering, presentation, and actual FPS samples during normal gameplay.
Both profiling options add timing overhead. Omit them when measuring FPS. `--fast-ram-raster` forces drawing in Fast RAM
when using an RTG board whose video memory is slower for CPU rendering.

Use `--benchmark 1 --level 1 --verify-water-filter --width 320 --height 240 --depth 16`
to exercise the original Level A water surface, with Paula playback in each
filter state. The log reports the CIA-A filter state and its restoration on
exit. In WinUAE, select emulated audio filtering (`sound_filter=emulated`).

## Performance

In patched, cycle-timed WinUAE at 50 MHz on a 68060 with 40 MB Fast RAM,
320x240 RGB565 PC, direct RTG rendering, Paula audio and the FPS counter
enabled, the following benchmarks measured actual rendered frames:

| Level 1 scene | Frames per second |
| --- | ---: |
| Rotating at the starting position (180 frames) | 54.0 |
| Walking forward (first 3.6 seconds) | 29.9 |
| Walking and rotating (360 frames) | 35.6 |

Native 320x240 gameplay does not yet sustain the 50 Hz target. The opening
view is substantially faster than more complex rooms. A normal title-menu and briefing playthrough with coarse profiling enabled
reported HUD samples as low as 21 FPS while walking and turning. Wall and
floor rasterization account for most of the additional CPU work in complex
views.

The renderer retains native-resolution geometry, texture sampling, sprite
clipping and 50 Hz gameplay simulation. It reuses exact opaque terrain groups
during stationary views. The measured RTG upload time was zero in the walking
benchmark, with 360 of 360 frames drawn directly into RTG pages. Paula reported
no underruns or errors. Rendering time varies with scene complexity and real
RTG hardware performance.

## Building

Use CMake, Ninja, Python 3, FFmpeg with libopenmpt, and
`m68k-amigaos-gcc` with clib2, AmigaOS NDK and CyberGraphX headers.
The SDL2 headers are obtained by CMake for the port's shared API declarations.

```sh
cmake -S . -B build/amiga-rtg -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/amiga-m68k.cmake
cmake --build build/amiga-rtg --target ab3d_amiga_package
```

The playable directory and ZIP archive are under `build/amiga-rtg/package`.
The package losslessly expands the original compressed assets during the host build
for faster startup on the Amiga.
`AB3D_AMIGA_FFMPEG` can specify a particular FFmpeg executable during configuration.
