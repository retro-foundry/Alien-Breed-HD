# Alien Breed 3D I on Amiga

## AGA edition

Extract the `AB3D-AGA` drawer and run `AB3D-AGA` from Workbench or Shell.
Use an accelerated AGA Amiga with AmigaOS 3.1+, 2 MB Chip RAM and accelerator
Fast RAM. The PAL benchmark below used 40 MB of Fast RAM. The two gameplay
bitmaps together use 160 KiB of Chip RAM at 320×256. Choose the 68020 executable for a compatible
accelerator such as PiStorm, or the 68060 executable for a classic 68060.

Gameplay opens at 320×256 on PAL and 320×200 on NTSC. PAL also accepts
`--width 320 --height 240` or `--height 200`. Briefings open a 640-pixel-wide
native screen. Menus, HUD, water, damage flashes and Paula audio use the same
game code as the RTG edition.

The display uses eight indexed bitplanes. At title and level entry the game
samples the composed frame in eight horizontal bands. Each band gets 32
additional 12-bit colours chosen for their frequency and the error of their
nearest shared pen. The 192 shared pens include exact greys and UI primaries.
This permits up to 448 distinct colours per frame and 224 per band. Actual
counts depend on the scene. The Copper loads eight pens on each of the four
lines before a band boundary, into the bank the next band uses.

The converter maps RGB565 pixels into the byte order expected by Mikael
Kalms' three-stage C2P and writes eight planes directly to the hidden page.
An optional Fast RAM snapshot lets it skip a 160-pixel span once an exact
comparison confirms that the destination page already holds those pixels
with the current palette. The snapshot takes 160 KiB at 320×256. Briefings
use the shared colour table and dispense with the 512 KiB of band lookup
tables that gameplay needs.

These fixed-tick runs used cycle-timed WinUAE, a 50 MHz 68060, a 320×256 PAL
display and sound disabled. Transfer time includes palette lookup, C2P and
writes to the hidden page. The previous build converted the complete frame
on every presentation.

| Scene | Frames | Previous FPS | Optimized FPS | Previous transfer | Optimized transfer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Level 1 turning | 120 | 19.8 | 20.9 | 27.0 ms | 24.0 ms |
| Level 1 stationary | 120 | 23.2 | 42.2 | 26.8 ms | 3.8 ms |
| Level 3 water drop | 90 | 17.9 | 20.7 | 26.9 ms | 19.0 ms |

Run `AB3D-AGA --benchmark 120 --level 1 --turn --fixed-ticks --nosound`
to reproduce the turn. Omit `--turn` for the stationary run. The water run
uses `--benchmark 90 --level 3 --water-drop --fixed-ticks --nosound`.
On the 68020 build, a 36-frame NTSC turn at 320×200 on the same 50 MHz
emulator profile reduced transfer time from 61.0 to 39.9 ms per frame.

The original Copper chunky renderer used the register banks differently.
Its seven repeating bitplanes selected 96 colour slots across each of 80
logical rows. Each 416-byte list row contained three sets of 32 colour
MOVEs plus control instructions. Walls and objects used `XTOCOPX` to find
the MOVE data word for a column. The CPU wrote the shaded 0RGB value there.
`BPLCON4` alternated the visible half of the palette while `BPLCON3` selected
the banks to refill. The game flipped the completed list through `COP2LC`.
The AGA edition uses that inactive-bank principle while retaining individual
320-wide pixels. See [the original row builder](amiga/ScreenSetup.s),
[the wall writer](amiga/WallRoutine3.ChipMem.s) and [the list flip](amiga/AB3DI.s).

Build with the same GCC toolchain as RTG and `vasmm68k_mot` from the Amiga
compiler distribution. The CPU defaults to 68060. Set
`-DAB3D_AMIGA_CPU=68020` in a separate build directory for that variant.

```sh
cmake -S . -B build/amiga-aga -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/amiga-m68k.cmake -DAB3D_WITH_AMIGA_AGA=ON
cmake --build build/amiga-aga --target ab3d_amiga_package
```

The playable drawer and `ABHD-AGA-<cpu>-<version>.zip` are in
`build/amiga-aga/package/`. The port adapts Kalms' public-domain routine
to accept the plane stride at each call for both gameplay and briefing
sizes. [Upstream eight-plane converter](https://github.com/Kalmalyzer/kalms-c2p/blob/d8ecf79a3325615305dd800ae7704b518e0d9dda/normal/c2p1x1_8_c3_sc_gen.s)

For the bitplane regression, build target `ab3d_aga_pixels` and run
`AGA-Pixels` from an Amiga Shell. It checks all 65,536 RGB565PC inputs, decodes
the eight planes at all six sizes, and verifies alternating pages across pixel
and palette changes. Two 448-colour test frames matched their RGB references
at every displayed pixel on both PAL and NTSC. A 32-frame Level 1 replay
also matched all 2,621,440 pen indices from the previous full-frame converter.

## RTG edition

The native Amiga build uses the original levels, textures, sprites, weapon
graphics, sound effects and title artwork. The renderer stores textures and
composes the complete scene and overlays in accelerator Fast RAM on every
RTG board. It uploads the completed framebuffer sequentially through
Picasso96 or CyberGraphX and flips the hidden bitmap when available.
Paula plays up to four original signed 8-bit sound effects from Chip RAM via
`audio.device` at period 443. The package includes stereo PCM recordings of the
original tracker modules, also played through Paula. Music is loaded in
small Fast RAM blocks so it can use fragmented memory. Optional soundtrack
WAVs stream from disk through a Fast RAM queue.
At the water surface and underwater, the game enables the original Amiga
hardware audio low-pass filter through CIA-A PA1. Above water it bypasses
that filter, and on exit it restores the previous system setting.

## Playing

- AmigaOS 3.1 or later with a working RTG driver. Choose the **68020 build
  for modern accelerators** such as PiStorm and other fast 68k-compatible
  implementations. Choose the 68060 build for a classic 68060 accelerator.
  The 68020 build targets that instruction set and still requires a fast CPU.
- Fast RAM is required. The 320x240 performance tests use 40 MB of accelerator
  Fast RAM for the measurements below. With less memory the game can
  use smaller or disabled optional caches. If a required allocation cannot fit, the game
  reports the requested allocation size, available Fast RAM and largest free block
  in an AmigaOS requester and in `ab3d.log`. More memory allows higher
  resolutions on modern accelerators. A 24 MB test reached the title menu,
  played Level 1 and exited cleanly with reduced wall caches. The 16 MB test
  displayed a clear Fast RAM error when the title recording could not fit.
- Startup or level-loading failures display an AmigaOS error requester with
  the cause, including missing files, RTG driver and screen-mode errors, Paula
  setup and insufficient Fast or Chip RAM. The same diagnostics are written
  to `ab3d.log` when the game directory is writable.
- Extract the entire `AB3D-RTG` directory. Double-click the game icon in
  Workbench or run `AB3D-RTG` from the Amiga shell. If necessary, use
  `Protect AB3D-RTG +e`.
- Choose an available RTG resolution and color depth in the AmigaOS screen
  mode requester, then select **Play**. A 16-bit mode has the lowest video
  bandwidth requirement. The game renders at the chosen resolution.
- The title screen and in-game menus use the selected gameplay resolution,
  with bitmap text sized to keep each entry on a single line.
  The dimmed menu background is cached in Fast RAM while navigating.
- Level briefings temporarily open a larger RTG screen when the gameplay mode
  cannot fit all the text at its native font size. Dismissing the briefing
  returns to the selected gameplay resolution.
- The normal title menu, keyboard/mouse controls, gamepad controls, options
  and saved games use the shared Alien Breed HD game code. Press Escape to
  open the in-game menu. Mouse Sensitivity in Options adjusts horizontal
  turning and vertical mouse look from 10 to 400 percent in steps of 10.
  The default 100 percent uses relative mouse counts at every resolution.
  Left/Right changes the value, and Enter or a mouse click cycles it. The setting is saved as
  `mouse_sensitivity` in `ab3d.ini`.
- Scroll the mouse wheel to cycle through available weapons during play.
  NewMouse-compatible drivers and AmigaOS 3.2 extended mouse events are
  supported.
- Play the optional music from a CD or stream WAV files from `data/music`.
  The setup below covers both editions and the conversion script.
  [Soundtrack setup](#optional-soundtrack-on-aga-and-rtg)

The executable reads `ab3d.ini` and writes its log and saved preferences in
its own directory. For automated testing, `--width 640 --height 480` selects
an available resolution directly, optionally with `--depth 16` or
`--depth 32`. `--nosound` disables audio, and
`--benchmark 120 --level 1 --profile-render` runs and profiles 120 frames
of the first level. Add `--turn` to rotate at the starting position. Use
`--benchmark 360 --level 1 --walk --turn` to walk forward for 3.6 seconds,
then rotate in the next part of the level. `--profile-coarse` also reports
rendering, presentation, and actual FPS samples during normal gameplay.
Both profiling options add timing overhead. Omit them when measuring FPS.

## Optional soundtrack on AGA and RTG

### Physical CD playback

Insert the original CD32 mixed-mode disc or the extended 12-track audio CD.
The game plays CD audio through `cd.device` or a mounted `CD0:` through
`CD9:` drive that supports SCSI CD audio. In an emulator, mount the CUE
from your soundtrack image and keep its BIN files alongside it. To burn
the extended CD edition from WAV files, use album order and select
disc-at-once audio CD with zero added gaps.

### WAV playback from disk

Name each WAV after its disc track number and put it in the edition's
subdirectory inside the game's `data/music` drawer.

- **CD32** uses `data/music/cd32/2.wav` through `6.wav`. Disc track 1 is game data.
- **Extended soundtrack** uses `data/music/extended/1.wav` through `11.wav`.
  Nightwatch is optional as `12.wav`.

A complete single edition can also go directly in `data/music` alongside
`README.txt`. Zero-padded names such as `02.wav` work in both layouts.
Restart the game after adding tracks so it can scan them at launch.

If you have `Alien-Breed-3D_Extended-Soundtrack-HD-install.zip`, extract it
beside the executable. It supplies the `data/music/extended` drawer.

The streamer accepts unsigned 8-bit PCM WAV, mono or stereo, at 8,000 to
28,000 Hz. Try 22,050 Hz stereo for slower storage or 27,928 Hz to match
Paula's period 127 on PAL. Streaming reserves one stereo pair for music
and leaves the other pair for game effects. The reader uses a 256 KiB Fast
RAM queue, or 128 KiB when memory is tight.

### Convert a CD image or iTunes album to WAV

Run `tools/convert_cd_to_wav.py` from the source checkout with Python 3 and
FFmpeg. Pass a local CUE file with its BINs, a ZIP containing the image, or
an iTunes album folder. The script writes numbered, unsigned 8-bit stereo
WAVs at 28,000 Hz. CD conversions skip data tracks and pregaps. Copy the
resulting `music/cd32` or `music/extended` subdirectory into the game's
`data/music` drawer, or pass the destination as the second argument.

```sh
python tools/convert_cd_to_wav.py "soundtrack.cue"
python tools/convert_cd_to_wav.py "Alien-Breed-3D_Extended-Soundtrack-CD.zip" "AB3D-AGA/data/music/extended" --rate 22050
```

For an iTunes download, pass the local album folder containing the numbered
`.m4a` files. The converter writes tracks 1–11 to `music/extended`, skips the
floppy-disc title version at track 12, and saves Nightwatch from track 13
as `12.wav`. [Alien Breed 3D (Original Game Soundtrack) on Apple Music](https://music.apple.com/us/album/alien-breed-3d-original-game-soundtrack/894970167)

```sh
python tools/convert_cd_to_wav.py "path/to/album folder"
```

### Soundtrack source and volume

`--music auto` is the default. For each scene, it tries local WAVs first in
this order: a complete extended set, the CD32 WAVs, then an available track
from a partial extended set. A supported disc plays when the scene has no
usable WAV. Local WAV playback continues through CD insertion and ejection.
`--music wav` uses only local WAVs, `--music cd` uses only the drive, and
`--music off` turns off the optional soundtrack. The bundled frontend music
plays when the optional soundtrack has no track for that scene.

**Options > CD Music Volume** controls both sources relative to master
Volume and saves `cd_music_volume` in `ab3d.ini`. Muting stops WAV reads
and releases the music voices for that scene. Unmuting restarts the selected
track. Intermediate CD volume levels require drive support.

### WAV streaming benchmark

Use the same benchmark route with SFX enabled for each run. `--music off`
measures SFX alone, `--music ram` feeds the stream queue from the first
64 KiB of the selected PCM in Fast RAM, `--music wav` reads the file, and
`--music cd` uses a supported disc. `--music-file` selects a WAV relative to
`data` for a RAM or disk benchmark.

```sh
AB3D-AGA --benchmark 720 --level 1 --route --hit-flash --fire --fixed-ticks --music off
AB3D-AGA --benchmark 720 --level 1 --route --hit-flash --fire --fixed-ticks --music ram --music-file music/test.wav
AB3D-AGA --benchmark 720 --level 1 --route --hit-flash --fire --fixed-ticks --music wav --music-file music/test.wav --music-trace
```

The report includes PCM and DMA counts, queue occupancy, read durations,
underruns, SFX replacements, presentation intervals and elapsed frame work
with presentation time removed. `--music-trace` retains DOS read timings
that overlap the slowest gameplay frame. `--music-baseline-ms` takes the
baseline median and counts presentation intervals above 1.5 times that
value. `--music-read-stall` takes milliseconds and delays the reader once
at normal occupancy. `--music-paula-stall` delays music submissions, while
`--music-once` plays the benchmark track through EOF. These controls use
wall-clock time even with fixed game ticks. For tuning, set
`AB3D_AMIGA_WAV_BLOCK_BYTES` and `AB3D_AMIGA_WAV_DMA_FRAMES` at configure time.

On cycle-timed WinUAE with a 50 MHz 68060 and a 320×256 PAL AGA display, a
240-frame Level 1 route with SFX, hit flash and firing produced these
presentation interval bounds using a synthetic stereo test signal.

| Soundtrack source | Median | p99 | WAV DMA slots |
| --- | ---: | ---: | ---: |
| Off | ≤55 ms | ≤59 ms | — |
| RAM | ≤57 ms | ≤62 ms | 398 |
| Disk | ≤57 ms | ≤63 ms | 399 |

The AGA RAM and disk runs and a 300-frame 320×240 RTG disk run had zero DMA
gaps, device errors or buffer starvation. An injected 5.2-second reader
stall in AGA produced one starvation event and recovered. The RTG run with
a 250 ms Paula submission stall recorded one DMA gap and recovered. These
are emulator results. Motherboard IDE timing and long-session performance
on a physical Amiga remain unmeasured.

## RTG rendering and performance

Fast RAM rendering is the default on every RTG board. World pixels, water,
sprites, HUD, automap, damage flashes, menus and briefings are composed in the
existing Fast RAM framebuffers, followed by a complete RTG upload at the selected
resolution. Picasso96 handles its own pixel-array transfers. The locked-bitmap
upload uses aligned 32-bit sequential stores, with non-native pixel formats
converted one scanline at a time in Fast RAM. The startup log identifies the
board and rendering path. `--fast-ram-raster` explicitly selects the default
path. `--direct-rtg` enables direct drawing on compatible bitmaps for
performance comparisons.

The earlier VideoCore-specific verification used the UAE RTG board in WinUAE with a test
VideoCore board-name query and Emu68 resource marker. At 640x480, the 68020
build uploaded all 144 gameplay frames, including damage flashes, and the
68060 build uploaded all 180 frames of a Level C water drop. With the UAE
board name, the 68060 build drew all 48 test frames directly at 640x480, and
the 68020 build drew all 48 directly at 320x240 with the Emu68 resource marker.
Actual VideoCore throughput still needs PiStorm hardware measurements.

The all-board policy was compared on a cycle-timed 50 MHz 68060 in WinUAE
with 40 MB Fast RAM, 16-bit UAE RTG, fixed simulation ticks, coarse profiling
and audio disabled. The Level 1 turn/fire routes ran for 120 frames, and
the Level C pool drop ran for 180 frames.

| Route | Previous direct FPS | Fast RAM FPS | Mean Picasso96 upload |
| --- | ---: | ---: | ---: |
| Level 1, 320x240 | 34.07 | 32.80 | 1.21 ms |
| Level 1, 640x480 | 9.10 | 8.74 | 4.70 ms |
| Level C pool, 640x480 | 8.67 | 8.34 | 4.69 ms |

All buffered frames used the upload path. On this emulator, direct bitmap
access is inexpensive and the additional transfer costs about 4% of frame
rate. Physical RTG cards have different memory and bus costs. With
`--cgx-copy`, the new aligned transfer reduces mean 640x480 upload time from
3.97 to 3.85 ms on the same Level 1 route. The copy kernels pass native
68020 and 68060 build checks for all 13 supported pixel formats, padded and
unaligned rows, and a complete 1920x1200 RGB565PC framebuffer.

On PiStorm and other Emu68 systems exposing `devicetree.resource`, the
game automatically uses its static wall sampling routines. This avoids
the translated-code cache flushes caused by generated wall routines on
Emu68 1.0.x. The `--no-generated-wall-code` argument also disables wall
code generation on other systems for testing.

The level D green door indicators use the original `GreenInd.vec` polygon
models. Their Amiga renderer now shares the DOS exact integer triangle
reference, including near-plane triangles whose projected area previously
exceeded the fast sampler's range. Magnified spans draw runs of identical
texels and brightness, keeping per-pixel depth tests where walls can obscure
the model. This removes software floating-point pixel sampling and its
rounding discrepancies at close range.

```text
--benchmark 192 --level 4 --door-lights --width 640 --height 512 --depth 16 --fixed-ticks --profile-coarse --no-generated-wall-code
```

The first 96 frames pass both green indicators in room 102 with door 103 open.
The second 96 frames approach the models more closely at changing angles.
Add `--verify-native-polygons` to compare each optimized triangle against the
independent wide integer reference. The initial 96-frame and 48-frame close
tests at 640x512 verified 2,077 triangles. With generated wall code disabled,
the cycle-timed WinUAE 50 MHz 68060 benchmark reduced average polygon work
from 239.61 to 73.92 ms per frame on the first pass. The faster-emulation close
test reduced mean polygon work from 349.55 to 3.93 ms per frame by eliminating
the former wide-triangle software floating-point path. Physical accelerator
performance depends on the machine and scene.

`--benchmark 240 --level 3 --water-drop --turn --width 640 --height 480 --depth 16 --profile-coarse`
replays the drop into the deep pool in the original third level while
turning. Omit `--turn` to measure a fixed view as the player falls and
settles. Add `--fixed-ticks` to advance the simulation by exactly 20 ms
per benchmark frame, so comparisons follow the same camera path even at
different rendering speeds. Reported frame times still measure real
elapsed time. `--verify-native-water` compares each optimized water span
to the original scalar sampler and exercises 768 packed-coordinate
carry, wraparound and overlapping-source cases. Native refraction reuses
the floor's scanline calculations across visible spans. Original water
uses packed fixed-point coordinates and a native RGB565PC Brighten lookup,
with 388 KiB of optional Fast RAM for the expanded phase and colour tables.
Systems with tighter Fast RAM use the compact native sampler when the
expanded tables cannot be allocated. Viewer-floor clipping reuses column
visibility bounds, and the optimized wall projection supports all RTG
widths, including 640 pixels. Wall texture coordinates retain their full
precision at the near clipping plane. Exact reduced-width floor projection
divisions also accelerate wider resolutions.

The default Water Effect in the Amiga Options menu uses the original
Amiga's single-scanline refraction. Choose Smooth for the HD two-row
interpolated effect. The choice is saved as `smooth_water` in `ab3d.ini`
(0 for Original, 1 for Smooth). `--original-water` and `--smooth-water`
select the respective effect for benchmark comparisons.

In a 240-frame Level C pool drop and turn at 640x480, with `--fixed-ticks`,
cycle-timed 50 MHz 68060 WinUAE, 40 MB Fast RAM, 16-bit RTG and audio
disabled, the further rendering optimizations gave these results. The
test installed a `devicetree.resource` marker to exercise static wall
sampling and the earlier Emu68 water-visible Fast RAM presentation policy.
That test selected Fast RAM presentation explicitly. The same presentation
path is now the default on WinUAE's UAE RTG board and all other boards.

| Measurement | Previous build | Updated build |
| --- | ---: | ---: |
| Mean FPS | 6.73 | 8.37 |
| Slowest steady frame | 201.4 ms | 147.7 ms |
| Mean water rendering time | 30.19 ms | 20.76 ms |
| Mean world rendering time | 133.82 ms | 104.63 ms |

Both runs rendered 13,411,474 water pixels over the same camera path.
All 240 full-resolution framebuffer checksums matched the earlier build,
including the drop through the surface. The independent diagnostics also
verified 13,411,474 water pixels, 6,212 wall strips, 278,528 floor rows and
28,129 floor edges. The same timed route at 320x240 improved from 16.92 to
19.37 FPS, with the slowest steady frame reduced from 77.3 to 65.1 ms.
Actual PiStorm performance depends on the accelerator and graphics driver.

The packed water and wider floor-projection changes improve the same
fixed-tick pool route further. The measurements below use Original
water and the same cycle-timed 50 MHz 68060 configuration, with audio
disabled. Water rendering time measures the surface stage before the
final underwater tint.

| Resolution | Frames | Previous FPS | Updated FPS | Previous water time | Updated water time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 320x240 | 240 | 19.37 | 19.97 | 7.34 ms | 5.79 ms |
| 640x480 | 240 | 8.37 | 8.84 | 20.76 ms | 14.43 ms |
| 1024x768 | 120 | 3.50 | 3.91 | 72.21 ms | 46.04 ms |

The whole-frame FPS gains are 3.1% at 320x240, 5.6% at 640x480 and
11.4% at 1024x768.
The mean water surface cost at 1024x768 falls by 36.3%. The slowest
steady frame at 640x480 is now 138.3 ms. All 240 framebuffer hashes at
640x480 and all 120 at 1024x768 match the preceding source build. The
diagnostics check 13,411,474 and 26,527,413 water pixels respectively.
Additional native water, floor and wall checks pass at 800x600 and
1280x720, and a 64-frame Smooth water replay matches at 640x480.
Including the earlier switch from Smooth to Original water and the
subsequent renderer optimizations, the same pool route improves from
5.24 to 8.84 FPS at 640x480 and from 2.00 to 3.91 FPS at 1024x768.

`--benchmark 720 --level 1 --route --hit-flash --fire --width 320 --height 240 --depth 16`
exercises walking, turning, damage flashes and sustained firing. Omit
`--fire` for the movement route. The benchmark accumulates frame latency
in memory and reports the 95th and 99th percentile frame times, slowest
frame, and number of frames over the 33.3 ms target at the end. It also
reports the slowest steady gameplay frame and counts over 50 ms and
66.7 ms, excluding the two cold frames hidden at ordinary level entry.
`--no-gun-cache` permits a same-build comparison of weapon animation costs.
`--verify-gun-cache` compares all retained weapon frames to the original
scaled draws. `--verify-floor-math` and `--verify-native-walls` compare the
native floor rows, edge interpolation and wall pixels with their reference
paths. `--verify-native-sprites` compares scanline sprite output against
the original column renderer and bounded portal geometry against the wide
integer calculations.
`--verify-zone-order` recalculates reused room orders and compares them
with the full portal-side sorting algorithm.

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

The original weapon animation frames are now prepared in Fast RAM before
gameplay at 320x240 and 320x256 when memory permits. All 24 frames at
320x240 match the previous renderer pixel for pixel and occupy about
235 KiB of retained storage. The exact wall-depth lookup occupies about
320 KiB, down from 2 MiB. Floor UV calculations retain the original
integer rounding and reuse the scanline math when its inputs are valid.

On the same 50 MHz 68060, 40 MB, 320x240 RGB565 setup, the 720-frame
combat route produced the following frame-latency measurements, with
Paula running and the emulator's host audio muted. Percentiles are
rounded up to whole milliseconds.

| Combat route | 95th percentile | 99th percentile | Frames over 33.3 ms |
| --- | ---: | ---: | ---: |
| Weapon cache disabled | 52 ms | 56 ms | 257 |
| Weapon cache enabled (same build) | 39 ms | 41 ms | 237 |
| Updated floor math and weapon cache | 38 ms | 40 ms | 222 |

The updated movement route (including damage flashes) averaged 37.8 FPS
at 320x240 and 37.4 FPS at 320x256, with 99th-percentile frame times of
40 ms and 42 ms respectively. At 320x256 the previous build took up to
43 ms at the 99th percentile and had 265 frames over 33.3 ms, compared
with 245 in the updated build.
The 300-frame stationary benchmark at 320x240 had a 30 ms
99th-percentile frame time, with only the initial cold frame exceeding
33.3 ms.
The updated build also completed a Level 1 walking benchmark with
24 MB Fast RAM and the optional wall and weapon caches disabled.

A further 68060 pass keeps wider wall projections in bounded 32-bit
arithmetic, retains compiled sampling maps across transient misses and
writes repeated magnified wall samples in groups of eight. The room order
is reused when all previously evaluated portal sides have the same sign.
The floor scanline cache reserves storage for the selected view height,
saving roughly 700 KiB of Fast RAM at 320x240.

| 720-frame Level 1 route, 320x240 | Previous average | Current average | Previous / current 99th percentile | Previous / current frames over 33.3 ms | Current slowest steady frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Movement and damage flashes | 38.0 FPS | 39.5 FPS | 41 / 39 ms | 207 / 166 | 40.4 ms |
| Movement, firing and damage flashes | 38.0 FPS | 39.4 FPS | 40 / 40 ms | 222 / 203 | 40.7 ms |

Neither current 320x240 route had a steady frame over 50 ms. The 30 FPS
minimum remains unmet in complex scenes. The slowest benchmark frames
overall occurred during the cold startup at 57.1 ms and 62.1 ms, respectively.
At 320x256 the current combat route averaged 38.8 FPS, with a 41 ms
99th percentile and a 42.9 ms slowest steady frame. The 24 MB walking
and turning test also completed using 2048 wall maps and shaded columns.
A shorter 360-frame Level 2 combat route completed in 4.888 seconds, with
zero frames over 33.3 ms and a 27.8 ms slowest steady frame. A 640x480
floor-math comparison and the Paula hardware water-filter diagnostic passed.

The subsequent scanline renderer schedules exact color changes for
magnified rectangular walls and writes their rows with aligned MOVE16
transfers. Magnified billboards reuse opaque scanline spans, portal-side
geometry uses bounded integer arithmetic, and the floor rasterizer and
polygon-edge setup use shorter exact inner loops.

| 720-frame Level 1 route, 320x240 | Previous average | New average | Previous / new 99th percentile | Previous / new frames over 33.3 ms | Previous / new slowest steady frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Movement and damage flashes | 39.5 FPS | 43.7 FPS | 39 / 36 ms | 166 / 102 | 40.4 / 38.1 ms |
| Movement, firing and damage flashes | 39.4 FPS | 44.0 FPS | 40 / 37 ms | 203 / 127 | 40.7 / 38.0 ms |

At 320x256, the new combat route averages 43.2 FPS, with 160 frames
above 33.3 ms (250 previously), a 38 ms 99th percentile and a 39.3 ms
slowest steady frame. The new routes have zero steady frames over 50 ms.
The complex Level 1 views still exceed the 33.3 ms target on some frames. Native pixel
comparisons covered 2413 wall strips, 60358 floor rows, 11490 floor edges,
74 sprites and 1083 portal geometry queries; all matched the references.
With 24 MB Fast RAM, the 140-frame walking and turning test completed
in 4.765 seconds with the optional wall-map and weapon caches disabled.
The 360-frame Level 2 route now completes in 4.240 seconds with all
frames below 33.3 ms. The 640x480 floor comparison and the original Paula
water-filter diagnostic also pass with the new renderer.

### December 17 latency and Fast RAM pass

The packed floor and ceiling cache retains all 15 original lighting levels
and both texture axes at full resolution. Pairing the shade rows reduces
its storage from about 7.7 MiB to 4.2 MiB. The wall rasterizer now reads
contiguous color-change events, the floor edge and Gouraud loops use exact
integer steps, and identical sky spans are combined before drawing.
Paula sound replacements wait for the cancelled request's reply
asynchronously. The RTG path overlaps safe back-buffer rendering with the
previous page's display confirmation.

These measurements use the same cycle-timed 50 MHz 68060 WinUAE profile,
native RGB565PC pages, the in-game FPS counter and active Paula DMA, with
host audio muted. The three 40 MB Level 1 routes each run for 720 rendered
frames. The 24 MB test runs for 140 frames with walking and turning.

| Route | Current average | Frames over 33.3 ms, previous / current | Slowest steady frame, previous / current | Lowest HUD FPS |
| --- | ---: | ---: | ---: | ---: |
| 320x240 movement and damage flashes, 40 MB | 44.0 FPS | 102 / 73 | 38.1 / 38.9 ms | 29 |
| 320x240 movement, firing and damage flashes, 40 MB | 44.5 FPS | 127 / 86 | 38.0 / 38.8 ms | 28 |
| 320x256 movement, firing and damage flashes, 40 MB | 43.5 FPS | 160 / 141 | 39.3 / 39.3 ms | 27 |
| 320x240 walking and turning, 24 MB | 30.8 FPS | 78 / 55 | 42.0 / 39.9 ms | 27 |

The HUD minimum is the lowest rounded 250 ms FPS sample after the first
sample. The slowest steady frame excludes the first two startup frames.
All four routes completed with zero steady frames exceeding 50 ms and
zero Paula underruns or errors. The 30 FPS minimum remains unmet in the
most complex scenes, especially the close walls during damage flashes.
The worst individual 320x240 frames were about 0.8 ms longer than in the
previous build even though fewer frames exceeded 33.3 ms.

The 24 MB route uses a compact 128-entry compiled wall map and shade cache
occupying approximately 290 KiB. Smaller systems reserve less memory for
stationary floor spans and select a compact cache after required level
allocations have succeeded.

The native renderer verification matched 2242 wall strips, 55457 floor
rows, 11032 polygon edges, 66 sprites and 992 geometry queries on the
220-frame route. The 640x480 floor and sky comparisons also passed.
Separate m68k checks matched 320 wall rectangles, 12000 floor edges,
8192 floor samples, 4096 Gouraud spans, 512 sprite rectangles, 512 sky
rows, 64 framebuffer copies and 65536 signed wide divisions. The sky
span union matched 100000 randomized coverage cases.

The shorter 360-frame Level 2 combat route completed in 4.339 seconds
with every frame below 33.3 ms. The original Paula filter diagnostic
passed above, at and below the water surface, including with visual tint
disabled. The desktop Visual Studio Release target also built successfully.

The renderer retains native-resolution geometry, texture sampling, sprite
clipping and 50 Hz gameplay simulation. It reuses exact opaque terrain groups
during stationary views. The measured RTG upload time was zero in the walking
benchmark, with 360 of 360 frames drawn directly into RTG pages. Paula reported
no underruns or errors. Rendering time varies with scene complexity and real
RTG hardware performance.

### Billboard profiling

The Amiga renderer caches each billboard's room membership by its exact
world-space segment and source room. Cache hits preserve the original portal
walk's room ordering. Moving or rotating billboards recalculate membership
when the segment changes, and level loads and scene resets invalidate the
cache. Native sprite palettes are converted before gameplay. Sprite columns
use a 68060 packed-word or decoded-texel loop, and opaque sprite rows use
aligned block copies. The bounded projection path retains the original
integer quotient.

The following measurements use the 50 MHz cycle-timed 68060, 40 MB Fast RAM,
native 320x240 RGB565PC, and the same combat-route parameters with coarse
profiling enabled. Room indexing includes the per-frame object index setup.
Geometric billboard clipping is included in billboard drawing time.

| Cost | Level 1 previous / current | Level 2 previous / current |
| --- | ---: | ---: |
| Mean room indexing | 0.619 / 0.390 ms | 1.594 / 0.658 ms |
| Maximum room indexing | 3.903 / 2.934 ms | 2.420 / 1.504 ms |
| Mean billboard drawing | 0.327 / 0.267 ms | 0.532 / 0.546 ms |
| Maximum billboard drawing | 3.015 / 2.567 ms | 5.224 / 4.959 ms |

Level 1 runs for 720 frames and Level 2 for 360 frames. The routes use
real elapsed simulation time, so the exact camera positions and sprite
coverage differ between builds. The cache reused 75% of eligible Level 1
room memberships and 97% in Level 2. In the new Level 1 slowest profiled
frame, wall and floor work took 26.9 ms combined, and billboard drawing
plus room indexing took 0.84 ms.

Without coarse profiling, the 720-frame Level 1 combat route improves
from 44.5 to 45.3 FPS at 320x240 and from 43.5 to 44.4 FPS at 320x256.

| Route | Frames over 33.3 ms, previous / current | Slowest steady frame, previous / current | Lowest HUD FPS |
| --- | ---: | ---: | ---: |
| 320x240 combat | 86 / 53 | 38.8 / 37.3 ms | 28 |
| 320x256 combat | 141 / 103 | 39.3 / 38.5 ms | 28 |

The 360-frame Level 2 combat route improves from 4.339 to 3.952 seconds.
Every frame stays below 33.3 ms, with a 22.1 ms slowest steady frame and
a minimum HUD sample of 49 FPS.

All three routes completed with zero steady frames above 50 ms, direct RTG
rendering and zero Paula underruns or errors. Complex scenes still fall
below the 30 FPS target.

The standalone m68k comparison passed 4096 packed and decoded sprite
column cases, 512 sprite rectangles and 32768 projection cases, including
transparent pixels, clipped strips, different framebuffer strides and
unaligned packed sources. The existing wall, floor, sky and division
comparisons passed as well. The two 220-frame gameplay verification
routes matched 10433 cached room memberships, 313 sprite rectangles
and 1742 portal geometry queries. Level 1 also matched 2387 native wall
strips, 59669 floor rows and 11258 floor edges. The desktop Release
build succeeded.

### Close barrel explosions

With the original explosion animation, damage, lighting and sound enabled,
a nearby barrel spawns several overlapping blast billboards. The Amiga
renderer now reverses dense billboard-only room passes and records opaque
pixel coverage, so a covered pixel can be skipped exactly. Polygon objects
and all room pass ordering retain their existing painter traversal.
Repeated source rows, matching coverage masks and unchanged sprite
projections reuse their computed spans. Transient blast lighting preserves
unaffected cached terrain groups, and the original blast distance and
falloff calculation uses bounded integer arithmetic and rejects
out-of-range targets before the room lookup.

The `--barrel-close` option places the player 128 world units in front of
the nearest authored barrel, using the existing DOS barrel-scene fixture
view. It queues lethal damage at benchmark iteration 30 and lets the
normal object, blast and render paths run while infinite health keeps the test alive. `--barrel-blast` detonates the
nearest barrel from the level's starting position. Both are benchmark-only
options. The frame latency trace is written after the route completes.

The 100-frame Level 1 close-barrel route used the cycle-timed 50 MHz 68060,
40 MB Fast RAM, 16-bit RGB565PC and active Paula audio with host sound muted.

| Native 320x240 close-barrel test | Previous | Current |
| --- | ---: | ---: |
| Slowest steady frame (normal) | 164.5 ms | 76.3 ms |
| Slowest steady frame (coarse profile) | 178.2 ms | 67.6 ms |
| Lowest HUD FPS sample (normal) | 14 | 18 |

The exact camera and simulation timing can differ between builds because
the benchmark uses elapsed VBlanks. The new 320x256 route has a 77.4 ms
slowest steady frame and a minimum HUD sample of 17 FPS. The worst
explosion hitch is substantially shorter, and complex close-up explosions
still miss the 30 FPS minimum.

The existing 720-frame Level 1 combat route improves from 45.3 to 45.8 FPS,
with 43 frames over 33.3 ms (53 previously), a 37.4 ms slowest steady frame
and no steady frames over 50 ms. Paula reported no underruns or errors.

The integrated verification rendered the same object passes in the original
forward order and compared every destination pixel against the native
coverage path. All 70 dense passes matched across 320x240 and 320x256.
The original corpse, rocket, grenade, barrel, blast lighting and explosion
cadence feedback suite also passed, as did 1048576 exact blast distance
and range-rejection comparisons.

### Incremental textured polygons and prepared explosion frames

The common textured 3D triangle path now computes an exact horizontal span
and advances UV, depth and brightness with integer quotients and remainders.
Samples at ambiguous legacy floating-point boundaries use the original
rounding expression. Wide triangles retain the existing reference sampler.
Explosions and barrels prepare their packed source strips when gameplay
starts, using about 42 KiB of Fast RAM. Their original palette, transparency
and animation remain intact. Terrain replay now supports 320x256 as well as
320x240, with about 30 KiB of additional cache scratch space.

At the same 50 MHz cycle-timed 68060 configuration, the 100-frame close-barrel
route recorded the following results with profiling disabled.

| Resolution | Previous FPS | Current FPS | Previous slowest steady frame | Current slowest steady frame | Current lowest HUD sample |
| --- | ---: | ---: | ---: | ---: | ---: |
| 320x240 | 27.4 | 38.7 | 76.3 ms | 54.3 ms | 27 FPS |
| 320x256 | 24.9 | 37.5 | 77.4 ms | 55.3 ms | 26 FPS |

Both resolutions have two steady frames longer than 50 ms and none over
66.7 ms. The close explosion still falls below the 30 FPS target. The
coarse-profile trace records the detonation frame at 61.4 ms, and attributes
most of that time to terrain, polygon and sprite drawing. Paula reported
zero underruns and errors in both runs.

The 720-frame Level 1 moving combat and damage-flash route averages
46.1 FPS (previously 45.8), with 41 frames over 33.3 ms, a 38.2 ms slowest
steady frame and a minimum HUD sample of 29. It also completes with zero
Paula underruns and errors.

Reference comparisons at 320x240 and 320x256 checked 3652 native triangles,
74 dense sprite passes, 839 sprite rectangles, 118 cached terrain groups and
29709 floor rows with exact pixel output. The DOS 4 MB scene comparisons
also matched the previous renderer pixel for pixel, with an 18% FPS increase
on the Level 1 barrel scene. The `--barrel-distance` benchmark option can
vary the close-barrel camera distance in world units from 32 to 512.

### Menu rendering

The title, pause, options, save and confirmation menus stay in the gameplay
RTG mode. The native 8x13 bitmap font magnifies in whole pixels, using the
options menu as its reference size. Text shrinks as needed to fit long
entries on a single line,
using the full screen width for menu text. Mouse hit testing uses the same
layout. The cached dimmed canvas is released as
soon as the menu closes, and regenerates if its HUD options change.

On the cycle-timed 50 MHz 68060 with 40 MB Fast RAM and 16-bit RTG, the
mean time for twelve keyboard selection changes was measured as follows.

| Menu | Previous 640x480 mode | Current 320x240 mode | Current 320x256 mode | Current 640x480 mode |
| --- | ---: | ---: | ---: | ---: |
| Title | 322.5 ms | 6.5 ms | 6.6 ms | 21.1 ms |
| Title options | 335.8 ms | 10.8 ms | 10.9 ms | 34.5 ms |
| Pause | 263.3 ms | 6.7 ms | 6.8 ms | 22.1 ms |
| Pause options | 274.6 ms | 10.5 ms | 10.5 ms | 33.3 ms |

Opening the pause menu at 320x240 fell from 291.7 to 32.3 ms. The black
overlay uses small component tables in place of per-pixel multiplication,
with all 16,646,144 RGB565 and partial-opacity combinations matching the
original blend. When testing the blend change in isolation, actual RTG
captures of title, options, pause and briefing matched pixel for pixel. Selection
roundtrips, mouse hit rows, HUD option changes and clean gameplay history
were verified at all three resolutions, with zero Paula underruns.
Level 1 still opens its 720x480 briefing screen and restores the selected
gameplay resolution when dismissed.
At 320x200, all five populated autosave entries and the complete load
confirmation fit on single lines. The confirmation uses a smaller bitmap
scale, and each menu entry has one mouse hit row. The original clean
world frame survives menu navigation and dismissal.

The menu cache now also records previously drawn characters. On a selection
change it restores and redraws only the changed character cells. A fresh
background is generated when the screen layout or HUD settings require it.
On the same 320x240 68060 setup, title, title options, pause and pause options
redraws average 2.38, 2.72, 2.20 and 2.63 ms respectively. Incremental
selection changes match fresh menu rendering pixel for pixel.

The borrowed world canvas supports numeric health/ammo as well as bars, keys,
crosshair and FPS. HUD preservation rectangles are reused until an option
or resolution changes. With the numeric HUD and FPS enabled, a 180-frame
Level 1 run reduces the mean HUD and presentation stage from 3.18 to 1.11 ms,
with all 180 frames presented directly and no Paula underruns. Eighteen
deterministic HUD combinations match the independent presentation path
exactly and retain the original clean world pixels.

The prepared gameplay HUD now combines the translucent bar track and fill
into one pass using deduplicated RGB565 component tables. Keys and digits
retain their visible samples at gameplay resolution, including both key
ownership states and every numeral. Level key metadata is cached until the
object data changes. The world preservation copies use longword transfers
for the wider rectangles.

On the cycle-timed 50 MHz 68060 WinUAE setup with 40 MB Fast RAM, 320x240
16-bit RTG and the FPS counter enabled, a 180-frame Level 1 benchmark gives
the following mean HUD and presentation times.

| HUD | Previous | Current | Reduction |
| --- | ---: | ---: | ---: |
| Bars | 1.781 ms | 1.076 ms | 39.6% |
| Numbers | 1.106 ms | 0.790 ms | 28.6% |

In those benchmarks all frames used direct RTG presentation and Paula reported zero underruns.
The 192 deterministic HUD combinations at 320x240, 320x256 and 640x480,
including the 32-bit upload path at 320x240, match the reference pixels and
retain the clean world framebuffer. The component-table oracle also checks
76,283,904 successive track/fill blends against the original RGB565 rounding.

The RTG automap uses single-pixel wall strokes at every gameplay resolution.
Important edges have one adjacent dark shadow pixel. The player heading
marker retains its size in screen pixels when the map zoom changes.
Integer projection and clipped line rasterization prepare a sparse overlay,
reusing the affected pixels until the projected segments or their colors
change. The map is composed in the borrowed Fast RAM world canvas before the
frame upload.

With the map open during a 90-frame Level 1 turning benchmark at 320x240,
the cycle-timed 50 MHz 68060 setup above reduced mean HUD and presentation
time from 31.08 ms to 1.71 ms. Both runs discovered 82 wall segments and
the optimized comparison build presented all 90 frames directly.
The map presentation oracle matches eight clipped and overlapping map/HUD
frames in the independent, borrowed and direct RTG paths at 320x200,
320x240, 320x256 and 640x480. The borrowed and independent 32-bit upload
paths also match at 320x240. All checks retain the original world pixels.

## Building

Use CMake, Ninja, Python 3, FFmpeg with libopenmpt, and
`m68k-amigaos-gcc` with clib2, AmigaOS NDK and CyberGraphX headers.
The SDL2 headers are obtained by CMake for the port's shared API declarations.

```sh
cmake -S . -B build/amiga-rtg -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/amiga-m68k.cmake
cmake --build build/amiga-rtg --target ab3d_amiga_package
```

For the modern-accelerator build, use a separate build directory:

```sh
cmake -S . -B build/amiga-rtg-020 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/amiga-m68k.cmake -DAB3D_AMIGA_CPU=68020
cmake --build build/amiga-rtg-020 --target ab3d_amiga_package
```

The playable directory and versioned Amiga ZIP archive are under each build's
`package` directory, for example `ABHD-Amiga-68020-v1.0.9.zip` or
`ABHD-Amiga-68060-v1.0.9.zip`. Stable-version names fit the classic 30-character
FFS limit. Long prerelease archive names can be shortened before copying to an
Amiga. The extracted game directory and executable are named `AB3D-RTG`.
The package losslessly expands the original compressed assets during the host build
for faster startup on the Amiga.
`AB3D_AMIGA_FFMPEG` can specify a particular FFmpeg executable during configuration.
