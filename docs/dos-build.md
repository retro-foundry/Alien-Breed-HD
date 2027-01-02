# DOS / 486 build

Target: 486 (DX2/DX4 recommended), optional x87 FPU, 4 MB RAM, DOS 5+, VGA and
Sound Blaster audio. High-color VESA is preferred when available. The build was
validated in DOSBox Staging 0.82.2 with `core=normal`, `cputype=486_slow`,
`machine=svga_s3`, 4 MB RAM and fixed CPU cycles. Real hardware remains untested.

Water Effect in Options defaults to Original single-scanline refraction
in both DOS video modes. Selecting Smooth enables two-row interpolation.
The preference is saved as `smooth_water` in `AB3D.INI` (0 for Original,
1 for Smooth). Existing INI files without this setting use Original.

### Water performance

The original-water renderer uses the prepared RGB565 phase offsets directly,
with a packed fixed-point sampler for angled spans. The indexed renderer
prepares a direct Brighten lookup for each VGA source colour. Water polygons
reuse scanline projection and refraction across visible spans. Viewer-floor
clipping skips covered column blocks, and the final underwater tint uses
packed RGB565 words or an indexed colour lookup.

A fixed 64-frame drop and turn in the Level C deep pool was replayed on
DOSBox Staging's 486 core at 40,000 fixed cycles, with audio disabled and
20 ms simulation steps. The two lower-resolution tests used 4 MB RAM and
the 640x480 test used 16 MB RAM. Both builds used Original water.

| Video mode | Previous FPS | Updated FPS | FPS gain | Mean render time (ms) |
| --- | ---: | ---: | ---: | ---: |
| RGB565 VESA 640x480 | 3.61 | 4.62 | 28.0% | 250.63 to 189.97 |
| RGB565 VESA 320x240 | 11.99 | 14.72 | 22.8% | 74.98 to 59.48 |
| Indexed VGA 320x200 | 10.30 | 10.87 | 5.5% | 87.91 to 82.86 |

All 64 full-frame checksums matched in each video mode. A separate
32-frame Smooth water comparison also matched in both renderers. The
native and indexed raster oracles passed, including the prepared phase
carry and overlapping-source cases. Both 4 MB builds passed the weapon
and water replays, menu exercise and audio checks.

## Build from Windows

Install CMake 3.16+, a native C compiler (MSVC on Windows), Ninja, Git,
Python 3.9+ and ffmpeg with libopenmpt support.
Run from the repository root in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/setup_dos.ps1
$dosbox = ./tools/setup_dosbox.ps1
./tools/build_dos.ps1 -ProfileGuided -DosBox $dosbox
```

Setup downloads DJGPP GCC 12.2 and CWSDPMI release 7, verifies their archive
SHA256 checksums, then builds a private SDL checkout pinned to
`c699512adcc139ec1a355ff97cb2e5dbab3c9ac2` with the tracked DOS patch.
Dependencies live under ignored `build/dos-deps`; no system compiler is replaced.
This is a Windows cross build, not a compiler installation on the DOS PC.

An existing GloomAmiga installation can supply the compiler and SDL Git cache:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/setup_dos.ps1 `
  -DjgppRoot ../GloomAmiga/build/dos-toolchain/djgpp-mingw/djgpp `
  -SdlCache ../GloomAmiga/build/dos-sdl/SDL
powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_dos.ps1
```

The cache is cloned without hard links; the reference project is not modified.
The build command stages assets, regenerates the desktop sprite palette header
and a private native RGB565 version for DOS, compiles the high-color and VGA
executables, sets 128 KB stacks, and creates
`build/dos/ABHD-DOS.zip`. The archive includes CWSDPMI, its redistribution notice,
SDL's license, game data, music, `AB3D.INI`, `README.TXT` and `ABHD.BAT`.
Only the distribution manifest is archived, excluding local saves, logs and tests.

### Automatic video compatibility

Use `ABHD.BAT` to select the supported video path. The high-color executable
prefers RGB565, then RGB555, then RGB444 when the BIOS explicitly reports that
layout. Each retains the original 4096 source colors. Basic VGA does not
guarantee high-color modes: its standard mode 13h is 320x200 with 256 colors
([IBM VGA reference](https://ardent-tool.com/video/IBM_VGA_XGA_Technical_Reference_Manual_May92.pdf)).

When no suitable high-color mode exists, `ABHD.EXE` returns the reserved status
86 after shutting down SDL. The launcher then runs `ABVGA.EXE --dos-vga`, using
the existing indexed renderer and palette derived per level from the original
assets. It forces standard 320x200 even if an existing INI requests 240 lines.
Other startup/game errors do not trigger another renderer. Run `ABHD.BAT`
explicitly: DOS resolves the same-named EXE before the BAT when given `ABHD`.

The renderer and cached artwork retain RGB565 internally in the high-color
build. RGB555/RGB444 displays use integer row conversion at presentation;
RGB565 keeps its existing direct-copy/canvas path. UI colors and damage/end
fades use the selected hardware masks. Conversion needs no extra framebuffer
and no floating point. Original gameplay, palettes and lighting calculations
are unchanged. The separate VGA executable keeps its renderer out of the
high-color program's 4 MB memory budget.

Both executables share their source assets, settings and saves. Fourteen wall
caches use a separate `Vxxxxxx.BIN` alias because indexed and native cache
layouts differ. Packaging verifies every shared asset before producing the
combined archive. `tools/build_dos.ps1` builds the indexed executable under
`<build-dir>/indexed`; `-Indexed` still makes a standalone indexed package.
Direct calls to `package_dos.py --archive` for the native build must supply
`--vga-build-dir <indexed-build-dir>`.

```powershell
python tools/check_dos_video.py --dosbox <dosbox-staging.exe>
python tools/check_dos.py --build-dir build/dos --dosbox <dosbox-x.exe> `
  --video rgb555 --no-fpu --height 200 --memory 4 --cycles 40000 --frames 32 --level 4 --sound on --mouse --exercise
python tools/check_dos.py --build-dir build/dos --dosbox <dosbox-x.exe> `
  --video vga --launcher --no-fpu --height 240 --memory 4 --cycles 40000 --frames 32 --level 4 --sound on --mouse --exercise
```

The primitive oracle checks every RGB565 input, odd/unaligned rows and guards,
all 4096 source colors in each layout and 3,538,944 clipped tint pixels. The
VGA-only integration check uses the real batch handoff and verifies clean
shutdown as well as gameplay. The tracked SDL desktop patch chooses an actual
320x200 descriptor when 640x480 is absent, fixing a null desktop-mode access
on exit from VGA-only hardware. Test-only handoff markers and DOSBox-X CPU-trap
setup stay inside isolated check directories.

The verified combined release is staged in `build/dos/game` and
`build/dos/ABHD-DOS.zip`; current build/test evidence is under
`build/dos-integer` and `build/dos-float-audit`.
The optimized build passes 31 feedback scenarios, all 22 4 MB capture checks
and the real-time 4 MB RGB565 SB16/mouse/UI exercise. All 22 RGB565 images
also match the preceding underwater-weapon release exactly, with and without
x87. RGB555 and the VGA-only launcher pass 32-frame 4 MB no-FPU sound/mouse
checks. The earlier video-compatibility pass also covers UI/save/load/briefings;
the VGA check starts with a 240-line INI and verifies actual 320x200 output.
The launcher contract preserves statuses 0, 1, 85, 87 and 255, and switches
only for 86 while forwarding all nine parameters. Desktop Release builds.

The combined ZIP contains 253 files (4,169,385 bytes), sharing all but fourteen
wall caches between the two executables. SHA-256:
`bec957d0246a6952fdabe0bbadbc2104d5808848b6cd64fb38bbe647d3ec31a8`.
Staging preserves 255 other installed files, including settings and saves.
Previous artifacts and detailed hashes are under
`build/dos-integer/previous-installed` and `build/dos-integer/staging.json`.

### Optional hardware FPU

The further integer-math pass replaces the remaining PC enemy `atan2` and
Euclidean-distance calculations in DOS. `math_angle_to_target` retains the
existing even-angle truncation and the original port's `3.14159265` scale;
integer vector rotation uses generated constants rather than substituting
rounded sine samples. Desktop callers share the API and retain the original
floating-point expression. DJGPP arithmetic oracles pass 264,441 directions
and distances, including every angle threshold at several word-coordinate
scales. DOS FPS calculation and render-size fitting also use integer ratios.

The former floating-point radius/slide branch in `movement.c` was unreachable:
all three valid passes already return through `ObjectMove.s`'s integer
`checkwalls`/`checkotherwalls`, leaving only the zero-extent point crossing.
Removing that branch changes no collision rule. The frozen movement oracle
passes 8,384 complete scans and sixteen scan-boundary cases byte for byte.

Sky field-of-view setup, music-fade progress and the DOS automap arrow now
also use integers. Fade phases retain DJGPP's existing binary32 rounding:
107,714 music positions produce identical phases and tint strengths. The
sky oracle checks 8,720 projection/centering cases. SDL3 mouse coordinates
are decoded from binary32 at the DOS transport boundary without x87
conversions; 100,000 bit-pattern cases and the actual mouse/INI checks pass.
`python tools/check_dos_integer.py --build-dir <DOS build>` compiles ten
gameplay/input/audio/UI/raster units to assembly and rejects x87 instructions
and floating-point math calls, including otherwise hidden compiler conversions.

This removes floating-point computation from the normal game-owned paths;
it does not make SDL3 or the DJGPP C runtime integer-only. SDL still exposes
floating-point window/mouse interfaces, and optional detailed renderer reports
retain floating-point formatting. Both DOS executables keep `libemu` for
those library/diagnostic calls. Hardware with no FPU remains supported.

The release completes fresh compiler training (31 scenarios), all 22 optimized
4 MB captures and the real-time SB16/mouse/UI/save exercise. With x87 genuinely
blocked, all 22 starting/turning scenes still match the preceding release's
FPU-enabled pixels. Five outcome-fade/lifecycle cases, exact audio mixing,
mouse/INI checks and the shared movement/shooting/audio/water/sky/tag/automap
regressions pass. Windows Release and the single-threaded web release rebuild.

A fresh DOSBox-X comparison uses `core=normal`, `cputype=486`, 40,000 fixed
cycles, 4 MB, 320x200, level 4, SB16 and mouse. Three 128-frame real-time runs
per case give these median FPS values:

| Build | Hardware FPU | Software emulation |
| --- | ---: | ---: |
| Previous underwater-weapon release | 50.38 | 44.46 |
| Integer-math release | 50.33 | 48.07 |

The no-FPU case improves about 8.1%; FPU-enabled performance is effectively
unchanged. The remaining software/FPU gap is about 4.5% in this profile.
These are emulator results, not measurements on a physical 486. Full runs,
executable hashes and settings are in `build/dos-float-audit/benchmark.json`.

The DOS executable includes DJGPP `libemu`, activated automatically when no
coprocessor is detected. A 486SX needs no separate emulator file. Remaining
library and diagnostic floating-point operations execute in software.
Desktop arithmetic is unchanged.

The frequent DOS rendering paths use integers: interpolation, sprite-zone
clipping and vector-object triangle sampling. Sine tables and audio filter
coefficients are generated offline; distance attenuation evaluates the same
curve with integer inequalities. Binary32 interpolation phases and existing
PC sine sampling are preserved rather than substituting the differently
scaled original Amiga table. Pixel loops retain their normal optimization;
cold/control code is compiled for size to keep the 4 MB memory target.

```powershell
python tools/check_dos_math.py --dosbox <dosbox-staging.exe>
python tools/check_dos_geometry.py --dosbox <dosbox-staging.exe>
python tools/check_dos_nofpu.py --build-dir build/dos --dosbox <dosbox-x.exe>
python tools/check_dos.py --build-dir build/dos --dosbox <dosbox-x.exe> `
  --no-fpu --memory 4 --height 200 --cycles 40000 --frames 32 --level 4 --sound on --mouse --exercise
```

The no-FPU matrix compares all sixteen starting scenes and six turning scenes
at 320x200 with SB16, mouse and 4 MB. An optional `--reference-build-dir`
compares against an unchanged source build. Fixed ticks and 200,000 cycles
are correctness checks, not performance claims.

Use DOSBox-X for no-FPU verification. Staging 0.82.2 ignores both `fpu=false`
and CR0.EM, so even a successful arithmetic probe with the trap flag set is
insufficient. The test requires a negative control without `libemu` to fail,
then verifies exact software multiply/divide/square-root results and active
CPU trapping through the game. DOSBox-X 2026.10.01 also needs CR0.EM set
explicitly because its task switches omit the TS bit CWSDPMI normally uses.
The harness supplies this and `387=N`; ordinary PCs use normal detection.
Its DOSBox-X profile loads kernel/private tables into UMBs to provide the
documented lean conventional-memory budget. Both native and indexed builds
include the emulator. Real hardware remains untested.

The SDL VGA patch accepts valid VBE BIOS detection on adapters whose DAC mask
does not support readback, while retaining the existing plain-VGA probe.

For the earlier FPU-removal pass, the verified candidate is in
`build/dos-no-fpu`; its compiler-feedback report
is `pgo/report.json`. All 22 native 320x240 captures at 4 MB match the unchanged
source build, as do 128 barrel/debris framebuffers and simulation hashes.
The DOSBox-X no-FPU matrix (`pgo/no-fpu-check/report.json`) also matches all
22 source scenes at 320x200. Native and indexed real-time 4 MB no-FPU
SB16/mouse/UI/save/load checks pass with zero audio underruns. Arithmetic
oracles cover 2,679,681 distance gains, 257,252 covered triangle samples and
126,000 independent clipping intersections. Desktop Release and the movement,
shooting, audio, teleport, water, sky, tag and automap regressions pass.

That earlier pass used 40,000 fixed cycles in DOSBox-X, 4 MB, 320x200,
SB16 and mouse. Its 128 real-time frames measured 24.85 FPS for the
unchanged ordinary source build with an FPU,
23.66 for the updated feedback build with an FPU and 22.21 without one.
The emulator overhead relative to the updated hardware-FPU build is about
6%; these are emulator comparisons, not measured 486 hardware speeds.
The optimized text/data/BSS total is 1,487,896 bytes. Both outcome fades and
all sixteen text briefings retain their exact tested pixels.

The FPU-removal executable and ZIP were staged in `build/dos`, with the runnable
directory at `build/dos/game`. That update preserved all
240 other installed files, including settings and saves. Previous artifacts
are backed up under `build/dos-no-fpu/previous-installed`; hashes and staging
checks are recorded in `build/dos-no-fpu/staging.json`. The 3,424,991-byte ZIP
has SHA-256 `5423a0783a7fcb1f561201d83734f56d24a6d88ea2ec3e7c110e8d8c352d853b`.

### Compiler feedback build

The recommended 4 MB release build uses compiler feedback. The setup command
above installs checksum-pinned DOSBox Staging 0.82.2. To use another installed
copy of that version:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_dos.ps1 `
  -ProfileGuided -DosBox <path-to-dosbox.exe>
```

This rebuilds feedback from the current sources, using all sixteen levels,
six turning runs, a save/load exercise and four dense barrel replays. The
barrel replays contribute only to the native billboard raster and source-row
lookup profiles; ordinary
gameplay, audio and production main profiles are retained. Instrumented
training uses 16 MB and 200,000 cycles;
those timings are not performance measurements. Before packaging, the
uninstrumented image must reproduce all 22 ordinary-build captures exactly at 4 MB
and pass the real-time 4 MB level-4 SB16/mouse exercise. Host audio is muted.
Training takes several minutes and stays under the selected build directory.
No compiler counters or additional texture/shade banks enter the package.
Compiler feedback targets the high-color executable; the bundled indexed
executable uses the ordinary build.
An ordinary build command clears the CMake feedback option and recompiles
the ordinary executable. Missing or mismatched feedback fails compilation.

### Direct 8-bit trial

The default build retains exact RGB565 colors. To build the optional 8-bit
version separately:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_dos.ps1 -BuildDir build/dos-indexed -Indexed
```

Its package is `build/dos-indexed/ABHD-DOS.zip`. This version uses native
320x200 indexed VGA through SDL, with 1:1 world pixels and native UI sizes.
It needs no RGB565 VESA mode. The retained drawing canvas occupies 64,000 bytes;
the default RGB565 canvas uses 153,600 bytes at 320x240. SDL owns a separate
presentation surface. There is no
full-frame color conversion. Gameplay and source texture sampling are unchanged.

`tools/dos_palette.py` builds the menu and 16 level palettes offline. It uses
original sprite/weapon/floor/sky/polygon palettes, with wall usage counted from
each level's original zone graphics streams. Weighted median cut selects actual
source colors; neutral/UI colors are reserved. Each palette has 255 opaque
entries and a separate cutout index. A packaged 4096-entry map resolves every
original 0RGB word. Some shades merge, so color accuracy is reduced. Water and
underwater tint decode palette representatives through the original color
tables and map their results back to indices.

World palette caches use the native pixel type. Weapon and UI cutouts remain
exact. UI source images retain their RGB565 pixels (or an exact grey palette
for disabled images) and acquire indexed SDL
caches when first used under a new palette. Palette changes invalidate weapon,
water, sky and UI caches; no UI quantization runs during steady-state blits.

Under the 128-frame level-1 comparison settings below, the 8-bit trial measures
5.27 FPS at 20,000 cycles and 10.57 FPS at 40,000, versus 4.82/9.67 FPS for the
then-current RGB565 build: about 9% faster in this starting view. Both builds run
with 4 MB; the performance comparison itself uses 16 MB consistently.

All 16 indexed level starts pass the 4 MB runner. RGB565 captures still match
the original reference byte-for-byte. The indexed world comparison checks
43,400 central world pixels per level against those RGB565 colors transformed
by the packaged palette map. Both comparisons request the same 320x240 mode;
the standard indexed package still defaults to 320x200 VGA. The comparison
excludes HUD regions. Run both variants and compare with:

```powershell
python tools/check_dos_indexed.py --dosbox <path-to-dosbox.exe>
```

Omit `--dosbox` to compare existing captures. The 4 MB indexed `--exercise`
check also covers 24 weapon frames, palette changes, original water/tint
tables, UI cache colors/cutouts, saves, menus and Sound Blaster underruns.

GitHub Actions builds the DOS ZIP on main-branch pushes and pull requests.
Version-tag releases also publish `ABHD-DOS.zip`, with its checksum and build
provenance, alongside the Windows and Linux packages. CI uses the same setup
and build scripts on a clean Windows runner without the local Gloom toolchain.

## Run on DOS

Extract the whole ZIP into a writable directory and run `ABHD.BAT` from there.
Use a lean DOS boot with XMS enabled and EMS disabled. The launcher starts
CWSDPMI with `-s-` so the 4 MB budget cannot be hidden by disk swapping.
Aim for about 600 KB free conventional RAM at the DOS prompt: four original 64 KB texture banks,
one 64 KB sky/gun bank, the original sound samples and the audio DMA buffer
live there. They are addressed directly through SDL's enabled near-pointer
mapping; there is no extra per-frame copy. Extra resident drivers, asset
replacements and larger physical video modes can exceed the tested budget.

For a startup failure, collect `STARTUP.LOG` and `AB3D.LOG` from the game
directory before retrying. `ABHD.BAT` creates `STARTUP.LOG` before launching
CWSDPMI and records DOS loader output and any VGA handoff. `AB3D.LOG` starts
before the game reserves its heap and commits checkpoints through video,
input, audio and asset initialization. Look for `Entered C startup` in
`STARTUP.LOG` to tell whether the current attempt reached the game.

Set `BLASTER` to the actual card resources first. If unset, the launcher uses
`A220 I7 D1 H5 T6`. SB16 signed 16-bit output and SB Pro unsigned 8-bit output
were exercised in DOSBox. Sound can be explicitly disabled:

```dos
SET AB3D_DOS_SOUND=0
ABHD.BAT
```

The DOS build includes keyboard and mouse input; gamepad/HID drivers are omitted
to keep the executable small. Keyboard controls match the desktop port: arrows/W/S move, A/D strafe, Ctrl
fires, Space operates, 1-6 or the mouse wheel select available weapons,
Esc opens the menu, Enter selects, Tab opens the map, F5/F9 save/load.
DOS menus default to keyboard input.
Wheel support uses the [CuteMouse WheelAPI](https://github.com/FDOS/mouse/blob/master/wheelapi.txt)
when the installed DOS mouse driver and attached mouse support it.
The installed DOS mouse driver is used by default, with automatic capture
in-game; Esc releases it for menus. `SET AB3D_DOS_MOUSE=0` explicitly disables
mouse polling. Enable Mouse Look in Options, or set
`mouse_look=1` in `AB3D.INI`, for vertical look. Mouse Sensitivity controls
both axes from 10 to 400 percent in 10-percent steps. Left/Right adjusts
it and Enter cycles it. Mouse movement has the same gain at all screen and
view sizes. The default is `mouse_sensitivity=100` in
`AB3D.INI`. Menu options save using DOS 8.3
temporary filenames. In DOSBox, click inside the window to capture the host
mouse; Ctrl+F10 releases it. DOSBox's `[mouse] dos_mouse_driver=true` enables its
built-in INT 33h driver. Mouse accuracy still needs real-hardware testing.

The focused input check uses the actual SDL DOS driver and game's capture,
button, motion, menu-release/recapture and INI paths in 4 MB:

```powershell
python tools/check_dos_mouse.py --dosbox <dosbox.exe>
```

On Windows, append `--physical` to also send small host mouse movements into
a dedicated DOSBox window. It verifies both game input axes through INT 33h
and refuses to send input if that test process loses focus. All checks mute
host audio; the default check does not move the host pointer.

The startup regression links the selected build's actual engine objects and
follows New Game, the VGA briefing, level loading and Esc/menu resume:

```powershell
python tools/check_dos_mouse_game.py --dosbox <dosbox.exe>
```

It checks an unset mouse environment, explicit enable/disable and an absent
driver in 4 MB. On Windows, `--physical` also sends real host motion and both
buttons, asserting changes to the player's yaw/pitch and fire/operate input
before and after menu recapture. Input is sent only while that test's DOSBox
owns focus. Use `--build-dir build/dos-indexed` for the indexed build.

The smallest RGB565 mode meeting the configured minimum size is selected.
The world fills that entire mode behind the keys and HUD, with 1:1 pixels and
no border. S3 in DOSBox uses 320x240. An existing INI requesting 320x200 also
fills its selected 320x240 mode. Larger native modes cost more CPU and RAM;
4 MB is validated at 320x240 RGB565 and 320x200 indexed VGA.
Plain 256-color VGA output requires the optional indexed build:
RGB565 retains every distinct original 12-bit color without inventing a palette.
DOS always uses the hardware full screen; the desktop window preference has no
effect. Errors and diagnostics are written beside the executable in `AB3D.LOG`.

`AB3D.INI` defaults to true 320x240 RGB565 world rendering, presented 1:1 without
enlargement, one rendering thread and normal game rules. DOS requires
`supersampling=1`. Menus, HUD, fonts and the map draw at native pixel sizes
with SDL; weapons continue scaling to the game view. Level briefings temporarily
select VGA 80x25 text mode, fitting each original heading and blurb on one screen.
Press a key to dismiss the briefing after loading. The Amiga similarly selects
its high-resolution `TextCop` screen (`amiga/AB3DI.s` and `amiga/TextCop.s`).
DOS uses the VGA ROM font and text memory, retaining its existing gameplay
surfaces and restoring the same graphics mode, palette and mouse ranges afterward.
No additional framebuffer or resident font table is allocated. Menus stay inside
the visible screen even when the native title artwork is cropped.
Key ownership underlines stay above the bottom margin, and bars
leave room above the key row in 200-line output.
Map lines are clipped to the UI viewport. The runner checks that the 200-line
HUD captures leave every pixel below that viewport black.
Change `render_width`/`render_height` only after measuring your PC. The staged
INI preserves local edits during rebuilds; the ZIP always contains clean defaults.

## Performance decisions

- Engine uses `-march=i486 -mtune=i486`; the SDL dependency remains i386-safe.
  Engine code uses whole-program `-O3` and LTO, without fast-math;
  unused sections are discarded. SDL SIMD assembly is disabled.
  The DOS CPUID probe is disabled because an EFLAGS.ID probe under DPMI can
  falsely report support on a 486. The executable runs with a 486 instruction set.
- The desktop renderer's 32 MB RGB-to-Amiga lookup is omitted. Existing small
  tables calculate the same 12-bit values. Buffers are allocated after selecting
  the native video mode, and aligned allocation has a DJGPP implementation.
- The zone-offset lookup uses sorted offset/slot triples on DOS, retaining
  first-slot behavior for duplicate offsets. This replaces the desktop table
  that occupies twice the level-data size. Diagnostics compare against the
  original zoneAdds linear search, including adjacent offsets and misses.
- Automap reservation follows the map's line count instead of preallocating
  262,144 walls (about 6 MB including the hash). Existing dynamic growth retains
  discovered segments. Allocation failures stop with an error.
- DOS palette caches and framebuffers hold native RGB565, in row-major order.
  One retained renderer canvas copies to SDL's presentation surface in the same
  format. There is no full-frame color conversion, transpose, texture upload or
  automatic scaling. The DOS framebuffer backend copies the result to VESA.
  Desktop ARGB, diagnostic pick buffers and byte-sized pixel tag buffers are
  not allocated. Tag stores and their pointer increments compile out of DOS
  raster loops, saving 128,000 framebuffer bytes at 320x200. Water reads native
  color words directly. Desktop tag tracing retains its buffers; requesting
  tag-dependent floor tracing on DOS reports that it needs a desktop build. Thread-local
  caches become ordinary static storage in this single-threaded target, avoiding
  emulated TLS allocations. The unused GL line scratch buffer is omitted.
  Large debug snapshots allocate only when explicitly requested on desktop.
  Alpha LUTs use a small exact cache and division instead of 320 KB of tables.
  Cache reservations start small and grow with actual sky/map content. DJGPP's
  allocator receives a contiguous 1.25 MiB heap up front to reduce wasted 64 KB
  DPMI-zone padding. Separately allocated shot/point arrays are freed using the
  exact level-data extent, fixing leaks on reload and level transitions.
- Weapons retain their original scale and sampling. Each sampled animation
  frame is cached in a native SDL surface, using a color key outside
  the 4096 source colors. Empty margins are cropped and only the selected
  weapon is retained. It decodes directly from the original PTR/WAD/palette
  without a temporary RGBA image. One buffer, sized from the largest authored
  frame, is reserved before loading a level and reused on animation changes.
  At 320x240 it occupies 15,312 bytes. Original 32-color weapon indices convert
  exactly to RGB565 through SDL; no color quantization is introduced. SDL's
  additional RLE copy is omitted. The former opaque weapon tag runs and
  their cache are omitted; the SDL surface already retains the cutout mask.
- UI draws synchronously with SDL3 surface fills/blits, without an SDL renderer
  queue or OpenGL. PNG fonts are converted offline to native RGB565 with their
  authored cutout masks. The font packs the original sampled 8x13 glyphs
  without unused cell padding; glyph size and layout stay identical. The DOS
  executable and SDL omit PNG/JPEG decoders.
  The original planar title streams a plane at a time into its final surface
  and is released before a level loads. Its native SDL strips avoid requiring
  a contiguous 160 KB allocation when returning to the menu. Opaque
  color-key blits preserve their cutout shapes without alpha blending. UI
  source bitmaps omit SDL's duplicate RLE storage to leave room for live caches.
  Uncollected keys and disabled labels use cached grey images; collected keys
  retain their colors. Grey images store the original dim transform exactly
  in a one-byte image with one shared immutable grey palette, index 255 reserved
  for cutouts and no RLE duplicate. This leaves room for the full-height view
  during level-4 reloads.
  HUD fonts, strips and all four key images are prepared before loading a
  level; bitmap invalidation follows sprite assets rather than key ownership.
  DOS keys use 16x16 cached images, half their original 32x32 size. A mask-aware
  2x2 box filter runs once during preparation, averaging only opaque colours
  and retaining cells with at least half coverage. Both coloured and disabled
  versions then draw with native-size SDL blits. Their RGB565/grey pixel buffers
  use 9 KiB less RAM in total; the indexed caches also shrink.
  Key-to-frame lookup shares one authored object-table scan per HUD draw.
  HUD backgrounds and map lines use solid colors. Menus
  and transitions use solid fills. Damage feedback tints the full view red
  before drawing the HUD, using the existing hit intensity/fade. A 256-byte
  lookup cache handles native RGB565 components or indexed palette entries;
  no extra framebuffer or per-pixel division is needed. Unhurt frames skip it.
- Original `LoadFromDisk.s SFX_NAMES` samples mix at 8007 Hz with integer math.
  Voice selection, sample mapping and `SoundPlayer.s MakeSomeNoise` distance
  volume follow the existing port. Underwater filtering uses a fixed-point
  version of its 2.2 kHz filter. No gameplay timers, AI or damage rules change.
- A bounded manual queue feeds the Sound Blaster IRQ ring. The manual audio
  hint is applied before SDL initializes its audio scheduler. Event polling runs
  every frame without yielding to a cooperative SDL audio thread. Audio is pumped
  around input, presentation and between world sections; the profiler counts
  IRQ-ring underruns. Music is converted offline to mono 8-bit 8007 Hz WAVs
  and streamed in 4 KB blocks rather than decoded as tracker modules on a 486.
- Assets use deterministic `DATA/Axxxxxx.BIN` names, with a generated logical
  path table. Original geometry/sprite/sample formats are retained; walls, UI
  images and music have offline derivatives. Shared marine sprites and
  the in-hand/pickup gun bank reuse one allocation with explicit ownership. The supplied binary FloorPalScaled
  is checked byte-for-byte against its assembly before packaging, avoiding slow
  assembly text parsing at startup. Rotated saves use `AUTO1.BIN`..`AUTO4.BIN`.

Original compressed level files are unpacked offline using a host tool built
from the existing `sb_decompress.c`. DOS loads the exact decoded bytes through
the existing raw-file path. This removes the roughly 134 KB decoder workspace
and compressed input buffer from each level-load peak, and avoids spending
486 time on decompression. Original source files stay untouched; the host tool
is not needed on the DOS PC.

## Memory budget

DOS full-save loading first validates the entire payload with a 4 KB buffer,
keeps the file open, then reads chunks directly into the reloaded level. This
preserves the existing full-save versions without holding two complete levels in RAM.
Truncated payloads are rejected before the live state changes. Desktop/web
continue to stage their saves in memory.
Saving discovered map walls also streams the existing disk records through a
64-record stack buffer, avoiding another live map allocation.

The runner defaults to `memsize=4`, `ems=false`, `umb=false` and `CWSDPMI -s-`.
`[DOSMEM]` reports XMS pages; that figure excludes conventional banks and is
not a whole-machine RAM measurement. The emulator's 4 MB configuration is the
whole-machine limit. The 128 KB stack is included. This is not a 2 MB build.
DOS retains one drawing canvas and a separate SDL presentation surface. The
two renderer color pointers alias that canvas; water samples the active image.
Weapon comparisons borrow SDL's independent pixels after capture, rather than
retaining another complete world buffer solely for diagnostics.

## Reproduce the checks

Use an installed DOSBox Staging executable. For example:

```powershell
python tools/check_dos.py --dosbox ../GloomAmiga/build/dos-toolchain/dosbox-staging/dosbox-staging-v0.82.2/dosbox.exe --sound off
python tools/check_dos.py --dosbox ../GloomAmiga/build/dos-toolchain/dosbox-staging/dosbox-staging-v0.82.2/dosbox.exe --exercise
python tools/check_dos.py --dosbox ../GloomAmiga/build/dos-toolchain/dosbox-staging/dosbox-staging-v0.82.2/dosbox.exe --cycles 40000 --exercise
python tools/check_dos.py --dosbox ../GloomAmiga/build/dos-toolchain/dosbox-staging/dosbox-staging-v0.82.2/dosbox.exe --exercise --sb sbpro2 --mouse
python tools/check_dos_briefings.py --dosbox ../GloomAmiga/build/dos-toolchain/dosbox-staging/dosbox-staging-v0.82.2/dosbox.exe
1..16 | ForEach-Object {
  python tools/check_dos.py --dosbox ../GloomAmiga/build/dos-toolchain/dosbox-staging/dosbox-staging-v0.82.2/dosbox.exe --cycles 40000 --frames 4 --level $_ --frontend --mouse
  if ($LASTEXITCODE -ne 0) { throw "DOS level $_ failed" }
}
```

The briefing check runs the real New Game and level-loader path for levels 1,
4 and 15 in 4 MB, comparing text memory captures before/after loading and exact
fixed-tick gameplay images with/without the briefing. It also checks one-key
dismissal and restoring graphics when quitting from a loaded briefing.
Use `--build-dir build/dos-indexed` to check the indexed package. The ordinary
`--exercise` runner checks all sixteen briefings directly against VGA text memory,
the indexed hardware palette and the retained graphics surface across mode switches.

The runner creates isolated trees under `build/dos/checks`. Each contains its
exact emulator config, startup log and a real, nonblank `FRAME.BMP`. It checks
the requested map, frame count, successful teardown and zero audio underruns.
The emulator window is hidden by default on Windows, and host mouse capture is
disabled for repeatable benchmarks. `--mouse` still exercises the guest mouse
driver each frame. Use `--visible` for interactive checks. The default height
comes from the packaged INI; `--height` requests a minimum video height.
Full-surface builds must report a 1:1 viewport at (0,0), with renderer and
capture dimensions equal to the selected video mode.
`--exercise` additionally checks aligned allocation, navigates New Game through
SDL key events, streams title music, captures `MENU.BMP`, writes/reads all five
autosave headers and the quicksave, restores full saves eight times before and eight times after
gameplay, verifies level/object/map payload hashes, rejects truncated payloads,
and mixes shotgun/flame effects. It captures
the map, numeric HUD, grey/collected keys and options screen, verifies native UI blit dimensions
and exact cutout masks in opaque grey images,
checks all 16 level narratives for lost glyphs, and compares cached scaled
weapon color pixels against the original CPU draw routine, both with the level
still resident and after returning to menus, and verifies that
both DOS tag buffer pointers remain null. Save tests
write only inside that isolated test directory.
Screen-fit diagnostics check every narrative page and the main, options,
autosave, confirmation and pause menus at both 320x200 and 320x240. HUD
diagnostics draw empty, one-unit and full bars/numbers, all four collected
keys and their underlines, the four-digit FPS counter, crosshair and map;
every UI image and fill is checked against the output bounds. `HUD200.BMP`,
`BAR200.BMP` and their 240-line counterparts capture those layouts.

For performance-only pixel parity, preserve a separate native build from
before the optimization, then compare both at the same native dimensions:

```powershell
python tools/check_dos_pixels.py --dosbox <dosbox.exe> --reference-build <preserved-native-build> --height 240
```

The historical pixel oracle instead builds the original v1.0.2 renderer from commit
`487c1aae41ae3443b8ea118b4d14550647597c61` in an ignored snapshot, with only
DOS memory/API adaptations, and compares complete captures against the native
pipeline using a 16 MB reference profile. Its color conversion exists only in
that test snapshot. This is a historical behavior comparison and currently
differs from the unmodified native baseline as described below:

```powershell
python tools/check_dos_pixels.py --dosbox ../GloomAmiga/build/dos-toolchain/dosbox-staging/dosbox-staging-v0.82.2/dosbox.exe
```

Both variants force exactly one 20 ms logic tick per diagnostic frame, including
the interpolation remainder, for deterministic comparison.
Those diagnostic FPS values are not performance results. The standalone pixel
regression also proves all 4096 colors remain distinct and that water indices,
underwater masks and the reserved weapon color key preserve source behavior.

Measured level 1, true 320x200 at 1:1, 32 frames, 4 MB, 320x240 output:

| Fixed cycles | Scenario | Average FPS | Average frame | p95 frame |
| --- | --- | ---: | ---: | ---: |
| 40,000 | SB16 exercise, mouse enabled | 8.70 | 114.93 ms | 115.86 ms |
| 20,000 | SB Pro exercise, mouse enabled | 4.27 | 234.41 ms | 237.93 ms |

The first frame includes cold cache setup; the worst frame in that sample was
187.56 ms at 40,000 cycles and 381.49 ms at 20,000 cycles. At 40,000 cycles,
presentation averaged 7.62 ms and world rendering 100.64 ms.
Regular frames remain renderer-bound; increasing resolution is
expensive. These initial emulator profiles do not establish that every DX2/DX4
configuration will be fast enough. Both sound exercises had zero measured ring
underruns. All 16 levels passed title-to-game startup/render checks at 40,000 cycles
with sound and mouse enabled, 4 MB, EMS/UMB disabled and swapping disabled.
The full exercise also passed on the larger level 4. Menu/title captures remain
byte-identical after packing the font and storing the title in native strips.
These are short stationary checks, not a complete playthrough or a sustained
combat stress test. Recheck longer combat and transitions on actual hardware.

Cycles are not MHz. These profiles provide repeatable comparisons and do not
establish DX2/66 or DX4/100 hardware frame rates. `cycles=max` was used only for
early smoke testing and is not used for the reported performance results.

Windows Release and the single-threaded web Release also build. The existing
movement, settings, audio/filter, enemy sound/shotgun, HUD, shooting, shared ammo
and 96-case level 15 teleporter regressions pass through `tools/check_feedback.py`.

### Renderer optimization measurements

The first renderer pass removes software 64-bit division from wall texture
column selection using an exact 386 IDIV and signed remainder correction.
The near plane bounds inverse Z to at most 2^24; original signed 16-bit texture
coordinates keep the reduced quotient within 32 bits. The desktop expression
remains unchanged. Wall palettes also skip unused ARGB cache writes when RGB
raster expansion is disabled. Floor projection/camera setup now runs once per
polygon, including clipped subspans, and row distance is calculated once per span.
These preserve the existing `WallRoutine3.ChipMem.s` wall raster and `AB3DI.s
pastfloorbright` sampling and shading. No detail or gameplay settings are reduced.

Level 1 stationary starting view, 128 real-time frames, DOSBox Staging 0.82.2,
normal 486 core, 320x200, 16 MB for comparison with Duke shareware, SB16 effects
and mouse enabled, music off, host OpenGL output and normal process priority:

| Fixed cycles | Original | Arithmetic/setup pass | DOS tags removed |
|---|---:|---:|---:|
| 20,000 | 4.46 FPS | 4.59 FPS | 4.82 FPS |
| 40,000 | 8.95 FPS | 9.20 FPS | 9.67 FPS |

The arithmetic/setup pass gains about 3%, and removing DOS pixel tags adds
about 5%, for about 8% overall in this view. Tag removal also saves 125 KiB of
framebuffer allocations plus the weapon tag cache. A substantial gap to Duke's
starting view remains.
At that stage, optimizing the renderer translation units with `-O2` increased
executable size without improving this scene, so the size flags were retained.
The DOS frontend diagnostic compares the hardware division against the former
64-bit expression at signed column boundaries and near-plane extremes.
Validation: 312 arithmetic cases passed on the DOS path; all 16 deterministic
level-start captures match the saved original-renderer reference byte-for-byte
with 4 MB. The 4 MB sound/mouse exercise passed save reloads, menus, weapon
color pixels, absent tag-buffer assertions and zero audio underruns. Windows
Release also builds.

### DOS cache audit

The optional indexed build still defaults to off. DOS already uses row-major
color buffers, no SSE2 raster path, and ordinary GCC pixel stores. Unsupported
prefetch instructions are not emitted for the forced i386/i486 target. Forcing
the prefetch macros off gave no material improvement and was not retained.

The retained DOS-only floor changes keep `BumpMap.s`/`AB3DI.s` Gouraud sampling:
prepare just the palette levels between the clamped gradient endpoints, skip
already prepared levels, and use a one-pixel loop for changing gradients.
Constant-shade and desktop loops retain their existing batching. With DJGPP
12.2 and the normal size/LTO flags, the indexed floor-span routine shrinks from
7,332 to 6,598 bytes (about 10%). This is the routine's code size, not a whole
renderer or frame-rate reduction.

Matched indexed starting-view profiles at 40,000 fixed cycles, normal 486 core,
16 MB, sound effects/mouse on and music off:

| Level | Frames | Before audit | After audit |
|---|---:|---:|---:|
| 1 | 128 | 10.57 FPS | 10.58 FPS |
| 6 | 64 | 10.20 FPS | 10.27 FPS |
| 15 | 64 | 16.59 FPS | 16.81 FPS |

The RGB565 level-1 profile moves from 9.67 to 9.69 FPS. These are small gains;
the level-1 change is effectively flat. A compact scalar wall loop reduced
code size but dropped the indexed level-1 result to 10.24 FPS, so it was
discarded. DOSBox timing does not establish actual 486 cache behavior; real
hardware measurements remain necessary for that comparison.
Both DOS packages were rebuilt. All 16 RGB565 captures remain byte-identical
to the original reference, and all 16 indexed center-world comparisons match
the same palette mapping. Both 4 MB sound/mouse exercises pass saves, menus
and weapon checks with zero audio underruns; Windows Release also builds.

### Performance target and initial renderer pass

The requested target is approximately **3x the pre-change FPS**, preserving
the existing visuals on a 486 DX2/DX4. **That target remains open.** This pass
initially improved level 1 by about 23%; it did not establish acceptable hardware speed.

The comparison baseline is the native DOS executable built from `de9d543`,
preserved before editing. Both builds use DOSBox Staging 0.82.2, normal 486
core, fixed cycles, 4 MB, EMS/UMB/swapping disabled, 320x200 at 1:1, SB16 sound
effects and mouse enabled, music off, and real-time logic ticks. Runs are
sequential. These figures use the final normal build, without detailed
renderer instrumentation:

| Cycles | Level | Frames | Before FPS | After FPS | Before p95 | After p95 |
|---|---|---:|---:|---:|---:|---:|
| 20,000 | 1 | 128 | 4.69 | 5.79 | 213.00 ms | 172.30 ms |
| 40,000 | 1 | 128 | 9.41 | 11.60 | 106.21 ms | 86.04 ms |
| 40,000 | 6 | 64 | 9.25 | 10.74 | 110.14 ms | 94.94 ms |
| 40,000 | 15 | 64 | 14.99 | 17.54 | 70.65 ms | 60.41 ms |

At 40,000 cycles, rendering falls from 95.70 to 75.70 ms/frame; presentation
remains 6.86 ms. The corresponding 3x target is 28.23 FPS, or 35.42 ms for the
entire frame. Substantial world-rendering work remains before that is met.
The stationary views remain short comparisons, not a moving/combat playthrough
or real-hardware measurement.

Retained changes preserve `WallRoutine3.ChipMem.s ScreenWallstripdraw`,
`AB3DI.s pastfloorbright` and `ObjDraw3.ChipRam.s ObjDraw` sampling/order:

- DOS already renders in screen order with `AB3D_CW_COL_MAJOR=0`. There is no
  OpenGL rotation or transpose in its presentation path.
- RGB565 wall/floor palettes are prepared in their owned RAM at load time.
  Drawing reads native shade tables directly; all 4096 source colors remain
  distinct. Indexed palettes retain their existing per-level mapping.
- Wall words expand once from three packed five-bit texels into three byte
  indices. Word order is retained because level-authored VALSHIFT values can
  interpret the same asset at different column heights. This costs 73,840
  extra heap bytes for the supplied wall set; disk assets remain unchanged.
- Constant-depth RGB565 walls draw in horizontal rows, including exact side
  and cap extensions and original column-clip registration order. Repeated
  sampled rows use a copy. Perspective-varying walls use a small column kernel.
- DOS floor kernels retain full wrapping 16.16 UVs and Gouraud levels. Exact
  axis-aligned spans avoid the constant UV coordinate's per-pixel work. Visible
  edge walks use 32 bits only after proving their endpoints and step fit;
  wider projections retain the existing 64-bit walk.
- Exact 64/32 projection/interpolation division uses 386 DIV, including a
  high-word step for wide quotients. Per-frame object candidates retain the
  original slot order while sharing camera/point rejects between rooms.

A 128 KiB shaded-column cache was slower (11.51 FPS in its matched level-1
trial) and was removed. Whole-program `-O3` also failed that pass's 4 MB startup
check, so it retained size optimization. The retained-canvas change below
allows the stronger optimization in the current build. No resolution, shading, texture
sampling, input cadence or gameplay timing cuts were introduced.

All 16 RGB565 starts match the preserved native baseline byte-for-byte, and
all 16 indexed center-world comparisons match the same source palette map.
Both variants pass the 4 MB SB16/mouse exercises on levels 1 and 4, including
save reloads, menus, original weapon-color comparisons and zero audio
underruns. Windows Release and `tools/check_feedback.py` pass.

The historical v1.0.2 whole-frame oracle is not the current renderer baseline:
the unmodified `de9d543` executable also differs in 810 central level-1
pixels. Its frozen vector-object header now stays paired with its source,
fixing a reference-build API mismatch; the historical image difference remains.
Use a separately preserved native build to check performance-only changes:

```powershell
python tools/check_dos_pixels.py --dosbox <dosbox.exe> --reference-build <preserved-native-build>
python tools/check_dos_indexed.py --dosbox <dosbox.exe>
python tools/check_dos_raster.py --dosbox <dosbox.exe>
```

The full-surface performance acceptance command below remains unmet.
`--min-fps` rejects fixed diagnostic ticks and fails below the supplied real-time average.
`--render-profile` separately reports wall, floor, sprite, object-pass and
backdrop costs; its counter/statistics overhead must not be included in the
before/after FPS comparison.

The standalone 4 MB raster check exercises the actual DJGPP/i486 kernels:
4,215 signed division cases, all 4096 prepared palette colors, 8,192 floor
spans, 4,096 edge walks, every packed wall word and 192 wall row/column rasters.

### Further DOS renderer work

The follow-up keeps exact colors, texture samples, clipping and object order.
The approximately 3x target remains open. DOS still draws directly in screen
order; no rotated framebuffer or OpenGL transpose is introduced.

- RGB565 wall columns, wall rows and floor spans use small 486 assembly loops.
  Axis-aligned floor spans process eight pixels per iteration with exact tails;
  general UVs retain their full 32-bit wrapping. Gouraud shade runs stop at
  exact fixed-point boundaries.
- Native floor spans use the prepared palette directly, avoiding the desktop
  cache setup. Floor and sky edge arrays initialize only their clipped row
  band. Empty edges skip division; reversed edges reuse the same exact slope.
- Wall clipping handles an empty or overlapping first span directly while
  retaining the original two-span merge and replacement policy.
- Sky source-column offsets are shared across spans, keyed by the view's pan,
  projection and asset layout. Sampling and endian conversion remain exact.
- Per-frame room masks select objects by their authored draw groups and exact
  adjacent source zones. Original slot order, billboard spill, polygon rejects
  and equal-depth sorting remain intact. Both live projectile lists are built
  once per frame instead of scanning 120 slots for every room.
- In that pass, only `renderer.c` used `-O2`; the rest retained `-Os` and LTO. Reserving
  1.25 MiB rather than 1.5 MiB leaves space for the larger optimized text in
  the same 4 MB runtime budget. A floor-row math cache gave less than 1% and
  was removed.

`tools/check_dos.py --turn` holds the real right-turn key through the normal
input path and verifies that the camera moves. For exact moving-view parity,
use the same diagnostic in the preserved original build and fixed ticks:

```powershell
python tools/check_dos_pixels.py --dosbox <dosbox.exe> --reference-build <original-with-turn-diagnostic> --levels 1 4 6 15 --frames 48 --turn
```

These comparisons use the original `de9d543` renderer with only the camera
diagnostic added to `main.c`. They compare complete captures after 48 frames
with fixed logic ticks, including oblique sampling and changed room visibility.
Real-time turning profiles also work, but faster builds advance farther in
the same frame count, so their views and elapsed game time differ.

Before the full-surface change, measurements used the same normal-486, 4 MB, RGB565,
sound/mouse-on settings as the native `de9d543` baseline above. These runs
were sequential, with detailed instrumentation off:

| Cycles | Level | Frames | Original FPS | Initial pass FPS | Current FPS | Original p95 | Current p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| 20,000 | 1 | 128 | 4.69 | 5.79 | 8.29 | 213.00 ms | 117.91 ms |
| 40,000 | 1 | 128 | 9.41 | 11.60 | 16.61 | 106.21 ms | 58.86 ms |
| 40,000 | 6 | 64 | 9.25 | 10.74 | 15.25 | 110.14 ms | 64.74 ms |
| 40,000 | 15 | 64 | 14.99 | 17.54 | 23.51 | 70.65 ms | 42.30 ms |

Level 1 gains about 77% over the original, or 43% over the initial pass.
Normal rendering falls from 95.70 to 48.75 ms/frame. The complete frame is
60.20 ms, leaving another 24.78 ms to remove for the 35.42 ms / 28.23 FPS
target. The real-time `--min-fps 28.23` acceptance check **still fails**.
In a separate instrumented run, walls take 23.8 ms (13.9 ms in pixel kernels),
floor spans 10.3 ms, floor geometry 3.4 ms, object passes 5.8 ms including
sprites, and backdrop work 1.9 ms. Instrumented costs include counter overhead.

Validation on the final packages: all 16 complete RGB565 level-start captures
are byte-identical to the original native baseline; four 48-frame turning
captures also match exactly. All 16 indexed center-world comparisons pass.
Both packages pass the 4 MB SB16/mouse exercises on levels 1 and 4, including
eight quickloads, menus, weapon frames and zero audio underruns. The DJGPP
raster/object tests, Windows Release build and feedback regression suite pass.
The raster tests also cover signed projection half-pixel boundaries, clipped
edge initialization canaries and 2,048 room object lists with both shot pools.
This remains emulator evidence; real 486 hardware has not been measured.

### Full native view and latest measurements

The DOS renderer now initializes after video-mode selection and draws the
entire native surface behind the HUD and keys. A 320x200 request on S3 still
selects 320x240 RGB565, but now renders all 240 rows instead of centering a
200-row image. Presentation neither clears a border nor rotates or scales
the image. Indexed VGA similarly fills its native 320x200 surface.

Additional exact wall work shares a palette across flat wall rows, unrolls
eight row samples at a time and addresses eight vertical samples directly in
320-pixel modes. Mixed-palette rows, other widths and remaining samples keep
their exact paths. A bounded native projection loop retains full 64-bit
interpolants; repeated projection factors are cached by their actual inputs.
No texture samples, shading, game ticks or input polls are omitted.

The comparison below renders **320x240 in every build**, at 40,000 fixed
cycles, normal 486 core, 4 MB, SB16 and guest mouse enabled, 128 real-time
frames on level 1. Runs are sequential, with detailed profiling disabled.

| Build | FPS | Render time | Average frame | p95 frame |
|---|---:|---:|---:|---:|
| Original `de9d543` | 8.60 | 105.00 ms | 116.23 ms | 116.21 ms |
| Previous renderer pass | 15.37 | 52.98 ms | 65.06 ms | 63.74 ms |
| Full native view, wall loops and prepared UI | 17.04 | 48.33 ms | 58.69 ms | 58.66 ms |
| Exact floor reuse, native palettes and prepared UI blits | 17.97 | 45.34 ms | 55.65 ms | 55.98 ms |
| Retained canvas, contiguous wall streams and `-O3` | 18.87 | 43.05 ms | 53.00 ms | 53.31 ms |
| Exact wall wrapping | 19.10 | 42.40 ms | 52.35 ms | 52.65 ms |
| Shared projections and contiguous presentation copy | 20.66 | 41.43 ms | 48.40 ms | 49.03 ms |
| Repeated automap wall updates | 20.97 | 40.73 ms | 47.70 ms | 48.31 ms |
| Frame lookup for sprite spill order | 21.04 | 40.56 ms | 47.53 ms | 48.14 ms |
| Connected-room cache slots without pointer mixing | 22.28 | 37.92 ms | 44.89 ms | 45.42 ms |
| Inline DOS wall clip registration | 22.33 | 37.83 ms | 44.79 ms | 45.32 ms |
| Exact 32-bit texture walk for flat walls | 22.45 | 37.58 ms | 44.54 ms | 45.07 ms |
| Wall clip guards once per native segment | 22.58 | 37.33 ms | 44.29 ms | 44.82 ms |
| Reuse exact wall endpoint values | 22.81 | 36.87 ms | 43.83 ms | 44.35 ms |
| Carry-based projection rounding | 22.83 | 36.83 ms | 43.80 ms | 44.31 ms |
| Clip native columns before texture/depth work | 22.87 | 36.76 ms | 43.72 ms | 44.23 ms |
| Shade wall core and side pixels together | 23.06 | 36.40 ms | 43.36 ms | 43.86 ms |
| Classify identical darkest-shade floor rows at load | 23.19 | 36.15 ms | 43.12 ms | 43.62 ms |
| Compiler feedback build (`-ProfileGuided`) | 24.32 | 34.47 ms | 41.12 ms | 41.67 ms |
| Compiler feedback without tracer duplication | 24.47 | 34.21 ms | 40.87 ms | 41.42 ms |
| Reuse flat-wall palettes and column scratch | 24.75 | 33.74 ms | 40.40 ms | 40.94 ms |

The trained build is a 2.88x increase over the original at the same rendering
size. The ordinary build without compiler feedback now measures 23.43 FPS.
The approximately 3x target remains unmet: it requires 25.80 FPS, or 38.76 ms
per frame, for this full-height baseline. The earlier 28.23 FPS target and
320x200 tables above describe the earlier, smaller view.

```powershell
python tools/check_dos.py --dosbox <dosbox.exe> --height 240 --cycles 40000 --frames 128 --mouse --min-fps 25.80
```

The raster regression covers both native and general wall pitches, zero-length
columns, all eight unroll tails, mixed palettes and widths 1..33. Grey UI checks
also verify each opaque palette color against the original dim transform.
Diagnostic BMP captures stream through bounded stack row/file buffers, so a
live 4 MB scene does not need additional heap space merely to save its image.
HUD diagnostic state also uses the reserved stack. Weapon cache invalidation
follows shared gun assets, view dimensions, animation and palette changes;
level geometry reloads retain it. All 24 weapon frames are checked with the
level still loaded, including the larger level 4.

Final package captures match the preserved original byte-for-byte on all 16
level starts and four 48-frame turning views. An old 320x200 INI produces the
same complete native capture as 320x240, including projection and aiming after
the shared-asset settings reload. All 16 indexed sampling comparisons pass.
The 4 MB memory exercises pass on native levels 1, 4 and 15 and indexed levels
1 and 4; these repeat full saves/quickloads before and after gameplay, test all
24 weapons while the level remains loaded, then check menus and palette changes.
The level-4 native real-time exercise also passes at 40,000 cycles with zero
audio underruns. Additional memory checks use 200,000 cycles and fixed logic
ticks to shorten validation; their diagnostic FPS is not a performance result.
Windows Release, the feedback suite, DJGPP raster/object checks and ZIP CRC,
executable and default-INI checks pass. Real hardware remains unmeasured.

### Conversion and shading within 4 MB

RGB565 sprite shade tables are now prepared during packaging. The executable
contains the same 17,280 bytes of authored shades, in native word order;
sprites select those blocks directly instead of rebuilding a 32-color table
on each draw. The raster check compares all 8,640 words with their original
`.pal` values. Sky words also acquire native byte order during the existing
in-place load conversion. The polygon renderer uses its owned palette
directly, removing a duplicate 7,680-byte allocation.

Wall and floor shades already use the original asset tables in native format.
A general 4096-color x 64-shade x 2-byte table would cost 512 KiB and is not
needed for these paths. A tested sixteen-block sprite cache added 1,088 bytes
without a measurable improvement; direct preconversion replaces it.
Weapon and disabled-UI images retain compact source indices with small SDL
palette maps, preserving the live-level 4 MB budget.

The larger speed gain in this pass comes from exact floor sampling. Equal
Gouraud endpoints dispatch directly to the constant shade path. Axis spans
stepping at most half a texel reuse the current color until the original
16.16 coordinate carries or borrows into the next texel. Every output pixel,
UV wrap and shade transition is retained. Other steps keep the original
sampling path. The standalone regression covers both signs and axes, the
half-texel threshold and all eight unroll tails.

With the same 320x240, 40,000-cycle, 4 MB SB16/mouse settings, 64-frame
real-time runs improve level 6 from 15.45 to 16.45 FPS and level 15 from
24.47 to 25.87 FPS. Level 1 improves from 17.04 to 17.97 FPS over 128 frames.
Palette preconversion itself has a small effect in these views; most of the
gain comes from floor reuse and eight-sample wall/floor loops.

The DOS test runners set DOSBox `nosound=true`, muting host output while
retaining guest Sound Blaster emulation, game mixing and underrun checks.
SDL's small UI palette-to-RGB565 blit tables are also prepared with the HUD,
before loading a level. This avoids first-use allocation failures in a full,
fragmented heap. The warm-up restores the target pixel and clip rectangle.

The local GloomAmiga DOS renderer is a useful comparison: it defaults to
320x200 INDEX8, pre-shades complete floor/roof and opaque wall texture banks,
and removes ray hits hidden by an opaque wall. Its two 128x128 flat banks
alone use 512 KiB for sixteen shades; its build script sets an 8 MiB stack
reservation (`minstack=8M`). This port's native 320x240 RGB565 frame
contains 153,600 bytes versus Gloom's 64,000-byte indexed frame. Copying its
complete shaded-bank strategy would compete with the 4 MB live-level budget.
Before UI blit warm-up, a 4,480-byte shaded-row trial preserved samples but slowed
levels 1/6/15 to 17.11/15.51/24.29 FPS versus 17.86/16.24/25.59; it was removed.
The palette preconversions above remain independent of that trial.

### Retained DOS canvas and prepared wall streams

DOS now draws into the retained native image directly. The previous path
copied the last complete image into a second color buffer before every frame.
All world and water background reads use the active image, and presentation is
synchronous, so retaining that image preserves the same initial pixels and
draw order. The change removes one full-frame copy and a 150 KiB allocation at
320x240 (62.5 KiB at indexed 320x200). Desktop buffering remains separate.

The original-versus-cached weapon comparison now uses SDL's independent display
pixels as scratch. It compares every row, respects surface pitch and rejects
aliased scratch. All 24 weapon frames are still tested with a live level.

`tools/dos_wall.py` prepares the original `WallRoutine3.ChipMem.s` three five-bit
streams into contiguous byte planes during packaging. Each plane retains the
original word order, so every level-authored VALSHIFT continues to address the
same texel. Vertical kernels no longer multiply the sample index by three.
The 73,840 extra texel bytes from the earlier unpacking remain unchanged; the
fourteen walls add 168 metadata bytes. Original Amiga files are untouched.
DOS neither decompresses nor expands walls at startup. RGB565 wall palettes
are also prepared offline; indexed caches keep their original palette words.
The versioned ABW1 cache records its format and plane length, which the loader
validates before exposing the palette and texels. Update the executable and
DATA together. The DJGPP regression tests the generated cache against all
65,536 packed words and checks the host palette converter on all 4,096 colors.

The canvas saving permits whole-program `-O3` with the existing i486 target,
LTO and 128 KiB stack. No fast-math option is enabled. The larger code consumes
part of the recovered memory; both packages still pass the 4 MB no-swap
exercises. Renderer-only `-O3` measured 18.76/17.11/27.13 FPS on levels 1/6/15;
whole-program `-O2` with that renderer measured 18.77/17.02/27.19. The selected
whole-program `-O3` build measures 18.87/17.11/27.56, using 128/64/64 real-time
frames at the common 320x240, 40,000-cycle, SB16/mouse-on settings.

All sixteen native starts and six 48-frame turns (levels 1, 2, 4, 6, 15 and 16)
match the preserved original captures. All sixteen complete indexed 320x200
starts also match the prior indexed build. The separate indexed 320x240
sampling comparison checks the original per-level color mapping. Native 4 MB
exercises pass on levels 1, 4 and 15; indexed exercises pass on levels 1 and 4.
Tests remain muted at the host while retaining guest audio emulation.

An adjacent-column copy trial was correct but slower (18.13/16.55/26.17 versus
18.25/16.59/26.32 for contiguous streams alone) and was removed. A separate
gprof sampling experiment produced no samples, then hit a DOSBox page fault
when instrumenting startup. Its executable is confined to an ignored build;
the normal packages use the existing frame and renderer timers.

### Unrotated floor loop and repeated object projections

The main thread and workers now reserve column-floor scratch only when that
renderer is enabled and the framebuffer is column-major. DOS's row-major
path never used these allocations. At 320x200/240, omitting the row records,
column bounds and column walk tables removes 24,588 requested heap bytes.

A 6,392-byte DOS billboard cache stores each object/shot's world dimensions,
screen X and estimated width for the current frame. Connected-room passes
reuse those values while retaining each room's original clipping and draw
order. Validity resets after rotating object points, before drawing any room;
level changes, moving objects and camera turns cannot reuse an older frame.
The final billboard draw also reuses the dimensions and screen X. Its room
projection, shading and actual draw-size calculations remain unchanged.

Native floor spans with both UV steps nonzero now process eight pixels per
iteration, as the axis-aligned loops already did. Every sample still uses the
original 32-bit wrapping accumulators. This adds no texture or shade bank.
The standalone DJGPP regression checks all unrolled tails against the original
expressions within its 8,192 floor-span cases.

At the same 40,000-cycle normal 486, 4 MB, SB16/mouse-on settings, the final
package measures 18.87 FPS on level 1, 17.32 on level 6 and 27.60 on level 15
(128/64/64 real-time frames). The earlier canvas build measured
18.87/17.11/27.56. A separate 128-frame level-one turning run improves from
24.80 before these changes to 25.28 FPS. Different views have different work;
this turning result does not meet the stationary baseline's 25.80 FPS target.
Level one remains 2.19x the original full-height baseline.

All sixteen native starts and six 48-frame turns match the original native
captures. All sixteen complete indexed 320x200 starts match the preserved
indexed build. Both packages pass full 4 MB exercises on levels 1 and 4,
including all 24 weapon frames with a live level. Native level 4 also passes
the full exercise at 40,000 cycles. Windows Release, feedback and DOS raster
checks pass. Host output remains muted with guest audio active. Final package
hashes and measurements are in `build/dos/gloom-comparison-performance.json`.

### Exact wall wrapping without a per-pixel mask

The native 320-pixel wall column loop now shifts the authored wrapping bits
to the top of a 32-bit accumulator. For masks 15/31/63/127/255, each sample
needs one right shift instead of a right shift followed by a memory-operand
AND. Shifting the initial coordinate and step preserves unsigned wrapping
after every addition, including negative steps and texture phase. Eight-pixel
groups and their tails use that representation. Other masks retain an
unrolled general loop; other pitches and short columns keep the general path.
No texture or working buffers are added, and no palette samples change.

The same native package now measures 19.10/17.47/28.08 FPS on levels 1/6/15,
versus 18.87/17.32/27.60 before this pass. The separate level-one turning run
improves from 25.28 to 26.25 FPS. These are 128/64/64/128 real-time frames at
the established 40,000-cycle normal 486, 4 MB, SB16/mouse-on settings. The
stationary level-one result is 2.22x the original 8.60 FPS; its 25.80 FPS
target remains unmet. Measurements, package hashes and validation records
are in `build/dos/wall-wrap-performance.json`.

The DOS raster regression now includes 16-row walls, noncanonical masks and
additional signed fractional floor steps. Complete native captures on all
sixteen starts and the six 48-frame turns remain the fidelity checks. Native
4 MB exercises cover levels 1, 4 and 15, including all 24 live-level weapon
frames; level 4 is also exercised at the normal 40,000 cycles. The indexed
executable is byte-identical to the previously validated package.

Exact floor-run fills and solid-shade classification trials were slower and
were removed. An isolated flat profiler started successfully after level
loading, but delivered zero SIGPROF callbacks despite an expired timer; its
histogram is not used as performance evidence. Release builds contain none
of that profiler setup. All emulator runs remain muted at the host.

### Shared projections and contiguous presentation copy

DOS reuses the unused 8,192-byte legacy 96-column projection array for exact
screen X coordinates. Shared level vertices reuse their projection within the
current rotation frame. Inactive, unrotated or stale entries use the original
calculation; near-clipped endpoints also retain it. Projections beyond signed
32-bit range remain fully 64-bit and uncached. The live-level diagnostic checks
432 input/validity combinations, including cache hits, stale entries and wide
results. No additional per-vertex allocation is required.

A single-entry Y quotient cache retains the full numerator and depth, with the
screen centre applied afterwards. Water projection cancels equal coordinate
scales before dividing, and vertical refraction cancels a common factor before
its division. These preserve the original signed rounding. The DJGPP raster
check compares 35,169 water projection/refraction cases with the original
expanded expressions, and checks changes to both Y-cache inputs.

Floor setup no longer clears unused brightness rows. Every valid edge bound
writes its brightness at the same time, and invalid spans are rejected before
reading it. Left/right bounds still initialize normally. Polygon edge loops
also advance their final vertex without a variable remainder operation.

The largest gain comes from presentation. For a complete, unclipped RGB565
view with contiguous SDL pitch, DOS locks the surface and copies the image in
one `memcpy`, replacing SDL's row-by-row blit. Other sizes, pitches and clip
rectangles retain the SDL path. Presentation falls from 6.77 to 3.81 ms in the
level-one run. The retained world canvas and separate UI surface still preserve
water background reads and HUD layering.

Fresh public-package timings are 20.66/18.92/31.01 FPS on levels 1/6/15 and
28.68 FPS while turning on level 1, using the same 128/64/64/128 real-time
frames, 40,000 cycles, 4 MB and SB16/mouse settings. The stationary level-one
result is 2.40x the original 8.60 FPS; the 25.80 FPS target remains unmet.
Measurements, package hashes and validation records are in
`build/dos/projection-performance.json`.

All sixteen native starts and six 48-frame turns match the original captures.
All sixteen indexed starts and the same six turns match the preserved indexed
package. Native 4 MB exercises pass on levels 1, 4 and 15; indexed exercises
pass on levels 1 and 4. They include the projection diagnostic, all 24 live-level
weapon frames, menus, save/load and zero audio underruns. Native level 4 also
passes at 40,000 cycles. An old 200-line INI produces the same full 240-line
native capture. Windows Release, feedback and DOS raster checks pass. All DOS
test output remains muted at the host, with guest audio emulation enabled.

Extending the X cache into wall endpoints was slightly slower in the matched
views and was removed. Full-frame pixels and authored shade values remain
unchanged; this pass adds no texture or shade bank.

### Repeated automap wall updates

DOS keeps a 1 KiB table of recently used automap hash buckets. Each hit reads
the current bucket and verifies the graphics offset and both complete
endpoints, accepting either drawing direction. A different segment, empty
bucket, rebuilt table or invalid index uses the existing hash lookup. The
cache retains indices rather than pointers into reallocatable wall storage.
Door/key colors, zone hints and internal-line metadata still refresh through
the same function on every discovered-wall update. Discovery order, hash keys
and the save format remain unchanged.

On levels 1 and 4, complete map captures and all six saves' level/map payloads
match the preserved build before this cache. The binary comparison excludes
the GameState snapshot, which contains runtime pointers; the existing
save/load diagnostics check its restoration. Save headers, complete level
chunks and discovered-wall records match exactly.
The comparison records are in `build/dos/automap-save-parity.json`.

Final public-package timings are 20.97/19.14/31.25 FPS on levels 1/6/15 and
28.95 FPS while turning on level 1, at the established 40,000-cycle, 4 MB,
SB16/mouse-on settings with 128/64/64/128 real-time frames. The stationary
result is 2.44x the original; the 25.80 FPS target remains unmet. Measurements
and package hashes are in `build/dos/automap-performance.json`.

Both final packages pass all sixteen level-start comparisons and six
48-frame turning comparisons. Native 4 MB exercises pass on levels 1, 4 and
15; indexed exercises pass on levels 1 and 4. Native level 4 also passes at
40,000 cycles. Windows Release and feedback checks pass. The raster kernels
are byte-identical to those covered by the preceding DOS raster regression.
Host test output remains muted with guest audio active. A short-row copy
experiment made no meaningful FPS difference and was removed; the isolated
automap timing probe is also absent from the final sources.

### Frame lookup for sprite spill order

DOS builds a 512-byte lookup of each room's first position in the current
draw order. Sprite spill checks reuse it during that world frame. It includes
rooms rejected by the clip prepass, preserving the existing ordering rules;
the prepass's visible-room lookup cannot substitute for it. Duplicate room
IDs retain their first match. Other GameState owners, IDs outside 0..255 and
calls outside the active world frame retain the original linear search.
The lookup rebuilds each frame and is disabled after world drawing.

The live-level diagnostic compares 429 cases with the original search,
covering repeated hits, changing lists, duplicate/missing/negative/large IDs,
clamped counts and other owners. The DOS exercise requires this diagnostic
in both native and indexed builds.

Public-package timings are 21.04/19.43/31.27 FPS on levels 1/6/15 and
28.95 FPS while turning on level 1, using the same 128/64/64/128 real-time
frames, 40,000 cycles, 4 MB and SB16/mouse settings. The previous build
measured 20.97/19.14/31.25/28.95. The 25.80 FPS target remains unmet.
Package hashes, measurements and validation records are in
`build/dos/zone-order-performance.json`.

All sixteen native and indexed starts and six 48-frame turns in each build
match their preserved references. Native 4 MB exercises pass on levels 1,
4 and 15, including a normal-cycle level-4 exercise; indexed exercises pass
on levels 1 and 4. Map captures and saved level/map payloads remain identical
on levels 1 and 4. Windows Release and feedback checks pass. Tests remain
muted at the host with guest audio enabled.

### Connected-room cache collisions

The DOS connected-room cache now chooses its existing 128 slots directly
from room ID instead of mixing the ID with the LevelState pointer. Authored
visible IDs tend to cluster. In level one's saved draw order, the old hash
put rooms 6 and 17 in the same slot, repeatedly replacing their adjacency
lists and repeating the complete reverse-link scan. Direct slots separate
those IDs. The entry still checks the complete level/data/zone/floor-line
identity before using a cached result; room traversal and list order are
unchanged. Desktop hashing is unchanged, and no storage is added.

At the established 40,000-cycle, 4 MB, SB16/mouse-on settings, public-package
timings are 22.28/21.65/31.27 FPS on levels 1/6/15 and 29.31 FPS while turning
on level 1, over 128/64/64/128 real-time frames. The previous build measured
21.04/19.43/31.27/28.95. The stationary baseline is now 2.59x the original
8.60 FPS; its 25.80 FPS target remains unmet.

A separate matched 32-frame comparison covers all sixteen starting views.
Its results are in `build/dos/connected-all-level-performance.json`, with
individual raw logs preserved. This shorter sample is separate from the
128-frame target measurement. Package hashes and validation records are in
`build/dos/connected-slot-performance.json`.

The short sample's largest gain is level 13, from 26.47 to 33.01 FPS. Small
decreases on levels 5 and 7 were checked with matched 128-frame runs: level 5
improves from 18.51 to 18.66 FPS, while level 7 measures 68.97 versus 68.94
FPS (both round to 14.50 ms per frame). These longer follow-ups are also
recorded with the comparison results.

All sixteen native and indexed starts and six 48-frame turns in each build
match the preserved captures. Before reusing each reference capture, the
runner verifies the logged level/frame count, fixed-tick and turn settings,
executable, CWSDPMI and every mapped asset against the frozen reference game.
Capture hashes and those input checks are recorded in
`build/dos/connected-slot-pixel-evidence.json`. Native 4 MB exercises pass
on levels 1, 4 and 15, including normal-cycle level 4; indexed exercises pass
on levels 1 and 4. All runs remain muted with guest audio active for the
performance and exercise checks.

### Inline DOS wall clip registration

DOS now forces the wall clip-registration helper into its callers. The
guard, span merge, depth replacement and boundary-extension rules remain the
same. This removes the generic helper call from approximately 1,100 columns
per level-one frame and permits optimization using the caller's values.
The native executable adds 5,632 text bytes; data and BSS sizes are unchanged.
Both packages still pass the full 4 MB exercises.

Matched public-package timings improve from 22.28/21.65/31.27/29.31 to
22.33/21.66/31.39/29.53 FPS for the established level 1/6/15/turning cases,
using 128/64/64/128 real-time frames at 40,000 cycles with SB16 and mouse.
The stationary result is 2.60x the original; the 25.80 FPS target remains
unmet. Measurements, code sizes and package hashes are in
`build/dos/clip-inline-performance.json`.

All sixteen native/indexed starts and six 48-frame turns in each build
match the verified reference captures. Native live-level 4 MB exercises
pass on levels 1, 4 and 15, including normal-cycle level 4; indexed exercises
pass on levels 1 and 4. Map captures and all six saves' level/map payloads
remain identical on levels 1 and 4. The non-DOS declaration and function body
are unchanged. All DOS tests remain muted with guest audio active where
requested. A combined zone-stream query trial saved only about 0.07 ms per
level-one frame and did not improve every measured view; it was removed.

### Exact 32-bit wall texture interpolation

The DOS binary already uses the 32-bit DJGPP/i486 ABI: `int`, `long` and
pointers occupy four bytes. Explicit `int64_t` values still occupy eight
bytes and can require multiple instructions or software division. Some wide
intermediates remain necessary for fixed-point products and near clipping.
The existing exact 64/32 helper already uses native 386/486 divide operations.

For constant-depth wall spans of at least sixteen columns, texture selection
now retains the original interpolation fraction and division remainder in
32-bit fields. Their carries reproduce the original floor division, including
negative coordinates and steps. Setup keeps the wide phase, and steps whose
integer part exceeds signed 32 bits retain the original division loop. Texture
pointers are prepared before the palette/clip loop, without changing draw
order, shade selection or samples. The walk uses 28 bytes of local state and
adds no heap allocation.

The DJGPP raster check compares 491,736 samples with the original expanded
expression and independent division at quotient boundaries. It also verifies
the wide-step guards. Native captures match all sixteen starts and six
48-frame turns. The live-level 4 MB exercises pass on levels 1, 4 and 15,
including normal-cycle level 4; map captures and all six saves' level/map
payloads remain identical on levels 1 and 4. The indexed executable and all
231 indexed assets are byte-identical to their preceding validated versions.
Windows Release and feedback checks pass.

Public native timings are 22.45/21.66/31.44/29.53 FPS for levels 1/6/15/turning,
over the established 128/64/64/128 real-time frames at 40,000 cycles, 4 MB,
SB16 and mouse. The previous build measured 22.33/21.66/31.39/29.53. The
stationary result is 2.61x the original; the 25.80 FPS target remains unmet.
Measurements and package hashes are in `build/dos/texture-walk-performance.json`.
Tests remain muted at the host with guest audio enabled for timing/exercises.

Two generic division-narrowing trials also passed 147,690 independent cases,
but their per-call range checks did not improve the principal level-one view.
The signed-32-bit-quotient guard measured 22.43/21.70/31.51/29.59 FPS; a simpler
signed-32-bit-numerator guard measured 22.40/21.73/31.47/29.59, against the
retained build's 22.45/21.66/31.44/29.53. Both global changes were removed.
The existing general divide helper remains, alongside the targeted texture
walk whose bounds are established once per span. Trial evidence is retained
locally in `build/dos/division-experiments/results.json`.


### Validate native wall clip inputs once per segment

The native wall paths now validate the column range and six clip-array pointers
once per segment. They pass those checked inputs to the existing span merge
routine; both paths already clamp depth to at least one. General rendering and
neighbor extensions retain the guarded entry point. Span normalization, merging,
replacement, sorting and boundary rules are unchanged. No cache or data buffer
is added; native text shrinks by 3,072 bytes, with data and BSS unchanged.

Public native timings are 22.58/21.80/31.54/29.54 FPS for levels 1/6/15/turning,
against 22.45/21.66/31.44/29.53 before this change. The level-1 average frame is
44.29 ms, render 37.33 ms and p95 44.82 ms. These use the same sequential,
real-time 40,000-cycle, 4 MB, SB16/mouse setup. Raw logs and executable/archive
hashes are retained in `build/dos/clip-guards-performance.json` and its named
logs. The main view is 2.63x the original; the 3x target remains unmet.

All sixteen starts and six turning views match the original captures exactly
in each package (44 comparisons). Native 4 MB exercises on levels 1, 4 and 15
and indexed exercises on levels 1 and 4 pass, as does native level 4 at real-time
40,000 cycles. Automap captures and all six saved level/map payloads on levels
1 and 4 match the earlier projection baseline. Windows Release, feedback,
DOS arithmetic/raster tests, ZIP CRCs and package contents pass; all 231 assets
in each package match the corresponding preserved assets. Testing remains
muted at the host, with guest audio active in performance and exercise runs.


### Reuse exact wall interpolation endpoints

DOS wall interpolation now reuses a zero or full-span endpoint and constant
attributes directly, avoiding their wide multiply/divide. Identical endpoint
values also retain the initialized zero step. Other clipped positions keep
the original signed 64/32 division and fractional precision. This adds no
cache or shade bank. The DOS regression compares 4,972 cases with the original
product/division, including signed deltas, wide products and clipped endpoints;
its random state is restored so the existing raster corpus stays unchanged.

Public native timings are 22.81/21.80/31.59/29.74 FPS for levels 1/6/15/turning,
against 22.58/21.80/31.54/29.54. Level 1 averages 43.83 ms per frame with a
36.87 ms render and 44.35 ms p95. Logs and executable/archive hashes are in
`build/dos/wall-endpoints-performance.json`. The main view is now 2.65x the
original; the 25.80 FPS target remains unmet.

Both packages pass all sixteen start captures and six turning captures,
native 4 MB exercises on levels 1/4/15 and indexed exercises on levels 1/4.
The real-time 40,000-cycle native level-4 exercise has no audio underruns.
Automap captures and all six saved level/map payloads on levels 1 and 4 match
the earlier projection baseline. Windows Release, feedback, DOS raster/math,
ZIP CRC/contents/default-INI checks pass; all 231 assets per package are
unchanged. Host audio remains muted throughout testing.


### Carry-based signed projection rounding

DOS projection rounding now compares the original high word as unsigned to
put the sign-dependent bias bit in carry, adds the exact bias with two ADCs,
and returns the low quotient word with SHRD. The original 64-bit product and
rounding of signed half ties are preserved. This replaces temporary bias
registers, sign branches and an unused high-word shift with four instructions;
the portable implementation remains unchanged. The regression adds 8,235
cases using a quotient/remainder oracle, including high-word sign boundaries,
low-word carries, signed half ties and wide returned quotients. It restores
the random generator state before the existing raster cases.

Public native timings are 22.83/21.88/31.55/29.74 FPS for levels 1/6/15/turning,
against 22.81/21.80/31.59/29.74. Render times change from
36.87/36.09/22.56/26.73 ms to 36.83/35.92/22.53/26.73 ms; level 15's total
frame time rises from 31.66 to 31.70 ms, with update time rising by 0.08 ms.
The main-view gain is small. Raw evidence and executable/archive hashes are
in `build/dos/round-carry-performance.json`. The 25.80 FPS target remains unmet.

All 44 original native/indexed captures match exactly. The native 4 MB
exercises on levels 1/4/15, indexed exercises on levels 1/4, and real-time
40,000-cycle native level-4 exercise pass without audio underruns. Automap
captures and saved level/map data on levels 1 and 4 match the projection
baseline. Windows Release, feedback, DOS raster/math and package checks pass;
all 231 assets per package are unchanged. No shade/cache bank is added.


### Clip native columns before texture/depth work

Native wall columns now project and clip before calculating their texture
column, rounded depth and shade. All interpolants advance in the loop's step
clause, including rejected columns. Accepted columns keep the original values,
cap and side pixels, clip registration order and painter order. No arithmetic
precision, allocation or asset format changes.

Public native timings are 22.87/21.92/31.58/29.77 FPS for levels 1/6/15/turning,
against 22.83/21.88/31.55/29.74. Level 1 averages 43.72 ms per frame, with
36.76 ms render and 44.23 ms p95. Evidence and executable/archive hashes are
in `build/dos/wall-visible-performance.json`. The 25.80 FPS target remains unmet.

All sixteen native starts and six turning captures match the preserved original.
The full native 4 MB exercises on levels 1/4/15 pass at 200,000 cycles with
fixed logic ticks; those diagnostic timings are not benchmark results. The
four public real-time benchmark runs at 40,000 cycles pass with SB16 and mouse
active and no audio underruns. All testing is muted at the host. Windows
Release, feedback, package checks, exact automap captures and saved level/map
payload comparisons on levels 1 and 4 pass. The indexed package is unchanged:
its executable and all 231 assets match all 22 previously validated capture
inputs, recorded in `build/dos/wall-visible-indexed-unchanged.json`.


### Shade native wall core and side pixels together

A native wall's first/last column previously sampled and shaded again for
each side extension. A dedicated two/three-word raster now stores those
identical adjacent pixels while the original shaded color is still in a
register. The 320-pixel path unrolls eight rows; other pitches keep the same
sampling expression. Interior columns retain their existing kernel. Vertical
caps, clipping, interpolation, clip registration and painter order are unchanged.
No cache or asset bank is added. Native text grows by 1,024 bytes; data and BSS
are unchanged.

The DOS regression adds 384 edge rasters against the original packed-word
samples, covering two/three adjacent words, canonical and general masks,
zero-length/full 240-row draws, every unroll tail, alternate pitches, unsigned
coordinate wrapping and untouched surrounding pixels. Existing raster/math
and object-order cases pass with their original random input sequence.

Public native timings are 23.06/22.01/31.61/29.88 FPS for levels 1/6/15/turning,
against 22.87/21.92/31.58/29.77. Level 1 averages 43.36 ms per frame with a
36.40 ms render and 43.86 ms p95. Raw logs and executable/archive hashes are
in `build/dos/wall-edges-performance.json`. The main view is 2.68x the original;
the 25.80 FPS target remains unmet.

All sixteen native starts and six turning captures match the preserved original.
Full native 4 MB exercises on levels 1/4/15 pass with fixed ticks at 200,000
cycles; those timings are diagnostic only. The four real-time 40,000-cycle
benchmark runs pass with SB16/mouse enabled and zero audio underruns. Host
sound remains muted. Windows Release, feedback, package contents and exact
automap/saved level-map data comparisons on levels 1 and 4 pass. The indexed
executable and 231 assets remain identical to all 22 previously validated
indexed capture inputs.


### Classify identical darkest-shade floor rows at load

The native DOS loader now classifies each interleaved horizontal/vertical
floor row against its actual darkest RGB565 palette. A row whose 64 samples
all produce the same word can use the existing fill loop. Other rows retain
their exact texture samples. A completely uniform palette also permits the
fill for spans with both coordinates moving. The check applies only to shade
14 and spans of at least 16 pixels, keeping the ordinary floor loop unchanged.
Classification is cleared before asset replacement and rebuilt after loading
the floor, bump and smooth-bump textures with their existing palette fallbacks.

The three records occupy 804 bytes, rather than a pre-shaded texture bank;
the linked native image gains 1,024 bytes each of text and padded BSS. Assets,
save formats and rendering precision are unchanged. The DOS regression adds
9,219 oracle comparisons covering both axes and signs, all sixteen interleaved
tile channels, palette selection, two-coordinate motion, unsigned UV wrapping,
zero/short/long spans, untouched guards and reloads at the same addresses.

Public native timings are 23.19/22.22/31.62/29.88 FPS for levels 1/6/15/turning,
against 23.06/22.01/31.61/29.88. Level 1 averages 43.12 ms per frame with a
36.15 ms render and 43.62 ms p95. Raw logs and executable/archive hashes are
in `build/dos/solid-floor-performance.json`. This is 2.70x the original;
the 25.80 FPS target remains unmet.

All 44 native/indexed start and turning captures match the preserved originals.
The native 4 MB exercises on levels 1/4/15, indexed exercises on levels 1/4,
and real-time 40,000-cycle native level-4 exercise pass without audio underruns.
Automap captures and all six saved level/map payloads on levels 1 and 4 match
the projection baseline. Windows Release, feedback, DOS raster/math and package
checks pass; all 231 assets per package are unchanged. Host output is muted,
with guest SB16 and mouse active. Real 486 hardware remains unmeasured.


### Reproducible compiler feedback

The optional `-ProfileGuided` build now trains from current sources, then uses
the collected counts through the normal CMake target. DOS writes counters
under unique short object names. Matching GCC auxiliary names in the final
compile preserve the IDs of static functions; see
[GCC 12.2's profile-ID implementation](https://github.com/gcc-mirror/gcc/blob/releases/gcc-12.2.0/gcc/coverage.cc#L515).
Missing feedback and checksum mismatches are compilation errors. Every object
depends on the feedback files: touching one rebuilt all 29 sources and
reproduced the exact verified executable. Ordinary builds clear the feedback
option and reproduce the preceding ordinary image byte-for-byte.

The 23 instrumented training runs use 16 MB, with fixed ticks and host audio
muted. These are not FPS measurements. The resulting uninstrumented image
must match 22 ordinary 4 MB captures and pass the real-time 4 MB level-4
SB16/mouse exercise before packaging. The ordinary images and executable
remain under `build/dos/pgo/ordinary-captures` and `ordinary.exe`; feedback,
logs and `report.json` remain under `build/dos/pgo`. No counters enter the ZIP.

The packaged native build measures 24.32/23.47/33.01/30.86 FPS for levels
1/6/15/turning, against 23.19/22.22/31.62/29.88. Level 1 averages 41.12 ms per
frame, with a 34.47 ms render and 41.67 ms p95. The four measurements remain
sequential real-time 40,000-cycle runs with 4 MB, SB16 and mouse. Raw logs and
executable/archive hashes are in `build/dos/compiler-feedback-performance.json`.
The main view reaches 2.83x the original; the 25.80 FPS target remains unmet.

All 22 native captures also match verified original inputs. The full native
4 MB exercises on levels 1/4/15 pass; automap captures and all six saved
level/map payloads on levels 1/4 remain exact. Both ZIPs pass CRC, contents,
executable and default-INI checks, with all 231 assets unchanged. The indexed
rebuild reproduces its previously validated executable. The 94 C/header files
in `src` and `tests` are unchanged from the preceding Windows Release, feedback
and DOS raster/math validation. Native text shrinks by 23,040 bytes; data is
unchanged and padded BSS grows by 1,024 bytes. Real hardware remains unmeasured.


### Compiler loop choices after feedback

The feedback build now uses `-fno-tracer`. Disabling automatic loop unrolling
and peeling reduced stationary performance in every tested level; disabling
late instruction scheduling was effectively neutral. Those changes were
rejected. All trials used the same verified feedback, strict checksum checks,
unchanged 320x240 pixels, 4 MB, 40,000 cycles, SB16 and mouse, with host output
muted. A control build reproduced the preceding executable byte-for-byte.

| Feedback variant | Level 1 | Level 6 | Level 15 | Level 1 turning |
|---|---:|---:|---:|---:|
| Previous | 24.32 | 23.47 | 33.01 | 30.86 |
| No automatic unrolling/peeling | 24.04 | 23.24 | 32.53 | 30.86 |
| No tracer duplication, final package | 24.47 | 23.50 | 32.92 | 30.86 |
| No late instruction scheduling | 24.32 | 23.47 | 32.99 | 30.87 |

The retained flag reduces level-1 render time from 34.47 to 34.21 ms. Its
average frame falls from 41.12 to 40.87 ms, with p95 falling from 41.67 to
41.42 ms. Level 15's frame rises from 30.29 to 30.37 ms; its update rises by
0.06 ms and render by 0.02 ms. This small tradeoff accompanies the main-view
gain. Turning remains unchanged. The native text section shrinks by another
1,024 bytes, with data/BSS unchanged and no additional runtime tables.

All sixteen native starts and six turning captures remain byte-identical
to the verified original inputs. The native 4 MB exercises on levels 1/4/15
and the real-time 40,000-cycle level-4 exercise pass without audio underruns.
Automap captures and all six saved level/map payloads on levels 1/4 remain
exact. Both packages pass CRC, contents, executable/default-INI and all 231
asset comparisons. The indexed image and all 94 C/header files in `src` and
`tests` retain their preceding validated bytes. Timings and package hashes
are in `build/dos/no-tracer-performance.json`; the rejected trials are under
`build/dos-compiler-trials`. The main view is 2.85x the original; the 25.80 FPS
target remains unmet. Real 486 hardware remains unmeasured.


### Reuse flat-wall palette selection and column scratch

A fixed-tick diagnostic run recorded 891 native flat-wall spans covering
28,446 columns, all with constant brightness and one shared palette. It also
found no vertical wall steps at or below half a texel, so adding another
repeated-sample kernel would not help that view. These counters were used for
workload analysis only and are absent from the final executable.

Native `ScreenWallstripdraw` spans with constant inverse Z and brightness now
select the authored palette once per span. Varying brightness retains its
original calculation for every column. Palette preparation finishes before
the existing clip-registration loop, whose column and neighbor order is
unchanged; the update flag is checked once outside that loop. Projection,
texture coordinates, sampling, painter order, caps and side extensions remain
exact.

The native renderer also owns a column array sized with its framebuffer,
releasing it on resize/shutdown. DOS rendering is synchronous, so successive
spans reuse it. This removes the variable-size stack array; the persistent
heap cost is 2,560 bytes at width 320, plus allocator metadata. No shade bank
is added, and the linked text/data/BSS section sizes are unchanged. The
palette-only ordinary build measured 23.41 FPS; array reuse raised that to
23.43, against 23.19 before this change.

Fresh feedback training and both ordinary/optimized 4 MB capture checks pass.
The final package measures 24.75/23.60/33.04/30.86 FPS for levels 1/6/15/turning,
against 24.47/23.50/32.92/30.86. Level 1 averages 40.40 ms per frame with a
33.74 ms render and 40.94 ms p95. The four sequential real-time runs retain
40,000 cycles, 4 MB, SB16 and mouse, with host output muted. Logs and hashes
are in `build/dos/flat-prepared-performance.json`; the main view reaches 2.88x
the original, with the 25.80 FPS target still unmet.

All 22 native captures match verified original inputs. Native 4 MB exercises
on levels 1/4/15 and the real-time level-4 exercise pass without audio underruns,
including all 24 weapon frames and repeated saves/quickloads. Automap images
and all six saved level/map payloads on levels 1/4 remain exact. The indexed
rebuild reproduces its preceding executable. Windows Release, feedback, DOS
raster/math/object checks and both package audits pass; all 231 assets per
package are unchanged. Real hardware remains unmeasured.


### Measured wall-clip merge alternatives

A temporary fixed-tick native diagnostic recorded 10,560 empty first slots,
20,548 existing first-span fast merges, 1,156 generic first-span merges,
3,209 second-span merges and 2,048 second-span insertions. Every second-span
insertion needed the original ordering swap. Startup drawing is included;
these counters describe the workload and are not FPS measurements.

Three alternatives passed 252,768 independent clip cases, including sequential
updates, invalid spans, depth ties and signed-16-bit writeback boundaries.
Their ordinary-build FPS for levels 1/6/15/turning were 23.33/22.27/31.69/29.84
(first-span shortcut), 23.43/22.30/31.69/29.85 (direct insertion/swap), and
23.38/22.25/31.67/29.84 (ordered merge writeback). The unchanged ordinary
control measured 23.43/22.28/31.71/29.88. These use the established sequential
real-time 40,000-cycle, 4 MB, SB16/mouse runs with muted host output.

None improved the principal view. All three changes and their temporary
production header were removed, and rebuilding reproduced the original
ordinary executable byte-for-byte. Trial sources, oracle cases, counters and
logs are retained locally in `build/dos-clip-experiments`. The public compiler
feedback build remained at 24.75 FPS while the next presentation trial began.


### Present native gameplay through a borrowed canvas

The native 320x240 bar HUD now presents the renderer's existing RGB565 canvas
directly. Its two 10x130 bar bounds and 134x36 key band come from the same
layout functions used to draw the HUD, including collected-key underlines.
Before overlay drawing, 7,424 world pixels are preserved in the existing SDL
RAM surface. They are restored after the video-memory copy. This replaces a
153,600-byte full-frame copy with 29,696 bytes of HUD backup/restoration.
The renderer's world history is exact when presentation returns, including
with frame clearing disabled. SDL retains ownership of its original pixels.

The pinned SDL driver loans its public surface and cached presentation pointer
only for that synchronous interval. Later surface reads and partial UI writes
materialize the displayed video-memory image on demand; a complete frame
replacement discards that pending readback. Readback uses the displayed LFB
page or readable banked window. Other HUD/overlay configurations and video
layouts continue through the existing independent surface path. Captures made
during presentation read the complete current image while the loan is active.

`cmake/dos-present.patch` contains the driver changes. `tools/setup_dos.ps1`
applies it alongside the existing SDL patch; existing dependency caches need
the setup step rerun. The patch applies to a clean pinned driver, reproduces
the working driver, and reverses exactly. The game adds surface metadata and
three saved rectangles, using the existing pixel allocations. Native text
grows by 5,632 bytes; data and BSS sizes are unchanged.

A native diagnostic compares both actual presentation paths for nine
combinations of key ownership and health/ammo, checking every display and
world word plus RenderReadPixels. It uses disk oracles to fit the 4 MB target.
All nine comparisons pass in the level 1/4/15 fixed-tick exercises and the
real-time level-4 exercise: 36 complete display/readback/history comparisons.
The same exercises retain all 24 weapon frames and repeated full quickloads.

Fresh compiler-feedback training covers all 23 scenarios. All sixteen native
starts and six turns match the preserved original images in both ordinary and
optimized builds. The indexed rebuild also matches all sixteen starts and six
turns, with 4 MB exercises passing on levels 1/4. Native automap images and all
six saves' level/map payloads remain exact on levels 1/4. Both packages pass
CRC, contents, executable/default-INI and all 231 asset comparisons. Windows
Release and feedback checks pass.

The final native package measures 25.11/24.02/33.75/31.36 FPS for levels
1/6/15/turning, against 24.75/23.60/33.04/30.86. These are the established
128/64/64/128 sequential real-time frames at 40,000 cycles, 4 MB, SB16 and
mouse, with host output muted. Level 1 falls from 40.40 to 39.82 ms per frame;
presentation falls from 3.81 to 3.25 ms, and p95 falls from 40.94 to 40.37 ms.
Logs and package hashes are in `build/dos/hud-canvas-performance.json`;
validation is in `build/dos/hud-canvas-validation.json` and
`build/dos/hud-canvas-exercises.json`. The main view reaches 2.92x the original;
the 25.80 FPS target remains unmet. Real 486 hardware remains unmeasured.


### Pass shared wall palettes and prepare HUD copies

Native constant-brightness flat walls pass their known authored palette directly
to the row rasterizer. This removes per-column palette writes and repeated
classification. Varying brightness retains automatic classification and its
original samples. An additional 128 packed-word oracle comparisons verify the
explicit-palette path with every per-column palette field set to NULL.

The HUD backup now copies each rectangle with one strided assembly loop. Its
leading/trailing word handling is selected once per rectangle; row pointers,
copy counts and stride stay in registers. HUD bounds are prepared with the UI
assets using the existing layout functions and saved rectangle storage. A
192-case comparison against ordinary row copies covers alignment, odd widths,
empty sizes and untouched row guards. The full image/readback/history check
also retains verification when hardware uses the independent surface fallback.

The ordinary control measured 23.69/22.54/32.24/30.30 FPS for levels
1/6/15/turning. Passing the palette measured 23.75/22.56/32.25/30.30; strided
copying raised this to 23.84/22.62/32.41/30.51, and preparing the bounds once
reached 23.85/22.62/32.42/30.51. Source sampling, shading, painter order, HUD
geometry and world history remain exact. No pixel allocation or shade bank is
added. Final native text grows by 512 bytes, with data/BSS unchanged.

Fresh feedback training and both ordinary/optimized 4 MB capture checks pass.
The final package measures 25.25/24.04/33.79/31.53 FPS, against the preceding
25.11/24.02/33.75/31.36. Level 1 averages 39.60 ms per frame, 33.63 ms rendering,
3.13 ms presentation and 40.15 ms p95. These retain the established sequential
128/64/64/128 real-time frames, 40,000 cycles, 4 MB, SB16 and mouse, with muted
host output. Logs/hashes are in `build/dos/row-copy-performance.json`.
The main view reaches 2.94x the original; the 25.80 FPS target remains unmet.

All 22 native captures match verified original inputs. Native 4 MB exercises
on levels 1/4/15 and real-time level 4 pass, including 768 guarded rectangle
cases, 36 complete canvas/readback/history comparisons, all 24 weapon frames
and repeated full quickloads. Map images and all six saved level/map payloads
remain exact on levels 1/4. The indexed rebuild reproduces its validated
executable byte-for-byte. Windows Release, feedback, DOS raster/math/object
checks and both package audits pass; all 231 assets per package are unchanged.
Evidence is in `build/dos/row-copy-validation.json` and `row-copy-exercises.json`.

A separate diagnostic found 891 shared-palette flat spans and 28,446 texture
columns, with no adjacent repeated columns; horizontal reuse was therefore
not added. GCC pointer analysis measured only 23.70/22.55/32.24/30.30 FPS and
was removed. A mapped linear-framebuffer trial measured 17.54 FPS with page
flipping and 22.11 FPS with direct visible-page writes, against the banked
23.75 FPS control. Both linear trials passed the level-1 canvas/readback check,
but were removed; the pinned driver/mode code was restored exactly. Trial
records are under `build/dos-row-runs`, `build/dos-pta-trial` and
`build/dos-lfb-trial`. Real hardware remains unmeasured.


### Cancel exact floor/projection factors and reuse sky bounds

The DOS executable is 32-bit i486 code. Explicit 64-bit arithmetic still costs
software work, so these changes remove repeated wide division only where its
original result is preserved. A temporary floor diagnostic recorded 10,804
row preparations across 33 draws; every sampled row used width 320/base 640.
For that exact ratio, cancelling the common width factor turns the original
rounded quotient into a signed shift. Signed half ties and INT32 extremes
remain exact, including in the four-instruction 386 shift specialization.
Other ratios and the existing unrounded full-width path are unchanged.

Billboard scales with no fractional 16.16 bits cancel their common 65536
factor before division. Fractional scales retain the original wide expression.
Sprite, explosion, zone-clip and vector-object projections reuse the existing
exact 64/32 divider, retaining wide numerators and genuinely wide quotients.
The sky caches its horizontal quotient with both width and view columns as
keys. Its existing offset table now records the largest offset; a subtraction
check proves all two-byte reads fit before using an unchecked sampling loop.
Short inputs retain the original checked loop. The two additions need 16 bytes
of cache fields within existing BSS padding, with no new pixel or shade bank.
Native text grows by 3,072 bytes; data and BSS remain 22,016/285,184 bytes.

Independent DOS checks pass 171,040 signed floor-rounding cases, 66,265
whole/fractional billboard projections, 3,120 sky-cache checks and 35,512
word-span bounds checks. These cover signed half ties, extreme values,
changed cache keys, wide quotients, short inputs and unsigned overflow.
The existing raster, water, sprite, wall and object-order checks also pass.
A separate diagnostic found no eligible constant-stride flat-wall spans;
no wall-stride kernel or full row-math cache was added. Diagnostic code is
absent from both release packages.

Fresh compiler-feedback training covers all 23 scenarios. The final package
measures 25.83/24.41/34.16/31.68 FPS for levels 1/6/15/turning, against the
preceding 25.25/24.04/33.79/31.53. The main view averages 38.72 ms per frame,
32.76 ms rendering, 3.13 ms presentation and 39.24 ms p95. An independent
128-frame repeat also returns 25.83 FPS. Both use the established sequential
real-time runs at normal/486_slow, 40,000 cycles, 4 MB, SB16 and mouse, with
host output muted and no fixed-tick shortcut. The main view reaches 3.00x
the original 8.60 FPS and meets the 25.80 FPS target. Real 486 hardware remains
unmeasured. Full 320x240 RGB565 rendering, sampling and shading are preserved.

All sixteen native starts and six turns match the verified original images
in both ordinary and optimized builds. The optional indexed build also
matches all sixteen starts and six turns. Native 4 MB exercises on levels
1/4/15 and real-time level 4 pass, including 768 guarded rectangle cases,
36 complete canvas/readback/history comparisons, all 24 weapon frames and
repeated full quickloads, without audio underruns. Indexed 4 MB exercises
pass on levels 1/4. Native automap images and all six saved level/map payloads
remain exact on levels 1/4. Both ZIPs pass CRC, executable/default-INI and all
231 asset comparisons. Windows Release and feedback checks pass.

Logs, executable/package hashes and confirmation are recorded in
`build/dos/floor-project-performance.json`; capture/package validation is in
`floor-project-validation.json`, live checks in `floor-project-exercises.json`
and indexed image evidence in `floor-project-indexed-pixel-evidence.json`.
The immutable source/package/evidence copy is `build/dos-floor-project-baseline`.


### Working DOS mouse capture and saved look options

The pinned DOS SDL backend had a relative-motion polling branch but did not
register `DOSVESA_SetRelativeMouseMode`. SDL therefore rejected capture, and
`input_apply_relative_mouse` correctly discarded gameplay mouse motion.
`cmake/dos-mouse.patch` registers the driver callback and clears old INT 33h
motion counters at capture transitions, so menu movement cannot jump the view.
It is applied by `tools/setup_dos.ps1` alongside the existing patches; rerun
setup for an existing dependency cache. With no mouse driver, capture still
reports failure.

Relative events now pass signed INT 33h/0Bh motion counts directly, matching
SDL's desktop raw-input path. The old backend incorrectly divided by the
INT 33h/1Bh sensitivity settings, making small moves disappear in integer
consumers. These are different driver quantities, as documented in the
[FreeDOS mouse interrupt reference](https://github.com/FDOS/mouse/blob/master/int33.lst).
The unused sensitivity fields and query are removed. Gameplay control scales,
mouse-look projection and aim logic remain unchanged.

`settings_path_with_suffix` replaces the INI extension for the DOS temporary
file, producing `ab3d.tmp` rather than the invalid `ab3d.ini.tmp`. Options can
now persist mouse look and inversion through the existing replacement path.
Desktop and web settings paths are unchanged.

`tools/check_dos_mouse.py` exercises the real DOS SDL capture callback and
actual game input/INI code in 4 MB, including motion gating, buttons, menu
release/recapture, missing-driver rejection and saved mouse-look/inversion
values. Its Windows `--physical` case also verifies small host movements in
both directions on both game axes through INT 33h, without injected SDL events.
The test refuses to send host input after another process gains focus.
All three cases pass, as do clean application of all three dependency patches
and reproduction of the working SDL source from its pinned revision.

Fresh feedback training covers all 23 scenarios. The final raw-motion backend
correction relinks that feedback without changing instrumented game sources;
the final public/private feedback executables match byte-for-byte. All sixteen
native starts and six turns, and all sixteen indexed starts and six turns,
match the verified original images. Final native and indexed 4 MB level-4
exercises pass, including repeated full quickloads and all 24 weapon frames.
Native map pixels and all six saved level/map payloads remain exact. Both
ZIPs pass CRC, executable/default-INI and all 231 asset comparisons. Windows
Release and the existing feedback regressions also pass.

The final native package retains 25.83 FPS in the sequential 128-frame level-1
benchmark at normal/486_slow, 40,000 cycles, 4 MB, SB16 and mouse enabled, with
host audio muted. Frame/render/present times remain 38.72/32.76/3.13 ms, with
39.24 ms p95 and no audio underruns. This is still 3.00x the original 8.60 FPS;
real hardware remains unmeasured. Package hashes, final input/image/exercise
checks and timing are recorded in `build/dos/mouse-validation.json`.


### Reject unreachable blast distances before visibility traversal

`compute_blast_apply_target` now applies its existing cylinder-edge distance
bucket rejection before `can_it_be_seen`. Targets outside that unchanged range
cannot take damage, so their room-portal traversal is unnecessary. Damage,
knockback, particles, corpse gibbing, random calls and update order are retained.

A diagnostic triggers the real `object_handle_barrel` handler after a lethal
weapon-1-equivalent hit on a real barrel, using original level 1/6 geometry.
Across quiet and close-up explosion cases, all 128 per-frame object/shot/point
hashes and all 20 selected complete images match the preceding code exactly.
The level-1 detonation drops from 109 to 32 visibility calls and 3.063 to
2.277 ms; level 6 drops from 67 to 30 calls and 3.587 to 2.339 ms. These are
fixed-tick diagnostic measurements at 40,000 cycles/4 MB, with host audio muted.
Windows Release and the existing feedback/corpse regressions pass.

This removes avoidable blast work but does not solve the large rendering
pause: the close-up explosion still tests over two million sprite pixels in
one frame. Diagnostic sources, images and timing are retained locally under
`build/dos-effects-trace` while that rendering work is investigated.


### Copy magnified native sprites by opaque row spans

The native 320-pixel renderer now groups identical source columns, decodes
one RGB565 row per distinct sampled source row, and copies its opaque spans
across repeated destination rows. Texel-zero cutouts remain separate from
pixel values, so opaque black stays opaque. Packed PTR modes, 16.16 stepping,
clipped sampling origins, strip offsets, truncated inputs and authored shade
palettes retain their original values. This uses about 6.3 KiB of stack scratch
without a new heap allocation or texture/shade bank. Magnified sprites
use the row path when no picking channel is active and the complete vertical
interval remains visible. Existing disjoint room-mask ranges are copied as
separate rectangles. A front wall span retains the general clipping path.

All 144 independent DOS row-raster cases pass, including every packed mode,
odd widths, clipping origins, repeated rows, black/cutout texels, short inputs
and untouched guards. In the real level-1/6 close-barrel diagnostic, all 128
per-frame object/shot/point hashes and all 20 selected complete images match
the original renderer. An additional 128 hashes match with detailed rendering
profiling disabled. All tests use 4 MB with host audio muted.

With detailed profiling disabled, the worst post-detonation frame in the
32-frame level-1 fixture falls from 1160.547 to 153.751 ms. Level 6 falls from
599.112 to 98.208 ms over the same post-detonation interval. These are diagnostic
ordinary-build timings at normal/486_slow, 40,000 cycles and fixed game ticks;
they are separate from the stationary real-time FPS benchmark. All explosion
particles, gibs and gameplay updates are preserved. Room-spill masks
retain their existing geometry and source sampling; any wall-depth occluder
retains the original per-column handling. All 256 state hashes and 20 selected
images remain exact after extending the row path to unobstructed room masks.


The final compiler-feedback package passes fresh training on all 23 scenarios
and all 22 ordinary/optimized 4 MB capture comparisons. Its sixteen starts and
six turns also match the verified original native images; the indexed build
matches all 22 of its original images. Native 4 MB exercises pass on levels
1/4/15, plus the real-time level-4 exercise; the indexed level-4 exercise also
passes. Repeated full quickloads, all weapon frames and native canvas/history
checks pass without audio underruns. Native map images and all six saved
level/map payloads remain exact on levels 1/4. Both packages retain all 231
assets and pass ZIP CRC, executable and default-INI checks.

The normal level-1 view measures 25.82 FPS over 128 sequential real-time frames
at normal/486_slow, 40,000 cycles, 4 MB, SB16 and mouse, with host audio muted.
Frame/render/present times are 38.72/32.76/3.13 ms, with 39.24 ms p95. This
retains the 3x target while reducing the barrel-explosion spike. Native text,
data and BSS measure 1,180,696/22,016/284,160 bytes; the row scratch stays on
the existing stack. Windows Release and feedback regressions pass. Real
hardware remains unmeasured. Final package hashes, diagnostic comparisons,
live exercises and timing are in `build/dos/effects-performance.json`; original
image, package, asset and save checks are in `effects-validation.json`.

### DOS water-surface conversion and interpolation

The level-1 pool slowdown reproduces from the dry shores in zones 91, 89 and
90. The old four-entry nibble-blend cache misses 115-157 times per frame in
these views. The native DOS path now prepares the original OldBrightenFile
colours as three byte-separated nibbles and uses an 8 KB difference table
for exact channel interpolation. It follows AB3DI.s texturedwater sampling,
including wateroff carrying from U into V, and retains the existing
fractional vertical refraction, rounding, animation and painter order.

The prepared data adds 31,264 bytes, including 544 bytes of native output
colours. It avoids building a blend row for every water span and converting
both tinted RGB565 samples back to Amiga12 for each pixel. The original
path still handles indexed output and diagnostic water tracing.

At normal/486_slow, 40,000 cycles, 4 MB, SB16 and mouse, with host sound muted,
64-frame fixed-tick diagnostic runs preserve all 192 game-state hashes and
15 selected full-frame images across the three shores. The 4 MB raster
check also verifies all 65,536 alpha/colour pairs plus 384 spans covering
UV wrap/carry, guards, clipping lengths and framebuffer aliasing. With
detailed rendering profiling off, mean game-loop times after eight warmup
frames fall from 110.35/98.96/111.72 ms to 81.11/76.19/84.70 ms. These
ordinary-build diagnostic timings are not the main real-time FPS benchmark
and do not establish physical 486 cache behaviour.

An identical pair of tinted samples now bypasses interpolation entirely.
That result is exact for every alpha. The same 15 frames, 192 state hashes
and 4 MB raster cases still match. The three ordinary-build mean loop
times improve further to 76.76/72.22/81.11 ms, with no profile audio
underruns in these runs.

Final compiler-feedback builds were also compared using the same diagnostic
camera/loop wrapper linked against the preserved old and new optimized
objects. Profiling and captures are off during the timed runs; all emulators
and builds run sequentially for those measurements. Each view runs 64 fixed
ticks, with the first eight frames excluded from the mean.

| Dry shore (level 1) | Camera X/Z, angle | Old loop ms | New loop ms | Reduction |
| --- | --- | ---: | ---: | ---: |
| Zone 91 | -48/2901, 0 | 120.57 | 74.57 | 38.2% |
| Zone 89 | -48/3285, 4096 | 106.57 | 70.42 | 33.9% |
| Zone 90 | 240/3100, 6144 | 120.87 | 79.12 | 34.5% |

All accepted comparisons preserve every per-frame simulation hash. One
timing attempt diverged after frame 27 and was rejected; its repeat matched
all 64 hashes. The cause of that divergent attempt was not established.
The optimized builds also preserve all 15 selected pool images. Independent
ordinary-build profiles put water work alone at 73.76/58.62/68.11 ms before
and 38.33/30.58/36.12 ms afterwards.

The normal 128-frame real-time level-1 benchmark remains 25.82 FPS: 38.72 ms
per frame, 32.76 ms render, 3.13 ms present and 39.24 ms p95, with no audio
underruns. This retains the original roughly-threefold performance gain.
All 22 ordinary and optimized starting/turning views match the preserved
original images. Level 1/4/15 full 4 MB exercises pass, including quickloads,
save payloads, canvas/readbacks, HUD, menus and weapon caches. The real-time
40,000-cycle level-4 exercise also passes with zero profile audio underruns.
Its complete disk-backed save/readback checks exceed four minutes, so the
host exercise deadline is now six minutes; the timed frame window is unchanged.

The indexed DOS executable is byte-identical to its previous validated
build. Windows Release and the feedback suite, including 3,600 authored
waterline cases, pass. Both packages retain all 231 original prepared assets
and 238 archive entries, with generated defaults and no diagnostic fixture
instrumentation. Native sections are text 1,182,232, data 22,016 and BSS
315,392 bytes. The final native EXE SHA-256 is
`fbe3540543005aaf0d0a0ae7092bedbdf33c18e0d55e34187036571667273a8b`;
local comparison and package evidence is in `build/dos/water-performance.json`
and `build/dos/water-validation.json`. Physical 486 hardware is unmeasured.

### Native clipped billboard columns

Normal-size and wall-clipped sprites now use a compact 486 packed/decoded
column sampler after the existing room, plane and wall clipping. It retains
ObjDraw3.ChipRam.s BitMapObj source rows, packed shifts, authored palettes
and texel-zero cutouts. Repeated screen columns also reuse their decoded
source column. This adds no texture bank, heap allocation or static RAM.

All 768 independent column cases pass at 4 MB, including packed/decoded
sources, clipping origins, strides, short columns, odd addresses, opaque
black, transparent texels and guards. Three real level-1 diagnostic views
retain all 192 simulation hashes and 15 selected complete images. Separate
ordinary-build profiles reduce sprite work from 1.517/15.364/4.576 ms to
1.067/13.097/3.126 ms across the starting, close-barrel and pool views.
Those profiles include diagnostic overhead; whole-frame timings and the
final compiler-feedback package are checked separately. Shooting rules,
including PlayerShoot.s's distance-based instant-hit accuracy roll, are unchanged.

### Preserve short DOS mouse presses across long frames

The SDL DOS backend previously sampled only the current INT 33h/03h button
state. A complete press/release during an enemy draw could disappear. The
new `cmake/dos-mouse-buttons.patch` queries the driver's latched press counts
with INT 33h/05h, emits a press edge and restores the actual held state.
This follows the [FreeDOS mouse API](https://github.com/FDOS/mouse/blob/master/wheelapi.txt).
The DOS SDL adapter drains old counts at capture transitions. Per-frame
event polling cadence, raw movement and mouse sensitivity are unchanged.

DOS game input also retains received left/right press edges until the next
control update consumes mouse input. Otherwise DOWN and UP events dequeued
together would still erase the press. Menu/capture changes clear pending
presses; a held physical button remains held after consuming its edge.
This does not buffer a shot past the original weapon cooldown or change
PlayerShoot.s's distance-based random hit roll, damage or target rules.

The 4 MB mouse regression passes capture/release/recapture, rapid queued taps,
holds and missing-driver checks. It compiles the installed SDL button helper
with a scripted INT 33h boundary and the real SDL event queue/game input,
checking latched counts, released taps and menu transitions. A live Windows
mouse probe was stopped when foreground ownership could not be retained;
that physical probe is not counted as passing. The optional physical test
also checks a released 30 ms host click across a 1,500 ms polling gap.
Repeated dependency setup recognizes the cached fourth patch correctly.

The final packages were built from committed DOS source `f4dce86` in
`build/dos-enemies-source`. A concurrent edit to the main worktree's game
loop invalidated an earlier training run; the detached checkout keeps the
compiler inputs fixed and leaves that separate engine/editor work intact.
Both compiler training and the 22 ordinary/optimized capture checks pass.
The indexed build matches all 22 original captures as well.

Matched optimized-object diagnostics retain all 192 per-frame simulation
hashes and 15 enemy-view images. With detailed profiling disabled, mean
loop times over frames 8-63 change as follows at normal/486_slow, 40,000
cycles, 4 MB, SB16 and mouse, with host sound muted:

| Level-1 view | Previous loop ms | Updated loop ms |
| --- | ---: | ---: |
| Starting room | 39.03 | 38.80 |
| Close barrel / approaching enemies | 44.18 | 42.81 |
| Pool north shore | 74.58 | 73.75 |

These are modest whole-frame improvements: larger sprites and scene work
still cost time. They are separate from the real-time 128-frame starting-view
benchmark, which now measures 26.00 FPS (38.46 ms frame, 32.46 ms render,
3.13 ms present, 38.98 ms p95). Button-counter polling raises input time
from 0.31 to 0.36 ms while preserving per-frame polling and short presses.

Native 4 MB full exercises on levels 1/4/15, the real-time level-4 exercise,
and the indexed level-4 exercise all pass without profile audio underruns.
Maps and all six saved level/map payloads remain exact. Both 238-entry
packages preserve all 231 prepared assets, generated defaults and ZIP CRCs;
diagnostic markers are absent. Local mouse-look preferences are retained.
Windows Release and the feedback suite pass, including 40 current-aim shot
cases. The queued-input/driver-boundary tests pass; the live host-click
probe remains unverified because it lost foreground ownership.

Native text/data/BSS are 1,180,696/22,016/315,392 bytes; total static RAM is
unchanged. Final EXE SHA-256 is
`070f7c4a0db8673f27a89280a061d42ee957c9e60a6ef0102e36133e338a1722`.
Local checks and comparisons are in `build/dos/enemies-performance.json`
and `build/dos/enemies-validation.json`. Physical 486 hardware is unmeasured.


### Native billboard row expansion at every scale

The DOS RGB565 row sampler now keeps BitMapObj packed-word extraction,
palette lookup and horizontal run expansion in one 486 register loop.
Opaque spans are recorded at alpha transitions and copied to repeated
screen rows with REP MOVSL. Ordinary-size and reduced sprites use this
path too when their existing screen, plane and geometric masks form
rectangles. Spill sprites with a front wall retain the clipped column
sampler. Source texel zero remains transparent; opaque black and equal
palette colours retain their original coverage.

The kernel uses approximately 7 KiB of bounded stack scratch at width 320,
about 640 bytes more than the previous row sampler. It adds no heap
allocation, static RAM, texture conversion cache or shade bank. The native
4 MB raster oracle covers 288 row cases, including repeated rows, all
packed modes, short WAD/PTR data, clipping origins, opaque black, shared
colours, noncanonical RGB565 word one, and surrounding guards. The 768
column cases and the existing wall, floor and water checks pass.


Matched detailed renderer diagnostics reduce sprite time from
1.069/13.095/3.124 ms to 0.853/8.022/2.233 ms in the level-1 starting,
close-barrel/enemy and pool views: about 20-39% less billboard work.
The following separate comparisons use the unchanged production renderer,
raster and other engine object files from each optimized release, with
only the diagnostic entry point relinked. Detailed profiling and captures
are disabled during timing. These are normal/486_slow, fixed 40,000-cycle,
4 MB, native 320x240, SB16/mouse runs with host sound muted; means cover
frames 8-63 of the same 64 fixed game updates.

| Level-1 view | Previous loop ms | Updated loop ms |
| --- | ---: | ---: |
| Starting room | 38.802 | 38.618 |
| Close barrel / approaching enemies | 42.809 | 38.422 |
| Pool north shore | 73.750 | 73.004 |
| Close barrel after detonation | 75.501 | 65.702 |

This is 11.4% more FPS in the close enemy view and 14.9% more during the
burst. Its worst loop falls from 188.754 to 146.697 ms, with p95 falling
from 186.978 to 145.403 ms; explosion frames still have visible stalls.
The explosion comparison invokes the original lethal barrel handler on
frame eight. All 256 optimized simulation hashes, 20 selected complete
images and four final captures match, including the blast/debris sequence.

The independently run real-time starting-view benchmark improves from
26.00 to 26.11 FPS: frame 38.30 ms, render 32.29 ms, present 3.13 ms,
input 0.36 ms, p95 38.81 ms. This lightly populated view sees much less
benefit than the close-up and burst scenes.

Both builds' 22 native captures match the original start/turn references.
The optimized 4 MB level-1/4/15 full exercises and real-time level-4
SB16/mouse exercise pass with zero profile audio underruns. Maps and all
six saved level/map payloads remain exact. The indexed executable is
byte-identical to its previously validated release. Windows Release and
the feedback suite pass. Both packages preserve all 231 prepared assets,
238 archive entries and generated defaults; diagnostic instrumentation
is absent, and local mouse-look preferences are retained.

The release is built from committed source `cd29e15` in
`build/dos-billboards-source`, keeping concurrent editor/engine work out of
compiler training. Native text/data/BSS are 1,179,672/22,016/315,392 bytes.
The final native EXE SHA-256 is
`0c9723ac5b4d3a26e8ea09f7546bfca975f599ef2a644c6fe542c857b69baac3`.
Local evidence is in `build/dos/billboards-performance.json` and
`build/dos/billboards-validation.json`. Physical 486 hardware is unmeasured.


### Dense native billboard passes: preserve pixels while avoiding overdraw

The original ObjDraw3.ChipRam.s BitMapObj composites opaque samples in
painter order, with source index zero as its only cutout. A DOS RGB565 pass
containing only billboards can therefore traverse that same sorted list in
reverse and retain the first opaque write at each pixel. The final pixels,
including equal-depth ownership and opaque black, are identical. The
coverage mask is reset at each room/section object pass so intervening walls,
floors and water keep their existing ordering. Passes containing polygon
objects and all picking/debug paths retain the original traversal.

The 320x240 mask and per-row counters use approximately 9.6 KiB of the
already reserved DOS stack, with no per-sprite texture/shade bank or new
heap allocation.
Packed and decoded clipped columns share the same coverage bits as row
spans. Fully covered rectangles and repeated source rows skip decoding.
Small lists retain the ordinary path; larger lists activate coverage only
when their existing projected-width estimates cover at least one screen.
The estimates reuse padding in the draw-list entries. This avoids paying
for coverage when late/distant debris has spread into sparse particles.

The independent DOS compositor oracle covers 32 layered row/column cases,
including source cutouts, black and RGB565 word one, mask-word boundaries,
complete coverage, repeated passes and surface guards. The existing 288 row,
768 column and floor/wall/water oracles pass at 4 MB. Both level-1 and level-6
burst comparisons capture every frame: all 128 simulation hashes and 130
complete images, including the final frames, match the unmodified current
renderer.


Matched diagnostics against the current source reduce burst billboard work
from 22.74 to 14.26 ms. Separate comparisons relink only the diagnostic
entry point against each release's unchanged optimized engine objects.
Detailed profiling and captures are disabled for those timings. At
normal/486_slow, fixed 40,000 cycles, 4 MB, 320x240, SB16 and mouse with
host sound muted, frames 8-63 of 64 identical updates measure:

| View | Previous release loop ms | Updated release loop ms |
| --- | ---: | ---: |
| Level-1 starting room | 38.648 | 38.757 |
| Close barrel / approaching enemies | 38.421 | 38.499 |
| Pool north shore | 73.005 | 73.081 |
| Close barrel after detonation | 65.702 | 58.156 |

The burst gains 13.0% more FPS. Early burst frames 8-15 fall from
142.808 to 86.386 ms on average. Burst p95 falls from 145.403 to 112.939 ms,
and the worst frame falls from 146.696 to 124.092 ms. Ordinary views change
by approximately 0.1 ms; late sparse debris retains its original traversal.
The independent real-time 128-frame starting benchmark changes from 26.11
to 26.04 FPS (38.40 ms frame, 32.39 ms render, 3.13 ms present, 0.36 ms input,
38.91 ms p95). This work targets expensive overlap rather than light scenes.

Keeping the mask on the already reserved 128 KiB DOS stack avoids reducing
save/reload headroom. Existing wall-column, sprite-row, sky-offset, floor
reciprocal and gun-column scratch now share one viewport-sized allocation:
6,084 bytes at 320x240 versus 12,804 bytes for the old allocation and static
tables. Original 96-column gun indices fit in bytes, enforced at compile
time. Cached sky offsets and floor reciprocals invalidate on reallocation.
The supported render limits and output dimensions are unchanged.

All 22 ordinary and optimized native captures and all 22 indexed captures
match the original start/turn references. The 4 MB full level-1/4/15 fixed
exercises and real-time level-4 SB16/mouse exercise pass, including repeated
quickloads and UI/weapon checks, with zero profile audio underruns. Maps and
all six saved level/map payloads remain exact. Both 238-entry packages
retain all 231 prepared assets and generated defaults, with no diagnostic
instrumentation. Windows Release and the feedback suite pass. Local mouse
settings are preserved when staging the packages.

The final code is committed as `88d0193` in `build/dos-consistency-source`.
Native text/data/BSS are 1,183,768/22,016/305,152 bytes: total static memory
is 6 KiB smaller than the previous release. The optimized shared-asset
checkpoint reports 108 KiB free physical memory versus 104 KiB previously.
The native EXE SHA-256 is
`f44c2a2a4b4a1794a32cd3f96a468664f75d5d299f496d07d39097b6d52a9ef4`.
Evidence is in `build/dos/consistency-performance.json` and
`build/dos/consistency-validation.json`. Physical 486 hardware is unmeasured.

The broader performance goal remains active. In the pool view, detailed
profiling attributes 38.33 ms to water within 40.27 ms of inclusive floor
work, versus 13.40 ms for walls and 2.22 ms for sprites. The next investigation
is water alpha switching and equal-background sample frequency, to select
an exact blend optimization that fits the same memory budget.


### Exact native water sampling with less table storage

The next profile isolates water as the dominant pool-view cost. Across
64 fixed updates it uses 220 alpha values, changing alpha in 9,872 of
10,232 spans; 527,267 samples brighten to the same colour and 608,682 need
interpolation. Rebuilding a large per-alpha bank would add work to almost
every span. The selected DOS kernel instead decodes RGB565 green/blue
indices through one 2 KiB table and shares its prepared Brighten colours
with the renderer, removing the duplicate 11 KiB native colour array.

The existing four-bit rounding is exactly symmetric when exchanging the
two samples and replacing alpha with 255-alpha. Only 128 delta rows are
needed. At half-alpha 0..8, every possible channel difference rounds to
zero, so a single-source walk is exact. The same kernel handles spans
without a second refraction row. Its loop is unrolled for the 486 while
retaining the original AB3DI.s texturedwater phase indexing and 16-bit
wateroff carry. No visual approximation or animation timing changes are
introduced.

The independent DOS oracle checks all 65,536 native RGB565 inputs,
65,536 alpha/colour pairs, all 5,632 shared Brighten colours and 768
single/blended spans with wrapping, aliases, clipping and guards. All
192 simulation hashes and 195 complete pool-view images match at three
camera angles. Matched diagnostics with detailed profiling and captures
disabled measure:

| Pool yaw | Previous loop ms | Updated loop ms |
| --- | ---: | ---: |
| 0 | 74.103 | 67.867 |
| 1024 | 58.672 | 55.417 |
| -1024 | 60.011 | 56.519 |

These are fixed 40,000-cycle normal/486_slow, 4 MB, 320x240 RGB565,
SB16/mouse runs with host sound muted, averaging frames 8-63 of the same
64 updates. The source is committed as `ac4da24` in `build/dos-water2-source`.

The completed PGO releases were also compared by relinking the same
diagnostic entry point against each release's unchanged optimized engine
objects. Profiling and captures were disabled for these measurements:

| Pool yaw | Previous release loop ms | Updated release loop ms |
| --- | ---: | ---: |
| 0 | 73.082 | 64.787 |
| 1024 | 57.889 | 53.494 |
| -1024 | 59.310 | 54.636 |

This reduces pool-view frame time by 7.6-11.3% at the same fixed-cycle
settings. Native text/data/BSS are 1,184,280/22,016/291,840 bytes: total
static memory falls by 12,800 bytes. The shared-assets checkpoint reports
120 KiB free physical memory versus the previous release's 108 KiB.

The separate 128-frame real-time starting-view benchmark remains stable:
26.04 to 26.03 FPS, 38.40 to 38.42 ms per frame and 38.91 to 38.93 ms p95.
This change targets water-heavy views rather than the starting room.

All 22 ordinary and optimized native captures and all 22 indexed captures
match the original start/turn references. Full 4 MB level-1/4/15 fixed
exercises and the real-time level-4 SB16/mouse exercise pass, including
save/reload and UI checks, with zero profile audio underruns. Level-1/4
maps and all six saved level/map payloads remain exact. Windows Release
and the feedback suite pass. Both packages retain the 231 prepared assets,
238 archive entries and generated defaults; private diagnostic markers
are absent. Local mouse settings are preserved during staging.

The native EXE SHA-256 is
`994925f074121a5f52687b3b20303e948a9dc9126a551f55adb7dd2621f6c00c`.
Local evidence is in `build/dos/water2-performance.json` and
`build/dos/water2-validation.json`. Physical 486 hardware is unmeasured.

### Keep native billboard run state in the decoder

The native DOS row sampler now retains its transparent/opaque run state
in separate assembly loops. It reads the source row into EDX once per
unique row, and closes spans on cutouts or the final opaque sample. This
removes the previous stack flag checks and repeated row-index loads from
BitMapObj sampling. Source index zero, packed modes, clipping, bounds,
opaque black, repeated rows and reverse-pass coverage keep their existing
semantics. No heap allocation, palette bank or static data is added.

The independent raster oracle now covers 308 row cases, including 20
explicit run-boundary cases: all-transparent/all-opaque rows, alternating
cutouts at the full 160-span capacity, odd/even widths, rejected rows,
repeated rows, opaque black and RGB565 word one. The 768 column and 32
reverse compositor cases and the other arithmetic/raster checks pass.
Five matched source diagnostics cover the level-1 starting, enemy and
pool views and barrel bursts on levels 1 and 6. All 320 simulation hashes
and 325 complete images match. Production kernel changes are committed as
`e119fc3` and `b79c997`; the expanded oracle is `e32b83f`.
Both optimized releases also match all 128 simulation hashes and 130 complete
images in the level-1/6 barrel-burst comparisons.

Two related experiments were rejected. A paired-pixel palette and STOSL
expansion made the enemy and burst views slower overall. Lowering the
reverse-pass object cutoff from 16 to four slowed the enemy view; eight
provided no useful burst gain. The existing cutoff and pixel-copy path
are retained.

The completed PGO releases were compared using the same diagnostic entry
point and each release's unchanged optimized engine objects. Profiling and
captures were disabled for timings; means cover frames 8-63 of 64 identical
updates at normal/486_slow, fixed 40,000 cycles, 4 MB, 320x240 RGB565,
SB16 and mouse, with host sound muted:

| View | Previous release loop ms | Updated release loop ms |
| --- | ---: | ---: |
| Level-1 starting room | 38.731 | 38.638 |
| Close barrel / approaching enemies | 38.652 | 37.668 |
| Pool north shore | 64.774 | 64.470 |
| Level-1 barrel burst | 58.307 | 57.369 |
| Level-6 barrel burst | 52.190 | 51.484 |

Enemy-view frame time falls 2.5%. Level-1 burst p95 improves from 112.942 to
109.118 ms and its worst frame from 124.082 to 123.305 ms. Level-6 burst p95
falls from 76.315 to 74.070 ms and its worst frame from 79.537 to 77.338 ms.
The early level-1 burst remains expensive; this improves the decoder without
claiming to eliminate that pause. The independent 128-frame real-time
starting benchmark improves from 26.03 to 26.10 FPS, 38.42 to 38.32 ms per
frame and 38.93 to 38.83 ms p95, passing the 25.80 FPS acceptance gate.

All 22 ordinary and optimized native captures match the verified original
start/turn references. The full 4 MB level-1/4/15 fixed exercises and real-time
level-4 SB16/mouse exercise pass with zero profile audio underruns, including
repeated quickloads, all five autosave slots, UI and weapon checks. Level-1/4
maps and all six saved level/map payloads remain exact. Native text/data/BSS
remain 1,184,280/22,016/291,840 bytes. The unchanged indexed package and both
packages' 231 assets, 238 archive entries, generated defaults and absent
diagnostic markers are verified. This change is inside the existing native
DOS guard; modern and indexed rendering source is unchanged.

The native EXE SHA-256 is
`79b43201f73076bee1b487877f3e49a4530ad35a05f3d77325580793ec8c871c`.
Local evidence is in `build/dos/sprite2-performance.json` and
`build/dos/sprite2-validation.json`. Physical 486 hardware is unmeasured.

### Reuse exact copy ranges across repeated covered billboard rows

The next barrel-burst diagnostic counts 2,937,727 requested batch-copy
pixels but only 1,365,857 fresh writes across frames 8-63. At the worst
frame, about 70% of visited mask words contain no fresh bits. Among repeated
source-row groups, 31,724 adjacent destination rows have identical coverage
versus 3,112 with different coverage: 91.1% match.

The native DOS compositor now records the first row's fresh copy ranges
and replays them while following rows have identical prior coverage.
Different masks start a new set of ranges. Complete mask words are compared,
including bits outside the clipped rectangle; closed-word counts are
adjusted per destination row. Original BitMapObj index-zero cutouts,
opaque black, draw ordering and per-room mask resets remain exact.
The bounded range list and mask snapshot use 1,320 bytes of temporary
stack storage, with no heap allocation or persistent table.

The initial C-library comparison made the burst slower. Disassembly shows
DJGPP memcmp walking byte by byte. The selected helpers compare and copy
32-bit mask words with CMPSL/MOVSL. Matched source diagnostics then reduce
burst mean/p95/worst loop time from 58.026/109.167/118.845 ms to
56.362/95.957/102.601 ms. The ordinary enemy view stays at 38.485 ms.
These diagnostics use the same fixed-cycle settings as the release
comparisons below, with profiling and captures disabled for timing.

The DOS raster oracle adds 18 repeated-band cases, covering all 160 fresh
copy ranges, changing masks, partial mask words, coverage outside clips,
different closed-word counts, opaque black and guards. The existing 308
row, 768 column, 32 reverse compositor and other raster/arithmetic checks
pass. All 320 simulation hashes and 325 complete images match in the five
level-1/6 starting, enemy, pool and barrel-burst scenes. The implementation
and oracle are committed as `621903c`.
The optimized release-object barrel comparisons also preserve all 128
simulation hashes and 130 complete images on levels 1 and 6.

The completed PGO release comparison relinks the same diagnostic entry
point against each release's unchanged optimized engine objects. Detailed
profiling and captures are disabled during timing. The mean loop times
cover frames 8-63 of 64 identical updates at normal/486_slow, fixed 40,000
cycles, 4 MB, 320x240 RGB565, SB16/mouse and muted host sound:

| View | Previous release loop ms | Updated release loop ms |
| --- | ---: | ---: |
| Level-1 starting room | 38.628 | 38.630 |
| Close barrel / approaching enemies | 37.636 | 37.640 |
| Pool north shore | 64.490 | 64.493 |
| Level-1 barrel burst | 57.338 | 55.010 |
| Level-6 barrel burst | 51.517 | 51.515 |

Level-1 burst p95 falls from 109.166 to 97.043 ms and its worst frame from
123.335 to 101.576 ms, a 17.6% reduction. Early burst frames 8-15 average
86.064 versus 80.071 ms. Sparse and ordinary views retain their existing
cost; the separate real-time 128-frame starting benchmark stays at
26.10 FPS, 38.32 ms per frame and 38.83 ms p95, passing the 25.80 FPS gate.

All 22 ordinary and optimized native captures match the verified original
references. Full 4 MB level-1/4/15 fixed exercises and the real-time level-4
SB16/mouse exercise pass with zero profile audio underruns, including
repeated quickloads, autosaves, UI and weapons. Level-1/4 maps and all six
saved level/map payloads remain exact. Both packages retain 231 prepared
assets, 238 archive entries, generated defaults and no private diagnostic
markers. The indexed package and modern/indexed rendering source are
unchanged. Local mouse settings are preserved when staging.

Native text/data/BSS remain 1,184,280/22,016/291,840 bytes, and the
shared-assets checkpoint still reports 120 KiB free physical memory.
The native EXE SHA-256 is
`18bbd6a8f5cfe3d8c8fc3ba69a40872d17dc6e579d0155af0cefc2066149107d`.
Local evidence is in `build/dos/copy-performance.json` and
`build/dos/copy-validation.json`. Physical 486 hardware is unmeasured.

The broader consistency investigation remains active. Private coarse
profiling attributes about 17.6 ms to object updates immediately after
the barrel explosion. A separate probe attributes most of that work to
substepped movement: 1,127 calls take 4,677 movement steps across the
64-frame burst, predominantly two to six steps per call. These diagnostics
add profiling overhead and identify the next investigation; gameplay and
movement have not been changed here.

### Reject movement non-hits before room and height work

The movement changes and polygon scratch fix are validated together. The
former explosion-image discrepancy was traced to failed
polygon scratch allocations in the earlier release-object diagnostic at
4 MB, as described below.

The movement profile identifies wall checks as the largest part of the
projectile/debris update cost. The port now defers destination-room lookup
and crossing-height calculation until the existing primary wall/segment
checks accept a possible hit. FindRoom likewise tests its existing crossing
gate before resolving the exit's zone ID. Room transition order, signed
word arithmetic, hit positions, bounce results, four-unit substeps and the
32-step limit are preserved from the current ObjectMove.s translation.

The near-wall flag test also avoids a software wide division. With positive
side and denominator, `side / denominator < threshold` is exactly
`side < denominator * threshold`. The existing denominator clamp and
position scales 0/16 keep the product within int64_t. Wall flags at floorline
offset 14 retain their original OR semantics. Crossing height returns the
existing Y immediately when old and new Y are equal; moving-Y division
order and clamping are retained.

Independent division oracles check 65,984 wall-touch cases, including exact
threshold boundaries, signed lengths/extents, clamped denominators, both
coordinate scales and all 16 line bytes. Another 32,768 crossing-height
cases cover signed division order, zero vertical motion/divisors and clamps.
These run in both the native 4 MB DOS raster suite and WebAssembly feedback
suite. All previous raster/compositor checks, Windows Release, and the full
movement/shooting/stairs/doors/robot/corpse feedback checks pass. The code and
tests are committed as `5b11810`.

Five matched source scenes preserve all 320 simulation hashes and 325
complete images. Separate burst fixtures also capture the complete mutable
level data, floorlines, zone table, points, objects and both shot pools,
plus normalized player coordinates/room/angle/energy, after every update.
These records compare bytes directly and include the wall-touch flags.

The two source burst fixtures preserve all 128 simulation hashes, 130
complete images and 128 mutable-state snapshots. The fresh native build
also passes the 22 ordinary/optimized reference captures, 4 MB level-1/4/15
exercises, and level-4 real-time SB16/mouse exercise. Windows Release,
the indexed build's 22 reference captures, package assets, and saved
level/map payload checks pass.

The initial optimized-object timing fixture carried extra profiling arrays.
Its level-1 barrel mean improved from 54.932 to 53.333 ms, but its memory
pressure allowed the compared builds to drop different polygon draws.
The final measurements below use a smaller timing entry point and include
the polygon scratch fix; the initial figures are not release-speed claims.

The initial optimized level-1 burst comparison differed at `EN23.BMP`: 63
pixels within x=79..139, y=101..116. All 64 simulation hashes and complete
mutable-state snapshots match, as do the captured previous/current object
points and nonpointer game state. Precision changes and unprofiled relinks
changed the image, but these experiments also changed the memory layout.
Direct probes in the unchanged release binaries show that billboard draws
match, and the first divergent pixels come from a polygon object between
two billboard passes. Renderer state, wall-depth spans, object records,
rotated points, texture/palette bytes and model data all match.

### Keep DOS polygon scratch on the reserved stack

The direct allocation-return probe establishes the cause: the earlier
release-object diagnostic at 4 MB returns NULL for both 3,840-byte
PolygonObj scratch allocations in the disputed frame. It silently skips those models and
retries allocation for each object. The movement candidate successfully
allocates the scratch once and draws the models. Running the earlier
executable at 16 MB produces exactly the candidate's disputed image.
The reference for this case is the larger-memory run, where the authored
models are present; a missing model cannot be an image-parity requirement.
The diagnostic adds profiling storage and its failure does not establish
that the shipped executable drops these models in the same scene.

DOS now uses a bounded local PolyThreadContext on its already reserved
128 KiB stack. The original rotobj/convtoscr loops initialize all fields
used by the model's validated point indices. This needs no additional
persistent table or heap allocation and avoids the TLS lookup, silent
failure and repeated allocation attempts during drawing. Other platforms
retain their existing per-thread context. The change is `df80b72`.

`tools/check_dos_models.py` relinks only a scene entry point against the
actual release engine objects. It detonates authored barrels on levels
1 and 6 through object_handle_barrel, runs 64 fixed updates per scene with
SB16/mouse and 32 KiB of extra static residency, and compares every complete
native RGB565 framebuffer and simulation hash at 4 and 16 MB. Frames are
written directly as complete 320x240 native buffers, avoiding BMP
conversion overhead during the audio exercise. This exercises late scratch
allocation under memory pressure. It is an image/memory oracle, not a
timing benchmark.
Local allocation, primitive and memory evidence remains under
`build/dos-move-trace/`; probes are absent from the playable executable.

The permanent oracle reproduces the earlier engine's level-1 frame-23
failure and passes all 128 simulation hashes and complete framebuffers
on levels 1 and 6 with the fix. It is committed as `d1b2cca` and can be run
after a native PGO build:

```powershell
python tools/check_dos_models.py --build-dir build/dos/pgo --dosbox <dosbox.exe>
```

Matched release-object timings use normal/486_slow, fixed 40,000 cycles,
4 MB, 320x240 RGB565, SB16/mouse and muted host sound. The smaller entry
point holds 512 bytes of timing samples, captures only frame 23 outside
the timed update, and has no residency stress or detailed profiling.
That frame matches byte for byte between the timed builds. Results cover
frames 8-63 of 64 identical fixed updates:

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Level-1 barrel burst | 55.120 / 97.354 / 102.317 | 55.470 / 94.657 / 99.481 |
| Level-6 barrel burst | 51.492 / 74.053 / 77.216 | 50.879 / 71.413 / 73.673 |

Level-1 early burst frames 8-15 improve from 80.086 to 74.924 ms. Its
overall mean rises by 0.350 ms while p95/worst improve by about 2.8%.
Level-6 early burst mean improves from 73.444 to 71.217 ms. These results
support steadier burst updates, rather than a broad average-FPS increase.
The separate unmodified 128-frame starting-room benchmark passes the
25.80 FPS gate at 26.09 FPS, 38.33 ms mean and 38.84 ms p95, versus
26.10 FPS, 38.32 ms and 38.83 ms before this change.

The fresh native build completes all 23 compiler-feedback training runs,
retains all 22 ordinary/optimized and original-reference captures, and
passes the 4 MB level-1/4/15 exercises and real-time level-4 SB16/mouse
exercise with zero profile audio underruns. All 22 indexed references,
Windows Release, package assets and level/map save payload checks pass.
The movement arithmetic/feedback checks above also pass.

Native text/data/BSS are 1,182,232/22,016/292,864 bytes: total static
storage is 1 KiB smaller than the previous release. The shared-assets
checkpoint still reports 120 KiB free physical memory. The native EXE
SHA-256 is `7207a8b0eeeb01648b0733367e10abeeba11ac7bf9696a6b757c8b0098c7fbb9`;
the indexed EXE is
`c240b01e8cd950083630c3e946a517a721cd3fc10afc3369367a5e2120148b09`.
Both archives retain 231 prepared assets and 238 entries. Existing local
settings and saved games are preserved when staging.

Local evidence is in `build/dos/move-performance.json`,
`build/dos/move-validation.json` and the isolated build's
`build/dos/pgo/model-check/report.json`. Further burst-cost investigation
remains active; physical 486 hardware is unmeasured.

### Reuse an exact single-span billboard spill clip

Spill drawing first narrows the billboard to the destination room geometry.
When that produces one range, DOS now passes the resulting exact bounds
through to the rasterizer without walking the same geometry again. Multiple
ranges retain their original per-span mask, and spill wall-depth clipping
remains enabled. This adds no persistent table or heap allocation.

Matched diagnostics retain the existing release engine objects and rebuild
both baseline and candidate renderers with the same unprofiled options.
At normal/486_slow, 40,000 cycles, 4 MB, native 320x240 and SB16/mouse,
the level-1 barrel burst changes from 56.996/95.623/99.716 ms mean/p95/worst
to 56.781/94.534/98.826 ms across fixed updates 8-63. The ordinary close
view and level-6 burst are effectively unchanged. These are diagnostic
results, not measurements of a newly trained PGO release or physical hardware.

All 320 complete RGB565 framebuffers and simulation hashes match between
the diagnostic builds: 64 updates each in the level-1 starting, close-enemy
and water views, plus barrel bursts on levels 1 and 6. Every run reports
zero audio underruns. Local evidence is in
`build/dos-sprite3-trace/narrow-validation.json` and the corresponding
`renderer-base`/`narrow` scene directories. The model scene fixture also
includes the headers declaring its level and barrel APIs.

### Prove billboard row bounds once per repeated band

The native decoder now finds the minimum valid source-column limit during
descriptor setup. A repeated source row within that limit needs one bounds
check for the band, instead of one per column. Setup also records whether
all source columns are nonempty, allowing that band to omit repeated null
checks. Empty columns, truncated data and negative/out-of-range rows keep
their original checked path. These changes are `adf5532` and `2b76b00`.
They add no persistent table or heap allocation.

A fresh native PGO build includes the spill-clip reuse above. Matched
release-engine diagnostics use normal/486_slow, 40,000 fixed cycles, 4 MB,
320x240 RGB565, SB16/mouse and muted host sound. Both entry points keep
512 bytes of timing samples and capture only frame 23 outside the timed
update. Results cover fixed updates 8-63:

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.663 / 38.720 / 38.721 | 38.611 / 38.669 / 38.669 |
| Close enemies/barrel | 39.730 / 40.679 / 40.790 | 39.344 / 40.338 / 40.437 |
| Pool surface | 64.229 / 65.352 / 65.938 | 64.110 / 65.023 / 65.245 |
| Level-1 barrel burst | 55.466 / 94.647 / 99.472 | 54.615 / 92.220 / 97.414 |
| Level-6 barrel burst | 50.863 / 71.404 / 73.653 | 50.512 / 70.320 / 70.548 |

The separate, unmodified 128-frame starting-room test passes the 25.80 FPS
gate at 26.13 FPS, 38.28 ms mean and 38.79 ms p95, versus 26.09 FPS,
38.33 ms and 38.84 ms before. These are small gains; expensive burst frames
remain, and physical 486 hardware is unmeasured.

All 320 complete release-engine images and simulation hashes match across
the five views. The 32 KiB residency-stress model oracle also retains all
128 image/hash comparisons at 4 versus 16 MB on levels 1 and 6. The native
486 raster suite passes, including 308 row, 768 column, 32 reverse-batch
and 18 repeated-band cases. Fresh compiler feedback completes 23 training
runs and 22 ordinary/optimized captures; all 22 original native and 22
indexed references remain exact. The real-time level-4 sound/mouse check
and full 4 MB level-1/4/15 exercises pass with zero profile audio underruns.
Original assets, map images and all six saved level/map payloads on levels
1 and 4 retain their earlier checks.

Native text/data/BSS are 1,183,768/22,016/292,864 bytes: 1.5 KiB more code,
with unchanged static data and BSS. The shared-assets checkpoint still
reports 120 KiB free physical memory. The staged native EXE SHA-256 is
`45c8da02bd757f4b41e831582f8f436cb6b4c3ad92e285bc5640925d53d65d3d`;
the indexed EXE is
`13e7b28467d1cad540839f8978b8aa8567e05a1c39ad763e2b7aac88f7e981f4`.
Both archives retain 231 prepared assets and 238 entries. Staging preserves
all 241 native and 238 indexed non-EXE game files, including local settings
and saves.

Local evidence is in `build/dos/sprite3-performance.json`,
`build/dos/sprite3-validation.json`, `build/dos/sprite3-staging.json` and
`build/dos-sprite3-source/build/dos/pgo/model-check/report.json`. Diagnostic
and source-format audit files remain under `build/dos-sprite3-trace/`.

### Advance magnified billboard descriptors by repeated source columns

Descriptor setup previously advanced the source DDA once per destination
pixel, even when many adjacent pixels sampled the same source column.
The native decoder now computes the first repeated-column run, then uses
the quotient and remainder of 65536/du to advance subsequent runs exactly.
Clamping and unsigned 32-bit wrapping retain their original behavior;
minified sprites keep their original traversal. The change is `7854d5b`.
It adds no persistent table or heap allocation.

Matched diagnostic profiling puts descriptor setup in the worst level-1
burst frame at 7.565 ms before and 3.621 ms afterwards. Coverage reset is
only 0.132 ms in that frame and is unchanged. Those probes add overhead
and are absent from the playable build.

Fresh native release-engine comparisons use normal/486_slow, 40,000 fixed
cycles, 4 MB, 320x240 RGB565, SB16/mouse and muted host sound. Each entry
point retains 512 bytes of timing samples, captures only frame 23 outside
the timed update, and reports fixed updates 8-63:

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.611 / 38.669 / 38.669 | 38.648 / 38.705 / 38.705 |
| Close enemies/barrel | 39.344 / 40.338 / 40.437 | 39.270 / 40.265 / 40.367 |
| Pool surface | 64.110 / 65.023 / 65.245 | 64.126 / 65.036 / 65.260 |
| Level-1 barrel burst | 54.615 / 92.220 / 97.414 | 54.334 / 86.629 / 93.064 |
| Level-6 barrel burst | 50.512 / 70.320 / 70.548 | 50.320 / 69.464 / 69.819 |

The improvement is concentrated in the largest magnified sprites:
level-1 burst p95 falls by about 6.1% and its worst frame by 4.5%.
The separate real-time starting-room test changes from 26.13 to 26.09 FPS,
38.28 to 38.33 ms mean and 38.79 to 38.85 ms p95, retaining the 25.80 FPS
gate. Starting and water views therefore show small regressions, while
the expensive burst frames improve. Physical 486 hardware is unmeasured.

The independent per-pixel row oracle now includes 144 additional fractional,
clamped-column and unsigned-wrap combinations: all 452 row cases pass,
alongside the original column, batch, water, floor and movement checks.
The arithmetic/pixel regression runs at fixed 200,000 cycles to accommodate
its expanded workload; performance comparisons above remain at 40,000.
The test flushes progress lines so a slow or failed run can be localized.

All 320 complete release-engine images and simulation hashes match across
the five views. All 128 residency-stress image/hash comparisons at 4/16 MB
on levels 1 and 6 remain exact. Fresh native compiler feedback completes
23 training runs and all 22 ordinary/optimized captures, also matching the
original native references. The real-time level-4 sound/mouse exercise
and full 4 MB level-1/4/15 checks pass with zero profile audio underruns.
Both packages retain the original 231 assets, map and saved level/map
payload checks. The indexed rebuild is byte-for-byte identical to its
previous executable, so its existing 22 reference captures remain valid.

Native text/data/BSS are 1,184,280/22,016/292,864 bytes: 512 more code bytes,
with unchanged data and BSS. Shared-assets free physical memory remains
120 KiB. The staged native EXE SHA-256 is
`4ae5bea86c2bf81cc8d8180d47b6828463c57d716b6b3ec4b9f071bf222f88da`;
the indexed EXE remains
`13e7b28467d1cad540839f8978b8aa8567e05a1c39ad763e2b7aac88f7e981f4`.
Staging preserves all 241 native and 238 indexed non-EXE game files,
including local settings and saves.

Local evidence is in `build/dos/sprite4-performance.json`,
`build/dos/sprite4-validation.json`, `build/dos/sprite4-staging.json` and
`build/dos-sprite4-source/build/dos/pgo/model-check/report.json`.
Diagnostic profiling remains under `build/dos-sprite4-trace/`.

### Reject separated spill bounds before wide geometry arithmetic

DOS now checks inclusive bounds before segment orientations and point-edge
cross products. Capsule admission first checks the radius-inflated bounds,
widening the additions to avoid signed 32-bit overflow. Separated shapes
return immediately; overlapping or touching bounds retain the original
wide geometry tests. This avoids unnecessary multiplications and software
division during billboard spill checks, without a new cache or heap allocation.
The changes are `aa4f04b` and `8e88664`.

`tools/check_dos_geometry.py` compiles the actual renderer helpers with the
unused renderer discarded. At 4 MB on normal/486_slow it checks 39,329
geometry cases against the original definitions, including endpoint order,
collinear and zero-length segments, point ownership and large coordinates.
Another 3,750 capsule cases cover squared lengths around 2^31 and signed
radius extremes. The tool uses fixed 200,000 cycles for this arithmetic
oracle and verifies both the success marker and DOS exit status:

```powershell
python tools/check_dos_geometry.py --dosbox <dosbox.exe>
```

Fresh release-engine timings use normal/486_slow, 40,000 fixed cycles,
4 MB, native 320x240 RGB565, SB16/mouse and muted host sound. Both entry
points retain 512 bytes of timing samples, capture only frame 23 outside
the timed update, and report updates 8-63. Turning views hold the original
right-turn input throughout the same 64 fixed updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.648 / 38.705 / 38.705 | 38.573 / 38.630 / 38.630 |
| Close enemies/barrel | 39.270 / 40.265 / 40.367 | 39.134 / 40.146 / 40.241 |
| Pool surface | 64.126 / 65.036 / 65.260 | 63.902 / 64.820 / 65.039 |
| Level-1 barrel burst | 54.334 / 86.629 / 93.064 | 53.221 / 87.474 / 88.431 |
| Level-6 barrel burst | 50.320 / 69.464 / 69.819 | 49.762 / 68.603 / 68.967 |
| Level-1 burst, turning | 55.799 / 92.886 / 103.250 | 54.706 / 92.843 / 99.320 |
| Level-6 burst, turning | 63.516 / 85.915 / 88.809 | 63.188 / 85.058 / 87.956 |
| Close enemies, turning | 39.736 / 48.490 / 48.588 | 39.634 / 48.368 / 48.466 |

Means and worst frames improve across these views. Stationary level-1
burst p95 rises by 0.845 ms while its mean falls by 1.113 ms and worst
frame falls by 4.633 ms. The unmodified 128-frame starting-room test
passes the 25.80 FPS gate at 26.13 FPS, 38.27 ms mean and 38.78 ms p95,
versus 26.09 FPS, 38.33 ms and 38.85 ms before. Physical hardware remains
unmeasured, and expensive burst frames remain.

All 512 complete release-engine images and simulation hashes match
across the eight views. The 32 KiB residency-stress model oracle retains
all 128 image/hash comparisons between 4 and 16 MB on levels 1 and 6.
Fresh compiler feedback completes 23 training runs and all 22
ordinary/optimized captures; all original native and indexed references
remain exact. The real-time 4 MB level-4 SB16/mouse exercise and full
level-1/4/15 exercises pass with zero profile audio underruns. Windows
Release also builds. Both packages retain the original 231 assets and
238 archive entries; map images and the six saved level/map payloads on
levels 1 and 4 retain their earlier comparisons.

Native text/data/BSS are 1,184,792/22,016/292,864 bytes: 512 more code bytes
and unchanged persistent data. Shared-assets free physical memory remains
120 KiB. The staged native EXE SHA-256 is
`82ecf263981519e8fb3a46e753e11b2a54ba74dbb50fce187dde3e0a79a2c7f0`;
the indexed EXE is
`c14000e45459a7b2835cfd1a3230e4855dded488ac4e740a94a4802894ccb5f3`.
Staging preserves all 241 native and 238 indexed non-EXE game files,
including local settings and saves.

Local evidence is in `build/dos/sprite5-performance.json`,
`build/dos/sprite5-validation.json`, `build/dos/sprite5-staging.json` and
`build/dos-sprite5-source/build/dos/pgo/model-check/report.json`.
Diagnostic profiling remains under `build/dos-sprite5-trace/`.

### Reject invalid billboard spills before sorting and draw preparation

DOS now performs the existing bitmap spill admission check during object
and shot selection, before sorting, vertical projection, shading and frame
setup. Accepted entries reuse that result during drawing. The check uses
the same cached dimensions, horizontal projection and signed-16-bit clamp
as the final draw path. Polygon sprites and pick/debug rendering retain
their original path. The change is `0e4ebad`.

The native batching threshold still uses the original candidate count,
projected area and polygon presence before this additional rejection.
Dropping an invisible entry therefore does not change which batching
algorithm the surviving entries use. The admission flag occupies existing
object-entry padding; a compile-time check keeps each entry at 32 bytes.
No persistent table or heap allocation is added. Axis-aligned segment and
point-edge tests also return directly after their inclusive bounds prove
intersection; other overlapping geometry retains the original wide math.

The geometry oracle now covers 101,829 cases, including 62,500 additional
large-coordinate horizontal/vertical combinations with reversed endpoints
and degenerate segments. All pass against the original definitions, as do
the separate 3,750 capsule boundary and signed-radius cases.

Matched native release-engine measurements use normal/486_slow, 40,000
fixed cycles, 4 MB, 320x240 RGB565, SB16/mouse and muted host sound. Both
entry points retain 512 bytes of timing samples and capture only frame 23
outside the timed update. Results cover fixed updates 8-63; turning holds
the original right-turn input throughout the same 64 updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.573 / 38.630 / 38.630 | 38.484 / 38.540 / 38.541 |
| Close enemies/barrel | 39.134 / 40.146 / 40.241 | 39.028 / 40.033 / 40.126 |
| Pool surface | 63.902 / 64.820 / 65.039 | 63.722 / 64.642 / 64.863 |
| Level-1 barrel burst | 53.221 / 87.474 / 88.431 | 51.963 / 82.704 / 88.221 |
| Level-6 barrel burst | 49.762 / 68.603 / 68.967 | 49.096 / 67.451 / 67.811 |
| Level-1 burst, turning | 54.706 / 92.843 / 99.320 | 53.570 / 88.339 / 98.802 |
| Level-6 burst, turning | 63.188 / 85.058 / 87.956 | 62.799 / 83.862 / 86.761 |
| Close enemies, turning | 39.635 / 48.369 / 48.465 | 39.555 / 48.257 / 48.354 |

Level-1 stationary burst p95 falls by 5.5%; its first eight burst updates
average 67.203 ms versus 70.644 ms. Turning burst p95 falls by 4.9%.
The worst burst frames improve much less and still approach 99 ms.
The unmodified 128-frame starting-room test passes the 25.80 FPS gate at
26.18 FPS, 38.20 ms mean and 38.72 ms p95, versus 26.13 FPS, 38.27 ms and
38.78 ms before. These remain emulator measurements; physical 486
hardware is unmeasured and a general threefold improvement is not proven.

All 512 release-engine framebuffers and simulation hashes match across
the eight scenes. A separate 512-frame diagnostic comparison is also
exact. The 32 KiB residency-stress oracle retains all 128 image/hash
comparisons at 4 versus 16 MB on levels 1 and 6. Fresh compiler feedback
completes 23 training runs and all 22 ordinary/optimized native captures;
all 22 original native and 22 freshly rebuilt indexed references match.
The real-time 4 MB level-4 SB16/mouse exercise and full level-1/4/15
exercises pass with zero profile audio underruns. Windows Release builds.
Both packages retain 231 original assets and 238 archive entries; map
images and all six saved level/map payloads on levels 1 and 4 remain exact.

Native text/data/BSS are 1,186,328/22,016/292,864 bytes: 1,536 more code
bytes and unchanged persistent data. The level-4 sound/mouse check reports
116 KiB free physical memory after shared assets, versus 120 KiB before,
and 24 KiB after the level is loaded. The staged native EXE SHA-256 is
`4aa706172e8c399e78d04d9d5e186639f22d13808f573fd3f2ad9de8df48802b`;
the indexed EXE is
`2b03b3b597bb424dcf1b1eb4419cfead03e13450df7f4b2c920c461b18289e8e`.
Staging preserves all 241 native and 238 indexed non-EXE game files,
including local settings and saves.

Local evidence is in `build/dos/sprite6-performance.json`,
`build/dos/sprite6-validation.json`, `build/dos/sprite6-staging.json` and
`build/dos-sprite6-source/build/dos/pgo/model-check/report.json`.
Diagnostic profiling remains under `build/dos-sprite6-trace/`.

### Reduce repeated billboard room selection and projection work

`f37e163` removes repeated preparation from the ObjDraw/BitMapObj path:
room/section clip validation runs once for the whole object pass, and
shot sizing follows the existing room, section and near-plane rejects.
DOS also reuses the already cached projected width during final bitmap
drawing when `EXPLOSION_SIZE_CORRECTION == 1`.

Adjacent-room membership for IDs 0-255 uses an eight-word stack mask
instead of repeatedly searching the connected-room list. Other signed
zone IDs keep the original list search. The mask adds 32 stack bytes,
with no persistent table, heap allocation or larger object-entry layout.
The geometry oracle now verifies 1,179,648 membership queries against an
independent linear scan: every signed 16-bit ID, six list lengths including
zero, and ordered, reversed and duplicate-heavy lists. The original
101,829 geometry and 3,750 capsule cases also pass.

Diagnostic profiling of level-1 burst frame 18 puts object selection at
7.504 ms versus 8.385 ms in the previous diagnostic build. Sprite drawing
still takes 35.614 ms. These probes add overhead and are absent from the
playable executable.

Matched release-engine timings use normal/486_slow, 40,000 fixed cycles,
4 MB, 320x240 RGB565, SB16/mouse and muted host sound. Both entry points
keep 512 bytes of timing samples and capture frame 23 outside the timed
update. Results cover fixed updates 8-63; turning views hold the original
right-turn input throughout all 64 updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.484 / 38.540 / 38.541 | 38.511 / 38.567 / 38.568 |
| Close enemies/barrel | 39.028 / 40.033 / 40.126 | 39.026 / 40.031 / 40.126 |
| Pool surface | 63.722 / 64.642 / 64.863 | 63.760 / 64.683 / 64.902 |
| Level-1 barrel burst | 51.963 / 82.704 / 88.221 | 51.518 / 81.999 / 87.451 |
| Level-6 barrel burst | 49.096 / 67.451 / 67.811 | 48.950 / 67.259 / 67.619 |
| Level-1 burst, turning | 53.570 / 88.339 / 98.802 | 53.192 / 87.673 / 98.018 |
| Level-6 burst, turning | 62.799 / 83.862 / 86.761 | 62.604 / 83.640 / 86.541 |
| Close enemies, turning | 39.554 / 48.257 / 48.352 | 39.553 / 48.254 / 48.352 |

The gain is modest and concentrated in bursts: level-1 first-eight-burst
updates average 66.423 ms versus 67.203 ms, and its worst turning frame
falls by 0.784 ms. Starting-room and pool means regress by 0.027 and
0.038 ms. The separate unmodified 128-frame starting-room test retains
the 25.80 FPS gate at 26.15 FPS, 38.23 ms mean and 38.74 ms p95, versus
26.18 FPS, 38.20 ms and 38.72 ms before. Its worst frame rises from
77.60 to 78.13 ms. Expensive burst frames still approach 98 ms; a general
threefold improvement and physical 486 performance remain unproven.

All 512 complete release-engine framebuffers and simulation hashes match
across the eight views, as do all 512 diagnostic comparisons. The 32 KiB
residency-stress oracle retains all 128 image/hash pairs between 4 and
16 MB on levels 1 and 6. Fresh compiler feedback completes 23 training
runs and all 22 ordinary/optimized native captures; all 22 original native
and 22 freshly rebuilt indexed references match. The real-time 4 MB
level-4 SB16/mouse exercise and full level-1/4/15 exercises pass with zero
profile audio underruns. Windows Release also builds. Both packages keep
231 original assets and 238 archive entries, with unchanged map images
and all six saved level/map payloads on levels 1 and 4.

Native text/data/BSS remain 1,186,328/22,016/292,864 bytes. The level-4
sound/mouse check still reports 116 KiB free physical memory after shared
assets and 24 KiB after loading the level. The staged native EXE SHA-256 is
`e2660946c9ed236e3a1780788c08810f122daabb6a1b3b4c295dd70668c9d886`;
the indexed EXE is
`74fae2a6061e729d13e4495b6b764e56ef7c4a8c104ee07ba4f1ee8b482c00e8`.
Staging preserves all 241 native and 238 indexed non-EXE game files,
including local settings and saves.

Local evidence is in `build/dos/sprite7-performance.json`,
`build/dos/sprite7-validation.json`, `build/dos/sprite7-staging.json` and
`build/dos-sprite7-source/build/dos/pgo/model-check/report.json`.
Diagnostic profiling remains under `build/dos-sprite7-trace/`.

### Transport packed sprite words in native byte order

`c845469` moves sprite word byte swapping into `tools/dos_sprite.py` and
the DOS packaging step. All 14 WADs retain their original packing of three
five-bit pixels per word, PTR offsets and 240,344 payload bytes. Each transported
file adds an eight-byte `ABS1` version/length header, for 112 extra disk
bytes across the package. DOS validates and consumes that header before
allocating the original payload size. Old raw WADs fail with a specific
error instead of silently using the wrong byte order. Use the matching
EXE and DATA files from the updated package together.

`sprite_format.h` centralizes native DOS word reads/writes while keeping
desktop assets in Amiga order. The readers cover general billboard paths,
keys, weapon caches, RGBA extraction and `io_sprite_clear_texel` fixups.
The native row and column assembly samplers no longer rotate each word's
bytes. RGB565 and indexed packages use the same prepared sprite format;
palette derivation still reads original source bytes before conversion.

The source audit verifies every one of the 120,172 original words and
all referenced word alignments. The other 217 asset payloads remain exact.
The raster oracle also loads all 65,536 word values through the actual
preparer and checks native unaligned reads/writes and invalid headers.
Packed row/column, reverse-batch and repeated-band cases pass with the
native transport ABI, including malformed PTR views and guards. The test
runner now captures assertion diagnostics and checks DOS exit status.
An actual DOS startup test rejects an old raw gun WAD with exit status 1.

Matched release-engine timings use normal/486_slow, 40,000 fixed cycles,
4 MB, 320x240 RGB565, SB16/mouse and muted host sound. Each entry point
keeps 512 bytes of timing samples and captures frame 23 outside the timed
update. Results cover fixed updates 8-63; turning holds the original
right-turn input throughout the 64 updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.511 / 38.567 / 38.568 | 38.500 / 38.556 / 38.557 |
| Close enemies/barrel | 39.026 / 40.031 / 40.126 | 38.832 / 39.817 / 39.931 |
| Pool surface | 63.760 / 64.683 / 64.902 | 63.689 / 64.612 / 64.833 |
| Level-1 barrel burst | 51.518 / 81.999 / 87.451 | 51.304 / 81.576 / 86.782 |
| Level-6 barrel burst | 48.950 / 67.259 / 67.619 | 48.842 / 66.722 / 70.212 |
| Level-1 burst, turning | 53.192 / 87.673 / 98.018 | 53.066 / 90.313 / 96.710 |
| Level-6 burst, turning | 62.604 / 83.640 / 86.541 | 62.500 / 83.096 / 85.662 |
| Close enemies, turning | 39.553 / 48.253 / 48.351 | 39.493 / 48.071 / 48.229 |

Means improve across these views, but stationary level-6 worst time rises
by 2.593 ms and turning level-1 p95 rises by 2.640 ms. A separate matched
sound-off diagnostic improves p95 and worst time in all four burst views:
worst frames change from 81.186/63.051/92.360/78.996 ms to
80.871/62.477/91.892/78.417 ms respectively. This suggests audio-related
pacing needs further investigation; it does not establish the cause of
the SB16 regressions. The unmodified 128-frame starting-room test passes
the 25.80 FPS gate at 26.19 FPS, 38.19 ms mean and 38.70 ms p95, versus
26.15 FPS, 38.23 ms and 38.74 ms before. Physical hardware is unmeasured.

All 512 release-engine framebuffers and simulation hashes match, as do
all 512 diagnostic comparisons. All 128 residency-stress image/hash pairs
at 4 versus 16 MB match on levels 1 and 6. Fresh compiler feedback completes
23 training runs and 22 ordinary/optimized captures; all 22 original native
and 22 fresh indexed references remain exact. Full 4 MB level-1/4/15 and
real-time level-4 SB16/mouse exercises pass with zero profile underruns.
Windows Release builds. Both packages retain 231 assets and 238 archive
entries. Map images and compared saved level/map chunks match for all six
saves on levels 1 and 4, excluding only unused bytes after negative door
and lift table terminators. Active table records and terminator words
remain exact; `level.c` initializes only the sentinel word in those tails.

Native text/data/BSS are 1,186,840/22,016/292,864 bytes: 512 more code bytes,
with unchanged persistent data. Shared-assets free physical memory remains
116 KiB; the level-4 loaded checkpoint reports 16 KiB versus 24 KiB before,
despite identical resident sprite payload sizes. This lower headroom and
the mixed burst pacing remain limitations of this release.

The staged native EXE SHA-256 is
`d03ce3c74ed8b73b07fd57665f90f5090f42be13881c3b07ab3f2342fe75b5fe`;
the indexed EXE is
`b19af1db3ac1570579d6c02d74bbb273df4c7858952582288d163154c28d023d`.
Staging refreshes the 14 prepared sprites with each executable and preserves
the other 227 native and 224 indexed non-EXE files, including settings and saves.

The original detailed diagnostic incorrectly attributed decoding time to
copying: its insertion hook no longer matched the source boundary. With
that hook repaired, the same burst-peak diagnostic reports 15.286 ms in
decoding and 15.982 ms in copying/coverage, plus 3.745 ms in setup. These
instrumented values include probe overhead. The release timings above
remain valid; the small byte-order gain does not resolve the remaining
burst stutter or prove a general threefold improvement.

Local evidence is in `build/dos/sprite8-performance.json`,
`build/dos/sprite8-validation.json`, `build/dos/sprite8-staging.json` and
`build/dos-sprite8-source/build/dos/pgo/model-check/report.json`.
Source-word, invalid-package, sound-off and diagnostic evidence remains
under `build/dos-sprite8-trace/`.

### Skip repeated billboard footprints within a reverse pass

`dos_raster_sprite_rows` now remembers four recent sampling footprints
within a reverse billboard pass. Repeating one cannot claim another opaque
pixel: coverage only increases during that pass. Matching includes geometry,
WAD/PTR identity and lengths, clipping, horizontal sampling, strip selection
and a private copy of the sampled rows. Palette differences do not change
source-index transparency. The existing whole-rectangle rejection runs
first, preserving visible/drawn accounting. Every new pass resets history;
source WAD/PTR data must remain immutable during a pass.

The history uses 4,104 bytes of the existing reserved DOS stack, with one
additional pointer in persistent state and no heap allocation. Ordinary
non-batch row drawing also decodes the first row directly into the
framebuffer, then copies opaque spans to repeated rows.

A captured level-1 barrel-burst frame contains 89 batch calls. Replaying
each call 64 times with its original incoming coverage/history state takes
22.991 ms versus 28.314 ms before, an 18.8% reduction in the recorded
billboard kernel. All framebuffer pixels, coverage bits, open-word counts
and visible/drawn tallies match. This is a kernel result, not overall FPS.
The replay uses normal/486_slow, 40,000 fixed cycles, 4 MB and no audio.

Across eight diagnostic scenes, all 512 complete framebuffers and
simulation hashes match, with zero reported profile audio underruns.
The 4 MB DOS raster oracle also passes 560 row cases, 768 column cases,
32 independent painter comparisons, 18 repeated-band cases and 216 cached
draw comparisons. The latter exercise palette changes, every sampling key,
reused row storage, eviction and pass reset.

Matched release-engine timings use normal/486_slow, 40,000 fixed cycles,
4 MB, 320x240 RGB565, SB16/mouse and muted host sound. Both entry points
keep 512 bytes of timing samples and capture frame 23 outside the timed
update. Results cover fixed updates 8-63; turning holds the original
right-turn input throughout all 64 updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.500 / 38.556 / 38.557 | 38.486 / 38.542 / 38.543 |
| Close enemies/barrel | 38.832 / 39.817 / 39.931 | 38.559 / 39.551 / 39.672 |
| Pool surface | 63.689 / 64.612 / 64.833 | 63.650 / 64.571 / 64.792 |
| Level-1 barrel burst | 51.304 / 81.576 / 86.782 | 50.672 / 76.640 / 79.324 |
| Level-6 barrel burst | 48.842 / 66.722 / 70.212 | 48.598 / 65.699 / 69.556 |
| Level-1 burst, turning | 53.066 / 90.313 / 96.710 | 52.357 / 82.579 / 90.544 |
| Level-6 burst, turning | 62.500 / 83.096 / 85.662 | 62.130 / 82.206 / 84.607 |
| Close enemies, turning | 39.493 / 48.069 / 48.229 | 39.404 / 47.892 / 48.059 |

All eight means, p95s and maxima improve in this comparison. The level-1
burst worst frame falls by 7.458 ms; while turning, its p95 falls by
7.734 ms and worst time by 6.166 ms. The separate unmodified 128-frame
starting-room test retains the 25.80 FPS gate at 26.20 FPS, 38.17 ms mean,
38.68 ms p95 and 77.96 ms worst, versus 26.19 FPS, 38.19/38.70/77.97 ms
before. Burst frames still approach 91 ms; general threefold improvement
across these views and physical 486 performance remain unproven.

All 512 complete release-engine framebuffers and simulation hashes match.
The 32 KiB residency-stress oracle retains all 128 image/hash pairs between
4 and 16 MB on levels 1 and 6. Fresh compiler feedback completes 23 training
runs and all 22 ordinary/optimized native captures; all 22 original native
references and 22 freshly rebuilt indexed references match. The real-time
4 MB level-4 SB16/mouse exercise and full level-1/4/15 exercises pass with
zero profile audio underruns. Windows Release builds. Both packages retain
231 assets and 238 archive entries. Maps and all six saved level/map payloads
on levels 1 and 4 retain the same active-byte comparisons described above.

Native text/data/BSS are 1,187,352/22,016/292,864 bytes: 512 more code bytes
and unchanged persistent data size. The level-4 sound/mouse check reports
116 KiB free physical memory after shared assets and 32 KiB after loading
the level, versus 116/16 KiB previously. The reserved stack accommodates
the history without another heap buffer.

The staged native EXE SHA-256 is
`904953697e13ebda52a2f0622998644bb79e15bcd14090abbbe6d364652d4b79`;
the freshly rebuilt indexed EXE remains
`b19af1db3ac1570579d6c02d74bbb273df4c7858952582288d163154c28d023d`.
Staging replaces only the EXE and distribution archive, preserving all
241 native and 238 indexed non-EXE game files, including settings and saves.

Local evidence is in `build/dos/sprite9-performance.json`,
`build/dos/sprite9-validation.json`, `build/dos/sprite9-staging.json` and
`build/dos-sprite9-source/build/dos/pgo/model-check/report.json`.
Diagnostic and captured-kernel evidence remains under
`build/dos-sprite9-trace/`; the raster oracle log is
`build/dos-sprite9-source/build/dos-raster-regression/RASTER.LOG`.

### Reuse prepared native water colours

`dos_raster_prepare_water` now stores a ready-to-write RGB565 colour in
the low word of each existing 32-bit Brighten entry. Its high word retains
the original four-bit components in five-bit lanes. Guard bits allow the
three signed channel differences to be calculated together for the existing
rounded interpolation. Single-source and equal-sample pixels write the
prepared colour directly instead of reconstructing it through two tables.
`dos_raster_water_color` also returns that prepared word directly.

The original AB3DI.s Brighten colours, sampling and rounding still define
the output. Table sizes remain unchanged, with no extra heap allocation.
The actual 486 raster oracle checks all 5,632 prepared colours, all 65,536
native inputs, 65,536 alpha/colour combinations and 768 single/blended,
wrapping, aliasing and clipping spans. Its other raster/arithmetic checks
also pass. Across eight diagnostic views, all 512 complete framebuffers
and simulation hashes remain exact, with zero profile audio underruns.

The diagnostic pool view averages 63.728 ms versus 66.646 ms, a 4.4%
reduction. These diagnostics replace selected engine objects with ordinary
O3 builds. The rebuilt compiler-feedback release uses normal/486_slow,
40,000 fixed cycles, 4 MB, 320x240 RGB565, SB16/mouse and muted host sound.
Both benchmark entry points keep 512 bytes of timing samples and capture
frame 23 outside the timed update. Results cover fixed updates 8-63;
turning holds the original right-turn input throughout all 64 updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.486 / 38.542 / 38.543 | 38.479 / 38.535 / 38.536 |
| Close enemies/barrel | 38.559 / 39.551 / 39.672 | 38.553 / 39.545 / 39.661 |
| Pool surface | 63.650 / 64.571 / 64.792 | 60.504 / 61.802 / 61.919 |
| Level-1 barrel burst | 50.672 / 76.640 / 79.324 | 50.667 / 76.639 / 79.318 |
| Level-6 barrel burst | 48.598 / 65.699 / 69.556 | 48.554 / 65.689 / 66.340 |
| Level-1 burst, turning | 52.357 / 82.579 / 90.544 | 52.353 / 82.574 / 90.851 |
| Level-6 burst, turning | 62.130 / 82.206 / 84.607 | 62.119 / 82.196 / 84.599 |
| Close enemies, turning | 39.404 / 47.892 / 48.059 | 39.398 / 47.888 / 48.052 |

The pool mean improves by 3.146 ms, or 4.9%, and its p95 by 2.769 ms.
Other means change little. The level-1 turning-burst maximum rises by
0.307 ms despite a slightly lower mean and p95. The unmodified 128-frame
starting-room test retains the 25.80 FPS gate at 26.21 FPS, 38.16 ms mean,
38.67 ms p95 and 77.96 ms worst, versus 26.20 FPS, 38.17/38.68/77.96 ms
before. Heavy bursts still approach 91 ms; physical 486 performance and
a general threefold improvement across these views remain unproven.

All 512 complete release-engine images and simulation hashes match, as do
all 128 image/hash pairs in the 32 KiB residency-stress test at 4 versus
16 MB on levels 1 and 6. Fresh compiler feedback completes 23 training
runs and all 22 ordinary/optimized native captures. All 22 original native
and 22 freshly rebuilt indexed reference images match. The real-time
4 MB level-4 SB16/mouse exercise and full level-1/4/15 exercises pass with
zero profile audio underruns. Windows Release builds. Both packages keep
231 original assets and 238 archive entries; maps and all six saved
level/map payloads on levels 1 and 4 retain the active-byte comparisons
described above.

Native text/data/BSS are 1,186,328/22,016/292,864 bytes: 1,024 fewer code
bytes and unchanged persistent data size. Shared-assets free physical
memory remains 116 KiB. The level-4 loaded checkpoint reports 16 KiB
versus 32 KiB before, so memory headroom remains a limitation despite
identical table sizes and the smaller executable.

The staged native EXE SHA-256 is
`0e566ed7d16f25d8826214f61787abb63a289671634b195b0edaeb52f6b3b9a5`;
the freshly rebuilt indexed EXE remains
`b19af1db3ac1570579d6c02d74bbb273df4c7858952582288d163154c28d023d`.
Staging replaces only the EXE and distribution archive, preserving all
241 native and 238 indexed non-EXE files, including settings and saves.

Local evidence is in `build/dos/water3-performance.json`,
`build/dos/water3-validation.json`, `build/dos/water3-staging.json` and
`build/dos-water3-source/build/dos/pgo/model-check/report.json`.
Diagnostic evidence is under `build/dos-water3-trace/`, with the raster
log at `build/dos-water3-source/build/dos-raster-regression/RASTER.LOG`.

A separate, unshipped compiler-training trial added two authored barrel
scenes to the previous release's unchanged engine. Its level-1 burst mean
improved by 0.162 ms and worst time by 0.577 ms, but the starting-room
mean regressed by 0.047 ms and level-6 turning p95/worst by 0.062/0.066 ms.
Those small, mixed changes do not justify adopting the extra training yet.
The isolated trial preserves all five checked frame-23 images and hashes;
its evidence remains under `build/dos-water3-trace/burst-training/`.

### Transport the water phase views directly

DOS `WaterFile` now carries an eight-byte `ABW1` version/length header and
a permutation of its complete 65,536-byte source payload. The first 32 KiB
contains the eight contiguous 64x64 phase planes selected by the original
AB3DI.s waterpt offsets. The second 32 KiB retains every odd source byte in
word order. `water_source_byte` preserves original byte addressing for scalar
sampling; the source maximum is unchanged by the permutation.

`renderer_build_water_level_phase_lut` uses a view into that existing
conventional-memory bank on DOS. It no longer builds or stores another
32 KiB phase array. Desktop keeps the original asset and phase builder.
DOS consumes and validates the header before allocating the same 64 KiB
resident bank. Both RGB565 and indexed packages prepare the new transport
automatically. Use matching updated EXE and DATA files together; raw water
files fail with an explicit ABW1 version/length error.

The source audit proves a bijection over all 65,536 bytes and all 32,768
phase samples. The actual 486 oracle loads the preparer's output, checks
every original byte through the scalar accessor and every direct phase
sample against the AB3DI.s address expression, and rejects invalid headers.
All other raster checks pass. Across eight diagnostic scenes, all 512 full
framebuffers and simulation hashes match, with zero profile audio underruns.
A real DOS startup test also rejects the old raw WaterFile.

Diagnostic BSS falls from 292,352 to 259,584 bytes, exactly 32 KiB. Its
pool mean is essentially unchanged at 63.712 versus 63.728 ms; this change
targets memory headroom. The rebuilt compiler-feedback release uses
normal/486_slow, 40,000 fixed cycles, 4 MB, 320x240 RGB565, SB16/mouse and
muted host sound. Both benchmark entry points keep 512 bytes of timing
samples and capture frame 23 outside the timed update. Results cover fixed
updates 8-63; turning holds the original right-turn input for all 64 updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.479 / 38.535 / 38.536 | 38.482 / 38.538 / 38.547 |
| Close enemies/barrel | 38.553 / 39.545 / 39.661 | 38.543 / 39.527 / 39.656 |
| Pool surface | 60.504 / 61.802 / 61.919 | 60.557 / 61.834 / 61.949 |
| Level-1 barrel burst | 50.667 / 76.639 / 79.318 | 50.667 / 76.667 / 79.322 |
| Level-6 barrel burst | 48.554 / 65.689 / 66.340 | 48.585 / 65.709 / 69.858 |
| Level-1 burst, turning | 52.353 / 82.574 / 90.851 | 52.358 / 83.516 / 91.712 |
| Level-6 burst, turning | 62.119 / 82.196 / 84.599 | 62.115 / 81.626 / 84.271 |
| Close enemies, turning | 39.398 / 47.888 / 48.052 | 39.398 / 47.878 / 48.043 |

Means change by at most 0.053 ms, but stationary level-6 worst time rises
by 3.518 ms and turning level-1 p95/worst by 0.942/0.861 ms. Four matched
sound-off burst comparisons differ by at most 0.024 ms in worst time;
all four frame-23 images remain exact. This points toward sound-enabled
execution for the larger changes, without establishing the underlying
operation. Audio/backend pacing still needs investigation.

The unmodified 128-frame starting-room test retains the 25.80 FPS gate at
26.20 FPS, 38.17 ms mean, 38.68 ms p95 and 77.96 ms worst, versus 26.21 FPS,
38.16/38.67/77.96 ms before. Heavy bursts still approach 92 ms; physical
486 performance and a general threefold gain across these views remain
unproven.

All 512 complete release-engine images and simulation hashes match.
The 32 KiB residency-stress oracle retains all 128 image/hash pairs at
4 versus 16 MB on levels 1 and 6. Fresh compiler feedback completes 23
training runs and all 22 ordinary/optimized native captures. All 22
original native and 22 freshly rebuilt indexed references match. Full
4 MB level-1/4/15 and real-time level-4 SB16/mouse exercises pass with zero
profile audio underruns. Windows Release builds. Both packages retain
231 assets and 238 archive entries. The 14 native sprite transports and
other 216 assets remain exact; the WaterFile permutation preserves all
source bytes. Maps and all six saved level/map payloads on levels 1 and 4
retain the active-byte comparisons described above.

Native text/data/BSS are 1,186,840/22,016/260,096 bytes: 512 more code bytes,
unchanged data and 32,768 fewer BSS bytes. The level-4 sound/mouse check
reports 148 KiB free physical memory after shared assets and 48 KiB after
loading the level, versus 116/16 KiB before. Both checkpoints gain 32 KiB.

The staged native EXE SHA-256 is
`fcd90668f75344621e17dc9d5d96e33d3b1c591c9160327010a290b9e684b633`;
the indexed EXE is
`be3ef90c196d58b6be5abe786471964dd78b733b6e49142d36579fd7949f9a10`.
Staging replaces each EXE/archive and `DATA/A000027.BIN` together, preserving
the other 240 native and 237 indexed non-EXE files, including settings/saves.

Local evidence is in `build/dos/phase1-performance.json`,
`build/dos/phase1-validation.json`, `build/dos/phase1-staging.json` and
`build/dos-phase1-source/build/dos/pgo/model-check/report.json`.
Byte/phase, startup-rejection, sound-off and diagnostic evidence is under
`build/dos-phase1-trace/`; the raster log is
`build/dos-phase1-source/build/dos-raster-regression/RASTER.LOG`.

### Mix DOS voices in blocks

Private per-frame profiling identifies actual mixer work during authored
barrel bursts: level-1 audio peaks at 7.831 ms and the turning level-6 case
at 9.102 ms, with up to 11 active voices. No music refills or underwater
filtering occur in those measured scenes; queue copies take about 0.057 ms
per chunk. These probes add overhead and are absent from playable builds.

`audio_dos.c:mix_chunk` now accumulates each active voice over its bounded
source span. Position, source length and volume are loaded once per chunk.
Full-volume PCM uses the exact identity `sample * 255 * 256 / 255 == sample * 256`.
Arbitrary-volume signed division, music gain, final master volume/clipping,
filter state and output packing retain their original equations. Voices
ending exactly at a chunk boundary retire on the next scan, as before.
The queue still requests the same chunks and target depth.

One accumulator is allocated at audio initialization and freed at shutdown.
The measured 512-frame device needs 2,048 bytes; there is no allocation in
the per-frame mixer. The independent 486 PCM oracle verifies every signed
byte/volume pair, 768 mixed chunks with 0-24 voices and 192 music chunks,
including EOF/looping/refills, both PCM formats/channels, exact voice and
filter state, and guards. All 1,216 chunks pass. Run it with:

```powershell
python tools/check_dos_audio.py --dosbox <dosbox.exe>
```

The block-mixing probe lowers the level-1 audio maximum to 4.158 ms and
the turning level-6 maximum to 4.057 ms. All 512 complete diagnostic images
and simulation hashes match. Matched compiler-feedback release timings use
normal/486_slow, 40,000 fixed cycles, 4 MB, 320x240 RGB565, SB16/mouse and
muted host sound. Both entry points keep 512 bytes of timing samples and
capture frame 23 outside the timed update. Results cover fixed updates
8-63; turning holds the original right-turn input throughout all 64 updates.

| View | Previous mean/p95/worst ms | Updated mean/p95/worst ms |
| --- | ---: | ---: |
| Starting room | 38.482 / 38.538 / 38.547 | 38.495 / 38.552 / 38.560 |
| Close enemies/barrel | 38.543 / 39.527 / 39.656 | 38.465 / 39.176 / 39.212 |
| Pool surface | 60.557 / 61.834 / 61.949 | 60.323 / 61.659 / 61.838 |
| Level-1 barrel burst | 50.667 / 76.667 / 79.322 | 49.572 / 75.016 / 78.585 |
| Level-6 barrel burst | 48.585 / 65.709 / 69.858 | 47.925 / 63.325 / 63.661 |
| Level-1 burst, turning | 52.358 / 83.516 / 91.712 | 51.271 / 82.665 / 87.572 |
| Level-6 burst, turning | 62.115 / 81.626 / 84.271 | 61.491 / 78.089 / 79.741 |
| Close enemies, turning | 39.398 / 47.878 / 48.043 | 39.319 / 47.479 / 47.571 |

All four burst means, p95s and maxima improve. Level-6 stationary worst
time falls by 6.197 ms, and turning worst times fall by 4.140/4.530 ms on
levels 1/6. The first eight burst updates improve by 2.394/2.949 ms on
levels 1/6. The starting-room diagnostic mean regresses by 0.013 ms.
The separate unmodified 128-frame starting-room test retains the 25.80 FPS
gate at 26.21 FPS, 38.15 ms mean, 38.65 ms p95 and 77.96 ms worst, versus
26.20 FPS, 38.17/38.68/77.96 ms before. Heavy turning bursts still approach
88 ms; physical 486 performance and a general threefold gain across these
views remain unproven.

All 512 complete release-engine images and simulation hashes match, as do
all 128 image/hash pairs in the 32 KiB residency-stress test at 4 versus
16 MB on levels 1 and 6. Fresh compiler feedback completes 23 training
runs and 22 ordinary/optimized native captures. All 22 original native
and 22 freshly rebuilt indexed reference images match. Full 4 MB level-1/4/15
and real-time level-4 SB16/mouse exercises pass with zero profile audio
underruns. Windows Release builds. Both packages retain 231 unchanged
assets and 238 archive entries, with exact maps and the existing active-byte
comparisons for all six saved level/map payloads on levels 1 and 4.

Native text/data/BSS are 1,189,912/22,016/260,096 bytes: 3,072 more code
bytes and unchanged persistent data size. The 2 KiB accumulator is bounded
by the negotiated device chunk. The level-4 sound/mouse checkpoint reports
144 KiB free physical memory after shared assets and 44 KiB after loading
the level, versus 148/48 KiB before. This retains the 4 MB target with a
4 KiB reduction in observed physical headroom.

The staged native EXE SHA-256 is
`def2fd6afd865b71ccae4e674e14c98db13ec74b2c8fef96a380421182cbf954`;
the indexed EXE is
`8a95188f1c78c213850ead3a65d8214bdb06b66c7bbfc6bd0027a8ea2ef8dae8`.
Staging replaces each EXE/archive, preserving all 241 native and 238 indexed
non-EXE game files, including settings, saves and the ABW1 water asset.

Local evidence is in `build/dos/audio2-performance.json`,
`build/dos/audio2-validation.json`, `build/dos/audio2-staging.json` and
`build/dos-audio2-source/build/dos/pgo/model-check/report.json`.
Diagnostic/PCM evidence remains under `build/dos-audio2-trace/` and
`build/dos-audio2-source/build/dos-audio-regression/`.

### Admit short billboard batches by their estimated area

`b522a29` extends the existing exact reverse billboard batch to shorter
lists with substantial overdraw. Lists of at least 16 candidates retain
their one-screen area gate. Lists of 4–15 candidates require an estimated
four screens of area. The estimate uses the same projected widths and
unfiltered candidates as before. Polygon objects, picking and other
existing exclusions retain their painter traversal. This changes only
native DOS 320×240 batch admission; `ObjDraw3.ChipRam.s:ObjDraw/BitMapObj`
projection, sampling, transparency and final painter-order pixels are
preserved. It adds no tables, scratch buffers or resident asset bytes.

The original count gate left some large explosion overlaps on the painter
path. Simply lowering it to four candidates reduced burst time but added
1.84 ms to the ordinary level-1 close view in the private O3 experiment.
The area gate excludes those small lists while admitting the overlapping
explosions. In the rebuilt release engine, normal/486_slow, fixed 40,000
cycles, 4 MB, RGB565 320×240, SB16/mouse, muted host, 64 fixed-update frames
and eight warmup frames give these mean/p95/worst times in milliseconds:

| Scene | Before | After |
| --- | --- | --- |
| Level 1 start | 38.495 / 38.552 / 38.560 | 38.497 / 38.553 / 38.562 |
| Level 1 close | 38.465 / 39.176 / 39.212 | 38.466 / 39.178 / 39.214 |
| Level 1 water | 60.323 / 61.659 / 61.838 | 60.326 / 61.659 / 61.841 |
| Level 1 barrel | 49.572 / 75.016 / 78.585 | 49.574 / 75.018 / 78.586 |
| Level 6 barrel | 47.925 / 63.325 / 63.661 | 47.318 / 58.866 / 60.180 |
| Level 1 barrel, turning | 51.271 / 82.665 / 87.572 | 51.273 / 82.667 / 87.574 |
| Level 6 barrel, turning | 61.491 / 78.089 / 79.741 | 59.827 / 69.255 / 70.326 |
| Level 1 close, turning | 39.319 / 47.476 / 47.571 | 39.320 / 47.481 / 47.573 |

The 128-frame unmodified real-time start retains the 25.80 FPS gate:
26.20 FPS, 38.16 ms mean, 38.67 ms p95 and 77.96 ms worst, versus
26.21 FPS and 38.15/38.65/77.96 ms before. Separate 64-frame burst probes
with ordinary clock timing and no image writes show essentially unchanged
worst frames: level 1 reaches 92.34 ms, or 115.31 ms while turning; level 6
reaches 64.59 ms, or 77.40 ms while turning. These probes advance original
latched VBlank logic and interpolation according to elapsed time, so they
visit different animation states from the fixed-update comparison. The
new admission rule improves some dense states; it does not establish
smoother live barrel bursts or complete the remaining level-1 work.

All 512 diagnostic and 512 release-engine frames and simulation hashes
match the preceding release. The 4-versus-16 MB model oracle matches all
128 image/hash pairs with its extra 32 KiB residency. Fresh compiler
feedback completes 23 training runs and 22 ordinary/optimized native
captures, all matching original native references. All 22 freshly rebuilt
indexed captures match, and the indexed EXE is byte-identical to the
preceding release. Full 4 MB level-1/4/15 and real-time level-4 SB16/mouse
exercises pass with zero profile audio underruns. Windows Release builds.
Both packages retain all 231 asset payloads, 238 archive entries and the
existing exact map/active saved-level payload checks.

Native text/data/BSS are 1,190,424/22,016/260,096 bytes: 512 more code bytes
and unchanged data sizes. The sound/mouse level-4 checkpoints still report
144 KiB free after shared assets and 44 KiB after loading the level.
The staged native EXE SHA-256 is
`f5764e55624fe0109f4df7c0c015066150252bce560dbf206e0cae027e21b0e5`;
the indexed EXE remains
`8a95188f1c78c213850ead3a65d8214bdb06b66c7bbfc6bd0027a8ea2ef8dae8`.
EXE/archive staging preserves all 241 native and 238 indexed non-EXE game
files, including settings, saves and the prepared sprite/water assets.

Additional private raster trials were not adopted. On the recorded
89-call barrel frame, 64 repeats per call, native pointer records gave
22.805 ms versus 22.991 ms; checking decoded opaque bounds gave 22.962 ms;
checking individual spans gave 25.439 ms. All pixels, masks and counts
matched, but the gains did not justify changing asset formats or adding
coverage work. A checked 32-bit geometry subtraction path also changed
the two measured scene means by less than 0.06 ms.

Local release evidence is in `build/dos/billboard10-performance.json`,
`build/dos/billboard10-validation.json`, `build/dos/billboard10-staging.json`
and `build/dos-billboard10-source/build/dos/pgo/model-check/report.json`.
Private experiments and the separate live-clock probes remain under
`build/dos-billboard10-trace/`.

### Reuse the wall-touch side test during debris movement

`ed76098` removes duplicate side arithmetic in DOS `checkwalls` calls.
`mark_floorline_touch_if_near` still performs its existing floorline flag
writes, then reports when the positive side used signed-word relative
coordinates. With zero wall offsets, that proves the later
`ObjectMove.s:checkwalls` word subtraction/multiplication would immediately
reject the same line. Other sides, shifted offsets and coordinates outside
the signed-word range retain their original collision path. The DOS
optimization applies to both pixel formats; desktop collision behavior
and all movement steps, positions and bounce calculations are preserved.
No resident table, asset bytes or scratch buffers are added.

A clock replay now exposes a cost hidden by the fixed-update scenes.
The recorder stores 64 ordinary-clock timestamps, latched VBlanks and
interpolation remainders, plus an image/state checkpoint at the busy
frame 10. That frame latched five VBlanks. A separate full-image trace
first verifies that replay reproduces all 64 original recorded images and
simulation hashes. Replaying the lean clock sequence then keeps the
original busy state stable while adding probes or image writes. Both
release engines match all 64 images/state hashes against the preceding
engine's lean replay, and assert every recorded clock/latched-tick value.

In that matched release-engine replay, normal/486_slow, fixed 40,000
cycles, 4 MB, RGB565 320×240, SB16/mouse and muted host, the worst frame
falls from 116.416 to 113.977 ms. Its update bucket falls from 29.797 to
27.314 ms; rendering remains about 79.7 ms. Earlier probes found roughly
4,275 wall checks and 775 room searches in this frame, with debris
movement accounting for most of the update cost.

Separate ordinary-clock 64-frame probes, with no image writes and eight
warmup frames, give these mean/p95/worst times in milliseconds. They can
visit different animation states as elapsed time changes, so the matched
clock replay above provides the direct comparison at the same busy state.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 41.425 / 77.974 / 92.342 | 41.419 / 76.516 / 89.934 |
| Level 1, turning | 36.142 / 84.253 / 115.306 | 36.043 / 82.859 / 112.770 |
| Level 6 | 44.897 / 63.394 / 64.585 | 44.801 / 62.844 / 64.207 |
| Level 6, turning | 52.572 / 68.468 / 77.400 | 52.302 / 67.935 / 76.859 |

The existing fixed-update release comparison remains in the performance
artifact. Its level-1 barrel mean/worst improve from 49.574/78.586 to
49.323/76.940 ms, while p95 rises from 75.018 to 76.417 ms. The turning
level-1 barrel result improves from 51.273/82.667/87.574 to
51.024/82.222/87.101 ms. The unmodified 128-frame real-time start retains
the 25.80 FPS gate at 26.21 FPS and 38.15/38.65/77.96 ms mean/p95/worst,
versus 26.20 FPS and 38.16/38.67/77.96 ms before. Large live burst spikes
and physical 486 performance remain unresolved.

The actual 486 arithmetic/raster oracle passes 73,728 touch cases,
including signed-word overflow boundaries and comparison with the original
word cross, plus 32,768 original crossing-height comparisons. All 512
diagnostic and 512 release-engine images and simulation hashes match.
Fresh compiler feedback completes 23 training runs and 22 ordinary/optimized
native captures, all matching original native references. All 22 freshly
rebuilt indexed captures also match. The 4-versus-16 MB model oracle
retains all 128 image/hash pairs with its extra 32 KiB residency. Full
4 MB level-1/4/15 and real-time level-4 SB16/mouse exercises pass with zero
profile audio underruns. Windows Release builds. Package checks preserve
all 231 assets, 238 archive entries and the existing map/active saved-level
payload comparisons.

Native text/data/BSS are 1,189,912/22,016/260,096 bytes: 512 fewer code
bytes and unchanged data sizes. Level-4 sound/mouse checkpoints still
report 144 KiB free after shared assets and 44 KiB after loading the level.
The staged native EXE SHA-256 is
`12b6f14ded0cbdd7d0f7bf3a2d38344e06203ea817ece87649ae28d6ba5ef9c3`;
the indexed EXE is
`8fc2876fc510ede5904adfa8d4a5f1488583a2076b504e04176803e5a954fb08`.
EXE/archive staging preserves all 241 native and 238 indexed non-EXE game
files, including settings and saves.

Private loop-copy, substep-DDA, native-geometry-cache and checked point-touch
trials produced smaller gains or regressions and were not adopted. A new
92-call live billboard fixture records actual batch and asset identities;
larger history caches add no hits to its existing 23. A separate mask-word
envelope experiment reduces that fixture's raster time from 30.309 to
28.985 ms across 64 repeats per call, with exact pixels, masks and counts.
That billboard change is still private and needs engine/package checks.

Local evidence is in `build/dos/movement11-performance.json`,
`build/dos/movement11-validation.json`, `build/dos/movement11-staging.json`
and `build/dos-movement11-source/build/dos/pgo/model-check/report.json`.
Clock replay evidence is under `build/dos-movement11-trace/`; the recorded
live clock and billboard fixture remain under `build/dos-billboard10-trace/`.

### Reuse billboard rows across unused outer mask words

`c50e6ea` narrows the coverage comparison for magnified billboard rows to
the complete mask words between their first and last opaque pixels. Rows
can reuse the same decoded copy ranges when coverage differs outside that
envelope. Comparing and copying whole boundary words preserves neighboring
pixels and the closed-word count. Packed source interpretation, transparency,
opaque black and the original `BitMapObj` drawing semantics are unchanged.
No resident tables, asset conversions or scratch buffers are added.

The recorded 92-call live billboard fixture improves from 30.309 to
28.985 ms; the earlier 89-call fixture improves from 22.991 to 22.329 ms.
Both use 64 repetitions per call and retain every pixel, mask, open-word
count and visible/drawn tally. A more complex single-word/span special case
was slower on both fixtures and was not adopted.

In the matched release-engine clock replay, normal/486_slow, 40,000 cycles,
4 MB, native 320x240, SB16/mouse and muted host, the busy frame improves
from 113.977 to 112.529 ms. Rendering falls from 79.749 to 78.297 ms;
update remains 27.314 ms. All 64 replay images and simulation hashes match,
including all recorded clock, latched-tick and remainder assertions.

Separate ordinary-clock probes, with no image writes, give the following
mean/p95/worst times in milliseconds. Each runs 64 frames with eight warmup
frames. Elapsed-time differences can change subsequent animation states;
the matched replay above compares the same busy state.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 41.419 / 76.516 / 89.934 | 41.427 / 76.503 / 89.512 |
| Level 1, turning | 36.043 / 82.859 / 112.770 | 36.042 / 82.806 / 111.536 |
| Level 6 | 44.801 / 62.844 / 64.207 | 44.793 / 62.792 / 64.062 |
| Level 6, turning | 52.302 / 67.935 / 76.859 | 52.529 / 67.924 / 76.746 |

The eight fixed-update release scenes retain all 512 images and simulation
hashes. Level-1 turning barrels improve from 51.024/82.222/87.101 to
50.967/80.860/86.389 ms mean/p95/worst. The unmodified 128-frame real-time
start passes the 25.80 FPS gate at 26.22 FPS, with 38.14/38.65/77.95 ms
mean/p95/worst, versus 26.21 FPS and 38.15/38.65/77.96 ms before. Large
live burst spikes remain; these emulator results do not establish physical
486 performance or completion of the overall consistency target.

The actual 486 raster oracle expands repeated-band coverage from 18 to
54 cases, adding transparent margins, separated opaque groups and changing
unused outer mask words. It also passes the existing independent painter,
coverage-history, packed-row/column and movement arithmetic cases. All
512 diagnostic images/hashes match. Fresh compiler feedback completes
23 training runs and 22 original native capture comparisons; all 22 fresh
indexed comparisons also match. The 4-versus-16 MB model oracle preserves
128 image/hash pairs with 32 KiB extra residency. Full 4 MB level-1/4/15
and real-time level-4 SB16/mouse exercises pass with zero profile audio
underruns. Windows Release builds. Package checks retain all 231 assets,
238 archive entries and the existing map/active saved-level payload checks.

Native text/data/BSS remain 1,189,912/22,016/260,096 bytes. Level-4
sound/mouse checkpoints retain 144 KiB free after shared assets and 44 KiB
after loading the level. The staged native EXE SHA-256 is
`9e3280ad1e4526bea94503ab86a78357b4333fdd098c76801be1110fe9652d23`;
the indexed EXE is unchanged at
`8fc2876fc510ede5904adfa8d4a5f1488583a2076b504e04176803e5a954fb08`.
EXE/archive staging preserves all 241 native and 238 indexed non-EXE
game files, including settings and saves.

Local evidence is in `build/dos/sprite12-performance.json`,
`build/dos/sprite12-validation.json`, `build/dos/sprite12-staging.json`
and `build/dos-sprite12-source/build/dos/pgo/model-check/report.json`.
Private fixtures and clock/live comparisons remain under
`build/dos-sprite12-trace/`.

### Check narrow billboard coverage directly

`40343e0` gives DOS reverse-pass coverage queries separate loops for
rectangles touching one or two mask words. Those loops read only the
boundary words. A closed row already has every coverage bit set, so its
open-word counter need not be loaded. Wider rectangles keep their existing
loop. Original `ObjDraw3.ChipRam.s:BitMapObj` source sampling, alpha,
opaque black, painter ownership and coverage counts remain unchanged.
No tables, assets or scratch buffers are added.

The 92-call recorded live billboard replay improves from 28.985 to
28.257 ms; the older 89-call replay improves from 22.329 to 22.065 ms.
Both run 64 repetitions per call and verify all pixels, coverage masks,
open-word counts and visible/drawn tallies. Combining neighboring empty
or identical source descriptors was slower on both fixtures and was not
adopted. An additional full-width coverage shortcut was slower than the
selected narrow loops on the live fixture and was also left out.

With the actual optimized release engine, normal/486_slow, 40,000 cycles,
4 MB, native 320x240, SB16/mouse and muted host, the matched busy frame
improves from 112.529 to 112.043 ms. Its render bucket falls
from 78.297 to 77.812 ms; update remains 27.314 ms.
All 64 recorded replay images, simulation hashes and clock/latched-tick
assertions remain exact.

Ordinary-clock probes, without image writes, give these mean/p95/worst
times in milliseconds over 64 frames with eight warmup frames. Changes in
elapsed time can alter subsequent animation states; the replay above
measures the same busy state.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 41.427 / 76.503 / 89.512 | 41.439 / 76.587 / 89.464 |
| Level 1, turning | 36.042 / 82.806 / 111.536 | 36.045 / 83.026 / 111.534 |
| Level 6 | 44.793 / 62.792 / 64.062 | 44.801 / 62.758 / 64.047 |
| Level 6, turning | 52.529 / 67.924 / 76.746 | 52.531 / 67.848 / 76.730 |

This is a small improvement to the renderer. Ordinary-clock burst results
remain nearly unchanged and still include roughly 112 ms spikes. The
unmodified 128-frame real-time start passes the 25.80 FPS gate at 26.20 FPS,
with 38.16/38.67/77.96 ms mean/p95/worst. Physical 486 performance and the
overall consistency target remain unproven.

The actual 486 raster oracle adds 1,024 independent pixel-coverage cases:
all 32 starting bit alignments, one/two/three-word rectangles, first/last
and interior row gaps, closed rows, opaque black, complete mask/count
comparisons and surface guards. Its existing 54 repeated-band, 32 painter,
216 history, packed row/column and arithmetic cases also pass. All 512
diagnostic and 512 release-engine images and simulation hashes match.
Fresh compiler feedback completes 23 training runs and 22 original native
capture comparisons, and all 22 rebuilt indexed comparisons match. The
4-versus-16 MB model oracle retains all 128 image/hash pairs with 32 KiB
extra residency. Full 4 MB level-1/4/15 and real-time level-4 SB16/mouse
exercises pass with zero profile audio underruns. Windows Release builds.
Package checks preserve all 231 assets, 238 archive entries and the existing
map/active saved-level payload comparisons.

Native text/data/BSS are 1,190,424/22,016/260,096 bytes: 512 more code
bytes, with unchanged data sizes. Level-4 checkpoints retain 144 KiB free
after shared assets and 44 KiB after loading the level. The staged native
EXE SHA-256 is
`32d55b39e7eb21a667bf3e2011fbe312b24fe8173b63dcafa4c8d6168ce421e0`;
the indexed EXE remains
`8fc2876fc510ede5904adfa8d4a5f1488583a2076b504e04176803e5a954fb08`.
Staging preserves all 241 native and 238 indexed non-EXE game files,
including settings and saves.

Local evidence is in `build/dos/sprite13-performance.json`,
`build/dos/sprite13-validation.json`, `build/dos/sprite13-staging.json`
and `build/dos-sprite13-source/build/dos/pgo/model-check/report.json`.
Private trials and clock/live probes remain under
`build/dos-sprite13-trace/`.

### Compare cached billboard row indices as words

`65e259c` reuses the DOS 32-bit equality helper for sampled row indices in
the billboard footprint history. The linked DJGPP `memcmp` walks bytes;
`REPE CMPSL` compares the same complete row values four bytes at a time.
A compile-time check verifies that the row-index type is 32 bits. Both
history and coverage callers already reject empty comparisons. The shared
helper now has the name `sprite_words_equal`; mask comparisons retain the
same instructions. Original `ObjDraw3.ChipRam.s:BitMapObj` sampling,
transparency, opaque black and drawing ownership remain exact. No table,
cache entry, asset bytes or scratch buffers are added.

The 92-call recorded live raster replay improves from 28.257 to 24.567 ms;
the earlier 89-call replay improves from 22.065 to 19.189 ms. Both run
64 repetitions per call with exact pixels, masks, open-word counts and
visible/drawn tallies. An explicit word-copy replacement for history rows
gave no useful additional gain, so their existing copy remains. Separate
clip-preparation and rectangle-query-cache trials gave smaller gains and
were not adopted.

With the actual optimized release engine, normal/486_slow, 40,000 cycles,
4 MB, native 320x240, SB16/mouse and muted host, the matched busy frame
falls from 112.043 to 108.238 ms. Its render bucket falls from
77.812 to 74.003 ms; update remains 27.314 ms. All 64 replay
images, simulation hashes and recorded clock/latched-tick assertions match.

Ordinary-clock 64-frame probes, with eight warmup frames and no image
writes, give these mean/p95/worst times in milliseconds. Elapsed-time
differences can change subsequent animation states; the matched replay
above compares the same busy state.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 41.439 / 76.587 / 89.464 | 41.106 / 76.448 / 89.353 |
| Level 1, turning | 36.045 / 83.026 / 111.534 | 36.032 / 82.656 / 109.593 |
| Level 6 | 44.801 / 62.758 / 64.047 | 44.882 / 62.152 / 63.311 |
| Level 6, turning | 52.531 / 67.848 / 76.730 | 52.513 / 67.512 / 75.921 |

The fixed-update level-1 turning-barrel comparison changes from
50.949 / 80.794 / 85.973 to 50.590 / 77.831 / 83.961 ms mean/p95/worst.
The unmodified 128-frame real-time start passes the 25.80 FPS gate at
26.20 FPS, with 38.16/38.67/77.96 ms mean/p95/worst. Live burst spikes
still need work, and physical 486 performance remains unmeasured. These
results do not prove completion of the overall consistency target.

The actual 486 oracle expands history coverage from 216 to 300 draws.
New cases expose valid samples from previously rejected row indices that
differ in their high bytes, at the first/middle/last row and at one/full
screen height, while reusing the row-array address. Cached and uncached
pixels, masks and counts match. All existing 1,024 narrow-coverage,
54 repeated-band, 32 independent painter, packed row/column and arithmetic
cases also pass. All 512 diagnostic and 512 release-engine images and
simulation hashes match. Fresh compiler feedback completes 23 training
runs and 22 original native capture comparisons; all 22 rebuilt indexed
comparisons match. The 4-versus-16 MB model oracle retains 128 image/hash
pairs with 32 KiB extra residency. Full 4 MB level-1/4/15 and real-time
level-4 SB16/mouse exercises pass with zero profile audio underruns.
Windows Release builds. Package checks preserve all 231 assets,
238 archive entries and the existing map/active saved-level payload checks.

Native text/data/BSS are 1,190,424/22,016/260,096 bytes. Data sizes are unchanged.
Level-4 checkpoints retain 144 KiB free after shared assets and 44 KiB
after loading the level. The staged native EXE SHA-256 is
`232d60f49b4071dc8e1689583bcb90f700a8126b78ca1c6217b10949039fecf3`;
the indexed EXE remains
`8fc2876fc510ede5904adfa8d4a5f1488583a2076b504e04176803e5a954fb08`.
Staging preserves all 241 native and 238 indexed non-EXE game files,
including settings and saves.

Local evidence is in `build/dos/sprite14-performance.json`,
`build/dos/sprite14-validation.json`, `build/dos/sprite14-staging.json`
and `build/dos-sprite14-source/build/dos/pgo/model-check/report.json`.
Private replays and experiments remain under `build/dos-sprite14-trace/`.

### Select shots and gibs by room before constructing draw lists

`d5de043` extends the existing DOS ObjDraw candidate preparation to both
shot pools. Each frame builds linked lists for owned draw-room groups and
raw source zones. A room query unions owned aliases and its actual adjacent
zones into four mask words, then enumerates nasty-shot slots followed by
player-shot slots in their original order. This retains equal-depth painter
ownership and the existing section, spill, geometry and raster tests.
The existing full scan handles zone/group IDs outside the bounded index.
No particles, collisions, timers or drawing rules change. Both DOS pixel
formats use the room query; desktop selection retains its existing path.

In the recorded level-1 busy frame, the old room loops scan 1,088 shot
candidates across 16 passes; 204 satisfy the original owned/adjacent room
test. The new loops see those 204 candidates directly. Separate counter
probes reproduce all 64 golden images and simulation hashes before and
after the change. The query's 120-byte output and 16-byte mask use the
already reserved DOS stack. Signed-byte links cover the original 100 nasty
and 20 player slots, with a compile-time capacity check.

The optimized release comparison uses normal/486_slow, 40,000 cycles,
4 MB, native 320x240, SB16/mouse and muted host. The matched busy frame
falls from 108.238 to 107.136 ms, with rendering falling from
74.003 to 72.899 ms and update staying about 27.3 ms. All 64 replay
images, simulation hashes and recorded clock/latched-tick assertions match.

Ordinary-clock 64-frame probes, with eight warmup frames and no image
writes, give these mean/p95/worst times in milliseconds. Elapsed-time
differences can change subsequent animation states; the clock replay above
compares the same busy state.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 41.106 / 76.448 / 89.353 | 41.091 / 73.956 / 88.288 |
| Level 1, turning | 36.032 / 82.656 / 109.593 | 35.889 / 81.565 / 107.060 |
| Level 6 | 44.882 / 62.152 / 63.311 | 44.804 / 61.899 / 63.063 |
| Level 6, turning | 52.513 / 67.512 / 75.921 | 52.502 / 67.179 / 75.228 |

The unmodified 128-frame real-time start passes the 25.80 FPS gate at
26.19 FPS, with 38.19/38.69/77.89 ms mean/p95/worst. The fixed-update
level-1 barrel mean improves from 48.952 to 48.302 ms, and its turning
counterpart from 50.590 to 50.094 ms. Large live spikes remain; physical
486 performance is unmeasured and the overall consistency goal is open.

The actual 486 oracle adds 2,272 combined room-shot queries, checking
4,544 pool lists against the original scalar ownership/adjacency tests.
Coverage includes both full pools, slot/pool boundaries, aliases, duplicate
neighbors, raw/negative/wide IDs and groups, invalid slots, empty and null
pools, frame resets and count/output guards. The original 2,048 room-object
queries, 300 history draws, 1,024 narrow-coverage cases and all existing
raster/arithmetic checks also pass. All 512 diagnostic and 512 release
images and simulation hashes match. Fresh compiler feedback completes
23 training runs and 22 original native capture comparisons; all 22 fresh
indexed comparisons match. The model oracle retains all 128 image/hash
pairs at 4 versus 16 MB with 32 KiB extra residency. Full native 4 MB
level-1/4/15 and real-time level-4 SB16/mouse exercises pass with zero
profile audio underruns. Windows Release builds.

Additional indexed coverage checks 256 burst images and simulation hashes
at 40,000 cycles with sound disabled; all match. Full indexed 4 MB
level-1/4 sound/mouse exercises pass at 200,000 cycles. A heavier indexed
sound stress test at 40,000 cycles still fails in both releases: the old
engine reports 108 underruns and the new engine 110, with worst frames
of 966.041 and 964.968 ms. Its 64 images and simulation hashes also
match. This existing indexed rendering/audio limitation remains unresolved;
the sound-disabled image oracle does not establish sound-on performance.

Native text/data/BSS are 1,189,912/22,016/260,608 bytes. BSS grows by
512 bytes while code shrinks by 512 bytes, leaving the combined size and
measured level-4 memory headroom unchanged: 144 KiB free after shared
assets and 44 KiB after loading the level. Package checks retain all
231 assets, 238 archive entries and the existing map/active save payload
comparisons. Staging preserves all 241 native and 238 indexed non-EXE game
files, including settings and saves. The native EXE SHA-256 is
`1282c77bc5506701f9f12ba147a11e03ab9f189652326856a5d547508dfd5a8d`;
the rebuilt indexed EXE is
`25f9784d47a460b361152aae013730bba87203dca2fd3f50b5803b37dfafd367`.

Local evidence is in `build/dos/select15-performance.json`,
`build/dos/select15-validation.json`, `build/dos/select15-staging.json`
and `build/dos-select15-source/build/dos/pgo/model-check/report.json`.
Candidate counters, indexed image checks and the sound stress limitation
are recorded under `build/dos-select15-trace/`.

### Apply the billboard samplers and coverage masks to indexed DOS

`09598ff` enables the existing DOS row/column samplers, repeated-column
decode reuse, reverse painter coverage and alpha-footprint history for the
optional 320x200 indexed build. Both DOS packages already contain the same
little-endian sprite words. Indexed stores and row copies now use byte
pixels, including exact two-byte and one-byte copy tails; source index zero
remains the only transparent value. Palette values zero and 255 stay opaque
when their source texel is nonzero. The indexed batch threshold uses its
200-row display height. The scratch buffers use the reserved DOS stack;
there is no new shading table or asset conversion.

Captured fixed-update barrel scenes use normal/486_slow, 40,000 cycles,
4 MB and mouse, with image writes outside the measured update. These are
matching-state scene timings, not ordinary-clock FPS measurements. With
sound disabled, mean/p95/worst milliseconds are:

| Indexed barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 243.883 / 945.411 / 963.490 | 65.711 / 85.204 / 85.819 |
| Level 1, turning | 214.837 / 865.912 / 876.678 | 60.974 / 86.726 / 93.126 |
| Level 6 | 110.986 / 294.942 / 297.803 | 68.167 / 76.361 / 78.569 |
| Level 6, turning | 132.781 / 359.460 / 363.221 | 74.298 / 79.602 / 83.525 |

All four new sound-on runs also retain the exact images and simulation
hashes, with zero audio underruns. The level-1 sound-on worst frame falls
from the previous release's 964.968 ms to 89.991 ms, and its underrun count
falls from 110 to zero. The new sound-on turning level-1 worst frame is
97.083 ms. An unmodified 128-frame indexed start with ordinary clock,
SB16/mouse and the same 40,000-cycle/4 MB setup gives 15.24 FPS,
65.64 ms mean and 65.58/120.35 ms p95/worst, with zero audio underruns.
The default native renderer's remaining consistency work is still open.

The actual 486 byte-pixel oracle reuses the six independent native sprite
test groups and adds 1,024 cases covering all 256 palette values, clipped
origins, transparency, repeated rows, byte-copy tails and bounds guards.
Run it with `python tools/check_dos_indexed_raster.py --dosbox <dosbox.exe>`
after setting up the DOS dependencies. Both raster oracle executables pass.
All 512 new indexed burst captures match the previous 256 silent reference
frames, once with sound disabled and once enabled. A native build with the
changed renderer/raster retains all 512 release reference images and state
hashes. All 22 original indexed captures also match. Full indexed 4 MB
level-1/4 sound/mouse exercises pass at 200,000 cycles; level 4 has 184 KiB
free after loading. Windows Release builds with the existing warnings.

This iteration stages the tested indexed EXE and ZIP in `build/dos-indexed`.
All 231 asset payloads and 238 archive entries pass validation, and all
238 existing non-EXE game files, including settings and saves, are preserved.
The indexed EXE SHA-256 is
`d3b57de5625f2690fd6180ee4b3f4e57fc2f7ee0cdfa4ac6bb3485761c5345a7`;
the ZIP SHA-256 is
`b83834e8d4b113ecb0f4ce4a023cbe1acd74e3819e69ed989d80df4c3385bed5`.
The default native package retains the previously verified `1282c77b...`
EXE. Local results are in `build/dos-indexed16-trace/scene-validation.json`,
`build/dos-indexed16-trace/package-validation.json` and
`build/dos/indexed16-staging.json`; oracle logs are under
`build/dos-indexed16-source/build/dos-raster-regression` and
`build/dos-indexed16-source/build/dos-indexed-raster-regression`.

### Generate DOS billboard row bands without a sampling table

`d685b11` passes the existing vertical 16.16 start, step and last source row
directly to the DOS row sampler. It generates repeated-row bands after the
whole-rectangle coverage/history checks, avoiding a full row-index table
for sprites those checks reject. History entries compare the direct sampling
parameters instead of copying and comparing their generated row arrays.
The existing table interface serves the column path and explicit table
callers. Both formats retain BitMapObj samples, clamping, transparency,
palette values, clipping and painter ownership. No asset format changes,
heap allocations or shading tables are introduced.

Fresh native compiler feedback completes 23 training runs and 22 capture
checks. The optimized matching-state clock replay uses normal/486_slow,
40,000 cycles, 4 MB, native 320x240, SB16/mouse and muted host sound.
The level-1 busy frame falls from 107.136 to 101.942 ms. Its rendering
bucket falls from 72.899 to 69.372 ms, update remains about 27.32 ms,
and audio work falls from 3.445 to 1.778 ms. All 64 golden images,
simulation hashes and clock/latched-tick assertions match, with zero
audio underruns.

Ordinary-clock 64-frame barrel probes, excluding eight warmup frames and
without capture writes, give these mean/p95/worst milliseconds. Different
elapsed times can change subsequent animation states; the clock replay
above compares the same busy state.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 41.091 / 73.956 / 88.288 | 41.057 / 72.998 / 85.328 |
| Level 1, turning | 35.889 / 81.565 / 107.060 | 35.887 / 78.963 / 94.105 |
| Level 6 | 44.804 / 61.899 / 63.063 | 44.743 / 61.173 / 62.394 |
| Level 6, turning | 52.502 / 67.179 / 75.228 | 52.434 / 67.965 / 74.384 |

The unmodified 128-frame native start retains 26.19 FPS and passes the
25.80 FPS gate, with 38.19 ms mean and 38.70/77.89 ms p95/worst.
Normal enemy-view mean improves from 38.468 to 38.371 ms; the starting
and pool views remain effectively unchanged at about 38.49 and 60.3 ms.
The indexed level-1 sound-on burst worst frame improves from 89.991 to
85.866 ms, and the turning version from 97.083 to 93.806 ms. All four
indexed sound-on burst scenes have zero audio underruns.

Both actual 486 C oracles pass, including 1,536 new direct/table comparisons
per pixel format against independently computed 64-bit row tables. Cases
cover fractional/zero/large steps, source clamping, signed-limit starts,
one/full-height clips, packed modes, black/255, partial/full coverage,
mixed history modes and framebuffer/mask guards. All 512 native release
and 512 indexed burst images and state hashes match their references.
All 22 original indexed captures match. The model oracle retains all
128 image/hash pairs at 4 versus 16 MB with 32 KiB extra residency.
Full native 4 MB level-1/4/15 and indexed level-1/4 sound/mouse exercises,
native real-time level-4 exercise, package/map/save checks and Windows
Release pass. Native text/data/BSS remain 1,189,912/22,016/260,608 bytes;
level-4 headroom remains 144 KiB after shared assets and 44 KiB after loading.

Separate captured-raster trials did not justify coordinate sharing, extra
mask intersections, masked equality, wider magnified stores or short word
comparisons. Those changes were left out. The direct sampling change
improves burst work; physical 486 timings remain unmeasured, and large
busy-frame spikes and the overall consistency goal remain open.

Staging updates both EXEs and ZIPs while preserving all 241 native and
238 indexed non-EXE game files, including settings and saves. All 231
assets and 238 archive entries pass validation. The native EXE SHA-256 is
`92e6e91062f70535bd71d3e2f109e65ae99d9c0a1fcd852d1d45a34e04423b6f`;
the indexed EXE is
`18af27166bf50f229f335edf34a4b6fdc36fc1951936e430c69d2a59f5fe7ed3`.
Local evidence is in `build/dos/span17-performance.json`,
`build/dos/span17-validation.json`, `build/dos/span17-staging.json`,
`build/dos-span17-source/build/dos/pgo/model-check/report.json` and
`build/dos-span17-trace/`. Both raster logs are under
`build/dos-span17-source/build/` in their usual regression directories.

### Recheck billboard walk and coverage shortcuts

Further matched native probes leave the staged span17 renderer in place.
A quotient/remainder vertical walk reduces the busy-frame rendering bucket
only from 69.078 to 69.061 ms. Checking full coverage before palette/geometry
preparation increases its matched bucket from about 70.177 to 70.428 ms;
checking rows from bottom to top increases 69.081 to 69.481 ms. Combining
those changes is slower again. Testing the right edge before interior mask
words gives only about 0.054 ms, with no useful mean-frame gain. None of
these runtime changes is retained. Every probe preserves all 64 original
clock-replay images and simulation hashes, with zero audio underruns.

The independent row-table oracle expands from 1,536 to 3,072 comparisons
per pixel format. New cases cover quotient/remainder boundaries around
half/third/fourth source steps and fractional positions 0/1/2, 32767/32768
and 65534/65535. Both 4 MB raster oracle executables pass against the
unchanged production sampler.

A separate instrumented replay also preserves all 64 golden images and
state hashes. At busy frame 10, object update is 28.132 ms; its nasty
shot/gib pool is 25.475 ms and movement calls take 24.128 ms. These are
overlapping measured buckets, not additive costs. This identifies movement
as a substantial remaining part of the barrel spike. Evidence, discarded
sources and timing logs are under `build/dos-walk18-trace/`; the staged
EXEs and ZIPs retain their verified span17 hashes.

### Bound DOS integer wall-touch arithmetic to 32 bits

`bcc6af0` adds a DOS fast path to the existing ObjectMove.s near-wall
touch calculation. Unshifted movers whose relative X/Z coordinates both
fit signed words have an exact cross bounded by 2,147,450,880. The largest
positive denominator times the 32-unit touch threshold is 2,097,120.
Both therefore fit signed 32-bit arithmetic. A shared helper retains the
existing signed length/extent handling and denominator clamp. Wider and
shifted-coordinate inputs keep the existing wide calculation. All touch
flag writes and positive-side proofs retain their previous values.

The optimized native comparison uses normal/486_slow, 40,000 cycles,
4 MB, native 320x240, SB16/mouse and muted host sound. The matched busy
frame falls from 101.942 to 99.640 ms; update falls from 27.320 to
24.995 ms, with rendering about 69.4 ms. All 64 golden images,
simulation hashes and clock/latched-tick assertions match, with zero
audio underruns. The unmodified 128-frame start retains 26.19 FPS and
passes the 25.80 FPS gate, at 38.18 ms mean and 38.69/77.91 ms p95/worst.

Ordinary-clock barrel probes cover 64 frames with eight warmup frames and
no capture writes. Mean/p95/worst milliseconds are below. Elapsed-time
differences can change later animation states; the clock replay above
supplies the matching-state result.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 41.057 / 72.998 / 85.328 | 40.857 / 71.953 / 75.397 |
| Level 1, turning | 35.887 / 78.963 / 94.105 | 35.779 / 77.669 / 92.225 |
| Level 6 | 44.743 / 61.173 / 62.394 | 44.719 / 60.673 / 62.084 |
| Level 6, turning | 52.434 / 67.965 / 74.384 | 52.307 / 70.766 / 77.673 |

These live results are mixed: level-6 turning p95/worst increase despite
its lower mean. All four captured indexed sound-on burst means and p95s
improve slightly, but level-1 worst rises from 85.866 to 86.219 ms and
level-6 turning worst from 84.356 to 85.522 ms. All have zero audio
underruns. This does not establish uniformly better pacing; large spikes,
the water-view cost and physical 486 measurements remain open.

The actual 486 oracle passes 73,748 movement-touch inputs, each called
twice to check repeated touches. Twenty new cases exercise the largest
denominator's exact threshold with cross deltas -2 through +2; the oracle
retains the original volatile wide division and checks every floorline
byte and side proof. Existing 3,072 row-table, movement-height and all
other arithmetic/raster cases also pass. An already-marked-line shortcut
was measured and discarded because it made the busy update slower.

Fresh compiler feedback completes 23 training runs and 22 original native
capture checks. All 512 native release and 512 indexed burst image/state
pairs, all 22 original indexed captures, and 128 model comparisons at
4 versus 16 MB with 32 KiB extra residency match. Native 4 MB level-1/4/15
and indexed level-1/4 sound/mouse exercises, native real-time level-4,
package/map/save audits and Windows Release pass. Native text grows by
1,024 bytes to 1,190,936; data/BSS remain 22,016/260,608 bytes. No heap,
BSS or lookup table is added. Level-4 memory headroom remains 144 KiB
after shared assets and 44 KiB after loading.

Both EXEs and ZIPs are staged, preserving all 241 native and 238 indexed
non-EXE game files, including settings and saves. Both packages retain
all 231 assets and 238 archive entries. The native EXE SHA-256 is
`72cdd70de2890b2f9a053f22fbc9a7337463e7a83f6c272d96efeb85203d5d49`;
the indexed EXE is
`80168e9e91cce91f219c58771ccd05840f5d8a5eddbda6dbc73563b83c2705b7`.
Evidence is in `build/dos/touch19-performance.json`,
`build/dos/touch19-validation.json`, `build/dos/touch19-staging.json`,
`build/dos-touch19-source/build/dos/pgo/model-check/report.json` and
`build/dos-touch19-trace/`. The native oracle log is under
`build/dos-touch19-source/build/dos-raster-regression/RASTER.LOG`.

### Prove clear particle paths before repeating wall scans

`ab04110` adds a DOS proof before the original movement substep loop.
For unshifted, zero-extent movers with negative wall clearance, it checks
the current room's floorlines once. Both endpoints must fit signed words,
and their exact crosses must exceed the near-touch threshold plus
`abs(vx) + abs(vz)`. Separately truncated intermediate coordinates differ
from their ideal segment by less than one unit per axis, so this margin
proves every original substep remains on the rejected side of every wall
and cannot write touch flags. Absolute and relative signed-word guards
retain the original subtraction behavior. The path only runs when the
original movement would need at least four substeps; every unproved case
uses the unchanged loop. It preserves collision, room/layer transitions,
touch writes and the complete movement context.

Fresh native compiler feedback completes 23 training runs and all 22
original capture checks. At normal/486_slow, 40,000 fixed cycles, 4 MB,
native 320x240, SB16/mouse and muted host sound, the matching-state busy
frame improves from 99.640 to 94.175 ms. Update falls from 24.995 to
17.860 ms; rendering remains about 69.4 ms. Audio work changes from
1.776 to 3.447 ms with its scheduling phase. All 64 golden images,
simulation hashes and clock/latched-tick assertions match, with zero
audio underruns.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds improve in all four scenes.
Elapsed-time differences can change later animation states; the clock
replay above supplies the matching-state comparison.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 40.857 / 71.953 / 75.397 | 40.206 / 61.691 / 69.653 |
| Level 1, turning | 35.779 / 77.669 / 92.225 | 35.705 / 64.172 / 83.268 |
| Level 6 | 44.719 / 60.673 / 62.084 | 44.101 / 57.734 / 58.300 |
| Level 6, turning | 52.307 / 70.766 / 77.673 | 51.750 / 65.594 / 68.840 |

The unmodified 128-frame native start passes the 25.80 FPS gate at
26.21 FPS, 38.15 ms mean and 38.66/77.91 ms p95/worst. Fixed-update
native burst means improve, but turning maxima rise from 77.925 to
79.163 ms on level 1 and 67.362 to 68.012 ms on level 6. All eight
captured indexed burst means improve; level-1 sound-on p95/worst rise
from 83.645/86.219 to 83.936/86.419 ms. All have zero audio underruns.
These measurements do not establish uniformly better pacing. The pool
view remains about 60.3 ms, large busy frames remain, and physical 486
timings are unmeasured.

The actual 4 MB 486 C oracle adds 8,320 complete movement comparisons
against the unchanged original substep worker: 2,753 clear proofs and
5,567 original paths. It compares every context, room and floorline byte,
including guards, and checks that the proof itself is read-only. Cases
cover room transitions, collisions, layers, touch flags, signed-word
limits, diagonal truncation, invalid/unterminated exit lists and inputs
that require the original loop. Real level-index functions are linked.
The existing 73,748 touch inputs, each called twice, 32,768 crossing
heights, 3,072 direct row-table comparisons and other raster cases pass.

All 512 native and 512 indexed release image/state pairs, 22 original
indexed captures and 128 model comparisons at 4 versus 16 MB with
32 KiB extra residency match. Native 4 MB level-1/4/15 and indexed
level-1/4 sound/mouse exercises, native real-time level-4, package/map/save
audits and Windows Release pass. Native text grows by 512 bytes to
1,191,448; data/BSS remain 22,016/260,608 bytes. No heap allocation,
BSS or lookup table is added. Level-4 free memory is 140 KiB after shared
assets and 44 KiB after loading, versus 144/44 KiB before this change.

Both EXEs and ZIPs are staged, preserving all 241 native and 238 indexed
non-EXE game files, including settings and saves. Both packages retain
231 assets and 238 archive entries. The native EXE SHA-256 is
`15bca377c0d2660463dfb2477c5f7c2daea8e6dc4ffd87e5c391ea3f49f939c2`;
the indexed EXE is
`6354f8bb6b793ff8b986f9ffdd1e51def5083b4fe2b91865c5ec5a757217205d`.
Evidence is in `build/dos/clear20-performance.json`,
`build/dos/clear20-validation.json`, `build/dos/clear20-staging.json`,
`build/dos-clear20-source/build/dos/pgo/model-check/report.json` and
`build/dos-clear20-trace/`. The native oracle log is under
`build/dos-clear20-source/build/dos-raster-regression/RASTER.LOG`.

### Retain clear particle proofs when touch flags already match

`348887e` extends the DOS clear-path proof to walls whose requested touch
bits are already present. ObjectMove.s ORs these bits into the floorline
word at byte offset 14; repeating that OR cannot change ordinary RAM. Such lines need only
the existing strict positive-cross margin for independently truncated
substeps. Lines missing any requested bit retain the full near-touch
clearance requirement. Signed-word bounds, collision rejection and the
original movement loop for unproved paths remain in place.

With fresh native compiler feedback, the matched busy barrel frame falls
from 94.175 to 90.217 ms. Update falls from 17.860 to 13.907 ms; rendering
remains about 69.4 ms and audio about 3.44 ms. The comparison uses
normal/486_slow, 40,000 fixed cycles, 4 MB, native 320x240, SB16/mouse and
muted host sound. All 64 golden images, simulation hashes and recorded
clock/latched-tick assertions match, with zero audio underruns.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds are below. Changed elapsed
times can select different subsequent animation states; the clock replay
above provides the matching-state comparison.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 40.206 / 61.691 / 69.653 | 40.030 / 58.093 / 66.564 |
| Level 1, turning | 35.705 / 64.172 / 83.268 | 35.594 / 64.172 / 80.578 |
| Level 6 | 44.101 / 57.734 / 58.300 | 44.569 / 57.051 / 58.300 |
| Level 6, turning | 51.750 / 65.594 / 68.840 | 51.717 / 65.192 / 68.839 |

Live level-6 mean increases despite its lower p95. The fixed-update native
level-1 turning burst also has a higher p95, 73.744 to 74.748 ms, while
its maximum falls from 79.163 to 75.673 ms. Indexed level-1 turning p95
rises from 85.648 to 86.717 ms while its maximum falls from 92.882 to
90.861 ms. All four indexed sound-on burst means improve, with zero
audio underruns. These are mixed pacing results. Large busy frames,
the roughly 60.3 ms pool view and physical 486 measurements remain open.
The unmodified 128-frame start retains 26.21 FPS and passes the 25.80 FPS
gate at 38.15 ms mean and 38.66/77.90 ms p95/worst.

The actual 4 MB 486 C oracle now compares 8,384 complete movements with
the unchanged original substep worker: 2,789 clear proofs and 5,595
original paths. Sixty-four new cases cover exact, extra, missing and
high-bit touch flags near one wall and room corners, at the exact diagonal
rounding margin and across a real wall. All context, room and floorline
bytes and guards match; proof queries remain read-only. Existing 73,748
twice-called touch inputs, 32,768 crossing heights, 3,072 direct row-table
comparisons and the remaining raster/arithmetic cases pass.

Further billboard trials were rejected. On the recorded 92-call raster
frame, 64 repetitions per call, short mask comparisons/copies, shared
copy coordinates, covered-edge trimming and merged empty/aliased source
groups all take longer than the 24.559 ms baseline. Avoiding redundant
coverage writes saves only about 0.063 ms of complete-frame rendering;
reusing projected vertical sizes increases its matched rendering bucket
from 70.176 to 70.227 ms. All trial pixels, masks and counts, and all
full-replay images/state hashes match. These renderer changes are absent
from the release. Trial evidence is in
`build/dos-bands21-trace/trial-validation.json`.

Fresh feedback completes 23 training runs, 22 original native capture
checks and the real-time 4 MB level-4 exercise. All 512 native and 512
indexed release image/state pairs, 22 original indexed captures and
128 model comparisons at 4 versus 16 MB with 32 KiB extra residency
match. Native level-1/4/15 and indexed level-1/4 4 MB sound/mouse exercises,
package/map/active saved-level payload audits and Windows Release pass.
Native text/data/BSS remain 1,191,448/22,016/260,608 bytes, with no added
allocation or lookup table. Level-4 free memory remains 140 KiB after
shared assets and 44 KiB after loading.

Both EXEs and ZIPs are staged, preserving all 241 native and 238 indexed
non-EXE game files, including settings and saves. Both packages retain
231 assets and 238 archive entries. The native EXE SHA-256 is
`adcc03c6f463e5612d50286e0cdb9451fd5476fa8de39e373097aed881ccc914`;
the indexed EXE is
`dc6e1e4e05b11a5e5a5a1f038092ba44dbc84eccc8ec87a49c4ad611584207f1`.
Evidence is in `build/dos/bands21-performance.json`,
`build/dos/bands21-validation.json`, `build/dos/bands21-staging.json`,
`build/dos-bands21-source/build/dos/pgo/model-check/report.json` and
`build/dos-bands21-trace/`. The native oracle log is under
`build/dos-bands21-source/build/dos-raster-regression/RASTER.LOG`.

### Reject positive integer walls before entering the collision worker

`9144831` puts the existing DOS signed-word side/touch proof directly in
the primary room and brute-force wall loops. Unshifted movers with negative
`awayfromwall` use zero wall offsets. When their exact relative
coordinates fit signed words, a positive cross proves that ObjectMove.s
checkwalls would reject the line. The shared word-side helper preserves
the original touch threshold and flag writes before continuing the scan.
Zero touch flags can also use the geometric proof. Unsigned subtraction
checks rejected wide inputs without adding signed overflow. Unproved
lines retain the original worker, steps, room transitions and bounce math.
The secondary wall pass retains its original traversal.

Fresh native compiler feedback reduces the matched busy barrel frame
from 90.217 to 86.992 ms. Update falls from 13.907 to 10.669 ms; rendering
remains about 69.4 ms and audio about 3.44 ms. The comparison uses
normal/486_slow, 40,000 fixed cycles, 4 MB, native 320x240, SB16/mouse and
muted host sound. All 64 golden images, simulation hashes and recorded
clock/latched-tick assertions match, with zero audio underruns.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds are below. Different elapsed
times can change later animation states; the clock replay above compares
the same busy state.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 40.030 / 58.093 / 66.564 | 39.884 / 56.664 / 64.744 |
| Level 1, turning | 35.594 / 64.172 / 80.578 | 35.491 / 63.983 / 75.021 |
| Level 6 | 44.569 / 57.051 / 58.300 | 44.593 / 56.859 / 58.341 |
| Level 6, turning | 51.717 / 65.192 / 68.839 | 51.714 / 65.156 / 68.881 |

Level-6 live maxima rise slightly, and its stationary mean also rises.
The fixed-update level-6 turning burst maximum increases from 67.731 to
68.189 ms despite lower mean/p95. All four indexed sound-on burst scenes
improve mean/p95/worst, with zero audio underruns. These results do not
establish uniformly better pacing. The unmodified 128-frame native start
passes the 25.80 FPS gate at 26.18 FPS, 38.19 ms mean and 38.70/77.91 ms
p95/worst, versus 26.21 FPS before. Large busy frames, the roughly 60.3 ms
pool view and physical 486 measurements remain open.

The actual 4 MB 486 oracle checks 73,876 touch inputs against the original
volatile wide division, each called twice, and checks the inline proof
against independent wide crosses, unchanged complete contexts and exact
flag writes. The 128 added inputs cover full-width zero-flag coordinates,
including INT32_MIN/MAX and word boundaries. Their random seed is restored
afterward so the established complete-movement corpus remains unchanged.
All 8,384 movements match the frozen pre-change scan/substep wrappers in
`tests/dos_movement_reference.h`: 2,789 bulk clear proofs and 5,595 original
paths. Every context, room and floorline byte and guard matches. The
reference wrappers are verified against committed `bd5f6ed` source, so
both sides cannot silently use the new primary-loop shortcut. Existing
32,768 crossing heights, 3,072 direct row-table comparisons and all other
arithmetic/raster cases pass.

Scoped clear-cell reuse was measured and rejected: a 128-unit grid reused
only eight of 47 moves in the busiest frame, saving about 0.106 ms in its
update bucket. Larger cells produced no reusable proofs in this replay.
Axis/monotonic margin shortcuts and replacing the crossing-height wide
divisions also gave negligible gains. All prototype images/state hashes
match. No cell cache or crossing-height change is shipped. Local evidence
is in `build/dos-cell22-trace/probe-opportunity.json`,
`build/dos-cell22-trace/reference-validation.json` and
`build/dos-cell22-trace/trial-validation.json`.

Fresh feedback completes 23 training runs, 22 original native captures
and the real-time 4 MB level-4 exercise. All 512 native and 512 indexed
release image/state pairs, 22 original indexed captures and 128 model
comparisons at 4 versus 16 MB with 32 KiB extra residency match. Native
level-1/4/15 and indexed level-1/4 4 MB sound/mouse exercises, package/map/
active saved-level payload audits and Windows Release pass. Native
text/data/BSS are 1,191,448/22,016/259,584 bytes. BSS reports 1,024 fewer
bytes with unchanged named storage sizes. No allocation or resident table
is added. Level-4 free memory is 144 KiB after shared assets and 44 KiB
after loading, versus 140/44 KiB before.

Both EXEs and ZIPs are staged, preserving all 241 native and 238 indexed
non-EXE game files, including settings and saves. Both packages retain
231 assets and 238 archive entries. The native EXE SHA-256 is
`c7e133594b9ac55b8371108edc6b5000352269f439bce008371bac2dd3b29929`;
the indexed EXE is
`2b783e6788bf62b3448b82dd2cb2cf9f4735d2a3bcd271474f0ca52f8579cf7c`.
Evidence is in `build/dos/cell22-performance.json`,
`build/dos/cell22-validation.json`, `build/dos/cell22-staging.json`,
`build/dos-cell22-source/build/dos/pgo/model-check/report.json` and
`build/dos-cell22-trace/`. The native oracle log is under
`build/dos-cell22-source/build/dos-raster-regression/RASTER.LOG`.

### Skip a proven redundant room scan

`8243206` skips ObjectMove.s FindRoom after a completed zero-extent primary
scan when every valid line passed the existing positive integer wall
proof. Those lines have strictly positive crosses at the unchanged new
position, so FindRoom would reject them again. Every call to the original
wall worker invalidates the proof. Each room rescan starts a new proof;
incomplete scans retain the original phase3 path, including the shared
200-iteration limit and room transitions. Nonzero extents retain the
secondary pass. Touch writes still occur in the primary proof.

Fresh native compiler feedback reduces the matched busy barrel frame
from 86.992 to 84.932 ms. Update falls from 10.669 to 8.544 ms; rendering
changes from 69.410 to 69.470 ms and audio from 3.440 to 3.446 ms. The
comparison uses normal/486_slow, 40,000 fixed cycles, 4 MB, native 320x240,
SB16/mouse and muted host sound. All 64 original images, simulation
hashes and clock/latched-tick assertions match, with zero audio underruns.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds are below; the clock replay
above fixes the busy state independently of elapsed-time changes.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.884 / 56.664 / 64.744 | 39.860 / 55.820 / 63.960 |
| Level 1, turning | 35.491 / 63.983 / 75.021 | 35.362 / 63.888 / 73.763 |
| Level 6 | 44.593 / 56.859 / 58.341 | 43.759 / 56.617 / 58.347 |
| Level 6, turning | 51.714 / 65.156 / 68.881 | 51.666 / 65.095 / 68.887 |

Both level-6 live worst frames rise by 0.006 ms. The fixed-update level-6
turning p95 rises from 65.672 to 65.948 ms while its maximum falls from
68.189 to 66.803 ms. All four indexed sound-on burst scenes improve
mean/p95/worst. The pool view remains about 60.314 ms. The unmodified
128-frame start passes the 25.80 FPS gate at 26.19 FPS, 38.18 ms mean and
38.69/77.91 ms p95/worst, versus 26.18 FPS before. Large busy frames,
renderer cost and physical 486 measurements remain open.

The actual 4 MB 486 C oracle now compares 8,384 direct scans against the
frozen `bd5f6ed` wrapper in `tests/dos_movement_reference.h`, in addition
to all 8,384 complete substeps. Sixteen targeted direct cases cover the
200-iteration transition, complete and unterminated lists, invalid/empty
exits, shifted inputs, nonzero extents and prior hits. Every context,
room and floorline byte and guard matches. The frozen wrappers remain
verified against their original commit. Existing 73,876 touch/inline
wall-proof cases, 32,768 crossing heights, 3,072 direct row-table cases
and all other raster/arithmetic cases pass. A broader connection-only
proof produced no further measured gain and was discarded.

Fresh feedback completes 23 training runs, 22 original native captures
and the real-time 4 MB level-4 exercise. All 512 native and 512 indexed
release image/state pairs, 22 original indexed captures and 128 model
comparisons at 4 versus 16 MB with 32 KiB extra residency match. Native
level-1/4/15 and indexed level-1/4 sound/mouse exercises, package/map/active
saved-level payload audits and Windows Release pass. Native text grows
by 512 bytes to 1,191,960; data/BSS remain 22,016/259,584 bytes. The change
adds no allocation or resident table. Level-4 free memory remains
144 KiB after shared assets and 44 KiB after loading.

A new local RSF3 fixture captures 92 current direct-row billboard calls
from the matched busy frame, preserving all 64 complete images and state
hashes. Its 32,163,228 bytes include incoming/outgoing pixels and masks,
stable source/batch identities and direct sampling parameters. Writing
that fixture inside drawing causes four capture-only audio underruns;
its timings and audio are excluded from release performance results.
Standalone replay of this new fixture remains pending. Renderer work
should use these current direct-row inputs rather than treating the old
table-row fixture as a measurement of the current path.

Both EXEs and ZIPs are staged, preserving all 241 native and 238 indexed
non-EXE game files, including settings and saves. Both packages retain
231 assets and 238 archive entries. The native EXE SHA-256 is
`1d6ca436851772522748216ad25d31420ac6729448cadb9c08023fc3dde6a69c`;
the indexed EXE is
`0d09d92d03204f17f22d4790912fc3f87a9478e8b2ff20efac52e1eb10213cc7`.
Evidence is in `build/dos/room23-performance.json`,
`build/dos/room23-validation.json`, `build/dos/room23-staging.json`,
`build/dos-room23-source/build/dos/pgo/model-check/report.json` and
`build/dos-room23-trace/`. The native oracle log is under
`build/dos-room23-source/build/dos-raster-regression/RASTER.LOG`.

### Share opaque masks across repeated billboard rows

`fa2417b` builds BitMapObj's opaque footprint once per repeated source-row
band. Each destination row subtracts its existing coverage from that
footprint, joins adjacent fresh runs across word boundaries and copies
only those runs. Matching prior mask words still reuse the exact copy
ranges and updates. Empty fresh words and rows avoid redundant writes.
Index-zero transparency, opaque black, painter ownership and closed-word
counts retain their existing meaning. The mask uses 40 bytes on the
already reserved stack; no allocation or resident lookup table is added.

The new RSF3 direct-row fixture now replays all 92 captured calls against
their full incoming/outgoing pixels, masks, open-word counts and visible/
drawn counts. Sixty-four repetitions of each incoming state reduce its
summed raster time from 24.041 to 21.916 ms, about 8.8%. The fixed-cycle
4 MB replay reads fixture data outside the timed kernel. Capture-file I/O
and its four capture-only audio underruns remain excluded. Separate
closed-row and footprint-prequery trials were slower and were discarded.
Three initially uncovered draws rise by at most 0.017 ms each; the large,
heavily overlapping calls account for the net gain.

Fresh native compiler feedback reduces the matched busy barrel frame
from 84.932 to 82.320 ms. Rendering falls from 69.470 to 66.862 ms; update
remains 8.544 ms and audio changes from 3.446 to 3.441 ms. Settings are
normal/486_slow, 40,000 fixed cycles, 4 MB, native 320x240, SB16/mouse and
muted host sound. All 64 original images, simulation hashes and recorded
clock/latched-tick assertions match, with zero audio underruns.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds are below.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.860 / 55.820 / 63.960 | 39.811 / 56.221 / 62.735 |
| Level 1, turning | 35.362 / 63.888 / 73.763 | 35.359 / 63.730 / 72.519 |
| Level 6 | 43.759 / 56.617 / 58.347 | 43.704 / 55.315 / 57.606 |
| Level 6, turning | 51.666 / 65.095 / 68.887 | 51.640 / 64.722 / 67.984 |

All four live worst frames fall; stationary level-1 p95 rises by 0.401 ms.
All four native fixed-update and indexed sound-on burst scenes improve
mean/p95/worst. Ordinary-clock changes can alter later animation states;
the matched clock replay above compares the same busy state. The pool
view remains 60.306 ms. The unmodified 128-frame start retains 26.19 FPS,
38.18 ms mean and 38.69 ms p95, passing the 25.80 FPS gate; its maximum
changes from 77.91 to 77.92 ms. Large busy frames, wall/floor costs, pool
rendering and physical 486 measurements remain open.

The 4 MB 486 native and indexed C oracles each add 384 independent
per-pixel/full-mask cases covering disjoint and same-word opaque spans,
160 fresh ranges, word joins, empty fresh rows, changing/outside coverage,
direct/table sampling, black and guards. The new cases also pass against
the frozen pre-change kernel. All existing raster, arithmetic, movement,
candidate-list and shot-pool oracles pass. Fresh feedback completes 23
training runs, 22 original native captures and the real-time 4 MB level-4
exercise. All 512 native and 512 indexed release image/state pairs, 22
original indexed captures and 128 model comparisons at 4 versus 16 MB
with 32 KiB extra residency match. Native level-1/4/15 and indexed
level-1/4 sound/mouse exercises, package/map/active saved-level payload
audits and Windows Release pass.

Native text grows by 1,024 bytes to 1,192,984; data/BSS remain
22,016/259,584 bytes. Measured level-4 free memory changes from 144/44 KiB
after shared assets/level loading to 140/40 KiB. Both EXEs and ZIPs are
staged, preserving all 241 native and 238 indexed non-EXE game files,
including settings and saves. Both packages retain 231 assets and 238
archive entries. Native EXE SHA-256:
`e6222549370c46c67fe79bc5214e94cbad42ad41225f23560d6320a90d2895db`;
indexed EXE:
`2460d4af838bcb7f82f2ff766fe075f9b5e6ca3df98fd488ef9525a328ce8303`.
Evidence is in `build/dos/rows24-performance.json`,
`build/dos/rows24-validation.json`, `build/dos/rows24-staging.json`,
`build/dos-rows24-source/build/dos/pgo/model-check/report.json` and
`build/dos-rows24-trace/`. Oracle logs are under
`build/dos-rows24-source/build/dos-raster-regression/`,
`build/dos-rows24-source/build/dos-raster-reference/` and
`build/dos-rows24-source/build/dos-indexed-raster-regression/`.

### Resolve horizontal water phase rows before sampling pixels

`474b4a5` resolves AB3DI.s texturedwater's phase row once per horizontal
segment when V is constant, U advances by at most one texel per pixel and
the span fits 320 pixels. The original packed 16-bit UV plus wateroff
addition can carry from the U byte into the V byte. Segments end at that
carry or U-byte wrap, retaining both exactly. A bounded endpoint product
proves spans that need no split before doing a division. Other walks use
the existing general sampling calculation.

Both paths share the original native Brighten colours, single-source
shortcut and rounded four-bit blend. No new allocation, lookup table,
colour approximation or animation change is introduced. The profile
attributes about 29.1 ms to water and 13.4 ms to walls in the pool view;
its floor bucket includes water. Fifteen matched probes reject packed
channel arithmetic and early source-equality checks, and select the
shared span implementation. The unchanged indexed translation unit
preprocesses to the same 294,021 bytes as the previous release.

Fresh compiler feedback produces the following native pool results.
Mean/p95/worst milliseconds cover frames 8-63 of 64 fixed updates at
normal/486_slow, 40,000 fixed cycles, 4 MB, 320x240 RGB565, SB16/mouse and
muted host sound. Detailed profiling and captures are disabled for timing;
frame 23 is written outside the timed update.

| Pool yaw | Before | After |
| --- | --- | --- |
| 0 | 60.305 / 61.639 / 61.820 | 55.492 / 56.948 / 57.192 |
| +1024 | 50.734 / 51.247 / 51.382 | 50.954 / 51.551 / 51.632 |
| -1024 | 51.873 / 52.363 / 52.527 | 52.101 / 52.617 / 52.798 |

The straight pool view improves by 4.813 ms, about 8%; angled means rise
by 0.220/0.228 ms. Other fixed-update means change by at most about
0.05 ms. The matched busy barrel replay changes from 82.336 to 82.348 ms,
with update fixed at 8.544 ms and rendering 66.874 to 66.888 ms. All 64
original images, state hashes and clock/latched-tick assertions match,
with zero audio underruns.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds are below.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.821 / 56.234 / 62.747 | 39.442 / 58.021 / 62.121 |
| Level 1, turning | 35.362 / 63.746 / 72.531 | 35.040 / 65.721 / 72.000 |
| Level 6 | 43.679 / 55.297 / 57.591 | 43.661 / 55.274 / 57.573 |
| Level 6, turning | 51.665 / 64.706 / 67.967 | 51.661 / 64.642 / 67.618 |

All four live means and maxima fall, but both level-1 p95 values rise by
about 1.8-2.0 ms. Elapsed-time changes can alter later animation states;
the clock replay compares the same busy state. Pacing remains mixed.
The unmodified 128-frame start retains 26.19 FPS, 38.18 ms mean and
38.69/77.92 ms p95/worst, passing the 25.80 FPS gate. Large busy frames,
angled-water overhead, wall costs and physical 486 measurements remain
open.

The actual 4 MB 486 C oracle adds 2,048 independent per-pixel cases for
U-byte/V-row/word carries, step boundaries, zero steps, source overlap,
clipping, alpha symmetry, single-source rounding and guards. Counts
321/322 check the general path outside the optimized width bound. The
new cases also pass with the frozen previous kernel. Existing 5,632
colours, all 65,536 native inputs and alpha/colour pairs, 768 water spans
and the complete raster/arithmetic/movement oracles pass.

Fresh feedback completes 23 training runs, 22 original native captures
and the real-time 4 MB level-4 exercise. All 512 standard release image/
state pairs, 128 extra angled-pool pairs and 128 model comparisons at
4 versus 16 MB with 32 KiB extra residency match. Native level-1/4/15
sound/mouse exercises, package/map/active saved-level payload audits and
Windows Release pass. Release probes report zero audio underruns.

Native text grows by 512 bytes to 1,193,496; data/BSS remain
22,016/259,584 bytes. Level-4 free memory remains 140 KiB after shared
assets and 40 KiB after loading. The native EXE and ZIP are staged,
preserving 241 other native game files and all 239 indexed game files,
including settings and saves. The indexed EXE/ZIP retain their previous
hashes. Both packages retain 231 assets and 238 archive entries.
Native EXE SHA-256:
`3a0538ddcb16f37b725a7c720c8b9fd6ef62d8b1106605c844b99324fb44d0b7`.
Evidence is in `build/dos/pool25-performance.json`,
`build/dos/pool25-validation.json`, `build/dos/pool25-staging.json`,
`build/dos-pool25-source/build/dos/pgo/model-check/report.json` and
`build/dos-pool25-trace/`. Current and frozen-kernel oracle logs are under
`build/dos-pool25-source/build/dos-raster-regression/` and
`build/dos-pool25-source/build/dos-raster-reference/`.

### Extract billboard coverage runs with fewer word operations

`a9c01fa` finds each fresh BitMapObj coverage run by adding its lowest set
bit. That unsigned addition clears the run and carries to its end; a zero
result identifies a run ending at bit 32. This removes the variable masks
previously constructed to clear each run. Sprite column descriptors also
use one unaligned-safe word load and the 486 BSWAP instruction to read the
original big-endian PTR entry. Both native and indexed drawing retain
source-index-zero transparency, opaque black and existing pixel ownership.
No allocation, lookup table or asset-format change is introduced.

The current 92-call RSF3 busy-frame fixture falls from 21.916 to 21.689 ms,
about 1%. Each call runs 64 times with input-file I/O outside the timed
kernel; all pixels, coverage masks, open-word counts and visible/drawn
counts match. Hoisting copied-pixel counts and copying repeated bands in
span order were slower and were discarded.

Fresh native compiler feedback reduces the matched busy frame from
82.348 to 82.147 ms. Rendering falls from 66.888 to 66.688 ms; update
remains 8.544 ms and audio remains 3.443 ms. All 64 original images,
simulation hashes and recorded clock/latched-tick assertions match, with
zero audio underruns. Settings are normal/486_slow, 40,000 fixed cycles,
4 MB, native 320x240, SB16/mouse and muted host sound.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds are below.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.442 / 58.021 / 62.121 | 39.511 / 57.193 / 62.802 |
| Level 1, turning | 35.040 / 65.721 / 72.000 | 35.010 / 65.581 / 71.777 |
| Level 6 | 43.661 / 55.274 / 57.573 | 43.604 / 55.193 / 57.496 |
| Level 6, turning | 51.661 / 64.642 / 67.618 | 51.653 / 64.615 / 67.558 |

All four live p95 values fall, but stationary level-1 mean/worst rise by
0.069/0.681 ms. Elapsed-time changes can alter later animation states;
the clock replay compares the same busy state. All eight native fixed-
update scenes and all four indexed sound-on burst scenes improve mean,
p95 and worst time. The pool view changes from 55.492 to 55.457 ms. The
unmodified 128-frame native start passes the 25.80 FPS gate at 26.20 FPS,
38.17 ms mean and 38.68/77.90 ms p95/worst, versus 26.19 FPS before.
These are modest gains; large busy frames, overall pacing and physical
486 measurements remain open.

The independent pixel oracle adds 2,048 cases per pixel format. It covers
all 528 contiguous word gaps, arbitrary multi-run masks, unaligned PTRs,
single/repeated rows, cutouts, black, complete masks/counts and guards.
The new cases also pass against the frozen previous kernel in both
formats. Existing sprite, wall, floor, water, arithmetic, movement and
object-selection checks pass in their respective suites.

Fresh feedback completes 23 training runs, 22 original native captures
and the real-time 4 MB level-4 exercise. All 512 native and 512 indexed
release image/state pairs, 22 original indexed captures and 128 model
comparisons at 4 versus 16 MB with 32 KiB extra residency match. Native
level-1/4/15 and indexed level-1/4 sound/mouse exercises, package/map/active
saved-level payload audits and Windows Release pass. Release probes
report zero audio underruns.

Separate wall investigations retain the existing renderer. Buffered
column groups, separate projection/drawing passes and per-wall height
quotient reuse were slower in all three measured scenes. Row-copy and
independent-load scheduling trials gave negligible or negative gains.
Depth probes found no repeated depth in the starting/pool views and
less than 30% reuse in the burst view. All diagnostic image/state checks
match; instrumented and capture-file I/O timings are excluded from the
release results above.

Native text grows by 512 bytes to 1,194,008; data/BSS remain
22,016/259,584 bytes. Level-4 free memory remains 140 KiB after shared
assets and 40 KiB after loading. Both EXEs and ZIPs are staged, preserving
all 241 native and 238 indexed non-EXE game files, including settings and
saves. Both packages retain 231 assets and 238 archive entries.
Native EXE SHA-256:
`c1afac328a4f9e0a7eb282f86880e8af05c26e946aca1b0048ab89b8b1c42f69`;
indexed EXE:
`832fb014b6d1da85c2c2fdb87374f1e5a2a122efddbf90fa9ed30e236bf47708`.
Evidence is in `build/dos/wall26-performance.json`,
`build/dos/wall26-validation.json`, `build/dos/wall26-staging.json`,
`build/dos-wall26-source/build/dos/pgo/model-check/report.json` and
`build/dos-wall26-trace/`. Current/frozen native and indexed oracle logs
are under `build/dos-wall26-source/build/` in their raster regression and
reference directories.

### Keep native billboard range copies in 486 registers

`0735829` copies BitMapObj's recorded spans with source, destination,
count and list position held in registers. This avoids rebuilding those
values in C for every span of a repeated row. Native copies also use
SHR's carry to select the final odd word after MOVS, which preserves that
flag. Pixel ownership, masks, open-word counts and visible/drawn totals
remain exact. The change adds no allocation or lookup table.

The current 92-call RSF3 fixture falls from 21.689 to 20.957 ms, about
3.4%. Tail handling alone gives 21.186 ms; the span-list loop alone gives
21.123 ms. Every call runs 64 times with input I/O outside the timed
kernel, checking complete pixels, masks, open-word counts and tallies.
The fixture contains 3,326 copies totalling 85,902 pixels. Only 146 copies
are one pixel long, so a previously rejected short-copy branch was not
retried. Coverage prechecks, flags for source groups covered on every row,
and deferring the first row's copies were slower. History subset checks
found no additional hits. These trials are absent from the release.

Fresh compiler feedback reduces the matched busy frame from 82.147 to
81.715 ms. Rendering falls from 66.688 to 66.257 ms; update remains
8.544 ms and audio changes from 3.443 to 3.442 ms. All 64 original images,
simulation hashes and recorded clock/latched-tick assertions match, with
zero audio underruns. Settings are normal/486_slow, 40,000 fixed cycles,
4 MB, native 320x240, SB16/mouse and muted host sound.

Ordinary-clock barrel probes use 64 frames, eight warmup frames and no
capture writes. Mean/p95/worst milliseconds are below.

| Live barrel scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.511 / 57.193 / 62.802 | 39.507 / 56.900 / 62.388 |
| Level 1, turning | 35.010 / 65.581 / 71.777 | 35.012 / 65.390 / 71.426 |
| Level 6 | 43.604 / 55.193 / 57.496 | 43.587 / 55.004 / 57.307 |
| Level 6, turning | 51.653 / 64.615 / 67.558 | 51.638 / 64.445 / 67.434 |

All four live p95/worst values fall; turning level-1 mean rises by
0.002 ms. All four fixed-update burst scenes improve mean/p95/worst.
The fixed-update starting view rises by 0.004/0.003/0.002 ms; pool mean
is 55.456 ms and its maximum rises by 0.002 ms. The unmodified 128-frame
start retains 26.20 FPS, 38.17 ms mean and 38.68/77.90 ms p95/worst,
passing the 25.80 FPS gate. Large busy frames, pool rendering, overall
consistency and physical 486 measurements remain open.

The independent pixel oracle adds 1,280 cases per pixel format covering
every copy width 1..320, both dword alignments, black, ordinary painter
and repeated-band copies, complete masks/counts and guards. These cases
also pass with the frozen previous kernel. Existing 160-range, fresh-mask,
sprite, wall, floor, water, arithmetic, movement and object-selection
checks pass in their respective suites.

Fresh feedback completes 23 training runs, 22 original native captures
and the real-time 4 MB level-4 exercise. All 512 native release image/state
pairs and 128 model comparisons at 4 versus 16 MB with 32 KiB extra
residency match. Native level-1/4/15 sound/mouse exercises, package/map/
active saved-level payload audits and Windows Release pass. Release
probes report zero audio underruns. The indexed translation unit remains
the same 293,954 preprocessed bytes, so its verified wall26 EXE/ZIP and
capture corpus are retained.

Native text/data/BSS remain 1,194,008/22,016/259,584 bytes. Level-4 free
memory remains 140 KiB after shared assets and 40 KiB after loading.
Staging updates the native EXE/ZIP while preserving all 241 other native
game files and all 239 indexed game files, including settings and saves.
Both packages retain 231 assets and 238 archive entries. Native EXE SHA-256:
`ec9fbd684a1060165ff6755bb3083c5eef33b8abfb894b70fbf3af6810b8b782`.
Evidence is in `build/dos/bprep27-performance.json`,
`build/dos/bprep27-validation.json`, `build/dos/bprep27-staging.json`,
`build/dos-bprep27-source/build/dos/pgo/model-check/report.json` and
`build/dos-bprep27-trace/`. Current/frozen native and indexed oracle logs
are under `build/dos-bprep27-source/build/` in their raster regression and
reference directories.

### Keep horizontal water sampling separate from segmentation

`b103a6e` keeps the selected water phase row's six integer coordinate bits
at the top of a 32-bit accumulator. Unsigned overflow supplies the exact
modulo-64 wrap, removing the pixel loop's offset addition and mask. A separate
native horizontal row function keeps its sampling state independent of the
caller's U-byte carry segmentation. AB3DI.s `texturedwater` addressing, the
existing interpolation and RGB565 output remain exact. No lookup bank or
allocation is added.

The final feedback build, compared with the staged bprep27 engine at
normal/486_slow, fixed 40,000 cycles, 4 MB, 320x240 RGB565, SB16/mouse and
muted host audio, gives these mean / p95 / maximum times in milliseconds:

| Level-1 pool yaw | Before | After |
| --- | --- | --- |
| 0 | 55.455 / 56.910 / 57.155 | 54.722 / 56.236 / 56.489 |
| +1024 | 50.923 / 51.523 / 51.600 | 50.979 / 51.566 / 51.645 |
| -1024 | 52.081 / 52.597 / 52.779 | 52.140 / 52.647 / 52.824 |

The straight pool view improves about 1.3%; angled means increase by
0.056/0.059 ms. This is a view-dependent gain. The real-time 128-frame
starting-view check remains 26.20 FPS, 38.17 ms mean, with p95/max changing
38.68/77.90 to 38.67/77.90 ms; the 25.8 FPS gate passes.

Live explosion runs retain practically the same pacing:

| Scene | Before mean / p95 / maximum | After mean / p95 / maximum |
| --- | --- | --- |
| Level 1 | 39.507 / 56.900 / 62.388 | 39.504 / 56.896 / 62.385 |
| Level 1, turning | 35.012 / 65.390 / 71.426 | 35.010 / 65.387 / 71.423 |
| Level 6 | 43.587 / 55.004 / 57.307 | 43.594 / 54.998 / 57.303 |
| Level 6, turning | 51.638 / 64.445 / 67.434 | 51.634 / 64.442 / 67.429 |

The matched original-clock busy frame changes 81.715 to 81.713 ms, with
render 66.257 to 66.253 ms, update 8.544 ms and audio 3.442 ms. Dense
billboard/explosion pacing remains open; physical 486 performance is unmeasured.

Fresh feedback trains all 23 scenarios at 16 MB and matches all 22 ordinary 4 MB
captures, then passes the real-time level-4 sound/mouse exercise. Eight
matched scenes preserve 512 complete images and simulation hashes; the
additional angled pool views preserve another 128. All 64 original-clock
images, simulation hashes and latched-clock assertions match. Both barrel
scenes retain all 128 images at 4 versus 16 MB with the extra 32 KiB residency
allocation. Native level-1/4/15 exercises, map captures and all active saved
level/map payloads pass. The existing native raster oracle passes, including
2,048 water carry/alias/wrap spans and 65,536 alpha/colour pairs. Windows
Release also builds. All sound-enabled checks report zero underruns.

Two simpler water changes were rejected after full feedback builds. Folding
only the offset once improved the isolated O3 test, but raised the final pool
mean from 55.456 to 56.640 ms. `1946401` was reverted by `34a8422`; its binary
was never staged. Using the high-six-bit accumulator without the separate row
function still took 56.163 ms. Their linked disassembly shows the coordinate
spilling to the stack, while the older single-source loop kept it in ECX.

Further billboard trials also retain the prior kernel. The exact 92-call,
64-repeat replay takes 20.956852 ms. Four/eight/combined direct-store fill
loops take 21.873952/21.117151/21.838648 ms; a one-span coverage path takes
21.402877 ms. A specialized one-word mask loop saves only 0.034100 ms,
and combining it with the span path takes 21.341250 ms. None was selected.
The peak frame already batches 92 bitmap row calls and 85,902 written pixels;
only four calls and 1,160 pixels are outside batching. Leading transparent
source margins skip zero of 623 positive source-row bands in that replay.
Extra mixed-pass machinery and preconverted leading-margin metadata therefore
have little opportunity in this captured view. Instrumented decode timing
and counter-logging frame times are excluded from performance claims.

Indexed raster preprocessing remains byte-identical: 293,954 bytes, SHA-256
`db80865a3b042bc38d092701d4a2ad43bbbb07760cf93199742d0ac44a764401`.
Its previously verified wall26 executable, package and captures are retained.
Native text/data/BSS remain 1,194,008/22,016/259,584 bytes; level-4 free memory
remains 140 KiB after shared assets and 40 KiB after loading. Staging preserves
all 241 other native game files and all 239 indexed game files, including
settings and saves. Both packages retain 231 assets and 238 archive entries.

Native EXE SHA-256:
`492fc66d9f60e6c91a2fb37ad5a2e3225ba046c4313ce3c71a7eb7dda85b42fc`.
Native ZIP SHA-256:
`fb887c0dbfa27d372a90f5289572620146c9a05c3e432c79e74b67afac41ffbe`.
Evidence is in `build/dos/water30-performance.json`,
`build/dos/water30-validation.json`, `build/dos/water30-staging.json`,
`build/dos-water30-source/build/dos/pgo/model-check/report.json`, and
`build/dos-water30-trace/`. Rejected trial evidence is retained under
`build/dos-decode28-trace/` and `build/dos-water29-trace/`.

### Train the repeated-row billboard paths

`2c94a57` adds four 64-frame, authored barrel replays to the compiler-feedback
build: levels 1 and 6, stationary and turning. The shared
`tests/dos_model_scene.c` fixture invokes `object_handle_barrel` and advances
the real game loop. Its training-only definition omits per-frame capture
writes; the ordinary pixel oracle retains them. Engine function identities
and source/control-flow checksums must match before counters are accepted.
The production-main profile is checked byte-for-byte and preserved.

The previous 23 training runs never entered `sprite_batch_rows`: all 27
instrumented edges were zero. The additional replays exercise all 27;
`dos_raster_sprite_rows` rises from 22/84 to 53/84 nonzero recorded edges.
These are compiler counters, not timings or a replacement for the pixel
oracle. Only `src/platform/dos/raster_dos.c` receives the additional
feedback. Other translation units retain the ordinary level/turn/save
profiles. Native profile-use raster builds also disable called-once
inlining, loop unrolling and peeling, keeping large helpers separate and
avoiding excess register use on the 486. Ordinary and indexed builds retain
their previous options. No fixture or compiler counter enters the package.

The fresh build uses normal/486_slow, fixed 40,000 cycles, 4 MB, native
320x240 RGB565, SB16/mouse and muted host sound for release measurements.
The matched original-clock explosion peak falls from 81.713 to 81.113 ms;
rendering changes 66.253 to 65.814 ms, update 8.544 to 8.540 ms, and audio
3.442 to 3.289 ms. Replay p95 falls from 63.417 to 62.810 ms. All 64
original images, simulation hashes and latched-clock assertions match.

Live explosion measurements, mean / p95 / maximum milliseconds:

| Scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.504 / 56.896 / 62.385 | 39.789 / 55.862 / 61.660 |
| Level 1, turning | 35.010 / 65.387 / 71.423 | 35.371 / 63.512 / 71.276 |
| Level 6 | 43.594 / 54.998 / 57.303 | 43.558 / 54.838 / 57.122 |
| Level 6, turning | 51.634 / 64.442 / 67.429 | 51.583 / 64.299 / 67.179 |

All four live p95/maximum values fall. Level-1 means rise by 0.285/0.361 ms,
so this is a pacing tradeoff. The fixed-20-ms, stationary level-1 burst
also has a higher p95, 60.487 to 61.991 ms, while mean/maximum fall
45.278/62.752 to 45.205/62.198 ms. The straight pool view changes
54.723/56.224/56.489 to 54.696/56.210/56.476 ms. Angled pool means fall
0.029/0.017 ms; the negative-yaw p95 rises 0.061 ms. The real-time
128-frame starting check changes 26.20 to 26.23 FPS and 38.17 to 38.12 ms
mean, with p95/maximum 38.67/77.90 to 38.62/78.02 ms. The 25.8 FPS gate
passes. Large busy frames and physical 486 measurements remain open.

Other feedback choices were rejected. Feeding all engine units plus three
pool replays improved the matched explosion peak to 80.284 ms but raised
pool mean from 54.723 to 56.814 ms. Barrel-only feedback for all units,
raster-only feedback without the selected options, and combined renderer/
raster feedback each worsened at least one live maximum. A single barrel
replay, called-once inlining disabled without new feedback, and keeping
unrolling enabled also failed to improve all four live p95/maximum pairs.
Their complete measurements are retained in the local trial records.

Fresh training completes 23 ordinary plus four scene runs at 16 MB, then
matches all 22 ordinary 4 MB captures and passes the real-time level-4
sound/mouse exercise. Eight release comparisons preserve 512 full images
and simulation hashes; angled pool views preserve another 128. All 128
model images match at 4 versus 16 MB with 32 KiB extra residency. Native
level-1/4/15 exercises, map captures and all active saved-level/map bytes
pass. The actual profile-use raster, palette, level and object-query
objects also pass the complete independent native raster/arithmetic/
movement oracle, including copy alignments, masks, cutouts, packed source
words, water blending and all boundary cases. Sound-enabled release
checks report zero underruns.

Native text/data/BSS are 1,194,520/22,016/259,584 bytes: 512 bytes more
text and unchanged BSS. Level-4 free memory remains 140 KiB after shared
assets and 40 KiB after loading. Indexed preprocessing remains the same
293,954 bytes and SHA-256
`db80865a3b042bc38d092701d4a2ad43bbbb07760cf93199742d0ac44a764401`;
the verified wall26 indexed package is retained. Staging preserves 241
other native game files and all 239 indexed game files, including settings
and saves. Packages retain 231 assets and 238 archive entries.

Native EXE SHA-256:
`cfc6a8b1b413431c926b017eda06efc4ea6c136bd6b4d41f28f3d657f9e00f40`.
Native ZIP SHA-256:
`900cf2573bd5bfcb0d2477235edc5fe162371c4cffb4afb3f8d732a3b0d5c646`.
Evidence is in `build/dos/training31-performance.json`,
`build/dos/training31-validation.json`, `build/dos/training31-staging.json`,
`build/dos-training31-source/build/dos/pgo/report.json`,
`build/dos-training31-source/build/dos/pgo/scene-training/report.json`,
`build/dos-training31-release/optimized-oracle.log` and
`build/dos-training31-trace/`.

### Further billboard mask and copy trials

The next trials retain the staged training31 engine. On the immutable
92-call explosion raster capture, 64 repetitions per call at normal/486_slow,
fixed 40,000 cycles and 4 MB, lightweight full-row identity tags increase
time from 21.410118 to 21.925888 ms. Tags propagate only from preceding
verified calls; captured rows are never deduplicated to seed them. Complete
pixels, coverage masks, open-word counts and visible/drawn totals match.
Folding the original-mask snapshot into the fresh-bit loop also loses,
at 21.452481 ms. Neither change enters production.

A separate native copier trial sums the first row's fresh pixels once and
reuses that total for subsequent identical range lists. This frees the
assembly copier's accumulator register and improves the raw capture to
21.329255 ms. Fresh feedback completes all 27 training runs, matches all
22 original 4 MB captures and passes the real-time level-4 sound/mouse
exercise. The actual optimized objects pass the complete independent
raster/arithmetic/movement oracle. Indexed preprocessing remains identical.

The fresh engine's matched original-clock peak changes only 81.113 to
81.082 ms; frame-10 rendering changes 65.814 to 65.783 ms. All 64 original
images, simulation hashes and latched-clock assertions remain exact.
Live barrel measurements, mean / p95 / maximum milliseconds:

| Scene | Staged engine | Copier trial |
| --- | --- | --- |
| Level 1 | 39.789 / 55.862 / 61.660 | 39.795 / 55.996 / 61.616 |
| Level 1, turning | 35.371 / 63.512 / 71.276 | 35.371 / 63.468 / 71.389 |
| Level 6 | 43.558 / 54.838 / 57.122 | 43.557 / 54.821 / 57.125 |
| Level 6, turning | 51.583 / 64.299 / 67.179 | 51.572 / 64.279 / 67.157 |

The negligible matched gain and worse level-1 tails do not justify retaining
the copier change. All runtime edits are discarded; native/indexed EXEs,
archives, settings and saves retain the previous verified versions. The full
release suite and staging are deliberately not run for this rejected trial.
Large busy frames and physical 486 measurements remain open.

Evidence is retained in `build/dos/copy32-development.json`,
`build/dos-mask32-trace/` and `build/dos-copy32-release/`.
The exact rejected production candidate is preserved separately as
`build/dos-mask32-trace/raster-uncounted-frozen.c`; the experimental worktree
has been restored to the staged renderer source.

### Reuse unobscured native billboard spans

`cac067f` lets `sprite_batch_rows` reuse BitMapObj's existing opaque spans
when none of those pixels has been claimed by an earlier billboard. It
updates coverage and closed-word counts directly, then copies rows whose
prior mask words match. Coverage outside the opaque spans remains intact.
Partially obscured rows retain the existing fresh-bit range reconstruction.
The additional path is native RGB565 only and allocates no memory or table.

The immutable 92-call explosion capture identifies 117 unobscured templates
out of 665, covering 866 rows. At normal/486_slow, fixed 40,000 cycles and
4 MB, 64 repetitions per call improve 21.410118 to 21.200201 ms, about 1%.
Every pixel, full coverage mask, open-word count and visible/drawn total
matches. Hoisting the first-row copy takes 21.242434 ms; sharing the ordinary
range-recording loop takes 21.279074 ms. Those variants are not retained.

The fresh compiler-feedback build uses the same 27 training scenarios.
Release comparisons use normal/486_slow, fixed 40,000 cycles, 4 MB, native
320x240 RGB565, SB16/mouse and muted host sound. The matched original-clock
explosion peak falls from 81.113 to 80.978 ms, p95 from 62.810 to 62.663 ms,
and frame-10 rendering from 65.814 to 65.681 ms. All 64 original images,
simulation hashes and latched-clock assertions remain exact.

Live barrel measurements, mean / p95 / maximum milliseconds:

| Scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.789 / 55.862 / 61.660 | 39.693 / 55.724 / 61.375 |
| Level 1, turning | 35.371 / 63.512 / 71.276 | 35.424 / 63.292 / 71.352 |
| Level 6 | 43.558 / 54.838 / 57.122 | 43.526 / 54.539 / 56.920 |
| Level 6, turning | 51.583 / 64.299 / 67.179 | 51.561 / 64.088 / 67.132 |

All four live p95 values fall, as do three maxima. Level-1 turning mean
and maximum rise by 0.053 and 0.076 ms. This is an incremental pacing
tradeoff. Fixed-update burst p95 values also fall in all four scenes;
level-6 turning mean rises 0.006 ms. The fixed starting view rises
38.426 to 38.475 ms mean; the straight pool rises 54.696 to 54.708 ms.
Angled pool means fall 0.022/0.023 ms, with lower p95 and maxima. The real-time
128-frame starting check changes 26.23 to 26.21 FPS, 38.12 to 38.15 ms mean,
and 38.62 to 38.66 ms p95; maximum remains 78.02 ms. The 25.8 FPS gate passes.
Large busy frames and physical 486 measurements remain open.

Fresh training matches all 22 original 4 MB captures and passes the real-time
level-4 sound/mouse exercise. Release comparisons preserve 512 full images
and simulation hashes, plus 128 angled pool images. All 128 model replays
match at 4 versus 16 MB with 32 KiB extra residency. The actual optimized
raster/arithmetic/movement oracle passes, including complete guarded masks,
outside coverage, disjoint cutouts, opaque black, all 1..320 copy widths,
fresh-bit runs, water carries and complete movement comparisons. Native
level-1/4/15 exercises, map captures and all active level/map bytes in the
level-1/4 saves pass. Sound-enabled release checks report zero underruns.

Native text/data/BSS are 1,195,544/22,016/259,584 bytes: 1,024 extra text
bytes and unchanged BSS. Level-4 free memory remains 140 KiB after shared
assets and 40 KiB after loading. Indexed preprocessing remains the same
293,954 bytes and SHA-256
`db80865a3b042bc38d092701d4a2ad43bbbb07760cf93199742d0ac44a764401`;
the verified wall26 indexed package is retained. Staging preserves 241 other
native game files and all 239 indexed game files, including settings/saves.
Both packages retain 231 assets and 238 archive entries.

Native EXE SHA-256:
`1fa48e5e243b811dd251ab5cad679c799495fa4ba86a321c87a7b50a40c0abe0`.
Native ZIP SHA-256:
`66811b2e83f9d61589bbc84f28e1b53ecb9cccb03360363b8c71d93afdbac935`.
Evidence is in `build/dos/spans33-performance.json`,
`build/dos/spans33-validation.json`, `build/dos/spans33-staging.json`,
`build/dos-spans33-source/build/dos/pgo/report.json`,
`build/dos-spans33-release/` and `build/dos-spans33-trace/`.

### Precomputed source-row occupancy experiment

`15a1b5f` on `codex/dos-alpha34` is an experimental implementation, not part
of the staged release. It derives conservative index-zero row masks from
the original renderer frame arrays and WAD/PTR bytes. Its 71 sparse recipe
keys and two bank descriptors occupy 876 bytes. Rows beyond the 64-row hint
capacity and other source recipes retain ordinary sampling. Existing startup
texel removals only make the original occupancy masks more conservative.

The 92-call explosion capture contains 600 decoded bands. Whole-source
transparency accounts for 56 bands and 510 screen rows; simple top/bottom
bounds cover only 28 of those bands. Ideal masks supplied outside the timed
draw reduce the matched raster replay from 21.199664 to 20.614346 ms.
Timing the catalog lookup gives 21.200175 to 20.848410 ms. All pixels,
coverage/open-word masks and visible/drawn totals remain exact. These are
prototype raster measurements, not full-engine performance.

Fresh feedback trains 23 ordinary plus four barrel scenarios, contributing
the barrel counters only to the raster and new alpha lookup units. All 22
original captures and the real-time 4 MB level-4 sound/mouse exercise pass.
The optimized-object oracle also verifies 77 source recipes, 154 guarded
painter/batch images and 1,546 empty source rows, including opaque black,
repeated bands, unknown keys and source rows outside the hint capacity.
All 64 original-clock images, game-state hashes and clock assertions match.

The complete matched replay does not retain the raster gain: peak changes
80.978 to 80.980 ms, rendering 65.681 to 65.683 ms, and p95 62.663 to
62.999 ms. Live barrel measurements, mean / p95 / maximum milliseconds:

| Scene | Staged engine | Experimental hints |
| --- | --- | --- |
| Level 1 | 39.693 / 55.724 / 61.375 | 39.646 / 54.982 / 61.711 |
| Level 1, turning | 35.424 / 63.292 / 71.352 | 35.427 / 63.573 / 70.964 |
| Level 6 | 43.526 / 54.539 / 56.920 | 43.544 / 54.416 / 56.739 |
| Level 6, turning | 51.561 / 64.088 / 67.132 | 51.570 / 63.954 / 67.219 |

A separate diagnostic confirms 616 calls receive hints and 1,059 bands are
skipped across the original replay, with all 64 original images/state hashes
preserved. Those counters verify use, not release timing. Native text grows
1,536 bytes to 1,197,080; data/BSS remain 22,016/259,584. At 4 MB, level-4
free memory falls from 140/40 KiB after shared assets/loading to 136/36 KiB.
Indexed raster preprocessing remains identical.

The mixed pacing and additional memory do not justify staging this version.
The full release suite is not run after this filter; native/indexed packages
retain the verified spans33 versions. Evidence and the frozen source hashes
are in `build/dos/alpha34-development.json`, `build/dos-alpha34-trace/`,
`build/dos-alpha34-release/` and the experimental branch.

### Bind preconverted row masks to loaded sprite banks

`c5ebf37` precomputes conservative row occupancy for the alien/gib and
explosion source recipes from the existing renderer frame arrays and original
WAD/PTR bytes. A clear bit proves the entire source row transparent, allowing
`sprite_rows` to skip its decode/fill work. Source index zero defines the
cutout; black palette entries remain opaque. The 71 sparse keys, 64-row masks
and two bank descriptors occupy 876 bytes. Other recipes and higher source
rows retain the existing sampler. No packed sprite words or palettes change.

`io_load_objects` resets bindings before freeing the old banks and binds each
new bank after the existing texel removals. The DOS raster matches the loaded
buffer identities and sizes, then resolves a local hint after whole-rectangle
coverage and exact-repeat rejects. The main renderer and `DosSpriteRows`
layout remain unchanged. Bindings use 32 bytes; no per-frame allocation or
additional frame buffer is introduced.

At normal/486_slow, fixed 40,000 cycles and 4 MB, the immutable 92-call raster
replay improves from 21.200201 to 20.723193 ms, about 2.25%, with 64 repetitions
per call. All pixels, full coverage/open-word masks and visible/drawn totals
match. The real source lookup is timed; bank binding occurs outside the draw.

Fresh feedback trains all 27 scenarios, contributing the four barrel replays
only to the native raster and alpha lookup units. Other units retain the 23
ordinary profiles, including byte-identical production-main feedback.
Release measurements use normal/486_slow, fixed 40,000 cycles, 4 MB, native
320x240 RGB565, SB16/mouse and muted host sound.

The matched original-clock explosion peak falls from 80.978 to 80.694 ms,
with rendering 65.681 to 65.397 ms. Replay mean falls 33.992 to 33.968 ms;
p95 changes 62.663 to 62.665 ms. All 64 original images, simulation hashes
and latched-clock assertions remain exact.

Live barrel measurements, mean / p95 / maximum milliseconds:

| Scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.693 / 55.724 / 61.375 | 39.605 / 54.645 / 61.238 |
| Level 1, turning | 35.424 / 63.292 / 71.352 | 35.416 / 63.250 / 70.952 |
| Level 6 | 43.526 / 54.539 / 56.920 | 43.497 / 54.366 / 56.684 |
| Level 6, turning | 51.561 / 64.088 / 67.132 | 51.554 / 63.904 / 67.154 |

All four live means and p95 values fall. Three maxima also fall; level-6
turning maximum rises 0.022 ms. The stationary level-1 p95 improves 1.079 ms.
Fixed-update burst means and p95 values fall in all four scenes, while
level-6 turning maximum rises 0.017 ms. Ordinary near-barrel/turning means
rise 0.019/0.008 ms; the straight pool falls 0.005 ms. Angled pool means rise
0.001/0.005 ms with small mixed tail changes. The real-time 128-frame start
changes 26.21 to 26.19 FPS, 38.15 to 38.18 ms mean, 38.66 to 38.68 ms p95
and 78.02 to 78.03 ms maximum. The 25.8 FPS gate passes. These are incremental
gains with small tradeoffs; large busy frames and physical 486 tests remain open.

Fresh training matches all 22 original native 4 MB captures and passes the
real-time level-4 sound/mouse exercise. The actual optimized-object oracle
checks 77 source recipes, 154 guarded painter/batch images and 1,546 empty
source rows against independent pixel/mask calculations. It also verifies
source identities, buffer lengths, reset/rebind lifetime, unknown keys,
opaque black, repeated rows and source indices outside the hint capacity.
The existing raster/arithmetic/movement boundary tests pass.

Release comparisons preserve 512 full images and game-state hashes, plus
128 angled pool images. All 128 model comparisons match at 4 versus 16 MB
with 32 KiB additional residency. Native level-1/4/15 exercises, maps and all
active level/map bytes in the level-1/4 saved payloads pass. Sound-enabled
release checks report zero underruns.

Native text/data/BSS are 1,197,592/22,016/259,584 bytes: 2,048 more text bytes
and unchanged total BSS. At 4 MB, level-4 free memory is 136 KiB after shared
assets and 36 KiB after loading, down from 140/40 KiB. The full 4 MB checks,
including model residency pressure, pass with this additional page occupied.
Indexed raster preprocessing remains the same 293,954 bytes and SHA-256
`db80865a3b042bc38d092701d4a2ad43bbbb07760cf93199742d0ac44a764401`;
the verified wall26 indexed package is retained. Staging preserves all 241
other native game files and all 239 indexed game files, including settings
and saves. Both archives retain 231 assets and 238 entries.

Native EXE SHA-256:
`fe3444082a5fd4a0fea1189622c73985917397da6cd212a032e6d1c48626faf7`.
Native ZIP SHA-256:
`db9067fd9ed6cfed198ae050cf2a683aad3cfc3c8b73da430428f8e16ceb92c0`.
Evidence is in `build/dos/alpha35-performance.json`,
`build/dos/alpha35-validation.json`, `build/dos/alpha35-staging.json`,
`build/dos-alpha35-source/build/dos/pgo/report.json`,
`build/dos-alpha35-release/` and `build/dos-alpha35-trace/`.

### Skip transparent explosion column margins

`8889871` extends the prepared BitMapObj source-row hints with conservative
first/exclusive-last column bounds for the nine original explosion recipes.
The bounds come from `frames_explosion` and the original WAD/PTR index-zero
cutouts. Existing texel removals cannot introduce pixels outside those bounds;
opaque black remains opaque. Magnified walks with consecutive source columns
can trim their descriptor interval before decoding a row. U wrapping,
minification, constant walks, truncated pointers and rows beyond the hint
capacity retain the existing sampling rules.

Native descriptors pack the destination start and width into their existing
word. Their size stays 16 bytes, with no additional scratch array or allocation.
The prepared bounds occupy 1,152 bytes; the bank pointers add eight bytes,
bringing all row-hint metadata to 2,036 bytes. The main renderer and public
`DosSpriteRows` layout remain unchanged. Indexed raster preprocessing remains
byte-identical to the retained source26 build.

In the immutable 92-call explosion capture, source bounds can skip 5,669 of
11,615 explosion descriptor visits after existing row/history/coverage rejects.
At normal/486_slow, fixed 40,000 cycles and 4 MB, the actual integrated raster
improves 20.723193 to 19.521311 ms, about 5.8%, with 64 repetitions per call.
The combined source lookup and descriptor setup are timed. Every pixel, full
coverage mask, open-word count and visible/drawn total matches.

Fresh feedback uses the same 27 training scenarios and selected native raster
and alpha lookup units. Release measurements use normal/486_slow, fixed 40,000
cycles, 4 MB, native 320x240 RGB565, SB16/mouse and muted host sound. The matched
original-clock explosion peak falls 80.694 to 79.510 ms, with frame-10 rendering
65.397 to 64.213 ms. Replay mean changes 33.968 to 33.987 ms and p95 falls
62.665 to 62.628 ms. All 64 original images, simulation hashes and latched-clock
assertions remain exact.

Live barrel measurements, mean / p95 / maximum milliseconds:

| Scene | Before | After |
| --- | --- | --- |
| Level 1 | 39.605 / 54.645 / 61.238 | 40.041 / 54.548 / 60.908 |
| Level 1, turning | 35.416 / 63.250 / 70.952 | 35.422 / 63.219 / 69.581 |
| Level 6 | 43.497 / 54.366 / 56.684 | 43.502 / 53.353 / 56.179 |
| Level 6, turning | 51.554 / 63.904 / 67.154 | 51.532 / 63.432 / 66.859 |

All four live p95 values and maxima fall. The stationary level-1 mean rises
0.436 ms; level-1 turning and level-6 stationary means rise 0.006/0.005 ms.
All four fixed-update burst p95 values and maxima also fall; level-1 stationary
p95 falls 61.113 to 58.337 ms, while its mean rises 0.020 ms. The other three
burst means fall. Ordinary start/near-barrel/turning means rise
0.009/0.067/0.037 ms; the straight pool rises 0.044 ms. Angled pool means rise
0.058/0.039 ms, with similarly small tail increases. The real-time 128-frame
start improves 26.19 to 26.22 FPS, mean 38.18 to 38.14 ms and p95 38.68 to
38.65 ms; maximum changes 78.03 to 78.04 ms. The 25.8 FPS gate passes.
These are pacing improvements with small tradeoffs. Large busy frames and
performance on a physical 486 remain open.

Fresh training preserves all 22 original 4 MB captures and passes the real-time
level-4 sound/mouse exercise. The actual optimized-object raster oracle checks
77 original recipes, 316 guarded painter/batch images, 1,546 empty source rows
and 576 independently calculated source-row bounds. Cases include clipped U
starts, magnification, final-column clamps, zero/minifying steps, unsigned
wrapping, 320-pixel widths, opaque black, repeated rows, source identity/lifetime
and row-cap boundaries. All existing raster/arithmetic/movement cases pass.

Release checks preserve 512 complete images and game-state hashes plus 128
angled pool images. All 128 model comparisons match at 4 versus 16 MB with
32 KiB extra residency. Native level-1/4/15 exercises, maps and all active
level/map bytes in the level-1/4 saves pass. Sound-enabled checks report zero
audio underruns. Both packages retain 231 assets and 238 entries, with no
instrumentation. Staging preserves 241 other native files and all 239 indexed
game files, including settings and saves.

Native text/data/BSS are 1,198,616/22,016/259,584 bytes: 1,024 more text bytes
and unchanged BSS. Level-4 free memory remains 136 KiB after shared assets and
36 KiB after loading. The retained indexed package is unchanged.

Native EXE SHA-256:
`695d288666985303b1b602be9ee14954bfee9425a8f19ac184fc3a65ebb0c973`.
Native ZIP SHA-256:
`76a18f7e28bc888a700cda94f365d8378028df0710dcc8259a0e3d56b7f212e9`.
Evidence is in `build/dos/bounds36-performance.json`,
`build/dos/bounds36-validation.json`, `build/dos/bounds36-staging.json`,
`build/dos-bounds36-source/build/dos/pgo/report.json`,
`build/dos-bounds36-release/`, `build/dos-runs36-trace/` and
`build/dos-runs36-integrated-trace/`.

### Repeated-row span copier experiment

`c10e2ae` on `codex/dos-band37` changes the native copier to walk each sampled
opaque span across matching coverage rows before advancing the span list.
In the immutable 92-call capture, 282 reusable groups cover 1,617 rows and
67,562 pixels. Grouping avoids 1,335 row-list restarts. The selected helper
still loads source/count fields for each row; it introduces no table, scratch
array or allocation.

At normal/486_slow, fixed 40,000 cycles and 4 MB, the unchanged raster takes
19.521193 ms across 64 repetitions per call. A span-first loop with a C pixel
sum takes 19.424340 ms; summing once per span inside assembly takes
19.338593 ms. Caching the source/width in registers takes 19.370715 ms, and
keeping the row stride in a register takes 19.343032 ms. Every variant retains
all pixels, coverage masks, open-word counts and visible/drawn totals.

The selected assembly-sum candidate completes fresh 27-scenario feedback,
all 22 original native 4 MB captures and the real-time level-4 sound/mouse
exercise. Its actual optimized-object raster oracle passes all existing cases
and the new tall-band checks. Native text/data/BSS remain
1,198,616/22,016/259,584 bytes, with level-4 free memory still 136/36 KiB after
shared assets/loading. Indexed raster preprocessing remains byte-identical.

The isolated gain does not survive the full-engine filter. Under the same
40,000-cycle, normal/486_slow, 4 MB, native RGB565 and SB16/mouse settings,
the matched original-clock peak rises 79.510 to 79.611 ms and frame-10 rendering
rises 64.213 to 64.314 ms. Mean changes 33.987 to 33.993 ms and p95 falls
62.628 to 62.589 ms. All 64 original images, simulation hashes and latched-clock
assertions match, with zero audio underruns.

Live barrel measurements, mean / p95 / maximum milliseconds:

| Scene | Retained engine | Copier trial |
| --- | --- | --- |
| Level 1 | 40.041 / 54.548 / 60.908 | 39.367 / 55.501 / 61.799 |
| Level 1, turning | 35.422 / 63.219 / 69.581 | 35.375 / 63.118 / 69.660 |
| Level 6 | 43.502 / 53.353 / 56.179 | 43.476 / 53.392 / 56.247 |
| Level 6, turning | 51.532 / 63.432 / 66.859 | 51.476 / 63.436 / 66.838 |

All four means fall, but three p95 values and three maxima rise. The level-1
stationary p95 rises 0.953 ms and maximum 0.891 ms. The trial is rejected;
the full release suite and staging are not run after this filter. Main keeps
the verified bounds36 production renderer and native package, plus the retained
wall26 indexed package. Large busy frames and physical 486 measurements remain
open.

Main retains 144 independent tall-band cases covering 2/3/31/240 rows,
odd/even widths, the full 160-span capacity, changing and unused coverage,
opaque black, complete masks/counts and guards. `5ba3268` reduces the test's
storage by calculating expected pixels during checking, saving a second
153,632-byte image allocation. This test-only amendment follows the frozen
production build; all production inputs and objects remain unchanged.
The expanded oracle passes against both the experimental and retained actual
optimized production objects in 4 MB. Existing 1,280 copy-width cases and all
other raster/arithmetic/movement cases also pass.

The experiment is preserved on its branch, with evidence and explicit build
versus test-amendment hashes in `build/dos/band37-development.json`,
`build/dos-band37-trace/` and `build/dos-band37-release/`.

### VGA level briefings

`24d1725` switches DOS level briefings to VGA 80x25 text mode, following the
Amiga's separate high-resolution `TextCop` screen. All sixteen original headings
and blurbs fit on one screen. The same graphics mode, palette, display page and
mouse ranges are restored on dismissal or quit. Gameplay retains the bounds36
renderer; the paused setup38 experiment is separate.

Both final packages pass the 4 MB level-4 exercise: all sixteen text-memory
readbacks retain every glyph, one key dismisses each briefing, the existing
graphics surface survives all switches, and the indexed DAC is restored exactly.
The real New Game/loading/dismissal path passes for levels 1, 4 and 15 in both
builds. Text remains identical throughout loading, with/without-briefing gameplay
images match exactly, quit restores graphics, and sound checks report zero
underruns. The native release completes fresh 27-scenario compiler feedback,
all 22 original gameplay captures and the real-time 4 MB level-4 exercise.
Material sources and the SDL library remain frozen throughout training.

Native text/data/BSS are 1,204,248/22,016/259,584 bytes; indexed values are
1,203,736/22,016/247,296. BSS is unchanged in both. Native level-4 free XMS is
132 KiB after shared assets and 32 KiB after loading. Briefings use VGA text
memory and its ROM font, with no additional heap framebuffer or resident font
table. Physical 486 hardware remains untested.

Both archives retain 231 assets and 238 entries; only the executable and readme
change. Staging preserves 240 other native and 237 other indexed game files,
including settings and saves. The root toolchain selects the verified private
SDL with the new text patch; the older shared SDL is preserved.

| Package | EXE SHA-256 | ZIP SHA-256 |
| --- | --- | --- |
| Native | `cd0d24c25399f39b5379621b857fdf0d6256ab66a4d0843a82244bd6b58da8e4` | `1769628e80540a8a75fee0a6a285493e27533f37fa8d4d4403fe8427e96a5f2b` |
| Indexed | `313d9e5042f20525edfe0086f2820ace008e5de221efcba7b8b3a72fa09f63cd` | `61953c4c17c63288afb21c675c2d30ee807886f54c71ee25cc8f76bcdf1cc597` |

Evidence is in `build/dos/briefing-validation.json`,
`build/dos/briefing-staging.json`, `build/dos-briefing-trace/`,
`build/dos-briefing-source/build/dos/pgo/report.json` and each build's
`briefing-check/report.json`. The staged native/indexed packages now include
the briefing change.

### Half-size DOS HUD keys

`db2ff64` prepares 16x16 DOS key images from the original 32x32 type-5 sprite
frames, using the mask-aware filter described above. The key row, underlines
and native canvas preservation bounds share the same size constant. Four
coloured/grey pixel buffers save 9 KiB; there is no per-frame resampling.

Both packages pass their 4 MB level-4 exercise, including grey cutouts, owned
keys, underlines, menus, all sixteen briefings and zero sound underruns. Fresh
native feedback completes all 27 scenarios and 22 image comparisons with frozen
sources/SDL. All 22 gameplay captures remain identical to the preceding
briefing build outside the former 134x36 key area. Native level-4 free XMS is
132 KiB after shared assets and 52 KiB after loading. Both builds add 512 text
bytes with unchanged data/BSS. Both archives retain 231 assets and 238 entries;
only EXE/README change. Staging preserves 240 other native and 237 other indexed
game files, including settings and saves.

| Package | EXE SHA-256 | ZIP SHA-256 |
| --- | --- | --- |
| Native | `a67bd31768eddb6179de9572f69e17dd196c322aebbd37a6fe53e6e092e2f946` | `14238737529fcc2391f4ed12660edea826ca0a1cb0bfea39c33354a8d28502a4` |
| Indexed | `8fb90cff846d2f38c26160865591c401c0b239b56299e3c34513528c8cbcb869` | `59bf848c8f8789e33efcc89874afb5ceb752ef67379fbfbdd2026744369e3148` |

These packages are staged under `build/dos` and `build/dos-indexed`. Evidence is
in `build/dos/hud-keys-validation.json`, `build/dos/hud-keys-staging.json`,
`build/dos-hud-keys-trace/` and
`build/dos-hud-keys-source/build/dos/pgo/report.json`.

### Default DOS mouse startup

`e92a9f4` fixes `dos_platform_init`: an unset `AB3D_DOS_MOUSE` now enables
driver polling. Previously it silently disabled the mouse unless the variable
was exactly `1`, while the normal launcher did not set it. Explicit `0` still
disables polling; `1` remains supported. Input logs now identify disabled
polling and successful gameplay capture. Sensitivity and Mouse Look preferences
remain unchanged; DOS menus still use the keyboard.

The preceding native engine reproduces the failure with an installed DOSBox
driver and an unset environment: New Game reaches gameplay without capture.
Both updated builds pass the 4 MB real-game startup matrix (unset, explicit
enable, disable and absent driver). Real host movement changes the player's
yaw and pitch in both directions, and released left/right taps reach
fire/operate once and clear after consumption. These checks pass after the
actual VGA briefing/load sequence and after Esc/menu recapture. The native
check also passes against the final optimized engine objects.

Fresh 27-scenario feedback retains all 22 gameplay images byte-for-byte and
passes the real-time 4 MB level-4 sound/mouse exercise with zero underruns.
Sources and SDL stay frozen during training. Both builds add 512 text bytes
with unchanged data/BSS; native level-4 free XMS is 128 KiB after shared assets
and 52 KiB after loading. Both packages retain 231 assets and 238 entries;
only EXE/README change. Staging preserves 240 other native and 237 other
indexed game files, including INI preferences and saves.

| Package | EXE SHA-256 | ZIP SHA-256 |
| --- | --- | --- |
| Native | `bc1e2772537d689a89ae7a922f7d40ea5d46da3da9c617645df9031cb60ae9d2` | `09e9b46d5cf59ea71c86f805d4eddf756fa1f553d10fb777e3d58ab1e84c6ab8` |
| Indexed | `02d3f3ba59f15a81af51784a5e5933531e5f2414fd5876cc2ef7bd7e29eafcd2` | `5d31043b7c4e52c097fa5b517446018104274206bd62f7239fec0759b860ce5f` |

The updated packages are staged under `build/dos` and `build/dos-indexed`.
Evidence is in `build/dos/mouse-startup-validation.json`,
`build/dos/mouse-startup-staging.json`, `build/dos-mouse-startup-trace/`,
each build's `mouse-game-check/report.json` and
`build/dos-mouse-startup-source/build/dos/pgo/report.json`.

### Full-view DOS hit flash

`ecc4911` replaces the two-pixel DOS damage border with a red tint over the
whole view. It retains the existing `hitcol` fade and desktop overlay opacity,
with the HUD drawn afterward. Native RGB565 uses three small component tables;
indexed output maps through the active level palette, invalidating its table
on a palette change. Each lookup occupies 256 bytes plus small cache metadata.
There is no extra framebuffer, no per-pixel division, and no tint work on
unhurt frames. The normal direct-canvas path remains available.

Both builds pass the level-4 exercise at 4 MB. Actual scene captures check the
centre tint, a weaker fading pulse, identical repeated flashes and exact
restoration after clearing. Renderer/water history remains unchanged throughout.
The native release completes fresh 27-scenario feedback, all 22 exact ordinary
gameplay comparisons and the real-time 4 MB SB16/mouse exercise with zero
underruns. Material sources and SDL remain frozen during training.

Each build adds 1,024 text bytes and 512 bytes in its aligned BSS section;
data is unchanged. Native level-4 free XMS remains 128 KiB after shared assets
and 52 KiB after loading. Both packages retain 231 assets and 238 entries;
only EXE/README change. Staging preserves 240 other native and 237 other indexed
game files, including settings and saves.

| Package | EXE SHA-256 | ZIP SHA-256 |
| --- | --- | --- |
| Native | `bc60836bf6ed399a3662d78914fc05f44d909bf367e6e0cd17bb15eedf3b7e6f` | `3c3b0d7d4749df1c14b8a0bfc216fa1e0096c6d7d7f49ae862b288375ae3f836` |
| Indexed | `8e03199ecde1a5d920f2c0300c809e6ac3c9c126a493bd15a5bce041cdb24b31` | `c4cee0f8713625e5e880e897dfa4aac72df84e4b8fbf6a68ea930392bccee829` |

These packages are staged under `build/dos` and `build/dos-indexed`. Evidence is
in `build/dos/hit-flash-validation.json`, `build/dos/hit-flash-staging.json`,
`build/dos-hit-flash-trace/` and
`build/dos-hit-flash-source/build/dos/pgo/report.json`.

### Convert rounded water channels directly to native pixels

`dos_raster_water` retains the AB3DI.s `texturedwater`/Brighten samples and
the port's exact rounded refraction blend. It now adds the signed channel
deltas at their existing five-bit lane weights, then selects the native
RGB565 result directly. Every rounded channel remains in 0..15, leaving
the two intermediate guard bits clear. A 16,384-word conversion table replaces
the separate red/green and blue tables. Sampling, water animation, resolution,
colours and gameplay timing are unchanged; no approximate rendering is added.

Compared with the preceding full-view hit-flash package, the freshly trained
release gives these mean / p95 / maximum frame times in milliseconds. Both
use DOSBox Staging 0.82.2, normal/486_slow, fixed 40,000 cycles, 4 MB,
320x240 RGB565, SB16/mouse and muted host audio. Pool runs use the existing
authored level-1 pool view, fixed simulation updates, 64 frames and timing
samples 8..63; image writes are outside the timed updates.

| Pool yaw | Previous release | Updated release |
| --- | --- | --- |
| 0 | 54.027 / 55.553 / 55.806 | 51.983 / 53.198 / 53.214 |
| +1024 | 50.240 / 50.786 / 50.911 | 49.094 / 49.575 / 49.692 |
| -1024 | 51.401 / 51.907 / 52.087 | 50.191 / 50.700 / 50.779 |

Mean pool frame time falls 3.78%, 2.28% and 2.35%; all three tails improve.
The unmodified real-time 128-frame starting-room check changes from 26.91
to 26.88 FPS, mean 37.16 to 37.20 ms, p95 37.93 to 37.98 ms and maximum
77.40 to 77.27 ms. The existing 25.8 FPS gate passes.

Live barrel scenes retain view-dependent pacing:

| Scene | Previous mean / p95 / maximum | Updated mean / p95 / maximum |
| --- | --- | --- |
| Level 1 | 39.044 / 55.269 / 61.748 | 38.926 / 54.501 / 59.374 |
| Level 1, turning | 34.904 / 62.072 / 72.396 | 34.948 / 62.084 / 72.431 |
| Level 6 | 42.344 / 51.914 / 53.537 | 43.081 / 51.324 / 53.554 |
| Level 6, turning | 51.098 / 63.471 / 64.569 | 51.093 / 63.480 / 64.571 |

The level-6 stationary mean increases 0.737 ms despite its lower p95.
This is a water improvement, not a general frame-rate multiplier. Duke3D
performance parity and physical 486 performance remain unverified.

Fresh compiler feedback completes all 27 training scenarios, all 22 ordinary
4 MB image checks and the real-time level-4 SB16/mouse exercise. Those 22
images also match the preceding release. All 192 pool images and simulation
hashes match at the three yaws. Both barrel scenes retain 128 complete images
and simulation hashes at 4 versus 16 MB with 32 KiB extra residency.
The actual optimized-object raster oracle passes, including the existing
65,536 alpha/colour pairs, 65,536 native inputs and 2,048 water carry/alias
spans. Additional level-1/15 memory exercises use fixed updates and 200,000
cycles, not performance measurements. Saves, menus, briefings and sound checks
pass; every sound-enabled check reports zero audio underruns.

Native text/data/BSS are 1,206,296/22,016/291,840 bytes: unchanged text/data
and 31 KiB more aligned BSS. The level-4 real-time exercise reports 96 KiB
free after shared assets and 36 KiB after loading. This trades memory headroom
for water speed while retaining the tested 4 MB limit. The indexed raster
preprocesses byte-identically; its package is unchanged.

The native archive retains 231 assets and 238 entries; only `ABHD.EXE`
changes. Staging preserves every other native game file, including settings
and saves. Native EXE SHA-256:
`9319bd4747e8cf4afccaffad73b7206a461dbf63993d894634e89c19f0b16ae3`.
Native ZIP SHA-256:
`cad9160f309e36bdbad6de72d4f27cc54351c34c13cc49bcbf7d571c07b2ff2c`.
Evidence is under `build/dos-water39-trace/`, including `performance.json`,
`validation.json`, `source-freeze.json`, `optimized-raster.log` and the
pool frame captures. The frozen build is under `build/dos-water39-source/`.

### Keep native water samplers in 486 registers

`dos_raster_water` now keeps both background pointers and one wrapping UV
accumulator in registers during blended spans. Horizontal spans retain the
resolved phase row; angled spans form the original packed U/V word directly.
The shared assembly pixel operation preserves AB3DI.s `texturedwater` samples,
Brighten colours, signed blend deltas and native conversion. Both source reads
precede each destination write, including when the buffers overlap.
Single-source spans retain their existing sampler. No persistent table,
framebuffer, allocation, resolution or timing change is added.

Against the preceding source39 release, the fully retrained release gives these
mean / p95 / maximum frame times in milliseconds. Settings and the 64-frame
pool harness are unchanged from the previous section: normal/486_slow, fixed
40,000 cycles, 4 MB, 320x240 RGB565, SB16/mouse, samples 8..63.

| Pool yaw | Source39 release | Direct-sampling release |
| --- | --- | --- |
| 0 | 51.983 / 53.198 / 53.214 | 50.752 / 51.765 / 51.897 |
| +1024 | 49.094 / 49.575 / 49.692 | 48.699 / 49.260 / 49.289 |
| -1024 | 50.191 / 50.700 / 50.779 | 49.765 / 50.249 / 50.327 |

Mean times improve another 2.37%, 0.80% and 0.85%; every p95 and maximum
also improves. All four live barrel mean/p95/maximum measurements retain
the preceding release's values to the reported precision.
The 128-frame real-time start remains 26.88 FPS, 37.20 ms mean, 37.98 ms
p95 and 77.27 ms maximum, passing the 25.8 FPS gate.

A prepared-sample variant was rejected after a complete source40 feedback
build: it improved the straight pool to 50.739 ms but slowed the angled means
to 49.848/50.966 ms. The retained direct U/V loop removes that regression.
A wider delta table was also slower in the ordinary-kernel comparison.
Neither experiment is staged. Colour-pair cache probes found only 43..51%
hits among differing samples with 128..512 slots, excluding equal-colour
pixels; these instrumented timings are not performance results.

Fresh feedback completes all 27 scenarios, 22 exact ordinary/optimized 4 MB
captures and the real-time level-4 SB16/mouse exercise. All 22 captures also
match source39. The three pool angles retain 192 complete images and game-state
hashes. Both barrel scenes retain 128 image/hash pairs at 4 versus 16 MB with
32 KiB extra residency. The actual optimized-object raster oracle passes,
including 65,536 native inputs, 65,536 alpha/colour pairs and 2,048 water
wrapping/alias spans.
The level-1/15 fixed-update memory exercises also pass. Sound-enabled checks
report zero underruns. Indexed raster preprocessing remains byte-identical.

Native text/data/BSS remain 1,206,296/22,016/291,840 bytes. The level-4
exercise retains 96 KiB free after shared assets and 36 KiB after loading.
The archive retains 231 assets and 238 entries; only `ABHD.EXE` changes.
Staging preserves every other native game file and the indexed package.

Native EXE SHA-256:
`a41dfba0462d24dbe480a05d8103617241c04cc68fab3d077bf4caf194b2071d`.
Native ZIP SHA-256:
`35d6a1db1ac391ccf3ac1402c895879db5208cb051cab1a98e925dc5e2e8c1dc`.
Evidence is in `build/dos-water41-trace/`, including `performance.json`,
`validation.json`, `source-freeze.json`, `optimized-raster.log` and pool
captures, plus `build/dos-water41-source/`. The rejected prepared-sample
release and its measurements remain under `build/dos-water40-source/`
and `build/dos-water40-trace/`.

### Original Duke3D reference readings

`tools/profile_duke_dos.py` runs the unmodified Duke Nukem 3D 1.3d shareware
executable and reads its original DNRATE counter. It verifies the EXE, GRP,
CON and RTS file hashes, copies them into an isolated build directory and
uses DOSBox's internal AUTOTYPE command. The installed source directory is
preserved. No Duke files enter the Alien Breed package.

The small resident `tests/dos_duke_sampler.s` reads the top-left 32x8 VGA
pixels every 18 BIOS timer ticks. It writes the records after Duke exits;
the interrupt handler performs no disk I/O. The Python tool decodes exact
glyphs using the game's original TABLES.DAT small font, skips startup and
takes eight early counter samples before the scripted quit menu. The original
Build routines are [loadtables and printext256](https://github.com/videogamepreservation/dukenukem3d/blob/ef609159bd352985a0c63734a11241d86c873fe5/SRC/ENGINE.C).

The source archive is the `3dduke13.zip` shareware listed in the preserved
[3D Realms download catalogue](https://ftp.idtech.space/3drealms/downloads/Downloads.html).
Supply its installed game directory when reproducing the reference:

```powershell
python tools/profile_duke_dos.py --dosbox path/to/dosbox.exe --game-dir path/to/duke-shareware --level 1 --sound on
python tools/profile_duke_dos.py --dosbox path/to/dosbox.exe --game-dir path/to/duke-shareware --level 2 --sound on
```

With normal/486_slow, fixed 40,000 cycles, 8 MB, 320x200 VGA, full detail,
SB16 stereo 16-bit 8000 Hz and music disabled, the stationary counter samples
are:

| Duke view | Median integer FPS | Sample range |
| --- | --- | --- |
| E1L1 rooftop | 32 | 30..32 |
| E1L2 start | 48 | 48..48 |

The sound-disabled rooftop settles at 32 FPS as well. At the same 8 MB and
CPU settings, Alien Breed's 128-frame start gives 26.88 FPS with sound and
27.17 without sound, using its 320x240 RGB565 full view. Duke uses fewer
pixels, a different view/status-bar layout and different geometry. Its integer
counter supplies no p95 or worst-frame measurement. These readings establish
a reference range; they do not establish matched gameplay or water performance.
The requested Duke3D performance target remains open.

The original Duke loader fails at 4 MB with DOS/4GW error 1307, including
without the resident sampler. Both games therefore use 8 MB for these starting
view comparisons; Alien Breed retains its separate 4 MB validation. The
reference tool reports that startup failure promptly. Physical 486 performance
and moving/combat Duke comparisons remain unmeasured.

Reproducible tool results are in `build/duke-profile/40000-8m-l1-on/report.json`
and `build/duke-profile/40000-8m-l2-on/report.json`. Initial captures, decoded
glyphs, source archive, loader diagnosis and original source evidence remain
under `build/dos-duke-benchmark/`.

### Indexed VGA floor, wall and water kernels

The optional `-Indexed` build now uses the same DOS floor/wall span setup and
fractional floor walks as RGB565. IO-owned floor palettes have a small prepared
byte cache, refreshed after palette changes and cleared before asset replacement.
Wall shade rows are converted once per source palette within a frame, rather
than per pixel. Shared-palette wall rows also avoid unused descriptor fields.

The VGA water kernel shares the horizontal carry segmentation and direct UV
assembly sampler. It preserves the previous indexed operation order: Brighten,
palette quantization, representative 0RGB channels, rounded interpolation, then
palette quantization again. Single-source water keeps its original single
conversion. Equal colours and tiny alpha values must still retain the second
conversion when blending; the byte oracle includes non-idempotent test palettes
to check that distinction. Water animation and all original source samples remain
unchanged.

Clean ordinary release builds, normal/486_slow, fixed 40,000 cycles, 4 MB,
320x200 indexed VGA and SB16 enabled:

| Measurement | Previous VGA release | Updated VGA release |
| --- | ---: | ---: |
| Real-time start, 128 frames | 15.37 FPS | 18.74 FPS |
| Real-time start mean / p95 / max | 65.04 / 65.50 / 120.24 ms | 53.36 / 53.65 / 108.86 ms |
| Pool straight mean / p95 / max | 99.782 / 101.689 / 101.798 ms | 57.168 / 57.798 / 57.851 ms |
| Pool +1024 mean / p95 / max | 73.702 / 75.236 / 75.509 ms | 56.094 / 56.584 / 56.597 ms |
| Pool -1024 mean / p95 / max | 74.732 / 75.881 / 76.444 ms | 57.099 / 57.576 / 57.811 ms |

Pool timings use the same fixed-tick scene and samples 8..63 of 64 frames;
captures happen after the frame timer. They are frame-cost comparisons, not
real-time gameplay FPS. Straight pool mean frame time falls 42.7%; angled views
fall about 24%. The real-time start gains 21.9% FPS. These VGA improvements do
not establish the requested Duke3D performance target.

Verification of the actual clean release includes all 22 still/turning level
captures, 192 pool frames and state hashes across all three directions, and 128
barrel/explosion frames and state hashes across levels 1 and 6. All match the
previous VGA release exactly. The independent byte oracle also checks 8,192 floor
spans, 4,608 classified floor/cache spans, 768 wall rasters, and water wrapping,
overlap, clipping, all alpha values and palette refreshes. The real-time 4 MB
level 4 sound/mouse/UI/save/reload exercise passes with zero audio underruns;
244 KiB remains free after shared assets and 108 KiB after loading that level.

An extra level 15 exercise completes its in-game diagnostics, but the host
checker's strict green-channel-decrease assertion fails in both old and new VGA
builds. All five hit-flash captures are byte-identical between releases. That
palette/checker limitation is unchanged and is not counted as a passing host
exercise.

The updated indexed executable has 1,223,192 text / 22,016 data / 305,152 BSS
bytes, versus 1,205,784 / 22,016 / 247,808 previously. The source snapshot is
`build/dos-index42-source`; verification and before/after measurements are under
`build/dos-index42-trace`. Native preprocessing of renderer, IO and raster code
is token-identical to the previous RGB565 release after concatenating adjacent
C string literals. The default RGB565 executable and archive retain their
previous hashes; this change updates only the optional indexed package.

Water-kernel release indexed executable SHA-256 (superseded below):
`5e95166bf526d52946bc1d55580b25e8ea681daef9e789741eca1d4d442bb270`.
Indexed archive SHA-256:
`5770ef647db2d9ee01ec00d754be38f734d47858cff0880634d3c2ca7b4b426d`.
The archive's only changed entry is `ABHD.EXE`; existing game files, settings,
saves and source assets are preserved during staging.

### VESA Duke reference at the native resolution

`tools/profile_duke_dos.py --height 240` now requests original Duke3D's 320x240
VESA mode. It rejects saved CFG fallback settings and checks DOSBox's actual
graphics-mode log. The confirmed mode is 151h, 320x240, 256 colours. The resident
sampler permits that BIOS mode without calling the BIOS from its timer hook;
the original 320x200 sampler remains byte-identical and still reports the
previous 32 FPS median (30..32) in the control run.

```powershell
python tools/profile_duke_dos.py --dosbox path/to/dosbox.exe --game-dir path/to/duke-shareware --height 240 --level 1 --sound on
```

At normal/486_slow, fixed 40,000 cycles, 8 MB, full detail and the same SB16
settings, the E1L1 rooftop reads **29 FPS**, range 29..29 across the eight
selected counter samples. The native Alien Breed start remains 26.88 FPS at
320x240 RGB565. Both now have the same canvas dimensions; colour depth,
geometry, view layout and game logic still differ. This is a stationary
reference and does not prove moving/combat or water parity. The full performance
goal remains open. Results, original-file hashes, selected counter records,
saved settings and confirmed video mode are in
`build/duke-profile/40000-8m-l1-on-320x240/report.json`.

Native water trials under `build/dos-water43-trace` did not earn a replacement
release: early duplicate-background tests and WaterFile run segmentation made
whole frames slower. Preparing channel-weighted deltas gained less than 1% for
another 16 KiB. Renderer compiler-option trials also provided no verified
improvement. The native executable and archive remain unchanged.

### Persistent indexed wall shades

The indexed renderer now keeps one 1,024-byte shade bank per loaded wall
palette. Previously switching wall textures rebuilt all 1,024 colours during
the frame, even when their source and display palette had not changed. IO asset
replacement and level/UI palette changes now refresh the banks; shutdown frees
them. Other palette sources retain the existing frame-local conversion cache.
Stock assets load 14 banks, occupying 14 KiB plus allocator metadata. A fixed
40 KiB bank failed 4 MB startup and was rejected.

Clean ordinary VGA releases, normal/486_slow, fixed 40,000 cycles, 4 MB,
320x200, SB16 and mouse, 128 real-time frames:

| Starting view | Previous VGA release | Updated VGA release |
| --- | ---: | ---: |
| FPS | 18.74 | 21.41 |
| Mean frame time | 53.36 ms | 46.71 ms |
| p95 / maximum | 53.65 / 108.86 ms | 46.91 / 101.77 ms |

That is another 14.2% FPS gain in the starting view. The pool is nearly
unchanged (57.168 to 56.944 ms straight ahead); the earlier water-kernel gain
is retained. All 22 still/turning captures, 192 pool frames and state hashes,
and 128 barrel/explosion frames and state hashes match the previous release.
The real-time 4 MB level 4 sound/mouse/UI/save/reload exercise passes, including
explicit checks of every cached wall shade after level/UI palette changes.
Audio underruns remain zero. Free XMS is 232 KiB after shared assets and 92 KiB
after loading level 4. The executable uses 1,223,704 text / 22,016 data / 305,152
BSS bytes. Native renderer/IO preprocessing remains token-identical.

Source and verification are in `build/dos-index44-source` and
`build/dos-index44-trace`. The indexed executable SHA-256 is
`b3dfad90646ce64c96f18c1ffb7a2ebb5b74e05a8d099168c4bf35240ff071a2`;
the archive SHA-256 is
`9492faa5f513bd131eca7bf1e855d204b480435b276d02e254df87bc77de4d06`.
Only `ABHD.EXE` changes in the archive and staged game tree; 238 other game
files, including settings and saves, are preserved. Default RGB565 rendering
and its package retain their previous hashes.

### Native wall rows and unchanged water blends

The standard RGB565 release now prepares a bounded 128-column x86 wall-row
routine for shared-palette spans. It embeds the immutable texel pointers,
pairs independent source reads and retains the exact repeated-row copies.
Short spans and varying palettes continue through the existing kernels.
The completed routine occupies at most 2,305 bytes of aligned BSS and executes
in DJGPP's flat DOS address space; rendering is synchronous.

Native water can also skip interpolation when all three channels round back
to the first brightened colour. For a channel difference `d` and half-alpha
`a`, the original result is unchanged exactly when `-120 <= d*a <= 134`.
Precomputed conservative intervals test the three packed lanes together;
misses retain the original signed delta lookups. Independent channel tests
cover both rounding boundaries and reversed alpha weights. Indexed water
keeps its existing palette conversion semantics; its preprocessed tokens are
identical and its staged package is unchanged.

Fresh compiler-feedback releases, normal/486_slow, fixed 40,000 cycles,
320x240 RGB565, SB16 and mouse, 128 real-time starting-view frames:

| Measurement | Previous RGB565 | Updated RGB565 |
| --- | ---: | ---: |
| FPS, at both 4 and 8 MB | 26.88 | 27.70 |
| Mean frame time | 37.20 ms | 36.11 ms |
| p95 / maximum, 4 MB | 37.98 / 77.27 ms | 36.85 / 76.16 ms |

That is a 3.1% FPS gain. The confirmed original Duke3D 320x240 reference above
remains 29 FPS; matching its stationary start and broader moving/water
performance are still open goals. Neither game changes resolution or detail
for these measurements.

Fixed-tick pool fixtures, 64 frames each, measuring frames 8..63 without
renderer profiling or continuous image capture:

| Pool direction | Previous mean | Updated mean | Updated p95 / maximum |
| --- | ---: | ---: | ---: |
| Straight | 50.752 ms | 47.621 ms | 48.583 / 48.691 ms |
| Yaw +1024 | 48.699 ms | 48.066 ms | 48.562 / 48.641 ms |
| Yaw -1024 | 49.765 ms | 49.111 ms | 49.615 / 49.678 ms |

The straight view saves 6.2% of frame time; the angled views save about 1.3%.
These fixed-tick figures describe the controlled water workload, not real-time
gameplay FPS. Real-time barrel workloads improve from 38.926 to 37.686 ms in
level 1 and 43.081 to 41.431 ms in level 6; turning variants are almost unchanged.

Verification uses the actual optimized release objects: the independent
native raster/arithmetic oracle passes, including 81,634 independent water
channel-boundary pairs and wall widths 0..321, zero/short heights and 64/128
column boundaries. A host proof checks all 3,545,129 active half-alpha/channel
difference combinations without a false no-change acceptance. All 22 previous
release captures, 192 pool images/state hashes and 128 barrel/explosion
images/state hashes match exactly. Barrel scenes also match at 4 and 16 MB.
The real-time 4 MB level 4 sound/mouse/UI/save/reload exercise passes with zero
audio underruns and 16 complete quickloads. Free XMS is 92 KiB after shared
assets and 28 KiB after loading level 4.

The executable uses 1,207,832 text / 22,016 data / 295,936 BSS bytes. Frozen
source and evidence are in `build/dos-native45-source` and
`build/dos-floor45-trace`. The native executable SHA-256 is
`32c2a9d82952fa2bea720aff871ff8690a0366cd05efc0249e35bf7ca826b96d`;
the archive SHA-256 is
`96a011065db3e9a1a6fceee122af6a44ed632a60f48fd2c1bf541796b104e8a2`.
Only `ABHD.EXE` changes in the archive. Staging preserves 241 other native game
files and all 239 indexed game files, including settings and saves.

### Four-pixel native water kernels

The native water row and general UV samplers now process four pixels per loop.
Each pixel retains its original sampling, blend rounding and forward read/write
order, including overlapping inputs. Source-pointer advances and the loop test
are shared across the group; scalar tails retain lengths 0..3. The general UV
sampler also omits an intermediate mask already supplied by its two final field
masks. Shared sampler/blend macros keep the scalar and grouped operations equal.
Indexed preprocessing remains token-identical to the preceding release.

Fresh native compiler-feedback releases, normal/486_slow, fixed 40,000 cycles,
320x240 RGB565, SB16 and mouse; fixed-tick pool frames 8..63:

| Pool direction | Previous mean | Updated mean | Updated p95 / maximum |
| --- | ---: | ---: | ---: |
| Straight | 47.621 ms | 46.565 ms | 47.440 / 47.574 ms |
| Yaw +1024 | 48.066 ms | 47.344 ms | 47.823 / 47.864 ms |
| Yaw -1024 | 49.111 ms | 48.324 ms | 48.794 / 48.852 ms |

This saves another 2.2% of frame time straight ahead and 1.5..1.6% in the angled
views. The real-time 128-frame start reads 27.71 FPS at both 4 and 8 MB, versus
27.70 previously: mean 36.08 ms, p95 36.82 ms, maximum 76.15 ms. Four real-time
barrel workloads remain within 0.03 ms of their previous mean frame times.
These measurements do not establish broader Duke3D or water parity.

The actual optimized raster oracle passes 163,268 independent water channel
boundary comparisons across both samplers, all group tails and reversed alpha
weights, plus the existing wrapping/overlap/guard cases. All 22 scene captures,
192 pool frames/state hashes and 128 barrel/explosion frames/state hashes match
the preceding release exactly; barrel scenes also match at 4 and 16 MB.
The real-time 4 MB sound/mouse/UI/save/reload exercise passes with zero audio
underruns and 16 full quickloads. Free XMS is 92 KiB after shared assets and
20 KiB after loading level 4. Text/data/BSS are 1,209,368 / 22,016 / 295,936 bytes.

Frozen source and evidence are in `build/dos-native46-source` and
`build/dos-project46-trace`. Native executable SHA-256:
`8ffd0a02caa0656f42ac6335dc3b651e8b94a153803064a05db7eabfa9e51d52`.
Archive SHA-256:
`b27a1bff7163bbddb8806a0ff0c44f44b2a08b66fdd6d76bb9c06637b918480d`.
Only the executable changes in the archive. Staging preserves all other native
and indexed game files, settings and saves.

### Duke viewport and banked counter readback

The profiler now accepts `--screen-size 4` for Duke's full world view with its
mini HUD (`8` remains the default status bar; `0` selects no HUD). It verifies
the saved setting as well as the actual video mode. Original `PREMAP.C:vscrn`
gives a 320x199 world viewport for size 8 at 320x240; size 4 uses all 320x240.
Alien Breed's default world view also uses all 320x240, with HUD overlays.

The VESA sampler now temporarily selects S3 bank zero, then restores both
the interrupted bank and CRTC index. Each record includes before/after values,
which the reader requires to match. This uses the emulator's
[versioned CR6A implementation](https://github.com/dosbox-staging/dosbox-staging/blob/v0.82.2/src/hardware/vga_s3.cpp);
there are no BIOS calls inside the timer handler. It is specific to the
profiler's configured `svga_s3` machine. The original VGA sampler is
byte-identical. VESA records use an eight-sample warmup because correct bank
selection observes DNRATE earlier during startup; VGA keeps its existing
three-sample window. Decoder replays also reject a corrupted restoration field.

Normal/486_slow, fixed 40,000 cycles, 8 MB, 320x240 and SB16. Duke uses full
detail with music off and 8-bit colour; Alien Breed retains RGB565:

| Reference | World viewport | FPS |
| --- | ---: | ---: |
| Original Duke, status bar | 320x199 | 29 |
| Original Duke, mini HUD | 320x240 | 25 |
| Alien Breed native release 46 | 320x240 | 27.71 |

Duke figures are eight integer counter samples, all equal in each selected
stationary window; Alien Breed uses its 128-frame real-time mean. This full
viewport comparison does not establish moving or water parity. The status-bar
control reproduces the prior 29 FPS reference with the corrected sampler.

The original shareware recordings also provide a moving reference: eight
samples between two F12 captures read 36, 41, 36, 28, 23, 20, 20 and 26 FPS
(median 27). The captures show movement and combat from a street into a shop.
The isolated demo fixture includes the three original loose `DEMO*.DMO` files,
in addition to the usual hashed game files. Captures are outside the selected
window, with a six-DOS-second warmup after the first. Timestamp matching follows
[DOSBox's BIOS-tick conversion](https://github.com/dosbox-staging/dosbox-staging/blob/v0.82.2/src/dos/dos.cpp).
This is a short sample of recorded gameplay, not a timedemo or a frame-time
distribution, and does not identify comparable water scenes in both games.

Results are in `build/duke-profile46`, `build/duke-s3probe46` and
`build/dos-project46-trace/duke-validation.json`. The public CLI run's raw samples
were replayed after extending the VESA reader warmup. The native runtime and
its frozen build remain exact; only the separately validated Duke profiler and
sampler changed after that build. The performance goal remains open.

### Native exact water-rounding threshold

Native release 47 replaces the packed interval checks with a 32 KiB table of
maximum normalized blend weights. For each three-channel difference, every
channel rounds back to its first Brighten colour exactly when
`-120 <= difference*alpha <= 134`. Taking the tightest channel bound makes one
lookup sufficient, including mixed-sign differences. This retains the original
`AB3DI.s:texturedwater` Brighten and rounded interpolation results.

Splitting native RGB565 conversion into red/green and blue tables, and removing
the old interval metadata, recovers the threshold table's storage. The fixed
native tables initialize once; asset-dependent Brighten colours still rebuild
on every preparation. Indexed preprocessing is identical to release 46.

Normal/486_slow, fixed 40,000 cycles, 4 MB, SB16 and mouse; full 320x240 RGB565.
Pool means use frames 8..63 of the same 64-frame fixed-tick scene:

| Pool view | Release 46 | Release 47 | New p95 / maximum |
| --- | ---: | ---: | ---: |
| Straight | 46.565 ms | 45.832 ms | 46.487 / 46.616 ms |
| Yaw +1024 | 47.344 ms | 46.968 ms | 47.414 / 47.461 ms |
| Yaw -1024 | 48.324 ms | 47.959 ms | 48.374 / 48.583 ms |

This saves 1.6% of straight pool frame time and about 0.8% in either angled
view. Real-time barrel means remain within 0.014 ms of release 46. The 8 MB
128-frame start reads 27.72 FPS versus 27.71. At 4 MB it reproducibly reads
27.52 versus 27.71; a separate 512-frame comparison reads 27.29 versus 27.33.
Both durations add approximately 31 ms to the whole run, with p95 unchanged at
36.82 ms. That pattern suggests a difference in initial real-time workload
phase; it does not establish its cause. The original 128-frame result and all
repeat runs are retained in the evidence.

The actual optimized-object oracle passes the existing 163,268 independent
channel-boundary pairs and a new 8,192 known-colour comparison set covering all
4,096 rounded colours through both samplers, repeated asset-table rebuilds and
output guards. An independent floor-formula check verifies all 4,194,304
difference/weight combinations. The enlarged optimized test harness disables
inlining of functions called once: GCC otherwise inlines a seven-register
sprite sampler into its specially aligned `main` and cannot allocate its
operands. The game and its original optimized raster object are unchanged by
this test-only compiler setting.

All 22 release captures, 192 pool frames/state hashes and 128 barrel/explosion
frames/state hashes match release 46. Barrel scenes also match at 4 and 16 MB.
The real-time 4 MB SB16/mouse/UI/save/reload exercise passes with zero audio
underruns and 16 full quickloads. Free XMS remains 92 KiB after shared assets
and 20 KiB after loading level 4. Padded text/data/BSS remain
1,209,368 / 22,016 / 295,936 bytes.

Frozen source and evidence are in `build/dos-native47-source`,
`build/dos-project47-trace` and `build/dos-perf47-trace`. Executable SHA-256:
`91cebd3dfd900996ef4a067189594b484035f57b7f8cbca48e89bcf2856546bd`.
Archive SHA-256:
`9433187d3553018210b0212f89115438758a76756a8784e6c97e93ba1af801da`.
Only the executable changes in the archive; staging preserves all other native
and indexed files, settings and saves. Broader moving and water parity with
Duke3D remains unproven.

An additional original Duke E1L4 full-view start at 8 MB, 40,000 cycles and
SB16 reads 35, 36, 37, 38, 40, 40, 40 and 40 FPS (median 39). Its 320x240 PCX
shows a compact interior rather than a matching surface-pool view; no water
parity conclusion follows. The pinned S3 sampler verifies bank/index restoration
and the saved full-view video settings. Report and capture are in
`build/duke-water47/40000-8m-l4-on-320x240-s3full`.

### Native packed water UV sampling

Native release 48 builds the `AB3DI.s:texturedwater` integer UV word with an
upper-word U load followed by a V-byte load into AH. It retains both full
32-bit accumulators in memory and keeps the phase pointer in the freed
register. Offset addition, byte/word carries, sampling, blending and forward
read/write order remain exact. Indexed preprocessing matches release 47.

Fresh PGO, normal/486_slow at 40,000 cycles, 4 MB, SB16/mouse and 320x240 RGB565:

| Pool view | Release 47 | Release 48 | New p95 / maximum |
| --- | ---: | ---: | ---: |
| Straight | 45.832 ms | 45.790 ms | 46.444 / 46.573 ms |
| Yaw +1024 | 46.968 ms | 46.067 ms | 46.553 / 46.565 ms |
| Yaw -1024 | 47.959 ms | 46.998 ms | 47.443 / 47.704 ms |

The angled views save 1.9..2.0% of total frame time. The four real-time barrel
means equal release 47. Start results remain 27.52 FPS at 4 MB and 27.72 at
8 MB, including the previously documented 4 MB caveat. Padded text/data/BSS
and free memory after shared assets/level 4 remain unchanged.

The actual optimized-object oracle, all 22 release captures, 192 pool
frames/state hashes, 128 combat frames/state hashes and the 4/16 MB capacity
comparison pass. The real-time 4 MB SB16/mouse/UI/save/reload exercise passes
with zero audio underruns and 16 full quickloads. The native preprocessed
kernel also matches the measured trial exactly. No asset or indexed package
changes accompany this release.

Frozen source/evidence: `build/dos-native48-source` and
`build/dos-project48-trace`. Executable SHA-256:
`c73f9c736c05bfcd6941c83a714d544ecb11d29f90147a18a24bd4b79f312866`.
Archive SHA-256:
`5a263d5923d7a5e30490e952216450c87ddbd64f371add6d7a8b55570e2156ad`.
Staging and final hash/archive checks pass, preserving settings and saves.
Broader Duke3D moving/water parity remains open.

### Native floor coordinate packing

Native release 49 retains the `AB3DI.s:sideloop` sample address while reducing
general UV extraction to a move, SHRD and mask. U holds its sampled integer
bits at the top; V rotates its 22 useful bits, with ADC returning fractional
carry around bit 31. The unused ten-bit gap receives at most 16 integer wraps
before each group clears it. Tails are at most 15 pixels. Axis kernels,
textures, palettes and gameplay timing retain their preceding behavior.
Indexed preprocessing is identical to release 48; native preprocessing matches
the measured trial exactly.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Pool view | Release 48 | Release 49 | New p95 / maximum |
| --- | ---: | ---: | ---: |
| Straight | 45.790 ms | 45.835 ms | 46.489 / 46.622 ms |
| Yaw +1024 | 46.067 ms | 44.869 ms | 45.364 / 45.366 ms |
| Yaw -1024 | 46.998 ms | 45.822 ms | 46.364 / 46.537 ms |

Angled pool frames improve 2.5..2.6%. Real-time turning combat improves from
34.901 to 33.639 ms in level 1 and 51.103 to 49.557 ms in level 6 (3.6% and
3.0%). Straight combat means differ by at most 0.008 ms. The start reads
27.67 FPS at both 4 and 8 MB, versus 27.52/27.72 previously; p95 is 36.88 ms
versus 36.82. The straight pool and 8 MB start have small regressions, so the
improvement is specific to workloads using general floor UV sampling.

The actual optimized-object oracle passes 1,331 additional long floor spans
through 65,541 pixels, including negative/zero steps, group boundaries, wrapping
and guards, plus the existing 8,192 floor spans and complete raster suite.
The independent address proof covers 1,419,730 samples. All 22 captures,
192 pool frames/state hashes, 128 combat frames/state hashes and the 4/16 MB
capacity comparison match release 48. The real-time 4 MB SB16/mouse/UI/save
exercise passes with zero underruns and 16 full quickloads.

Text/data/BSS are 1,209,880 / 22,016 / 295,936 bytes: text grows by 512 bytes.
Physical RAM remains 3008 KiB. Free XMS is 88 KiB after shared assets and
20 KiB after level 4. Frozen source/evidence: `build/dos-native49-source` and
`build/dos-project49-trace`. Executable SHA-256:
`1df1e7e9ff7aa469b3f6d954577ad82b6e2b6578f7983cb01f75090753e93f47`.
Archive SHA-256:
`bb6f949b9dfcc0f3ba116e692373d4cb04f1bfde3078c6ca4f8e43b3bd85eb10`.
Only the executable changes in the archive; staging preserves all other files,
settings and saves. Duke3D performance parity remains unproven.

### Native cached floor fraction and index

Native release 50 keeps the cached axis floor fraction in CX and the current
texture offset in EAX. A fractional carry or borrow advances AL by four for U,
or AX by 1024 for V, preserving the original 64-texel wrap and all interleaved
texture variants. This shortens a colour refresh from six instructions to
three. It needs no extra allocation or texture preparation. Indexed
preprocessing remains identical to release 49; native preprocessing matches
the measured candidate.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Workload | Release 49 | Release 50 |
| --- | ---: | ---: |
| Straight pool | 45.835 ms | 45.620 ms |
| Pool yaw +1024 | 44.869 ms | 44.871 ms |
| Pool yaw -1024 | 45.822 ms | 45.821 ms |
| Level 1 straight combat | 37.698 ms | 37.346 ms |
| Level 6 straight combat | 41.438 ms | 40.945 ms |
| Level 1 turning combat | 33.639 ms | 33.670 ms |
| Level 6 turning combat | 49.557 ms | 49.556 ms |

Straight pool frames improve 0.5%, with p95/max of 46.279/46.469 ms. Straight
combat improves 0.9..1.2%; the turning and angled results are essentially
unchanged. The 4 MB start rises from 27.67 to 27.85 FPS, with p95 improving
from 36.88 to 36.38 ms. At 8 MB the start reads 28.05 FPS. These are small
workload-specific gains, not evidence of overall Duke3D performance parity.

The actual optimized-object oracle passes, including 1,331 long floor spans
through 65,541 pixels and the existing full raster suite. All 22 release
captures, 192 pool frames/state hashes, 128 combat frames/state hashes and
the 4/16 MB capacity comparison match release 49. The real-time 4 MB
SB16/mouse/UI/save exercise passes with zero underruns and 16 full quickloads.
Text/data/BSS are 1,209,368 / 22,016 / 295,936 bytes, reducing text by 512
bytes. Free memory is 92 KiB after shared assets and 20 KiB after level 4.

Conservative diagnostic backward paint liveness retains about 95% of pool-view
wall pixels when accounting for refraction reads. A four-row background-conversion
cache model reuses only 49.5..50.1% of its inputs, leaving too little saving
to cover conversion and bookkeeping. Neither diagnostic changes drawing in
the playable package; their timings are not release measurements.

Three isolated water trials retain their tested captures but earn no promotion:
fraction/phase-level caching makes the straight pool 0.219 ms slower; copying
a phase row for direct indexed reads changes pool means by -0.012/+0.018 ms;
sharing identical green/blue Brighten inputs changes them by +0.021/0.000 ms.
The latter two are mixed or negligible, and none changes the staged source.

Frozen source/evidence: `build/dos-native50-source` and
`build/dos-project50-trace`. Executable SHA-256:
`bb17a699235c24e75858fad2d7a782bfd2eddd83a8b10e3415c777cc181c22b4`.
Archive SHA-256:
`43b1b92e89e3cdddd4ae043250b3f1a5f10c9818a3c675ebbc646b3bc6759f13`.
Only the executable changes in the archive. Final source/package checks pass;
241 other native files and all 239 indexed files, settings and saves remain
intact. Broader moving and water parity remains open.

### Waterside reference and prepared-phase investigation

The original shareware Duke 1.3d executable now has a visually confirmed
waterside reference in Toxic Dump (E1L4, water sector 80). An isolated GRP copy
changes only the map's 16 camera-start bytes. All geometry, sprites and other
assets remain byte exact. The coordinate-overlay capture reads X=11592,
Y=21041, Z=-48640, A=527, matching the fixture. A second capture without that
overlay shows the same living camera and visible water surface. The original
invulnerability cheat holds the camera alive; AI and SB16 remain enabled.

At normal/486_slow, 40,000 cycles, 8 MB, full 320x240 world and mini HUD, the
plain capture's eight original DNRATE readings are 34, 33, 33, 34, 35, 36, 35
and 34 FPS (median 34). The S3 sampler hash remains
`5922a1efd80fcea10c785dbc0b6ee07ff797073952326c4cc876f7c7681b3be9`;
every saved bank/index is restored. These are counter samples, not a timedemo
or frame-time distribution, and the scenes/effects differ from AB3D.

Release 50's pool, with real-time updates and SB16/mouse, measures the following
over frames 8..63. The fixture uses the actual release's engine objects.

| Memory | Mean frame | Reciprocal mean FPS | p95 / maximum |
| --- | ---: | ---: | ---: |
| 4 MB | 45.908 ms | 21.78 | 46.616 / 46.891 ms |
| 8 MB | 46.123 ms | 21.68 | 47.823 / 48.155 ms |

This comparison leaves a substantial performance gap. Instrumented profiling
reports about 17 ms in floor/water drawing and 11.5 ms in walls; profiling
itself adds overhead, so these component figures are diagnostic. An independent
pixel probe finds only 40..45% equal raw background pairs and 8..20% equal
four-pixel groups. This explains why extra equality checks lose time.

The original WaterFile contains 32,768 zero odd bytes. A private prototype
reuses that space for 16-bit phase values scaled by 1024, removing the level
shift from the water kernel. Against a matching ordinary-renderer baseline,
straight/+1024/-1024 pool means change from 46.572/45.767/46.698 ms to
46.131/45.576/46.497 ms. All 192 pool frames/state hashes match, audio reports
zero underruns, and the existing full raster oracle passes through a test-only
byte-to-prepared-phase adapter. These are prototype results, not a new release.

At the end of this investigation, the playable package remained release 50. Before promotion, the prepared path
needs an explicit resource/API contract that preserves every source byte,
including nonuniform odd data and scalar/debug/IO reads. DOS shared assets use
fixed 64 KiB conventional-memory banks; compression recovers space inside the
bank, rather than freeing XMS. A word phase bank fills all 65,536 bytes, so
format metadata must remain outside it. The generic byte-phase raster and
indexed build must retain their existing behavior. Fresh PGO, actual optimized
object tests, all release captures and 4 MB UI/save/capacity checks remain
required for any promoted implementation.

Evidence: `build/duke-water51/reference-validation.json` and
`build/dos-project51-trace`. Register pinning and four-pixel equality trials
failed to improve performance. A 12 KiB scaled-delta trial saves only
0.02..0.03 ms and was also rejected. No runtime source or package changes
from these investigations were staged at that point.

### Native release 53: lossless prepared water phases

Release 53 prepares the native water bank once at load time. Uniform odd bytes
are recorded outside the bank, and even-byte phase levels expand backwards
into that same 64 KiB allocation as 16-bit values scaled by 1024. The assembly
sampler can then omit a shift for each phase read. Logical source reads still
recover every original byte, including the recorded odd value. Nonuniform odd
bytes or out-of-range levels retain the original byte representation. Generic
byte-phase and prepared samplers share one template; the indexed preprocessor
output remains identical to release 50.

The first integrated build exposed a heap-reservation boundary before startup
in the unchanged 32 KiB capacity fixture. A ten-case DJGPP allocator probe
showed that its 48-byte overhead made the old 1,280 KiB request reserve an
extra 64 KiB zone. Subtracting that overhead keeps the intended arena size.
Release 53 was built fresh from this source fix; the diagnostic patched binary
was not packaged. The original capacity fixture passes at both 4 and 16 MB.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Workload | Release 50 | Release 53 |
| --- | ---: | ---: |
| Straight pool, fixed updates | 45.620 ms | 45.326 ms |
| Pool yaw +1024, fixed updates | 44.871 ms | 44.699 ms |
| Pool yaw -1024, fixed updates | 45.821 ms | 45.647 ms |
| Pool, real-time updates | 45.908 ms | 45.819 ms |
| Level 1 straight combat | 37.346 ms | 37.309 ms |
| Level 1 turning combat | 33.670 ms | 33.670 ms |
| Level 6 straight combat | 40.945 ms | 40.903 ms |
| Level 6 turning combat | 49.556 ms | 49.568 ms |

Fixed pool means improve 0.4..0.6%. Real-time pool throughput moves from
21.78 to 21.83 FPS at 4 MB and from 21.68 to 21.83 FPS at 8 MB. Its 4 MB
p95/max change from 46.616/46.891 to 46.821/47.443 ms, so this small mean
gain does not establish better tail latency. Combat is essentially unchanged.
The 4 MB start reads 28.04 FPS versus 27.85 before; the 8 MB start remains
28.04 FPS. Duke's waterside counter remains ahead; overall parity is open.

The actual optimized-object oracle passes, including 262,144 source-byte
checks, 326,536 water boundary pairs and 16,384 rounded-colour checks. All
22 release captures, 192 pool frames, 128 explosion frames, and 192 additional
byte/scalar-path frames match release 50, with exact simulation hashes.
The 4 MB SB16/mouse/UI/save exercise completes 16 full quickloads with zero
audio underruns. Desktop Release also builds. Text/data/BSS are
1,213,464 / 22,016 / 295,936 bytes. Free memory is 88 KiB after shared assets
and 16 KiB after level 4; no water allocation was added.

Frozen source and evidence: `build/dos-native53-source` and
`build/dos-project53-trace`. Executable SHA-256:
`916fbad674ee38d924ecb4d09ac7460bfdca5ed68ff446e7132db823d23f07a7`.
Archive SHA-256:
`57af0e133d9a98c8c0b75b77825a226707cbb81bcd5166f18d61f5fa1db33956`.
The staged `build/dos/ABHD-DOS.zip` changes only `ABHD.EXE`. Final source and
package checks pass; all 241 other native files and all 239 indexed files,
settings and saves are preserved.

### Further water trials after release 53

An isolated pixel probe finds that the straight pool uses brightness offsets
1 and 2, and only 4.38% of all water pixels require a changed interpolated
colour. Equal shaded samples account for 36.52%, the exact zero-delta gate
for another 38.25%, and single-sample paths for 20.85%. These counts include
the initial frames; instrumented timings are not release measurements.

A universal input-pair zero-delta bound accepts only 69.48% of blended samples
in the straight pool and 72.89% at yaw +1024. That is too little to cover its
extra operations. Its 64 KiB conventional allocation also fails after startup;
an 8 MB diagnostic using heap storage reports 55,408 free conventional bytes.
The bound has no false acceptances in either capture, but is not promoted.
A separate probe finds consecutive input-pair/phase repetition of only
30.95% and 25.58%, discouraging a complete-result cache.

Two smaller prototypes have matching captures against the same ordinary
raster baseline linked to release 53's other optimized engine objects:

| Workload | Baseline | Immediate brightness | Dense native lookup |
| --- | ---: | ---: | ---: |
| Straight pool | 45.178 ms | 45.074 ms | 44.611 ms |
| Pool yaw +1024 | 44.624 ms | 44.322 ms | 44.407 ms |
| Pool yaw -1024 | 45.602 ms | 45.283 ms | 45.352 ms |
| Start view | 36.332 ms | 36.309 ms | 36.305 ms |

The immediate version removes one addition for the two common brightness
offsets, but adds 7,680 bytes of text. The dense version instead returns native
RGB565 words directly, omitting two input-index lookups per blended pixel.
It moves 44 KiB of lookup data into conventional RAM, removes the old packed
Brighten table and expands the exact zero-delta table to 64 KiB. Its text/BSS
increase by 512/10,240 bytes against this fixture's baseline.

The dense arithmetic proof checks all 16,777,216 native colour pairs and
4,194,304 threshold cases. Its ordinary byte/prepared raster oracle passes,
as do 192 pool frames and 256 explosion frames at 4/16 MB, with exact state
hashes and zero audio underruns. The 32 KiB residency fixture is unchanged.
These remain prototype results: platform allocation must move out of the
raster code into an explicit owned workspace, the regular C11 oracle must
remain usable, and fresh PGO plus the complete 4 MB UI/save/capture checks
were still required before promotion. At that point the playable package
remained release 53.

Evidence and scripts: `build/dos-project54-trace`,
`build/native54_water_immediate_trial.py`, `build/native54_water_dense_trial.py`,
`build/native54_dense_proof.py` and `build/native54_dense_validate.py`.

### Native release 55: direct water colours with a compact difference gate

Release 55 stores the native Brighten colours in a caller-owned 44 KiB lookup.
The renderer owns that buffer for its lifetime; the DOS platform allocates it
in conventional RAM and releases it after the raster view is detached.
Palette refreshes reuse the allocation. The raster itself performs no platform
allocation, and the ordinary C11 oracle supplies guarded buffers in regular RAM.
The shared colour representation now lives in `raster_water_color.inc`, while
the byte/prepared phase traversal remains in `raster_water_span.inc`.

RGB565 green/blue bits address the ready native words directly, eliminating
two intermediate index lookups per blended pixel. The first integrated version
used a 64 KiB zero-delta table and crossed the ordinary build's 4 MB startup
boundary. Rotating the native difference's zero gap bit to bit 15 packs its
three five-bit channel differences into 32 KiB instead. This preserves the
exact interpolation while retaining the existing heap reservation and stress
fixtures. The failed version was not packaged. All source WaterFile and
Brighten bytes, animation timing, refraction, filtering and drawing order remain
unchanged. Indexed preprocessing remains identical.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Workload | Release 53 | Release 55 |
| --- | ---: | ---: |
| Straight pool, fixed updates | 45.326 ms | 45.092 ms |
| Pool yaw +1024, fixed updates | 44.699 ms | 44.607 ms |
| Pool yaw -1024, fixed updates | 45.647 ms | 45.541 ms |
| Pool, real-time updates | 45.819 ms | 45.450 ms |
| Level 1 straight combat | 37.309 ms | 37.306 ms |
| Level 1 turning combat | 33.670 ms | 33.698 ms |
| Level 6 straight combat | 40.903 ms | 40.914 ms |
| Level 6 turning combat | 49.568 ms | 49.572 ms |

Fixed pool means improve 0.2..0.5%. Real-time pool throughput rises from
21.83 to 22.00 FPS at 4 MB, with p95/max improving from 46.821/47.443 to
46.069/46.749 ms. At 8 MB it rises from 21.83 to 21.91 FPS, with p95/max
47.363/47.717 to 46.623/47.347 ms. Combat is essentially unchanged. The
start reads 28.01 FPS at 4 MB and 27.82 at 8 MB, versus 28.04 before;
its p95 is 36.43 ms. These small start regressions remain visible in the
report; the water gain does not establish overall Duke3D parity.

The rotated arithmetic proof covers all 16,777,216 native colour pairs and
4,194,304 threshold cases. Both the ordinary C11 and actual optimized-object
raster suites pass, including lookup replacement/release guards. All 22 release
captures, 192 pool frames, 128 explosion frames and 192 byte/scalar frames
match release 53 with exact simulation hashes. The unchanged capacity oracle
passes at 4/16 MB; the real-time 4 MB SB16/mouse/UI/save exercise completes
16 full quickloads with zero underruns. Desktop Release builds. Text/data/BSS
are 1,212,440 / 22,016 / 271,360 bytes. Free memory is 112 KiB after shared
assets and 32 KiB after level 4, versus 88/16 KiB before. The lookup consumes
44 KiB of conventional RAM within the documented lean-boot configuration.

Frozen source and evidence: `build/dos-native55-source` and
`build/dos-project55-trace`. Executable SHA-256:
`67c6981ad49705140597faf6eeb80c4281ce9703be3c79829c8fb6676d465947`.
Archive SHA-256:
`d48a3626c205f73261affca67fcaff85b1a52d07dfd868431ecb929ef44d3d3c`.
The staged `build/dos/ABHD-DOS.zip` changes only `ABHD.EXE`. Final source and
package checks pass; all 241 other native files and all 239 indexed files,
settings and saves are preserved.

A subsequent isolated trial shares phase selection when four pixels have the
same integer U coordinate. Its four captures match, but the straight pool
slows from 44.774 to 44.907 ms; angled views change by only -0.018/-0.023 ms,
and the start slows by 0.026 ms. Those are ordinary-raster fixture timings,
not release measurements. The trial is rejected and does not alter release 55.
Evidence: `build/native56_phase_quad_trial.py` and `build/dos-project56-trace`.

The direct native lookup has four equivalent slots for each input colour:
adding 0/32/64/96 to its masked byte offset changes only the ignored low green
bits. An exhaustive 262,144-input proof verifies this for all RGB565 words.
A private resource-owner trial uses phase-word bits 4..5 to record a same-level
distance of one to four texels. Logical source reads still discard those bits,
and ordinary UV sampling selects an equivalent colour slot without an extra
mask. No extra resident array or on-disk format is introduced.

A C loop around these hints is too expensive: the straight pool rises from
44.794 to 48.067 ms. An assembly trial keeps the original four-pixel loop,
sharing a level only when the hint covers even the worst fractional U start.
It changes that mean to 44.407 ms; +1024/-1024 angles read 44.494/45.443 ms
versus 44.497/45.431 before, and the start is essentially unchanged. These
remain ordinary-raster/IO fixture timings linked to release 55's other PGO
objects, not promoted release performance.

The assembly trial passes the expanded C11 oracle, including all source bytes,
the additional step/class boundaries and a phase/output overlap case. All
192 pool frames and simulation hashes match release 55, with zero underruns.
Integration must retain all duplicate lookup slots, encode hints only in the
mutable resource owner, document the prepared-word field, and preserve legacy
zero hints and the byte/indexed APIs. Fresh PGO and the full 4 MB checks remain
required. At that point the playable package remained release 55. Evidence:
`build/dos-project57-trace`, `build/native57_water_run_asm_trial.py` and
`build/native57_run_validate.py`.

### Native release 58: prepared phase runs

Release 58 integrates that assembly trial into the shared pixel kernel.
The mutable water-resource owner records a conservative circular run of one
to four equal levels in prepared phase-word bits 4..5; the original level
remains in bits 10..15. Logical source views still reproduce every original
WaterFile byte, including odd bytes and nonuniform source records. The disk
format, allocation size and animation timing are unchanged. Legacy prepared
words with zero hints remain valid, as do the byte and indexed APIs.

Four row pixels share phase selection only when the run covers the largest
possible fractional U start. An overlapping output/phase bank disables that
sharing to preserve per-pixel source reads. Both background samples are read
before each forward store. All 1,024 native lookup slots per brightness row
remain populated: their duplicate entries absorb the hint bits without extra
masking in the general UV kernel. This implements the existing
`amiga/AB3DI.s:texturedwater` sampling and Brighten arithmetic without a new
resident table or a change to filtering, refraction or drawing order.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Workload | Release 55 | Release 58 |
| --- | ---: | ---: |
| Straight pool, fixed updates | 45.092 ms | 44.635 ms |
| Pool yaw +1024, fixed updates | 44.607 ms | 44.602 ms |
| Pool yaw -1024, fixed updates | 45.541 ms | 45.535 ms |
| Pool, real-time updates | 45.450 ms | 44.930 ms |
| Level 1 straight combat | 37.306 ms | 37.354 ms |
| Level 1 turning combat | 33.698 ms | 33.679 ms |
| Level 6 straight combat | 40.914 ms | 40.971 ms |
| Level 6 turning combat | 49.572 ms | 49.567 ms |

The straight fixed pool improves 1.01%; its p95/max improve from
45.969/46.009 to 45.524/45.563 ms. Angled pool means are essentially unchanged;
the -1024 p95/max move from 45.970/46.263 to 46.089/46.278 ms. Real-time pool
throughput rises from 22.00 to 22.26 FPS at 4 MB, with p95/max improving from
46.069/46.749 to 45.632/46.430 ms. At 8 MB it rises from 21.91 to 22.26 FPS,
with p95/max 46.623/47.347 to 45.631/46.431 ms. Combat remains essentially
unchanged. The start reads 27.85 FPS at both memory sizes, versus 28.01/27.82
before; p95/max are 36.39/75.14 ms. The small 4 MB start regression is retained
in the report. These gains do not establish Duke3D parity: its separately
validated waterside counter has a median of 34 FPS, with different geometry,
effects and measurement semantics.

Both the ordinary strict C11 and actual optimized-object raster suites pass.
They check 262,144 source bytes, 65,536 prepared hints, all 22,528 lookup slots
and 262,144 native input/hint aliases. Byte, legacy prepared and hinted prepared
paths each run 163,268 independent channel-boundary pairs and 8,192 rounded
colour checks. Additional U-step boundaries, long carry/wrap walks and an
explicit phase/output alias case pass. The existing exhaustive native-colour,
zero-delta threshold, workspace replacement and release proofs remain valid.
Indexed preprocessing matches release 55 exactly.

All 22 release captures, 192 pool frames, 128 explosion frames and 192 additional
byte/scalar frames match release 55, with exact simulation hashes. The unchanged
32 KiB residency fixture passes at 4/16 MB. The 4 MB real-time SB16/mouse/UI/save
exercise completes 16 full quickloads with zero audio underruns; desktop Release
also builds. Text/data/BSS are 1,213,464 / 22,016 / 271,360 bytes: 1,024 extra
text bytes, no additional resident array. Shared-assets/level-4 free memory
remains 112/32 KiB, with the existing heap reservation retained.

Frozen source and evidence: `build/dos-native58-source` and
`build/dos-project58-trace`. Executable SHA-256:
`c56dd8dbe4104058bbd7878d43a67d544b77a8076235315fb0f9cd20fe8235e1`.
Archive SHA-256:
`7a350dd3205f073126cd05fc7d56a2852d979cd655278559cda8cd15b8f5c612`.
The staged `build/dos/ABHD-DOS.zip` changes only `ABHD.EXE`. Final source and
package checks pass; all 241 other native files and all 239 indexed files,
settings and saves are preserved. Reproduction scripts are
`build/native58_fresh.py`, `build/native58_validate.py` and
`build/native58_final_check.py`; the staging audit must use its saved release-55
baseline after release 58 has been installed.

### Wall probes after release 58

Two private diagnostics examine the remaining vertical wall calls in the pool,
start and level-6 explosion views. No eligible columns have at least eight
pixels and a positive step of at most half a texel; the small-step work is
already handled by the row path. No called 32-entry wall palette is entirely
one colour, and no texture mask is zero. Neither proposed cache/fill has a
measured workload to accelerate, so neither is implemented. Instrumented
captures match their baselines, with zero underruns; their timings are not
release performance. Evidence: `build/dos-project59-trace`,
`build/native59_wall_probe.py` and `build/native59_wall_solid_probe.py`.

A private UV trial keeps both coordinates in registers for the native prepared
path when the refracted background rows are 640 bytes apart. U retains its
fraction and integer byte at the top; V rotates its fraction above its integer
byte. SHRD forms the exact original packed UV word. ADD/ADC and a gap-bit mask
every eight pixels retain all fractional, byte and offset carries. The V register
is borrowed for a blend pointer only when the shaded colour actually changes.

| Ordinary-raster fixture | Baseline | Four pixels | Eight pixels |
| --- | ---: | ---: | ---: |
| Straight pool | 44.380 ms | 44.371 ms | 44.429 ms |
| Pool yaw +1024 | 44.493 ms | 44.355 ms | 44.255 ms |
| Pool yaw -1024 | 45.445 ms | 45.268 ms | 45.189 ms |
| Start | 36.283 ms | 36.309 ms | 36.309 ms |

The eight-pixel trial passes the complete C11 oracle plus 4,096 additional
legacy/hinted UV spans covering both source directions, other strides, alpha
swaps, long walks, tails and overlapping backgrounds. All 192 pool frames and
simulation hashes match release 58, with zero underruns. An independent host
proof checks 21,156 starting-coordinate/step cases and 888,552 samples. The
additional test buffers are allocated only while their check runs, retaining
the unrelated long floor test's existing 4 MB memory budget. These timings
are linked to release 58's other PGO objects; fresh integrated PGO and the full
4 MB verification are still required before promotion. Evidence:
`build/dos-project60-trace`, `build/native60_uv_proof.py`,
`build/native60_water_uv_trial.py`, `build/native60_water_uv8_trial.py` and
`build/native60_validate.py`.

### Native release 61: register-based angled water

Release 61 integrates the eight-pixel UV traversal. A pure extraction first
parameterizes the existing native difference and blend operations; native and
indexed preprocessing remain identical at that step. The new
`raster_water_uv.inc` instantiates one traversal for each adjacent-row direction,
sharing those colour operations with the existing samplers. Prepared UV spans
with other source distances retain the general kernel. Legacy phase words,
run hints, byte/indexed APIs, source/output aliases and forward drawing order
keep their existing contracts. No resident lookup, resource allocation, disk
format, resolution, filtering or animation change is introduced.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Workload | Release 58 | Release 61 |
| --- | ---: | ---: |
| Straight pool, fixed updates | 44.635 ms | 44.644 ms |
| Pool yaw +1024, fixed updates | 44.602 ms | 44.324 ms |
| Pool yaw -1024, fixed updates | 45.535 ms | 45.220 ms |
| Pool, real-time updates | 44.930 ms | 44.927 ms |
| Level 1 straight combat | 37.354 ms | 37.363 ms |
| Level 1 turning combat | 33.679 ms | 33.636 ms |
| Level 6 straight combat | 40.971 ms | 40.957 ms |
| Level 6 turning combat | 49.567 ms | 49.555 ms |

Angled pool means improve 0.62/0.69%; their p95/max move from
45.129/45.137 to 44.860/44.878 ms and from 46.089/46.278 to 45.727/45.972 ms.
Straight water and combat are essentially unchanged. Straight fixed-pool
p95/max move from 45.524/45.563 to 45.535/45.571 ms. Real-time pool performance
remains 22.26 FPS at both 4 and 8 MB, with 4 MB p95/max 45.629/46.431 ms.
The start remains 27.85 FPS at both memory sizes, with p95/max 36.38/75.13 ms.
Across releases 58 and 61, real-time pool throughput improves from release 55's
22.00 to 22.26 FPS; this still falls short of the separate Duke3D waterside
reference and does not establish broader moving-gameplay parity.

Both the ordinary strict C11 and actual PGO-object oracles pass in 4 MB,
including all existing tests and the 4,096 new UV spans. Two explicit
17-pixel phase/output alias walks cover both normalized source directions,
eight-pixel groups and tails. The sequential floor, wall and sprite DDA checks
now share one pair of full-surface test images, retaining all original pixels,
cases and guards, including all 1,331 long floor walks and the 16 sprite guard
pixels. This removes duplicate test residency without reducing the game's heap
or its unchanged 32 KiB residency fixture. These test-only edits are recorded
separately in `test-shared-workspace.json`; the tested PGO executable and its
runtime source remain unchanged by that harness correction.

All 22 release captures, 192 pool frames, 128 explosion frames and 192 retained
byte/scalar frames match release 58 with exact simulation hashes. The capacity
oracle passes at 4/16 MB. The real-time 4 MB SB16/mouse/UI/save exercise completes
16 full quickloads with zero audio underruns. Indexed preprocessing remains
identical. Text/data/BSS are 1,217,560 / 22,016 / 271,360 bytes, adding 4,096 text
bytes to release 58. The UI exercise reports 108 KiB free after shared assets
and 44 KiB at its post-load snapshot, versus 112/32 KiB in release 58; the
changed post-load allocator snapshot is not a claim of reduced asset storage.

Frozen source and evidence: `build/dos-native61-source` and
`build/dos-project61-trace`. Executable SHA-256:
`e9e69a673618b7091b825a9d19c97408358d964e2f216cbd911779486fb0896b`.
Archive SHA-256:
`950479244031da183b76d197fdbf0a4c5bbdf7534064fc2643b89481addd04b3`.
The staged `build/dos/ABHD-DOS.zip` changes only `ABHD.EXE`. Final source/package
checks pass; all 241 other native files and all 239 indexed files, settings and
saves are preserved. Reproduction scripts are `build/native61_fresh.py`,
`build/native61_finish_checks.py`, `build/native61_validate.py` and
`build/native61_final_check.py`. After staging, use the final check rather than
rerunning the audit against the now-replaced release-58 archive.

### Wall profiling after release 61

A sampled-column probe finds no source-index-uniform columns in the pool,
start or level-6 explosion views. The pool has no columns whose complete
palette-mapped texture or actual sampled walk is one colour. The start has
only 3,706 full-column and 10,873 sampled-walk row pixels out of 1,618,676;
no complete wall-row call qualifies. Those counts do not justify a fill cache.
All three captures match release 61, with zero underruns. Evidence:
`build/native62_wall_column_probe.py` and `build/dos-project62-trace`.

A separate diagnostic renderer, linked to the actual release-61 raster and
other PGO objects, measures 11.520 ms in walls and 14.271 ms in water in the
straight pool. Generated wall rows account for 4.921 ms. At yaw +1024 walls
take 19.874 ms and water 9.240 ms, with no row-kernel work. The start has
16.216 ms of wall work, including 3.591 ms in rows; the explosion view has
10.703/3.110 ms. These instrumented ordinary-renderer figures identify costs,
not release performance. All four captures match; zero underruns. Evidence:
`build/native62_world_profile.py` and `world-profile.json` in that trace.

### Native wall-pair prototype

A private row program packs two original five-bit indices into DL/DH and uses
one sparse DWORD palette lookup/store for two native pixels. Its 32 KiB heap
workspace has 1,024 populated entries, indexed by `(right<<8)|left`; palette
contents are compared before reuse, including changes at the same address.
Rebuilding that table for every palette loses time on small walls:

| Ordinary-raster fixture | Baseline | Every row call | 4,096-pixel gate | 8,192-pixel gate |
| --- | ---: | ---: | ---: | ---: |
| Straight pool | 44.425 ms | 43.105 ms | 43.080 ms | 43.121 ms |
| Start | 36.304 ms | 38.992 ms | 36.670 ms | 36.328 ms |
| Level 6 explosion | 43.380 ms | 43.483 ms | 43.309 ms | 42.808 ms |

The 8,192-pixel version leaves smaller spans on their existing program unless
the palette is already cached. It passes the complete C11 oracle, all 1,024
colour pairs, palette replacements and alternating DWORD alignment. Its 192
pool frames/state hashes match release 61. The unchanged 32 KiB residency
fixture passes at 4/16 MB for both explosion scenes, with all 128 images/state
hashes matching across memory sizes. All 22 ordinary game starts/turning
captures match release 61 at 4 MB. Underruns remain zero. These are prototype
results; caller-owned integration, fresh PGO and the full 4 MB UI/save checks
were still required at that point. Evidence: `build/dos-project63-trace`,
`build/native63_wall_pair_trial.py`, `build/native63_wall_pair_gate.py`,
`build/native63_validate.py` and `build/native63_start_checks.py`.

### Native release 64: paired native wall-row output

Release 64 integrates the 8,192-pixel gate with explicit renderer ownership.
The renderer allocates one 32 KiB `DosWallPairLookup` at initialization, binds
it to the raster, and detaches it before freeing it at shutdown. The raster
performs no allocation. Its palette snapshot owns all 32 source colours;
content comparison handles in-place palette edits without retaining an asset
pointer. A pure extraction first moves the row program and traversal into
`raster_wall_rows.inc`, with complete native/indexed preprocessing unchanged.
Single/pair programs then share that template, including clipping, coordinate
wrap, repeated-row copies, chunk boundaries and odd tails. This preserves
`WallRoutine3.ChipMem.s` five-bit source sampling and every native palette word.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Workload | Release 61 | Release 64 |
| --- | ---: | ---: |
| Straight pool, fixed updates | 44.644 ms | 43.353 ms |
| Pool yaw +1024, fixed updates | 44.324 ms | 44.304 ms |
| Pool yaw -1024, fixed updates | 45.220 ms | 45.199 ms |
| Pool, real-time updates | 44.927 ms | 43.586 ms |
| Level 1 straight combat | 37.363 ms | 37.199 ms |
| Level 1 turning combat | 33.636 ms | 33.686 ms |
| Level 6 straight combat | 40.957 ms | 40.372 ms |
| Level 6 turning combat | 49.555 ms | 49.544 ms |

Real-time pool throughput rises from 22.26 to 22.94 FPS at both 4 and 8 MB,
about 3.1%. At 4 MB p95/max improve from 45.629/46.431 to 44.210/44.475 ms.
The fixed pool improves 2.9%, with p95/max 45.535/45.571 to 44.123/44.275 ms.
Angled views are essentially unchanged, as their walls do not use the row
path. Level 6 straight combat improves 1.4%; its p95/max move from
49.864/52.351 to 48.883/51.627 ms. Level 1 turning combat is slightly slower
in mean. The start reads 27.80 FPS at both memory sizes versus 27.85 before,
with p95/max 36.45/75.15 ms versus 36.38/75.13 ms. These small regressions
remain in the report. Duke3D parity is still open.

The ordinary C11 and actual PGO-object suites pass, including all 1,024 colour
pairs across six palette/lifecycle passes, guarded workspace replacement,
same-address palette changes, detach/rebind, repeated release and original
unbound drawing. Alternating DWORD alignment, nonstandard pitch, odd tails
and complete wall guards match the independent reference. All existing water,
sprite, movement, rounding and source-byte checks remain. All 22 release
captures, 192 pool frames, 128 explosion frames and 192 retained-byte/scalar
frames match release 61 with exact state hashes. The unchanged 32 KiB residency
fixture passes at 4/16 MB; the real-time 4 MB SB16/mouse/UI/save exercise
completes 16 full quickloads with zero underruns. Desktop Release builds.
Indexed preprocessing and its staged package remain unchanged.

Text/data/BSS are 1,220,632 / 22,016 / 271,360 bytes, adding 3,072 text bytes.
The new lookup consumes 32 KiB of the renderer's heap. The existing heap
reservation is retained. The UI run reports 100 KiB free after shared assets
and 44 KiB at its post-load snapshot; these allocator snapshots do not replace
the residency test or imply that the lookup has no memory cost.

Frozen source and evidence: `build/dos-native64-source` and
`build/dos-project64-trace`. Executable SHA-256:
`0e62357341b8c7b13167c788232d636afd308739eb9774c837fa4d952e424b93`.
Archive SHA-256:
`be613d60de6a8cd00aa1643aa75441ff7773d2d60e7e3748e4576ffcad45f068`.
The staged `build/dos/ABHD-DOS.zip` changes only `ABHD.EXE`. Source/package
checks pass; all 241 other native files and all 239 indexed files, settings
and saves are preserved. Reproduction scripts are `build/native64_fresh.py`,
`build/native64_validate.py` and `build/native64_final_check.py`; after staging,
use the final check rather than the audit against the replaced release-61 ZIP.

Two subsequent private diagnostics retain release 64 as the playable build.
The first measures conservative phase-run coverage for groups of 4/8/16 using
the current prepared words. In the straight pool, 572,724 of 965,868 tested
four-pixel positions qualify (59.3%), versus 157,888 of 935,536 for eight
(16.9%) and zero of 873,328 for sixteen. Scanning the underlying levels beyond
the current four-texel hint limit raises eight/sixteen coverage only to
330,616/125,664 pixels (35.3/14.4%). Both angled views use prepared UV spans
and never enter the horizontal row sampler. All three captures match and
underruns remain zero. These counts do not justify blindly extending the
phase format or duplicating a sixteen-pixel shader. Evidence:
`build/native65_water_hint_probe.py` and `build/dos-project65-trace`.

The second times calls to the actual release-64 water raster from an ordinary
diagnostic renderer. Straight water takes 15.686 ms, with 12.130 ms inside
168 raster calls per measured frame; yaw +1024 takes 9.930 ms, including
8.200 ms in 82 raster calls. These nested timings include instrumentation
overhead and are not release frame times. The renderer-only profile without
these extra timestamp pairs measured 14.271/9.240 ms of water earlier.
The start and explosion controls make no water calls. All four captures match,
with zero underruns. The remaining water cost is primarily in the shader,
while angled walls remain a separate substantial cost. Evidence:
`build/native66_water_cost_probe.py` and `build/dos-project66-trace`.

### Varying-coordinate column pairs

A per-wall probe groups consecutive interior columns only while their native
palette and mask match. At pool yaw +1024, 3,141,400 of 4,118,190 core pixels
belong to groups with at least 8,192 overlapping pixels; yaw -1024 has
2,961,358 of 4,152,839. Those large groups retain more than 99% of their pixels
in adjacent columns' common vertical intervals. The start also has one large
group per draw; the straight pool and explosion view have none. All five
diagnostic captures match release 64, with zero underruns. Evidence:
`build/native67_wall_group_probe.py` and `build/dos-project67-trace`.

A private two-column program keeps both original coordinates and steps. It
draws the common rows together and retains independent draws above/below them.
Its independent-coordinate loop saves only 0.13..0.21 ms in angled views.
Specializing equal normalized steps and equal normalized starts/steps shares
coordinate work as well as native palette lookup/output:

| Ordinary-renderer/raster fixture | Baseline | Independent walks | Shared-coordinate cases |
| --- | ---: | ---: | ---: |
| Straight pool | 44.154 ms | 44.255 ms | 44.243 ms |
| Pool yaw +1024 | 45.178 ms | 44.972 ms | 43.574 ms |
| Pool yaw -1024 | 46.011 ms | 45.883 ms | 44.621 ms |
| Start | 37.834 ms | 37.816 ms | 37.851 ms |
| Level 6 explosion | 44.166 ms | 44.336 ms | 44.367 ms |

A tighter projected-area gate improves the private start to 37.774 ms but
adds projection work and only slightly changes the other controls. The
integration keeps the simpler screen-space gate. An explicit early-clobber
offset operand fixes the generated program's EBP role even if input values
coincide. The selected private sampler passes the complete C11 suite plus
1,256 independent span cases and 320 focused cases covering every eight-row
tail length, all five native masks, four sampling modes and both alignments.
It retains 192 exact pool frames/state hashes, the unchanged 32 KiB residency
fixture at 4/16 MB with 128 explosion images/state hashes, and all 22 ordinary
4 MB game captures. No new heap or persistent table is required: the programs
reuse the existing bounded code workspace and native pair lookup. These are
prototype measurements; fresh integrated PGO and full 4 MB checks were still
required at that point. Evidence: `build/dos-project68-trace` through
`build/dos-project70-trace` and the corresponding `build/native68_*`,
`build/native69_*` and `build/native70_*` scripts.

### Release 71: integrated column pairs

The varying-coordinate column sampler is now integrated, built with fresh PGO
and staged in `build/dos/game/ABHD.EXE`, `build/dos/ABHD.exe` and
`build/dos/ABHD-DOS.zip`. The native wall batch groups adjacent interior
columns sharing a palette and mask. Independent, common-step and equal-walk
programs reuse release 64's 32 KiB colour-pair lookup and 2,305-byte code
workspace. Original upper/lower pieces, caps, edge copies, projection and
clip registration preserve `WallRoutine3.ChipMem.s:ScreenWallstripdraw` /
`walldraw` samples and ordering. The scalar helper was extracted and checked
before integration. Indexed renderer and raster preprocessing remain exact.

Fresh PGO, normal/486_slow, 40,000 cycles, 4 MB, SB16/mouse, 320x240 RGB565:

| Workload | Release 64 mean | Release 71 mean | Release 64 p95/max | Release 71 p95/max |
| --- | ---: | ---: | ---: | ---: |
| Straight pool, fixed updates | 43.353 ms | 43.464 ms | 44.123/44.275 ms | 44.353/44.400 ms |
| Pool yaw +1024, fixed updates | 44.304 ms | 42.742 ms | 44.839/44.857 ms | 43.279/43.303 ms |
| Pool yaw -1024, fixed updates | 45.199 ms | 43.861 ms | 45.707/45.951 ms | 44.336/44.593 ms |
| Pool, real-time updates | 43.586 ms | 43.751 ms | 44.210/44.475 ms | 44.417/44.604 ms |
| Level 1 straight combat | 37.199 ms | 37.384 ms | 51.513/56.867 ms | 51.633/57.103 ms |
| Level 1 turning combat | 33.686 ms | 33.710 ms | 59.403/70.078 ms | 58.512/70.708 ms |
| Level 6 straight combat | 40.372 ms | 40.559 ms | 48.883/51.627 ms | 49.094/51.998 ms |
| Level 6 turning combat | 49.544 ms | 48.672 ms | 59.055/62.933 ms | 59.946/64.057 ms |

Angled pool frame times improve 3.53% and 2.96%. Straight real-time pool
throughput regresses slightly, 22.94 to 22.86 FPS at 4 MB and 22.94 to
22.80 FPS at 8 MB. The 8 MB pool p95/max change from 44.208/44.474 to
44.742/45.065 ms. At both memory sizes the start changes from 27.80 to
27.76 FPS, with p95/max 36.45/75.15 to 36.51/75.66 ms. Level 6 turning
combat improves in mean but has worse tail times. These regressions remain
part of the release assessment. Duke3D water/moving parity is still open.

The ordinary C11 and actual PGO-object raster suites pass, including 1,576
independent column-span cases: 1,256 mixed cases and 320 focused cases covering
all eight tail lengths, five masks, four sampling modes and both alignments.
Full output guards, unsigned coordinate wrap, caps, clipping, palette/workspace
replacement and the existing unbound path match the independent reference.
All 22 game captures, 192 pool frames, 128 explosion frames and 192 retained
byte/scalar frames match release 64, including simulation hashes. The original
32 KiB residency fixture passes at 4/16 MB. The full 4 MB SB16/mouse/UI run
completes 16 quickloads with zero audio underruns. Desktop Release builds.

Text/data/BSS are 1,224,216 / 22,016 / 272,384 bytes: +3,584 text and +1,024
BSS bytes versus release 64. No new heap allocation or persistent lookup is
introduced. The frame-local descriptor array uses about 6,400 bytes of the
existing 128 KiB stack. The heap reservation remains 1,280 KiB minus 48 bytes.
The 4 MB UI run reports 96 KiB free after shared assets and 40 KiB at its
post-load snapshot, versus 100/44 KiB before; the residency fixture remains
unchanged.

Frozen source and evidence: `build/dos-native71-source` and
`build/dos-project71-trace`. Executable SHA-256:
`e4037599d3c1fbb6a3ac2959786d4442ce66fedb619b8ad7918f9859944778d2`.
Archive SHA-256:
`ef60bfb5069b426bab45388a09f39776fb8421a727f26747e674ac70faeabef1`.
The ZIP changes only `ABHD.EXE`; all 241 other native files/settings/saves and
239 indexed files are preserved. The previous package is retained under
`build/dos-project71-trace/previous-package`. Reproduction scripts are
`build/native71_fresh.py`, `build/native71_validate.py` and
`build/native71_final_check.py`. Use the final check after staging; the earlier
audit compares against the replaced release-64 archive.

A subsequent private trial tested minimum batch widths of 64 and 96 columns.
Matched builds use the actual release-71 PGO raster/other engine objects and
ordinary renderer objects for all three variants. The 64-column gate saves
0.059 ms in the straight pool but costs 0.072 ms at the start and slightly
slows both angled views. The 96-column gate costs about 0.23 ms in each angled
view despite a 0.155 ms explosion-view gain. Both are rejected; release 71
retains the simple screen-space gate. All five captures per variant match,
with zero underruns. An initial comparison accidentally mixed raster object
types; its results are preserved as `rejected-mixed-object-*` and excluded.
Corrected evidence: `build/native72_width_gate_trial.py` and
`build/dos-project72-trace/width-trials.json`. No further runtime experiment
is in progress.

### Enemy death animation at low frame rates

Marine death poses were held too long when a display update latched multiple
50 Hz game ticks. The corpse path accumulated `temp_frames` but discarded the
extra ticks after advancing only one table entry. At 25 updates/s, a marine's
first two ten-tick poses each lasted about 0.4 seconds instead of 0.2 seconds.

`enemy_update_corpse_animation` now owns corpse validation and sequence
advancement. It preserves the full elapsed tick count for the original
`NormalAlien.s`, `HalfWorm.s`, `MutantMarine.s`, `ToughMarine.s` and
`FlameMarine.s` death paths: each subtracts `TempFrames` from `ThirdTimer`
before indexing `.dyinganim`. The port's reversed tables advance by that
same count and retain the final corpse pose. `BigRedThing.s` and `BigClaws.s`
retain their separate `add.w #1,10(a0)` cadence. Authored vector/billboard
props retain their existing guard. No animation-speed multiplier or new
timing constant is introduced.

The helper was extracted before changing timing; the existing 429 corpse
frame/blast-strength cases and weapon/debris/audio checks still pass.
`tests/feedback_corpses.c` adds 1,200 independent original-countdown/frame
checkpoints across five timed enemy types and six update cadences, including
two/three/five/fifteen elapsed ticks and uneven/zero-tick updates. The old
code fails this test at 25 updates/s. The corrected code passes in WebAssembly
and native DOS, including a separate driver linked against the actual fresh
PGO engine objects. DOS checks use normal/486_slow, fixed 40,000 cycles and
4 MB RAM. Per-call red-enemy sequences, persistent corpses and authored props
also pass. Desktop Release builds. Evidence is under
`build/dos-animation-trace`; the DOS driver uses the original level_h geometry
with short DOS filename aliases.

Fresh compiler feedback completes all 27 training scenarios. All 22 optimized
captures match both the new ordinary build and release 71's single-tick
captures. The real-time 4 MB SB16/mouse/UI exercise completes 16 full quickloads
with zero audio underruns. Text/data/BSS remain
1,224,216 / 22,016 / 272,384 bytes; the fix adds no allocation or lookup.

The verified executable is staged in `build/dos/game/ABHD.EXE`,
`build/dos/ABHD.exe` and `build/dos/ABHD-DOS.zip` (3,433,368 bytes).
Executable SHA-256:
`2570f6e14d39caf44bab7336134338162baf31d749d398c3d49a57b6d736b753`.
Archive SHA-256:
`a6b1fd5597aefa1518291bc1aeaa150800c2166fe419cd438c5bc562add627d9`.
Only `ABHD.EXE` changes in the archive. All 241 other native files/settings/saves
and 239 indexed files are preserved. The previous package is under
`build/dos-animation-trace/previous-package`. Build/profiling output is under
`build/dos-animation`; source digests, before/after regression logs and staging
evidence are under `build/dos-animation-trace` and `build/feedback-tests`.

### Plain label areas on the small DOS HUD keys

The small DOS HUD badges omit the PASS inscription. The original mask-aware
filter was first extracted into `display_key_hud_minify`; the helper now fills
only the original 15x5 inscription at (10,23) with the card's own paper colour
before reducing it. Source coordinates come from the original 32x32 type-5
cards in `ObjDraw3.ChipRam.s:KEYS_FRAMES`.

This retains the original 16x16 badge shape, key art, layout, ownership
underlines and coloured/grey caching. Only the inscription's 8x3 filtered
area can change. World/automap sprites and desktop HUD preparation retain
their original source pixels. Preparation uses the existing in-place cache
buffer, with no new allocation, per-frame filtering or draw call. Final
wordless-badge build and capture evidence is under `build/dos-no-pass-trace`.

The staged native executable retains the animation release's 30 unchanged
PGO engine objects and rebuilds the display unit with O3/LTO, without applying
stale feedback to the edited function. Its fixed-tick 128-frame start compares
at 36.65 ms before / 36.64 ms after (27.28 / 27.29 FPS), with every captured
pixel outside the four 8x3 inscription areas identical. Coloured and grey key
captures verify blank label interiors while retaining the original edge
shading. The real-time start passes at 27.74 FPS, mean 36.05 ms, at
normal/486_slow, 40,000 cycles, 4 MB, SB16 and mouse, with zero underruns.

The full 4 MB UI/save/load correctness exercise uses 200,000 cycles and fixed
ticks; those timings are excluded from performance results. All 16 quickloads,
grey cutouts, HUD bounds/readbacks, 24 weapon frames, menus and sixteen text
screens pass, with zero underruns. Text/data/BSS are
1,233,432 / 22,016 / 271,360 bytes (+9 KiB text / -1 KiB BSS compared with the
animation build). The level-4 post-load snapshot reports 36 KiB free versus
40 KiB before. The existing heap reservation and image allocations are retained.

The verified native package is staged in `build/dos/game/ABHD.EXE`,
`build/dos/ABHD.exe` and `build/dos/ABHD-DOS.zip` (3,412,643 bytes).
Executable SHA-256:
`aa394ac24345f3f6ed7fe388d35bcdb88cc051140586931e45ac904c267dabf4`.
Archive SHA-256:
`ef9af095e8dececaf13a27dc715f2178bfccfda18e7c3190ac9557b397ab4255`.
Only the executable's contents change in the archive. Staging preserves all
241 other native files/settings/saves and all 239 indexed files. The previous
package is under `build/dos-no-pass-trace/previous-package`; reproduction and
staging scripts are `build/build_no_pass.py` and `build/stage_no_pass.py`.

### Optional smaller DOS game views

DOS Options now includes SCREEN SIZE. Left/Right selects 100%, 80%, 60% or
40%; Enter cycles to the next smaller size, then wraps to full size. The choice
saves as `dos_screen_size` in `AB3D.INI` and is preserved when loading an older
full save. The default is 100%. The native video mode, HUD, map and menus keep
their size; reduced views draw at 1:1 pixels in the centre of a black border.

| Setting | RGB565 320x240 view | Indexed 320x200 view |
| --- | --- | --- |
| 100% | 320x240 | 320x200 |
| 80% | 256x192 | 256x160 |
| 60% | 192x144 | 192x120 |
| 40% | 128x96 | 128x80 |

The renderer retains its original full-size framebuffer, clip/scratch arrays
and largest weapon-cache reservation. Screen changes select a compact view
inside those allocations, reset view-dependent clipping/projection caches and
clear incompatible water history. Shared assets and weapon caches are prepared
at full size before applying the saved choice. The existing projection and
wall/floor/water/sprite samplers draw at the selected dimensions. The crosshair
uses the game-view rectangle; HUD and menu layout use the physical surface.

The native presenter copies reduced rows and clears their border in one pass,
keeping the full-size contiguous-copy/direct-canvas paths. This avoids the
separate SDL rectangle fills and intermediate surface blit that initially made
the 80% view slower. Compiler feedback now covers all four sizes: 27 ordinary
training scenarios plus four raster scenes, 31 total. Cold settings and view
setup/diagnostic code are optimized for size; heap reservation remains unchanged.

Real-time 128-frame starting-scene measurements use normal/486_slow,
40,000 cycles, 4 MB, 320x240 RGB565, SB16 and mouse:

| Size | FPS | Mean | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| 100% | 27.99 | 35.73 ms | 36.46 ms | 76.26 ms |
| 80% | 28.60 | 34.97 ms | 34.28 ms | 91.78 ms |
| 60% | 34.48 | 29.01 ms | 28.29 ms | 91.35 ms |
| 40% | 42.15 | 23.72 ms | 22.98 ms | 91.01 ms |

The smaller views retain worse cold-start maxima in this sample. Interactive
size changes render their preview while paused, before resetting the game clock.
These figures describe the starting scene, not a guarantee for every level.

The settings regression covers defaults, all four INI round trips, duplicate-key
avoidance, invalid values and bounds. DOS diagnostics compare every presented
pixel against the compact framebuffer and black border, verify renderer/water
history remains unchanged by presentation, retain the framebuffer pointer across
32 switches and compare 96 scaled weapon frames with the original draws. Native
and indexed 4 MB runs pass; 200,000-cycle correctness checks are excluded from
performance results. The actual menu decrease/increase/save path also passes.
All 22 full-size default captures match the previous renderer outside the
already removed old PASS lettering. Desktop Release builds. Evidence and
reproduction scripts are under `build/dos-screen-size-trace`,
`build/build_screen_size_fix.py`, `build/measure_screen_sizes.py` and
`build/stage_screen_size_fix.py`.

The final optimized build completes the real-time level-4 UI exercise at
40,000 cycles with 4 MB, SB16 and mouse: all 16 full quickloads, all save slots,
screen-size menu changes/persistence, weapon/HUD/readbacks and sixteen text
screens pass with zero audio underruns. Text/data/BSS are
1,222,680 / 22,016 / 272,384 bytes. The shared-assets snapshot has 96 KiB free;
the level-4 snapshot has 40 KiB free. The indexed 4 MB UI exercise also passes
at 200,000 cycles with fixed ticks, used for correctness only.

The updated native package is staged in `build/dos/game/ABHD.EXE`,
`build/dos/ABHD.exe` and `build/dos/ABHD-DOS.zip` (3,433,699 bytes).
Executable SHA-256:
`bbdf30cd901706a1a851a85181258d829417ad979e17a99f92b25571ad859aeb`.
Archive SHA-256:
`273b6e0e4ff02fd7ebf45d2a99a81544923402353ae43b33f66ed437cf9affa6`.
Archive changes are limited to the executable, default INI and README. Local
staging updates the executable and README, retaining 240 other native files
including existing settings/saves and all 239 indexed files. Previous native
artifacts are under `build/dos-screen-size-trace/previous-package`; final source
and package hashes are recorded in `source-freeze.json` and `staging.json`.

### Level-end and death fades

DOS now retains the opacity requested by
`control_level_complete_fade_tick` and `control_game_over_fade_tick` in
`src/control_loop.c`. Previously `display_set_screen_tint` forced every
nonzero opacity to 255, and presentation used an opaque rectangle. The first
level-end fade tick therefore replaced the image with solid white.

The DOS damage-flash helper is now `dos_ui_tint`, sharing its small native
component/index lookup tables with the white completion and red death fades.
It blends only the presentation surface, starts every tick from the retained
world image and refreshes indexed colors when the level palette changes.
No additional framebuffer is allocated. The existing PC fade colors, music
progress and opacity remain unchanged; the original music lifecycle is
`amiga/AB3DI.s:playWellDone` / `playGameOver`.

The regression harness calls the real outcome callbacks and checks every
captured pixel at quarter, half and full progress. It also checks repeated
presentation, switching from red to white, clearing the tint, renderer history,
next-level loading, death returning to the menu and final-level completion:

```powershell
python tools/check_dos_fades.py --build-dir build/dos-fade --dosbox <dosbox.exe> --cycles 40000
python tools/check_dos_fades.py --build-dir build/dos-fade-indexed --dosbox <dosbox.exe> --cycles 40000
```

Both use normal/486_slow, 4 MB and SB16. The default 200,000 cycles are for
correctness; `--cycles 40000` selects the existing hardware-like profile.

Both formats pass five scenarios at 40,000 cycles with 4 MB: levels 1 and 16
at 100% and 60%, plus death on level 1. Every fade capture matches the blend
equation, repeated frames are identical, clearing restores the source image
exactly and outcome music reports zero underruns. The native checks use the
optimized compiler-feedback candidate. All 22 ordinary gameplay captures also
match that candidate. Desktop Release builds successfully. Reports and captures
are under `build/dos-fade/pgo/fade-checks` and
`build/dos-fade-indexed/fade-checks`; earlier correctness reports are retained
under `build/dos-fade-trace`.

The fresh native build completes 31 compiler-feedback training scenarios,
all 22 capture comparisons and the real-time 4 MB level-4 SB16/mouse UI,
save/load and briefing exercise. The verified executable is staged in
`build/dos/game/ABHD.EXE`, `build/dos/ABHD.exe` and
`build/dos/ABHD-DOS.zip` (3,437,193 bytes). Executable SHA-256:
`6ecbadeb746b66e4af933b2bd0d5628d0b381af9188f4de270e27105660e5201`.
Archive SHA-256:
`3ccebe81c7a1f919be5e9442e3d106aa61408431b3ac8364b40a0c304b24320a`.
Staging preserves all 241 other installed files, including local settings and
saves. The ZIP also picks up the preceding source commit's yellow-crosshair
default and updated controls README. Previous native artifacts and staging
hashes are under `build/dos-fade-trace`; reproduction/staging uses
`tools/build_dos.ps1 -BuildDir build/dos-fade -ProfileGuided -DosBox <dosbox.exe>`
and `build/stage_dos_fade.py`.

## Automap resolution scaling

Automap coordinates now use the renderer's reference height when applying
the zoom divisor. A 320x200 or 320x240 viewport consequently shows the same
vertical world coverage as desktop rendering at the same zoom, instead of
magnifying the map as the framebuffer shrinks. The player arrow scales with
the viewport too. The established reference-resolution map and PgUp/PgDn
zoom range remain exact.

`tests/feedback_automap.c` checks eight resolutions, seven zoom settings and
eight headings. A fresh native compiler-feedback build completes 31 training
scenarios, all 22 exact capture comparisons and the real-time 4 MB SB16/mouse
UI/map/save-load exercise. The optimized executable is staged in
`build/dos/game/ABHD.EXE`, `build/dos/ABHD.exe` and `build/dos/ABHD-DOS.zip`.
All 241 other installed game files retain their original hashes. Build and
package verification records are under `build/automap-scale/`, with the
compiler-feedback report under `build/dos/pgo/report.json`.

## Incremental polygon texturing

Textured 3D object triangles now find the covered span on each scanline and
advance depth, texture coordinates and vertex brightness with integer
quotients and remainders. The same pixel-centre interpolation is shared
with the Amiga RTG renderer. The wide sampler handles unusual triangles.
The native DOS path requires no additional texture or framebuffer allocation.

Ordinary Release builds (before compiler feedback) were compared with only
the polygon renderer replaced, using DOSBox Staging's normal/486_slow core,
40,000 fixed cycles, 4 MB RAM, native 320x240, SB16 and mouse.

| 120-frame authored barrel scene | Previous FPS | Current FPS | Previous p95 | Current p95 |
| --- | ---: | ---: | ---: | ---: |
| Level 1 | 20.10 | 23.75 | 66.44 ms | 58.41 ms |
| Level 6 | 20.71 | 20.71 | 50.30 ms | 50.29 ms |

Both sets of 64 deterministic framebuffers and simulation hashes matched
the previous renderer exactly. `tools/check_dos_models.py` additionally
matched all 128 framebuffers and hashes between 4 and 16 MB. A 120-frame
320x200 VGA run also completed at 4 MB with 18.58 FPS. All real-time runs
reported zero Sound Blaster underruns. The ordinary DOS distribution is
under `build/dos-smooth/ABHD-DOS.zip`.

## Opaque UI and native HUD presentation

Native RGB565 presentation now preserves the exact HUD rectangles for both
bar and numeric layouts, including the optional FPS counter and crosshair.
The same plan is reused until a HUD setting or resolution changes. Menu
navigation redraws only when the selection or content changes. Small
in-bounds RGB565 and grey cutout blits copy native pixels directly, with
SDL handling format conversion, clipped images and indexed RLE blits.

On DOSBox Staging's normal/486_slow core at 40,000 fixed cycles with 4 MB RAM,
320x240, SB16 and mouse, the 180-frame Level 1 routes measured:

| Native HUD | Previous FPS | Current FPS | Previous present | Current present |
| --- | ---: | ---: | ---: | ---: |
| Bars and crosshair | 21.50 | 23.36 | 6.16 ms | 2.45 ms |
| Numbers, crosshair and FPS counter | 21.68 | 23.67 | 5.78 ms | 1.90 ms |

The standard 320x200 indexed route maintains 18.58 FPS. All real-time
tests report zero Sound Blaster underruns. Eighteen native direct HUD
captures match independent presentation surfaces and retain the clean
world framebuffer. The disk-backed HUD comparisons run with sound disabled
to avoid mixing capture-file latency into audio timing. HUD pixels match
the previous native renderer in the saved 200- and 240-line test captures.
The ordinary DOS distribution is under `build/dos-ui-fast/ABHD-DOS.zip`.

## Prepared gameplay HUD

The opaque bar artwork and its dark track are composed once. Each frame
copies the empty rows and filled rows directly into the native surface.
The digit layout is rebuilt on value or resolution changes, and prepared
key and digit samples retain their native colors and visible pixel offsets.
Indexed samples are rebuilt for the current level palette. The level reserves
its automap storage before preparing the optional samples and can reclaim
them when discovered walls need more memory.

Ordinary Release builds were compared using the same Level 1 180-frame run,
DOSBox Staging normal/486_slow at 40,000 fixed cycles, 4 MB, SB16 and mouse.

| HUD and video mode | Previous present | Current present | Previous FPS | Current FPS |
| --- | ---: | ---: | ---: | ---: |
| RGB565 320x240 bars | 2.45 ms | 1.81 ms | 23.36 | 23.71 |
| RGB565 320x240 numbers and FPS | 1.90 ms | 1.50 ms | 23.67 | 23.89 |
| Indexed VGA 320x200 bars | 3.04 ms | 2.49 ms | 18.59 | 18.77 |

All profiles report zero audio underruns. Forty deterministic captures at
4 MB match the original build, covering all sixteen levels in both color
modes, turning views and reduced screen size. The Level D UI and repeated
save/load exercise retains all 28 discovered wall entries in both modes.
The native surface oracle checks 768 clipped and complete bar/key draws in
RGB565, RGB555 and RGB444 against the original layered blits. The integer
assembly checks pass for all ten gameplay/input/audio/UI/raster units.

## Native automap strokes

Both the 16-bit VESA and indexed VGA renderers use single-pixel wall lines,
an adjacent dark shadow, distinct door colors and a yellow heading marker.
The width stays one display pixel at every zoom and gameplay screen size.
The overlay clips and rasterizes integer line segments under one surface
lock, using the active video format or level palette. The surface oracle
checks stroke width, pen priority and 3,584 clipped line cases. The Level D
map and save/load exercises pass with 4 MB in both video modes, retaining
all 28 discovered wall entries in each of the six saves. Forty deterministic
non-map captures also match the original output across every level, turning
views and reduced screen size.

At the 4 MB limit with Sound Blaster audio enabled, shared UI images are
allocated before the temporary title strips so their release leaves space
for the level data. Optional HUD sample descriptors and pixels are freed
together at level transitions. If a full-map reservation cannot fit, the
automap starts with 64 wall entries and a 128-entry hash table and grows
as the player explores. Full saves reconstruct the hash at the smaller
initial size when possible.
When the compact map reservation is needed, optional HUD samples are
left unallocated to preserve gameplay headroom. Cached DOS weapons
retain their one-byte source samples and draw opaque pixels directly
into the framebuffer, eliminating the SDL allocation on animation
changes. The existing weapon comparison checks the cached output
against the original draws in both native and indexed modes.
