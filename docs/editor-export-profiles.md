# Original Amiga level export

In Project, set **Export target** to **Original Amiga game** and click **Export
level**. Install the ZIP paths relative to the directory containing the game's
`levels` folder. The Alien Breed HD target continues to export the files used
by the PC, DOS and browser port.

## Loader contract

`amiga/AB3DI.s`, `PlayTheGame`, reads all three `twolev` files and calls
`UnLHA` on each. `amiga/LoadFromDisk.s` provides the routine from
`amiga/data/code/DeComp4.bin`. Changed files are written as `=SB=` streams
with LH6 tables and distances. Untouched packed files retain their original
bytes. Outer ZIP compression is only for download and installation.

| File | Maximum packed bytes | Maximum unpacked bytes |
| --- | ---: | ---: |
| `twolev.bin` | 40,000 | 120,000 |
| `twolev.graph.bin` | 40,000 | 50,000 |
| `twolev.clips` | 16,000 | 40,000 |

The limits come from `PlayTheGame`, `AllocLevelMemory` and `amiga/includes/AB3DI.i`.
Wall overrides use the original sheet sizes and are also packed. `LoadWalls`
in `amiga/WallChunk.s` reads each packed wall into the 32 KiB `WorkSpace`.

## Engine checks

- `assignclips` walks each room offset from `twolev.graph.bin` using the
  room count from `twolev.bin`. It requires a complete room table.
- `RotateLevelPts` indexes 800 rotated map-point records. `CalcPLR1InLine`
  iterates through object points and writes to a 250-word distance table.
- `OrderZones` uses eight-byte `OrderTab` records and reserves entry zero.
  Its 1,600-byte allocation fits 199 visible rooms. Collision line offsets
  are multiplied by 16 as signed words, limiting the usable index to 2047.
- `DoorRoutine` and `LiftRoutine` each use 40 word entries, including the
  final `999` sentinel.
- The original game reads its exit from `ENDZONES` and compares it to the
  room header ID. Export checks that the compiled exit still matches that
  ID. Concave builds that require shared draw groups are rejected because
  the original game has no `twolev.cfg` support.

## Verification

Unit tests check all 16 original triplets, repack edits, and verify generated
room data, wall overrides and rejection cases. The Chromium and Firefox tests
export a new room with its own player start. The original 68020 `UnLHA`
routine decoded the browser-generated triplets byte-for-byte against
`sb_unpack`. The released AGA executable ran under ENGINE9000 and rendered
the new room at the authored player start.

The browser preview runs the C port. The Amiga gameplay check covers the new
room scenario. Full renderer arithmetic, clipping and moving-mechanism parity
across all authored maps remains open.
