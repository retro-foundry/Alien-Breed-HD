# Combat feedback changes

## DOS instant-hit shots at cross-zone enemies

Gun 1 and the shotgun use `PlayerShoot.s` instant-hit targeting, so projectile
travel steps cannot tunnel past enemies at low frame rates. Their original
distance-dependent hit rolls remain in use.

Mouse-look had a separate visibility error: it tested the reticle's impact
coordinates against the enemy centre's room. When the near side of a billboard
extended through an open portal into another room, `CanItBeSeen` could reject
that visible impact because the ray did not enter the centre's room.

`hitscan_target_has_line_of_sight` now resolves the impact room from the enemy
centre using `ObjectMove.s`'s `MoveObject`, zero radius and zero step-up
allowance, without writing wall-touch flags. It then checks the player's sight
line to that room.
Solid walls still clip the target's extent. Damage, hit boxes, random accuracy,
fire delays and ammunition costs are unchanged.

`tests/feedback_shooting.c` replays an enemy straddling an open/solid boundary,
in both directions, for both players and both instant guns. It checks upper,
central and lower aim, plus shots above and below the original collision box.
The same cases run with `TempFrames` 1, 2, 3, 4, 8 and 16: 144 portal hits,
240 solid-wall rejections and 96 vertical misses. The open-portal case fails
against v1.0.4 before the correction. These checks isolate shot selection from
display interpolation; they do not establish that every low-frame-rate aiming
complaint has the same cause.

The native fixture runs in DOSBox at fixed 20,000/40,000 cycles with 4 MB RAM
and at 100,000 cycles with the Pentium dynamic core:

```sh
python tools/check_dos_shooting.py --dosbox <path-to-dosbox.exe>
```

The six requested changes are implemented in the PC and web paths:

1. `marine_hitscan_projectiles=0` in both the template and engine defaults.
   `objects.c` already separates the normal rifle's `marine_hitscan_burst`
   from the other ranks' attacks. Existing INI files with `=1` retain that preference;
   change it to `=0` to select hitscan.
2. The original `AB3DI.s` `hitcol` pulse now drives a translucent red overlay
   across the borderless view. Both players' timers fade independently in
   VBlank units, so batched ticks do not prolong the pulse. HUD draws afterward.
3. Missing keys use alpha 40 instead of 128; collected keys remain fully
   opaque and gain a bright underline, giving an additional ownership cue.
4. Vertical side bars replace the numeric health/ammo block. `EnergyBar` and
   `AmmoBar` in `amiga/AB3DI.s` provide the left/right placement, row-24 offset,
   top-down depletion, 127-health/63-ammo ranges and two rows per ammo unit.
   The original `healthstrip` and `ammostrip` four-plane silhouettes are decoded
   directly, using `ScreenSetup.s`'s `HealthPal` green/yellow/red ramp.
   Following the user's Amiga screenshot, the compact borderless bars occupy
   half the viewport height, use narrow strips at 38% opacity, and have a very
   faint empty track. They centre vertically and anchor to the sides for widescreen.
   The old framebuffer bar writes (before the world render) are removed.
   Options > HUD switches between BARS (default, `hud_bars=1`) and the previous
   NUMBERS display (`hud_bars=0`). The choice persists in the desktop INI or
   browser local storage, and loading a game keeps the current HUD preference.
   Small viewports use filtered bar textures (mipmaps on the GL path), a
   four-pixel minimum width, and upward-rounded fill heights. Amiga RTG
   prefilters the full strips at display resolution with alpha-weighted area
   sampling, then crops partial fills from the bottom. Non-zero health
   or ammo remains visible, and full values fill the track at every size.
5. `AB3DI.s` `oknothalf` / `nowaterfull` switch the CIA audio filter whenever
   `fillscrnwater` is nonzero. The port follows that same water state, independently
   of `post_tint`, using a 2.2 kHz two-pole Butterworth filter on the mixed output.
   A 20 ms wet/dry transition avoids abrupt switching. This is an audible
   software approximation, not an analog circuit simulation. Leaving gameplay
   clears the water target so menu/end music is not left muffled.
6. Keyboard and mouse/gamepad control share a movement acceleration helper
   that applies the selected 50-200% multiplier only while running, after the
   original `Plr1Control.s` integer speed/crouch calculation. Walking, friction,
   turning and the run/walk modifier retain their existing behavior. Options >
   Run Speed adjusts in 10-point steps; 100% is original speed and the default
   130% retains the requested PC boost. `run_speed` persists in the desktop INI
   or browser local storage, and loading a game keeps the current preference.

No replacement gameplay rules or placeholder effects were introduced.

Enemy attacks, idle vocals, pain/death cries and wall fire-spouts now share
`SoundPlayer.s` `MakeSomeNoise` distance attenuation instead of fixed mixer
gains. Original enemy handlers and `AlienControl.s` `FireAtPlayer1/2` supply
the sound strengths. Simultaneous sources of the same sample retain the
loudest contribution without restarting the burst. The active local player
determines the listener, including the slave player in multiplayer.

The initial level 8 walker check covered straight movement through the
authored `level_h` exits. The subsequent report exposed differences in
wandering, targeting, turn thresholds and attack recovery; see the level 8
robot section below. Its original collision dimensions remain in use.

A follow-up to the level 15 worm report found that targeting used the previous
tick's position/aim. `AB3DI.s` refreshes `CalcPLR1InLine` / `CalcPLR2InLine`
after player control, before `Anims.s` invokes `Player1Shot` / `Player2Shot`.
The port had refreshed only after object movement. The public shooting entry
points now refresh immediately before selecting a target. Turning/strafing onto
a worm can hit on that tick; turning/strafing away no longer damages a target
from the stale list. This also corrects controller projectile auto-aim when the
old cached distance was zero. Level 15 (`level_o/twolev.bin`) contains 13 worms
with authored health 80. Their original `HalfWorm.s` quarter-damage rule and
the previously requested run-speed boost are preserved.

Validation: Windows Release and single-threaded Emscripten Release builds;
focused movement and audio checks using the production C routines; browser
level smoke checks through both the OpenGL and SDL display paths, with no
browser errors. The visual harness exercises full/partial bars, collected and
missing keys, and the red hit overlay. Asset paths use the shipped `HealthStrip`
and `AmmoStrip` capitalization for case-sensitive web/Linux filesystems. Run:

```sh
python tools/check_feedback.py
# If needed, select Emscripten's Python entry point explicitly:
python tools/check_feedback.py --emcc /path/to/emscripten/emcc.py
```

The movement checks cover 1,920 combinations of control mode, always-run,
modifier, crouch, direction and tick batching. Audio checks cover desktop
8007 Hz and web 48000 Hz, dry bypass, low/high frequency response, silence,
and entering/leaving water.
HUD checks cover bottom alignment, monotonic fill, empty/full values and a
visible last health/ammo unit at small sizes. Browser pixel comparisons at
160x120, 320x200, 640x480 and 1280x720 pass through both GL and SDL paths.
Shooting checks cover 40 cases: both players, mouse/fixed-view pistol and
shotgun, and controller plasma auto-aim, each turning/strafing into and out
of a worm target. The turn-onto-target case failed before the cache fix
(zero damage, ammo consumed) and passes afterward.

The shotgun soldier report exposed an unreachable shotgun branch in
`object_handle_marine`: `OBJ_NBR_FLAME_MARINE` always selected a flame projectile.
Despite its legacy name, `amiga/FlameMarine.s` `FlameMarineAttackPLR1` fires
five instant-hit pellets, each dealing two damage, with sample 21 at Noisevol
200 and a `200+(rand&255)` recovery timer after the attack timer drops below 20.
That attack now replaces the flamer branch, and the enemy data describes the
shotgun. The source's conflicting `FlameMarineAttackPLR2` flamer code is
deliberately not reproduced: both targets receive the single-player shotgun
attack. The rifle projectile preference does not affect this enemy.

`tests/feedback_enemy_audio.c` adds 16 shotgun attack cases covering both
targets, both rifle-option values, near/far damage, single/batched ticks,
windup, sound, recovery, and an unused projectile pool. These use synthetic
states and the production handler; an original-game emulator comparison
has not been performed. For an oracle check, capture `FlameMarineAttackPLR1`
before/after firing at close range: `FourthTimer`, `ThirdTimer`, sample/volume,
player `damagetaken`, and `NastyShotData`; expect sample 21, five hit rolls,
at most ten queued damage, and no projectile allocation.

The next player report led to three changes:

- Distance fading retains `SoundPlayer.s` `MakeSomeNoise`'s inverse-distance
  curve, source loudness and cap, with fractional distance/gain retained until
  conversion to the mixer's 0..255 volume. This deliberately smooths the
  original Paula rounding and approximate square root. At distances 1600..3200,
  a Noisevol-200 source now has 64 volume changes instead of 16. Sample
  coalescing and the loudest simultaneous emitter still work as before.
- The underwater filter cutoff is reduced from 3 kHz to 2.2 kHz so muffling
  affects more of the original samples' audible band. The 20 ms transition
  and exact dry bypass remain. This is requested audio tuning, not a claim
  of analog circuit equivalence.
- The browser ending now returns to the title menu after the end music/fade.
  `EM_OUTER_BR_ENDGAME` previously returned zero, making `em_frame` tear down
  the game and cancel its callback. Keeping that callback alive allows another
  New Game without refreshing the page. Desktop exit behavior is unchanged.

The teleporter investigation also found a port bug. In `AB3DI.s`
`PLR1_Control` / `PLR2_Control`, an occupied destination restores the attempted
walking X/Z before ordinary collision runs. `check_teleport` left its attempted
destination X/Z in the context on failure. A second collision test could then
hit the remote blocker again and reject walking, trapping the player on the
pad. Failed teleports now restore walking X/Z. Occupied exits still refuse
teleportation; walking off and retrying after the blocker clears both work.
This reproduces a plausible cause of the report, without claiming to recover
the player's exact incident.

`tests/feedback_teleport.c` loads the original level 15 data and checks all
four authored teleporters (including the extra zone-table slot): 96 cases
cover both players, standing/crouching, stationary/moving attempts, occupied
destinations and retry. The blocked moving cases fail before the fix.
`tests/feedback_ending.c` is a browser harness for the production ending and
menu lifecycle, with only the music clock advanced for the check. Two repeated
ending -> title -> New Game cycles pass on each of the GL and SDL display paths.
Build that harness with `python tools/build_ending_check.py` after building
the single-threaded web target (the same `--emcc` option is supported).
Windows and single-threaded Emscripten Release builds and the complete
`tools/check_feedback.py` suite also pass.

Shotgun recovery remains `200+(rand&255)` VBlanks with the original windup;
the slight aggression difference has not been demonstrated as a timer bug.
Flamethrower damage/burning balance is unchanged. An original-game emulator
capture of blocked teleport attempts remains an oracle follow-up: capture
`PLR1_Control`'s teleport collision return, `newx/newz`, `hitwall`, player
position and `PLR1_Roompt`, then compare a walking attempt with an occupied
exit against the native fixture.

By request, the starting pulse rifle (gun 0, `PISTOL` in the original data)
and the optional PC flamethrower (gun 3) now share gun 0's inventory counter.
`player_weapon_ammo_ptr` owns the mapping for firing, recharge and the HUD.
This is a deliberate change from the original separate gun slots, not an
assembly-parity correction. Each shot consumes eight internal ammo units
(one displayed round), preserving one flamethrower charge per shot.
The existing three-second recharge delay, one charge per five VBlanks and
20-charge refill ceiling remain. Firing either shared weapon holds off the
refill. Only time with the flamethrower equipped advances the refill; gun 1
and other selected weapons do not regenerate the shared stock. The cooldown
still elapses while unequipped, and switching retains partial flamethrower
refill progress. The refill ceiling
does not trim ammo gained from the original `Anims.s` `ItsAnAmmoClip` pickup.
Flamethrower enable/disable and saved-game config application leave the
shared stock intact. The existing gun 0 counter in passwords and full saves
carries the pool without changing save layouts. Other weapons retain their
own ammunition.

`tests/feedback_shared_ammo.c` checks both players' shared consumption and
empty clicks, actual rifle ammo pickups, unrelated plasma ammo, delayed and
batched refill, stopping refill while firing, no refill while the rifle or
other weapons are selected (including empty/low ammo), switching with partial
refill progress, preserving stock above the
refill ceiling, config toggles and existing infinite-ammo behavior.
Earlier browser GL/SDL checks verified shared consumption and an actual
autosave/load restoring 37 shared rounds without trimming them to 20. The
equipped-only correction passes both-player shooting/shared-ammo regressions
in WebAssembly and a native 4 MB DOSBox fixture; Windows Release builds.

The updated native DOS executable retains the 30 unchanged optimized engine
objects from the billboard-spill release. The player unit is rebuilt with
Os/LTO without applying stale compiler feedback. An O3-only player rebuild
was rejected after exceeding the 4 MB asset-allocation budget. The compact
build passes all 22 starting/turning pixel comparisons and the 4 MB SB16/mouse
UI exercise (16 full quickloads, all save slots, zero underruns). That UI
exercise uses 200,000 cycles and fixed ticks for correctness only. A real-time
128-frame start at normal/486_slow, 40,000 cycles, 4 MB, SB16 and mouse measures
26.65 FPS / 37.53 ms, consistent with the previous 26.62 FPS / 37.56 ms.
Text/data/BSS are 1,220,632 / 22,016 / 278,528 bytes.

The native update is staged in `build/dos/game/ABHD.EXE`, `build/dos/ABHD.exe`
and `build/dos/ABHD-DOS.zip` (3,407,663 bytes). Executable SHA-256:
`74f9eb838744e3ebf11cfdd8b96fdc4e82787bb74ff127b3c595adfe6ea1f3fd`.
Archive SHA-256:
`8ef47560d9af0e050432ff35828fb385bda0e551b4568cbc912c4514fd42e82f`.
Only the executable changes in the archive. Staging retains 241 other native
files/settings/saves and all 239 indexed files. Source/object hashes, build
commands and validation logs are under `build/flame-recharge`; the previous
native package is retained there under `previous-package`.

## Weapon animation when switching

Weapon selection previously carried the old weapon's `gun_frame` countdown
into the newly selected weapon. This could show the new gun firing or reloading
without a shot. A long shotgun countdown could initially appear harmless,
then show incorrect frames once it reached another gun's shorter animation.

`src/player.c` now commits weapon changes through one helper that selects
frame zero from the new gun's authored `AB3DI.s:GunAnims` table. Keyboard,
wheel/controller cycling and availability corrections use that helper. Holding
the current selection keeps its animation; simultaneous number keys resolve
their original priority before committing the selection. Ammo and firing
cooldown are retained, and the equipped-only flamethrower refill remains intact.

`tests/feedback_weapon_switch.c` reproduces the original failure through the
real controls and `renderer_get_gun_draw_info`. Its 1,340 checks cover both
players, every firing/reload countdown position, number keys, wheel/controller
cycling, hidden guns, held keys, availability and cooldown/ammo preservation.
The tests pass in WebAssembly and a native 4 MB DOSBox fixture. Shooting and
shared-ammo regressions pass; Windows Release builds.

The native update retains the 30 unchanged optimized engine objects and
rebuilds the player unit with Os/LTO without stale feedback. All 22 standard
starting/turning captures remain exact. The 4 MB SB16/mouse UI exercise passes
16 full quickloads and all save slots with zero underruns (200,000 cycles,
fixed ticks, correctness only). The real-time 128-frame start at
normal/486_slow, 40,000 cycles, 4 MB, SB16 and mouse retains 26.65 FPS /
37.53 ms. Text/data/BSS remain 1,220,632 / 22,016 / 278,528 bytes.

The verified native executable is staged at `build/dos/game/ABHD.EXE` and
`build/dos/ABHD.exe`; `build/dos/ABHD-DOS.zip` is 3,407,684 bytes.
Executable SHA-256:
`6d3e5cd7b79c98fd7c8ae8ad354edf48e7f1a92392a73787bf2ebb39abbe4b57`.
Archive SHA-256:
`4a8de75f4d1902cf1f98227b16e4ada2f5df32502482ba328dcdec848377a9fd`.
Only the executable's archive entry changes. Staging preserves 241 other
native files/settings/saves and all 239 indexed files. Evidence and reproduction
scripts are under `build/weapon-switch`, with the prior package retained under
`previous-package` there.

## Windows crash after death on level 12

Report received 2026-10-30: the downloaded Windows executable intermittently
crashes after the player is killed on level 12, while returning to the main
menu. The Windows platform was confirmed after an initial browser-build
investigation. Game version, PC specifications, crash message and a save/replay
were not supplied. Status: unresolved; native Windows reproduction is pending.

The transition follows `amiga/AB3DI.s` `quitGame`, `playGameOver`,
`weveLost` and `CleanupForMainMenu`. The shared implementation spans
`game_loop_tick`, `play_the_game_after_game_loop`,
`play_the_game_finalize_session` and `play_game_outer_should_continue`.
The browser uses the separate `EM_OUTER_POST`/`EM_FRONT_MENU` phases in
`src/emscripten_loop.c` for the outer transition.

`tests/feedback_ending.c` now supports a configured starting level and exports
`feedback_die`, `feedback_current_level` and `feedback_save_autosave`.
With `start_level=12` in the preloaded INI, load `ending-check.html`, wait for
`Module._feedback_started_new_game()` to return 1, and call
`Module._feedback_save_autosave()` followed by `Module._feedback_die()`.
Death runs through the regular browser callback, including the final game
frame, level cleanup, full game-over music/red fade and title-menu setup.
Wait for `Module._feedback_at_title()` to return 1, select New Game, dismiss
the level text and verify that level 12 starts again. Repeat to exercise
cleanup and autosave rotation.

Build the harness with `python tools/build_ending_check.py`. Its `--asan`
option supports a separate single-threaded web build compiled and linked
with `-fsanitize=address`; use `--build-dir` to select that build. Assertions
and stack-overflow checks are also enabled when linking that harness.

All six full-fade death/restart cycles passed in local Chromium: three each
through GL and SDL presentation, with autosaves created before death and
AddressSanitizer/assertion/stack checks enabled. The existing final-ending
regression also passed twice per presentation path. These are short
stationary browser scenarios with controlled death; they do not reproduce
or rule out the reported Windows crash. No production behavior was changed
without a reproduced failure or a confirmed cause. The next native check
needs the reported Windows version and its `ab3d.log`/crash details, or a
save and combat sequence that reproduces the failure.

## Crawling up the level 7 flame-spout stairs

The level 7 (`level_g`) flame-spout stairways have authored 16*256 risers.
The separate crouched 10*256 step allowance blocked these while standing
could climb them. Player movement now shares the existing 40*256 step-up
limit between both stances, as requested, while using the current body
height for roof clearance. This deliberately adjusts the archived
`AB3DI.s` `PLR1_Control`/`PLR2_Control` crouched override to provide the
requested crawling behavior. The standing
limit, step-down allowance and `ObjectMove.s` clearance rules are unchanged.

`tests/feedback_stairs.c` loads the original `level_g/twolev.bin` and graphics.
The zone 123->124 crouched ascent failed before the fix. All 96 authored
crossings on both flame-spout stairways now pass for both players, both
stances and three bob phases. Another 18 cases check the step-height limit
and roof clearance, including openings that only admit a crouched player.
The 28 hazard cases fire the seven actual stairway emitters through the
production gas-pipe and bullet handlers: standing players are hit and
crouched players pass beneath the flames. `Anims.s` `ItsAGasPipe`'s authored
height minus 80 and `ItsABullet`'s collision-height checks are retained.

The full `tools/check_feedback.py` suite, Windows Release build and
single-threaded Emscripten Release build pass.

## Door texture alignment across all levels

The door routine decodes legacy texture-byte bases into the separate tile
and row words read by `amiga/WallRoutine3.ChipMem.s` `itsawalldraw`. The
original lists use 4096 bytes per tile, including faces with a different
`VALSHIFT`. This preserves the horizontal tile on 25 door faces and keeps
the legacy wall-list/save bytes intact.

The first global fix incorrectly treated preservation of the authored
absolute row offset as proof of visible alignment. It regressed the C
renderer, whose raster starts at the visible wall top and fits one texture
period to the authored closed panel. The original `amiga/Anims.s`
`DoorRoutine` scroll is in world units; it cannot be passed directly to
that fitted, top-relative raster. Level 1's first stairway door (zone 22)
demonstrated both the shifted closed texture and the wrong scrolling speed.

Rendering now anchors the texture to the moving lower edge. The closed
position provides the zero origin; displacement and visible span are both
converted with the same texture-period/authored-height ratio. Both retain
16.16 precision through the wall raster, avoiding independent whole-row
rounding as the door opens or closes. Fully hidden panels are skipped.
Other walls and lifts retain their existing integer texture inputs through
the fixed-point conversion. Door movement, level data and save layouts do
not change.

`tests/feedback_doors.c` explicitly checks legacy records: 8,085 samples
over 123 doors / 245 faces on all 16 levels. It does not claim to prove
visible alignment. `tests/feedback_door_render.c` adds 23,514 actual
framebuffer texel samples. Its independent reference keeps material points
fixed relative to the moving lower edge, covering closed alignment and
opening/closing across every door face. The regressed build fails on level
1 zone 22 while closed: rendered row 79 versus expected row 32.

Browser screenshots reproduce the reported stairway view. During a quarter
opening the regressed texture moved 81 pixels while the panel moved 92.46;
the corrected texture moves 92 pixels. The closed scene outside that door
is pixel-identical. The rendered checks also pass with native RGB565
pixels. The full feedback suite, Windows Release build and single-threaded
Emscripten Release build pass.

## Lift texture alignment across all levels

The archived AMOS compiler (`amiga/archive/amos/leveld.asc`) writes the same
4096-byte tile base for door and lift wall lists. The lift renderer had been
reading the base as a pair of packed tile and row words, losing seven authored
horizontal offsets across levels A, F and I. In level A, lift zone 29 uses
tile 2 (column 32) with a legacy base of `0x2000`.

The retained graphic tile now identifies matching legacy bases. Existing
HD-editor exports retain their packed tile and row offsets, including signed
row phases. `tests/feedback_door_render.c` checks both encodings and 716
alignment samples through the movement of all 61 lifts and 179 lift faces,
including the seven nonzero tiles. The existing 8,085 door record samples
and 23,514 rendered door texel samples also pass. Both DOS renderers and both
Amiga CPU builds compile successfully.

## Independent authored door and lift shifts

Both moving-wall routines in the original `amiga/Anims.s` write the
controller's longword to the two graphic offset words at +10 and +12.
The archived AMOS compiler emits the same 4096-byte tile base for both
mechanisms. The HD renderer now preserves separately authored horizontal and
vertical shifts in the graphics. For doors, the parser subtracts the native
initial absolute-height scroll from the row word to recover the authored
phase bias. The existing per-door-wall texture metadata retains this resolved
base and the original wall identity across movement and save restoration.
The saved-game structure and controller records retain their layout.

Lift graphics retain their offset words during movement. The renderer uses
the matching legacy or packed controller encoding and preserves explicit
graphic shifts on either axis. When the graphic carries its default values,
explicit controller-only offsets remain supported. The editor synchronizes
both records for explicit resets, decodes inherited lift tiles when editing
only the row, and retains source alignment during controller retirement.

`tests/feedback_door_render.c` renders 231 additional texel samples from
edited level A faces, including separate horizontal and vertical edits,
signed rows, and live door graphics restored from older saves. Dedicated
encoding cases cover legacy and packed bases. It also checks all 23,514
original door texel samples and 716
original lift phases. The rendered checks pass in ARGB and native RGB565,
and the historical v7, v8 and v9 save-layout regressions pass. Targeted
editor tests cover both axes, copied mechanisms and retirement across all
16 original levels. Both Amiga CPU builds and both DOS renderers compile,
and the 4 MB DOS runtime checks pass at 320x240 and 320x200. WinUAE at
cycle-timed 50 MHz 68060 and 640x480 16-bit RTG renders the edited level A
test copy, verifying 975 native wall strips across 20 frames.

## Level 8 robot movement, attacks and death

The follow-up report is addressed in the shared robot handler, using
`amiga/Robot.s` `ItsARobot`, `.waitandsee`, `.nonewdir`,
`ROBAttack_Player`, `MUSTPLR1/2` and `amiga/ObjectMove.s` `HeadTowardsAng`:

- Wandering now retains `CurrCPt` and turns toward it gradually, including
  stopping forward movement when facing away. The shared wander helper's
  immediate random-facing replacement did not reproduce this behavior.
- The attack turn comparison now scales the sine-table threshold to the
  long cross product. Previously even a player almost directly ahead
  caused a full turn, repeatedly overshooting the aim direction.
- Pursuit reads resolved `PLR*_xoff/zoff` instead of the `p_*` inputs from
  before player collision. A stale target could send the robot toward a
  different wall or away from the player it was shooting at.
- `ObjTimer` expiry can resume pursuit during `ThirdTimer` recovery, as in
  `.waitandsee`. Wall contact retains the original `ObjTimer=-1` signal.
  The original shot bursts, random recovery values, turning increments,
  speed, 300-unit attack range, 160-unit extent and step limits are retained.
- Damage is applied after movement, and a pain hit suppresses firing on
  that tick. The death blast uses the original 120 while prowling or 400
  while attacking, replacing the port's fixed 40. The blue key still drops.
  `Robot.s` calls `ComputeBlast` on death; it does not fire a grenade volley.

`tests/feedback_robot.c` reproduces the old aim oscillation and stale-position
targeting failures. It checks both targets, gradual prowl turns, recovery
interruption, single/batched shot timing, actual projectiles, pain suppression,
death blast damage and the blue key. The original `level_h` data supplies
eight routes from the authored spawn to adjoining rooms and four centered
crossings through the outer enclosure's 192-unit exits, with the original
collision size. Diagonal contact with a door jamb may still restart wandering;
these checks do not assert that every approach angle must pass unobstructed.

The complete `tools/check_feedback.py` suite, Windows Release build and
single-threaded Emscripten Release build pass with these changes.

An original-game emulator replay remains pending. For that comparison,
capture `ItsARobot` entry/exit around a narrow exit during recovery: the
64-byte object, its `ObjectPoints` slot, `TempFrames`, `CurrCPt`, `Facing`,
`ObjTimer`, `ThirdTimer`, `FourthTimer`, `SinRet/CosRet`, `canshootgun`,
`objroom` and `oldx/oldz/newx/newz`, plus projectile-pool changes when firing.
Replay those state windows in the native fixture; also capture a lethal
hit in each prowl/attack branch to compare `ComputeBlast` input and key output.

## Level 9 teleporter arrival collision mask

A follow-up report described intermittent failed teleports on level 9,
possibly after enemies used a pad. The authored `level_i` data has four
teleporters (35->36, 42->85, 90->109 and 134->82) and four tough marines.
The reported incident has no replay, but a matching port-specific refusal
is reproducible on the actual pad records.

`amiga/AB3DI.s` `PLR1_Control` / `PLR2_Control` uses the 18-bit
`%111111111111111111` (`0x3FFFF`) arrival collision mask. The separate
`amiga/ObjectMove.s` `CheckTeleport` routine used by enemies uses 19 bits
(`0x7FFFF`). The shared C helper hard-coded the latter mask for players
as well. Bit 18 adds tough marines as arrival blockers, although the
original player routine ignores that type. Thus an enemy reaching the
arrival point could prevent a player teleport that the original permits.

`check_teleport` now takes the caller's arrival collision mask explicitly:
players pass `0x3FFFF`; enemies retain `0x7FFFF`. It restores the ordinary
walking collision mask afterward. This restores the original player rule
throughout the game without modifying any map or teleporter records.
The earlier failed-attempt rollback remains: a blocked attempt preserves
walking X/Z and height, and a later tick retries normally. Ordinary aliens
still block occupied arrivals until they move away or die; enemy activity
does not permanently disable a pad. No alternate landing spot or telefrag
behavior is added.

`tests/feedback_teleport.c` now checks all four pads on levels 9 and 15:
480 cases across both players, standing/crouching, stationary/moving
attempts, clear arrivals, live/dead aliens, tough marines and shotgun
marines. Repeated blocked attempts recover after a living alien moves
away or dies. Enemy probes retain the wider mask, restore their caller's
mask, use the same pad and leave its six-byte teleport record intact.
The old code fails on level 9 pad 35 with a tough marine at destination 36.
All 480 cases, the complete feedback suite, Windows Release build and
single-threaded Emscripten Release build pass after the correction.

An original-game replay is still pending. Capture `PLR1_Control` /
`PLR2_Control` immediately before and after their arrival `Collision`
call, including `CollideFlags`, `hitwall`, `newx/newz/newy`, the tough
marine's object/point records and the source/destination room pointers.
Compare this with the native fixture before and after that enemy uses
the source pad.

### Player teleport collision height

`AB3DI.s` `PLR1_Control` and `PLR2_Control` probe the landing X/Z at the
player's current Y, apply the floor-height difference on success, and jump
to `.cantmove`. `ObjectMove.s` `CheckTeleport` applies the floor difference
before its enemy collision probe. The PC port used the enemy ordering for
players, which could incorrectly reject a pad if a living alien overlapped
the adjusted landing height. The corrected player path commits the landing
room and coordinates directly, including the original fractional X/Z words.

The regression reproduces the refusal on level 9 pad 42 -> 85, covers the
opposite floor change on 134 -> 82, and checks that an alien overlapping the
source-height probe still blocks the player. The 504 level 9 and 15 cases
pass, along with 624 clear-landing checks across all 52 shipped pads. A
68020 instruction-level check of both original player routines and `Collision`
confirmed the block/arrival result, position and room pointer in 16 cases
using the two level 9 pad records.

Level 3 reproduces the same failure on both pads (67 -> 69 and 159 -> 127).
The walk-on test uses the authored marine and flying alien already in the
landing rooms. The previous build passed all 240 approaches with the enemies
at their authored positions and refused all 240 when the matching enemy was
placed at the landing point. The corrected build passes all 480 approaches
through the four entrances, across both players, both stances, and updates
of one to fifteen VBlanks.

## Silent corpse gibbing from explosions

By request, every retained enemy corpse can now be destroyed by an explosion
without replaying its pain or death sound. This deliberately extends the
original behavior, while reusing `amiga/Anims.s` `ComputeBlast` reach/visibility
and the existing `ExplodeIntoBits` debris effect.

The floater report reproduced before the fix: blasting its resting frame 20
corpse produced two sounds, including pain sample 8. Soft-dead floaters keep
their live enemy type, so queued blast damage re-entered the living death
handler. Other corpses use `OBJ_NBR_DEAD` and were skipped by blast targeting.
Their raw byte 19 stores the original enemy type rather than pending damage.

The shared blast path now recognizes both corpse formats. A reached corpse
spawns debris immediately, clears its burning/pending explosion state and
is removed. It bypasses living damage/death code and never queues damage
into the corpse's original-type tag. Copying that type into the debris
source preserves the existing per-type gib effect, including floaters.
Queued damage on dead floaters also bypasses pain/death processing; ordinary
non-explosive damage is discarded. Corpse blasts cannot repeat death blasts
or loot drops, or regenerate debris from an already removed body.

Animated alien, worm, rifle/shotgun/tough marine and small-red/claws corpses
are covered, along with falling and settled floaters. The existing corpse
metadata check protects decorative billboard and vector props. Living
damage/pain, blue-key drops, explosion audio and debris impact sounds retain
their existing behavior. No state or full-save layouts change.

`tests/feedback_corpses.c` covers the reported floater sound and 429
corpse-animation/blast-strength cases across all seven retained corpse
types, including dormant/burning bodies and repeat explosions. Further
checks cover zero/out-of-range blasts, props, keys, living pain, stale
queued damage and a full debris pool. Actual rocket floor impacts, grenade
fuses and barrel detonations remove corpses with only the weapon's explosion
sound. The robot death regression also checks that its own blast leaves
the blue key in a collectible zone.

The complete feedback suite, Windows Release build and single-threaded
Emscripten Release build pass.

## Waterline flash during head bob

Water used the fractional camera height to choose its visible side, then
discarded that fraction during edge projection and texture-distance setup.
Together with a whole-unit near clip, this collapsed the surface to a thin
strip as the eye approached it. A separate bottom-half tint switched on
within one world unit of the surface, producing a sudden cyan flash.

The water raster now keeps fractional height through projection and UV
distance, clips at one fractional Z unit, and retains wide screen coordinates
until edge bounds are stored. At exact eye height, a water polygon containing
the camera draws its limiting below-horizon view. Remote coplanar polygons
remain invisible. This replaces the skipped surface and substitute half-screen
mask in `amiga/AB3DI.s` `itsafloordraw`; the surface still uses the original
`texturedwater` animation, refraction and brighten assets. Both software and
GL presentation omit that extra half-screen mask. Actual submersion retains
the full-view underwater tint, and the exact-surface audio state is retained.
Player bob, collision, authored water heights and save layouts are unchanged.

`tests/feedback_water.c` rasterizes original water polygons from levels 1, 14
and 15 over 3,600 combinations of fractional eye height, pitch, view angle,
resolution and vertical projection scale. It checks foreground coverage on
both sides, continuity into exact eye height, remote coplanar rejection,
full underwater tint, and identical
output for whole-view and column-sliced rendering. The old renderer fails with
a missing span at 1/256 unit above water. The complete feedback suite passes;
Windows and Emscripten Release builds and browser waterline captures also pass.

### Missing ceiling beside the level_m skylight

The saved view in room 124 exposed an omitted room in the original
`amiga/data/levels/level_m/twolev.bin` ListOfGraphRooms. Room 121 has a real
four-point floor and roof in `twolev.graph.bin` (points 241..244, roof -57344),
but room 124's list omits it; surrounding rooms 107..130 include it.
`OrderZones.s` `settodraw` only admits listed rooms, so the roof never reached
the polygon renderer. The gap could display clear color or previous-frame
pixels with frame clearing disabled.

`level_view_graph_rooms` repairs this specific stock-map omission in temporary
view storage before the ordinary OrderZones pass. It appends room 121's own
authored entry, retaining its exit-order flags and unrestricted self clip.
The correction checks the stock roof record and leaves replacement geometry
alone. Original assets, saved buffers and save layouts remain intact; loading
an existing quicksave uses the corrected list on the next rendered frame.
No substitute polygon or sky fill is introduced.

`tests/feedback_visibility.c` loads the original map, reproduces the missing
entry, checks its inclusion in the final order and verifies source-list
preservation, repeat calls, unaffected rooms and replacement geometry.
The test passes. Windows Debug and Release builds pass. Native captures of
the reported quicksave at 3840x2160 and 1920x1080 show the roof restored;
the 4K capture also passes with 24 renderer workers. The quicksave SHA-256
was unchanged after validation. This is a visibility-data correction, not
a change to `itsafloordraw` or `pastfloorbright` shading.

### Missing generated sky above the outdoor lift roof

The real roof above the outdoor lift remains part of the original geometry.
The port's sky cache previously rejected every floor footprint with a matching
roof. In `level_m`, room 74's roof is at -61440, below the connected outdoor
sky plane at -65536. Rejecting its footprint left a strip of undrawn sky above
the roof, which could retain clear color or previous-frame pixels.

The cache now retains roofed exterior footprints while resolving their sky
planes. A portal traversal finds the nearest connected unroofed sky surface
above each real roof, using original exit links and plane heights. Valid
footprints become additional sky polygons at that background height; unused
candidates are compacted out. The ordinary roof and wall passes still draw
over the generated sky. Existing unroofed sky footprints continue to follow
their live room heights. Original assets and saved state remain unchanged.

`tests/feedback_sky.c` loads the original map and `BackFile`. It verifies the
lift's extra sky polygon, fills 668 previously uncovered background pixels,
and checks that 2,641 real roof pixels and all rendered wall pixels stay
identical. Column-sliced sky rendering matches, and the original graphics
buffer is preserved. The sky, visibility and 3,600-case waterline tests pass;
Windows Debug and Release builds pass. Native outdoor captures pass at 1080p
and 4K with 24 workers, and the earlier skylight quicksave view is unchanged.

### Desktop auxiliary-buffer overhead

Normal desktop rendering now omits writes and prefetches for the diagnostic
byte-tag buffer. Picking, renderer profiling and debug visualizations enable
those tags for the frames that consume them; direct diagnostic raster calls
continue to populate them. The actual color-word and optional ARGB raster
outputs remain identical.

When GPU unpack presents the native color-word buffer, frame-history setup
also skips copying the unused ARGB buffer. At 3840x2160 that avoids a 33 MB
copy per frame and the resulting cache eviction. Color-word history still
copies normally for retained pixels and water; ARGB history remains enabled
when ARGB raster expansion is active.

On the local i9-12900KS/RTX 3090, a fixed level-one starting view at 4K with
24 renderer workers measured about 8.4 ms before these changes versus
3.9..4.2 ms afterward for rendering alone. The same hidden-window OpenGL
presentation path, including uploads and overlays with VSync unchanged,
improved from 11.85 ms (84 FPS) to 8.36 ms (120 FPS, the 120 Hz display limit).
These are fixed-view measurements, not a claim about every gameplay scene.
The presented 4K frame is pixel-identical. The outdoor lift view also retains
its roof and generated sky.

`tests/feedback_tags.c` compares actual color-word and ARGB frames with tags
enabled and disabled, checks that normal frames leave tags untouched, checks
that GPU-mode rendering preserves color output without copying ARGB history,
and verifies that a subsequent diagnostic capture still populates the tags.

### Automap scale at DOS and desktop resolutions

The port-owned automap used a fixed world-units-per-native-pixel divisor.
At small framebuffers this showed less of the explored level, while the
player arrow retained its desktop pixel size. Projection now interprets the
existing zoom divisor at `RENDER_DEFAULT_HEIGHT` and scales both coordinate
axes uniformly with the map viewport height. The player marker uses the same
reference-pixel conversion. At the reference resolution the established
projection is exact; PgUp/PgDn retain their existing zoom range and steps.

`tests/feedback_automap.c` checks explored-map coverage and arrow heading at
320x200, 320x240, 640x480, 768x640, 1280x720, 1920x1080, 3840x2160 and
7680x4320, across seven zoom settings and eight headings. The test passes,
including zoom limits. Windows Release and Debug builds pass.
The native DOS build completes fresh compiler-feedback training (31 scenarios),
all 22 optimized capture comparisons and the real-time 4 MB sound/mouse UI,
map and save/load exercise. The verified executable and DOS ZIP are updated;
all 241 other installed files, including local settings and saves, are preserved.

### Continue with autosaves from before authored draw rooms

The port-owned title menu already chooses the newest available autosave slot.
Older full saves could exit immediately instead of continuing: commit `38859d9`
enlarged the embedded `LevelState` with authored draw groups, shifting subsequent
`GameState` fields without changing save version 7. Reading an earlier snapshot
at current offsets restored `running=false` and the wrong level number.

`player_save_read_game_state` now translates that older layout before the full
save is applied, while retaining the freshly loaded level's allocations. The
offset adjustment respects 32-bit DOS/web and 64-bit desktop alignment. New saves
use version 8; existing version 7 saves from both layouts remain readable.
No gameplay or original Amiga save behavior changes.

`tests/fixtures/save-v7-before-draw-groups.bin` is a synthetic wasm32 snapshot
generated with `38859d9^:src/game_state.h`, containing only zero initialization
and the scalar values asserted by `tests/feedback_save_layout.c`. The regression
checks level progress, running flags, player position, keys, enemy burn state,
preferences, current v7/v8 snapshots and truncated input. Run it with
`python tools/check_feedback.py --only save_layout`.

Windows Release and Debug and the single-threaded browser builds pass. All five
existing desktop autosaves load their expected levels, run logic/render frames
and shut down cleanly. Browser autosave persistence followed by page reload and
title-menu Continue also passes without JavaScript errors.
The isolated ordinary DOS build passes the full menu/save/load exercise with
8 MB RAM. With 4 MB, eight full loads, all five autosave slots and truncated-save
rejection pass before a later title-image allocation exhausts memory in the UI
exercise. This ordinary build does not replace the installed profile-optimized
4 MB DOS package; a new optimized release still requires fresh compiler training
and the complete 4 MB validation.

### Underwater weapons in every compositor

`AB3DI.s` draws `DrawInGun` before `fillscrnwater` removes red with
`AND #$00FF`. The serial renderer and deferred GL weapon previously drew the
gun after that mask. Both now composite the weapon before tinting the view,
with the HUD drawn afterward. Thread workers also respect GL weapon ownership
so they do not draw a second CPU weapon under the deferred quad. Above water
and at the exact surface, weapon colors are unchanged.

`feedback_weapon_water` uses the original level-1 water polygon and gun assets
for both players, all six drawable guns and their animation frames. Native
CPU checks cover serial/threaded rendering and ARGB/color-word output.
`python tools/check_weapon_water.py` additionally captures real SDL software
and OpenGL output, with CPU and GL weapons, and checks that HUD colors survive.
`python tools/check_weapon_water_web.py --emcc <emcc.py>` runs the same display
capture in Chromium WebGL2. These checks and the existing waterline, weapon
selection and tag regressions pass.

`python tools/check_dos_weapon_water.py --build-dir <DOS build> --dosbox <exe>`
loads the prepared release assets and samples actual weapon pixels in the
authored water room. Native RGB565 and indexed VGA each pass 64 cases with
4 MB RAM, covering both players, all six guns and underwater/surface/dry views.
The indexed check compares the palette's original red-removal mapping rather
than assuming every representative palette color has a zero red channel.

Windows Release and the single-threaded web release are rebuilt. Fresh native
DOS compiler training completes 31 scenarios, all 22 optimized capture
comparisons and the real-time 4 MB sound/mouse/menu/save exercise. The final
RGB555 build and automatic indexed VGA launcher also pass with x87 blocked
and software emulation active. The installed DOS binaries and ZIP are updated;
all 255 other local files, including settings and saves, are preserved.

The software display check also exposed a column-major upload writing 32-bit
pixels into a 16-bit texture; it now transposes into 16-bit rows. Environment
options are consumed before SDL's Windows environment buffer is reused, keeping
the requested software/GL driver and tint path available for these checks.

### DOS mouse sensitivity and mouselook defaults

DOS SDL supplies raw INT 33h/0Bh relative counts. Treating them as desktop
window pixels multiplied motion by 768/320 horizontally and 640/240 vertically
at the normal DOS resolution. The DOS control path now retains those counts
in the source units consumed by AB3D2 `Sys_ReadMouse`; its existing turn scale
is unchanged. Desktop window normalization remains unchanged. Small moves are
retained without dividing or discarding integer counts.

New DOS packages and DOS startup without an INI enable mouselook. Existing
INI choices remain respected. `feedback_dos_mouse_scale` verifies both axes,
both players, small signed movements and five view sizes, plus the DOS default.
Movement/settings regressions pass. The real DOS New Game/briefing/pause-menu
capture lifecycle passes with 4 MB in default, explicitly enabled, explicitly
disabled and missing-driver configurations, using the packaged mouselook
default rather than a test override.

## Combat sound levels

`AB3DI.s` `RotateObjectPts` supplies `SoundPlayer.s` `MakeSomeNoise` with
listener-relative coordinates in view space, with forward depth scaled by
two. Enemy sounds, gas pipes, barrel explosions, rocket and grenade impacts,
and falling debris now use those coordinates and their original `Noisevol`.
The mono mixer evaluates the falloff with smooth 8-bit gain.

`NormalAlien.s` and `MutantMarine.s` can request a splat and a scream for the
same kill. Both calls use the enemy's `IDNUM`, so `MakeSomeNoise` reuses the
voice. The desktop/web and DOS mixers now do the same. Simultaneous sources
of the same sample still share the loudest contribution. `PlayerShoot.s`
uses `Noisevol` 300 for shots and empty clicks. This gives the listener's own
gun full gain and fades the remote player's gun with distance.

A 68020 trace of the original `RotateObjectPts` and `MakeSomeNoise` recorded
gain 64/64 for the local gun. At world depth 800, it recorded a splat at
63/64 followed by a scream at 31/64 in the same voice. The port's scream at
that distance now uses gain 127/255. The original raw `Scream` sample has
about 8 dB more RMS level than `Shoot.dm` at equal gain.

The audio, enemy, shared-ammo and DOS mixer regressions cover falloff, kill
voice replacement, and weapon gain. A full Amiga gameplay listening comparison
remains open.

## Starting a level after crouching

`AB3DI.s` initializes both player heights to standing and clears the crouch
flags before the level starts. The port now also resets the live and
per-frame stance before writing the transition autosave. Loading a full save
with a carried-over crouch flag and both simulation heights already set to
standing repairs that combination. A save made during a crouch retains its
height and target.

`python tools/check_feedback.py --only level_start` uses the authored level 3
spawns. It reproduces the stale crouch flag before the fix and verifies both
players at entry, new and old autosaves, and a crouched quicksave.
