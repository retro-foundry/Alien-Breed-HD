ALIEN BREED 3D I (PC PORT) - v1.0.9

OPTIONAL CD MUSIC
The game detects the original CD32 soundtrack and the 12-track extended CD edition.
CD32 image ZIP             Alien-Breed-3D_Amiga-CD32_EN.zip
Extended CD image ZIP      Alien-Breed-3D_Extended-Soundtrack-CD.zip
Extended Amiga WAV install Alien-Breed-3D_Extended-Soundtrack-HD-install.zip
- Desktop: Place the ZIP beside the game executable. For the extended album,
  set cd_music_path=Alien-Breed-3D_Extended-Soundtrack-CD.zip in ab3d.ini on
  the published v1.0.9 build. You can also set cd_music_path to a CD image
  ZIP kept elsewhere or to the complete CD-quality WAV album ZIP. Relative
  paths start at the executable's directory. Restart after changing the path.
- Web: Drop either CD image ZIP or the complete extended album WAV ZIP onto
  the game window. Select Enable CD music if prompted.
- Amiga AGA and RTG: Extract the HD-install ZIP beside the game executable
  to install the numbered WAVs in data/music/extended.
- Amiga and DOS: Insert the original CD32 disc or a 12-track extended audio CD
  before launch. Burn the extended CD edition WAVs in order (01-12) as a
  disc-at-once audio CD with zero added gaps between tracks. In an emulator,
  extract the CD image ZIP and mount its CUE with the BIN files beside it.
Open Options > CD Music Volume when the soundtrack is available. Use
Left/Right to adjust it or Enter to cycle it. 0% mutes the CD music.
The game saves this setting. The regular Volume option is the master level.
CD32 uses track 2 on the title screen and rotates tracks 3-6 through the levels.
The extended CD uses track 1 on the title screen. Tracks 8, 2, 5, 4, 3, 6,
7, 9, 10 play on levels 1-9. The rotation restarts on level 10.
At the Level 16 exit, the level music fades out and the original escape
epilogue appears with the tracker ending theme (EndGame.mt). Advance when
you finish reading. When "Congratulations!" appears, the game switches to
extended track 11 if it is available. Otherwise the tracker theme continues.
The completion message, credits cards, and music repeat until you dismiss them.
Track 12, The Nightwatch, is a listening bonus on the CD.

CONTROLS

MOVEMENT
- W or Up Arrow: Move forward
- S or Down Arrow: Move backward
- A or . : Strafe left
- D or / : Strafe right
- Left Arrow / Right Arrow: Turn left/right
- Mouse X: Turn left/right (when mouse is captured)
- Shift (Left or Right), or Caps Lock while enabled: Run
- C: Duck (toggle)
- L: Look behind

ACTIONS
- Left Mouse Button: Fire
- Right Alt / Left Alt / Left Ctrl / Right Ctrl: Fire
- Space: Operate / Use
- Right Mouse Button: Operate / Use (when mouse is captured)

GAMEPAD (MODERN FPS LAYOUT)
- Left Stick: Move
- Right Stick (X): Turn / look left-right
- Right Trigger: Fire; controller aim assist when mouse look is on
- Left Trigger or A: Operate / Use
- B (press): Duck toggle
- Left Bumper / Right Bumper: Previous / next weapon
- Left Stick Click (or full stick tilt): Run
- Right Stick Click or Y: Look behind
- Start: Open the in-game menu
- Back: Toggle automap
- D-pad Up / Down: Automap zoom in / out

MENU
- D-pad or Left Stick: Move selection
- A or Start: Select
- B or Back: Back / close menu

WEAPONS
- 1-6 (or Numpad 1-6): Select weapon
- Mouse Wheel: Cycle weapons

GAME / UI
- Quit: Alt + F4
- P: Pause
- Tab: Toggle automap
- Page Up / Page Down: Automap zoom in/out
- Esc: Open the in-game menu; also releases mouse capture when captured
- Options: Invert Mouse toggles vertical mouse-look inversion and saves the setting.
- Options: HUD switches between BARS (default) and the previous NUMBERS display.
- Options: Run Speed adjusts from 50% to 200% in 10-point steps and saves the setting.
- Autosaves: Load from the Autosaves menu
- F5/F9: Quick save/load only when quicksave_load=1 is enabled in ab3d.ini
- F6: Toggle Gouraud visualize mode

COMBAT / HUD
- The starting pulse rifle (key 1) and flamethrower (key 6) share ammunition.
  Both use one round per shot. After three seconds without firing either,
  automatic refill restores up to 20 rounds at the existing rate.
  Collected ammunition above 20 rounds is kept.
- Normal mutant rifles use original instant-hit attacks by default. Set
  marine_hitscan_projectiles=1 in ab3d.ini to enable the optional orange shots.
- Shotgun soldiers fire five instant-hit pellets with the shotgun sound.
- Taking damage flashes the view red; repeated hits refresh the pulse.
- Collected keys are opaque and underlined; missing keys are faint.
- Compact translucent vertical health (left) and ammo (right) bars replace the
  numbers, using the original green/yellow/red palette.
  Ammo uses the original bar scale (full at 63 displayed rounds).
- Water enables a software low-pass audio filter, including with post_tint=0.
- Browser: finishing the final level returns to the title menu after the fade.
- Run Speed: 100% is original Amiga speed; the default 130% retains the PC boost.
  Walking speed is unchanged.
- Enemy attacks, cries and deaths, and wall fire-spouts fade with distance.

MOUSE CAPTURE
- The mouse pointer is visible until you left-click inside the game window to capture it (windowed or fullscreen).
- Press Esc while captured to release capture, show the pointer again, and open the menu.

LINUX BUILD
- Extract the entire .tar.gz into a writable directory and run ./ab3d1 inside the extracted folder.
- Keep data/ and fonts/ beside the executable.
- Linux x64 releases are built on Ubuntu 22.04 and use system audio/display libraries.

WEB BUILD
- The web build plays all 16 levels, with the same progression and ending as the desktop build.
- Browser autosaves, menu options, and settings persist in local storage for the site.
