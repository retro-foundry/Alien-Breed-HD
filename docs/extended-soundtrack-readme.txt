ALIEN BREED 3D - EXTENDED SOUNDTRACK
Music by Bjorn Lynne

DOWNLOADS

Alien-Breed-3D_Extended-Soundtrack-CD.zip
  The 12-track BIN/CUE audio CD image. Use the ZIP directly on desktop
  and web, mount the CUE in an emulator, or burn it as an audio CD.

Alien-Breed-3D_Extended-Soundtrack-HD-install.zip
  The same 12 tracks in unsigned 8-bit PCM stereo at 28,000 Hz, ready to
  stream from HDD or CompactFlash on Amiga AGA and RTG.

The Nightwatch is the final track in both editions. It is track 13 on
the original album and track 12 on this CD and in the Amiga WAV pack.

GET THE LATEST GAME BUILD

Download the latest release: https://github.com/retro-foundry/Alien-Breed-HD/releases/latest
Play in your browser: https://retro-foundry.github.io/abhd/
Discord community and support: https://discord.gg/gXYDaaaKbm
Support Retro Foundry on Patreon: https://www.patreon.com/cw/retrofoundry

DESKTOP (WINDOWS, LINUX, MACOS)

Keep Alien-Breed-3D_Extended-Soundtrack-CD.zip intact and place it beside
the game executable. For the published v1.0.9 desktop build, add this
setting to the ab3d.ini file beside the executable.

  cd_music_path=Alien-Breed-3D_Extended-Soundtrack-CD.zip

If you store the ZIP elsewhere, set cd_music_path to its full path in
quotes. Relaunch the game after changing the setting.

WEB

Drop the intact Alien-Breed-3D_Extended-Soundtrack-CD.zip onto the game
window. If the browser prompts you, select Enable CD music.

AMIGA AGA AND RTG WITH WAV FILES

Extract Alien-Breed-3D_Extended-Soundtrack-HD-install.zip into the game
directory containing AB3D-AGA or AB3D-RTG. The numbered files go in
data/music/extended, from 1.wav through 12.wav. If you have the loose
files, copy the supplied data/music/extended drawer into the same place.
Restart the game after copying. Auto mode prefers the WAV files when a
CD is inserted. Use --music cd to play from the drive.

AMIGA AND DOS WITH A PHYSICAL DRIVE

Burn the audio CD as described below, then insert it in a drive that
supports CD audio. Amiga uses cd.device or a mounted SCSI CD drive.
DOS uses an MSCDEX-compatible driver. The game detects the disc layout.

WINUAE, DOSBOX, AND OTHER EMULATORS

Extract the CD image ZIP. Keep Alien Breed 3D (Extended Soundtrack).cue
and all 12 Track NN.bin files in one folder. Mount the CUE as a CD in the emulator.
In WinUAE, select the CUE as the CD image. In DOSBox, use IMGMOUNT with
the host path to the CUE and -t cdrom, for example:

  IMGMOUNT D "C:\Soundtrack\Alien Breed 3D (Extended Soundtrack).cue" -t cdrom

BURNING AN AUDIO CD

1. Extract the CD image ZIP and keep the CUE and all 12 BIN files together.
2. In your burning app, choose Burn disc image and select
   Alien Breed 3D (Extended Soundtrack).cue.
3. Burn the image to a blank CD-R. Use the CUE as the image descriptor.

To burn from individual WAV files, use the 16-bit, 44,100 Hz stereo masters
in the CD WAVs folder. Add 01-12 in order and select disc-at-once with zero
added gaps. The game identifies the disc by its track order and lengths.

HOSTING THE DOWNLOADS

Offer both ZIPs using the filenames under DOWNLOADS. Label the CD ZIP as the
CD image and the HD-install ZIP as the Amiga AGA and RTG soundtrack install.
Include this README with the download links.

VOLUME

Open Options > CD Music Volume after the game detects the soundtrack.
0% mutes the CD music. On physical drives, intermediate settings require
drive volume control support.
