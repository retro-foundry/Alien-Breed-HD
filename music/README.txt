Alien Breed 3D HD music for Amiga AGA and RTG

Place your WAV files here, in the game's data/music directory. Name them
1.wav, 2.wav, 3.wav, and so on, using the original disc track numbers.

For the extended soundtrack, use 1.wav through 11.wav. Track 12.wav is optional.
For the CD32 soundtrack, use 2.wav through 6.wav. Disc track 1 contains game data.

To keep both editions installed, put the files in extended/ and cd32/ inside
this directory. Zero-padded names such as 02.wav also work in either layout.
For a single track, put it in the edition's subdirectory so the game can tell
which disc numbering to use. Restart the game after copying the files.

Use unsigned 8-bit PCM WAV at 8,000-28,000 Hz, stereo or mono. Try 22,050 Hz
stereo if disk throughput is limited. Auto mode prefers local WAVs and uses
a supported CD for scenes with no usable WAV. Run with --music cd to select
the drive directly. Options > CD Music Volume controls the soundtrack level.

The source repository includes tools/convert_cd_to_wav.py for converting
a local BIN/CUE disc image, its ZIP archive, or the downloaded iTunes album.
Run it on a computer with Python 3 and FFmpeg. Pass the folder containing
the numbered .m4a files, then copy the generated extended/ folder here.
The converter skips album track 12, the floppy version of the title, and
writes Nightwatch from album track 13 as 12.wav.

Alien Breed 3D (Original Game Soundtrack) on Apple Music
https://music.apple.com/us/album/alien-breed-3d-original-game-soundtrack/894970167
