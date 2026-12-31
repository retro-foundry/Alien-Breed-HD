#!/usr/bin/env python3
"""Prepare the authorized extended Alien Breed 3D album for CD and the game."""

import argparse
import re
import shutil
import subprocess
import tempfile
import wave
import zipfile
from contextlib import ExitStack
from pathlib import Path


ARCHIVE = "Alien-Breed-3D_Extended-Soundtrack.zip"
CUE = "Alien Breed 3D (Extended Soundtrack).cue"
README = Path(__file__).resolve().parents[1] / "docs" / "extended-soundtrack-readme.txt"
SECTOR_BYTES = 2352
TITLES = (
    "The Breed (Alien Breed 3D Title Track)",
    "A Promise of Fear",
    "Alien Encounter",
    "Ashes of the Dead",
    "Breed Theory",
    "Walls (Deeper Waters)",
    "Go With a Grin",
    "Riding the Stream",
    "The Steam Pits",
    "Overcome",
    "Alien Breed 3D (End Credits)",
    "The Nightwatch (Bonus Track)",
)


def album_tracks(names):
    tracks = {}
    for name in names:
        path = Path(name)
        if path.suffix.lower() not in {".wav", ".m4a", ".aiff", ".aif", ".flac", ".alac"}:
            continue
        numbers = re.findall(r"(?:^| - )(\d{2}) ", path.name)
        if not numbers:
            continue
        number = int(numbers[-1])
        if number in tracks:
            raise ValueError(f"More than one file for track {number:02d}")
        tracks[number] = name
    # The original 13-track album has the floppy version at 12 and Nightwatch at 13.
    if set(tracks) == set(range(1, 14)):
        tracks[12] = tracks.pop(13)
    if set(tracks) != set(range(1, len(TITLES) + 1)):
        raise ValueError("Expected the original 13 numbered tracks or the 12-track CD edition")
    return tracks


def make_package(source, destination, ffmpeg):
    with ExitStack() as resources:
        album = None
        if source.is_dir():
            tracks = album_tracks(str(path) for path in source.iterdir() if path.is_file())
        else:
            album = resources.enter_context(zipfile.ZipFile(source))
            tracks = album_tracks(album.namelist())
        wav_dir = destination / "Bandcamp WAVs"
        wav_dir.mkdir()
        cue_lines = ['TITLE "Alien Breed 3D (Original Game Soundtrack)"']
        sectors = []
        with zipfile.ZipFile(destination / ARCHIVE, "w", zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=False) as image:
            for number, title in enumerate(TITLES, 1):
                input_path = Path(tracks[number])
                if album:
                    extracted = destination / ("input" + input_path.suffix)
                    with album.open(tracks[number]) as entry, extracted.open("wb") as output:
                        shutil.copyfileobj(entry, output)
                    input_path = extracted

                bin_name = f"Track {number:02d}.bin"
                wav_path = wav_dir / f"{number:02d} {title}.wav"
                with tempfile.TemporaryFile() as pcm:
                    subprocess.run(
                        [ffmpeg, "-nostdin", "-v", "error", "-i", str(input_path),
                         "-map", "0:a:0", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                         "-f", "s16le", "pipe:1"],
                        stdout=pcm, check=True,
                    )
                    length = pcm.tell()
                    if not length or length % 4:
                        raise ValueError(f"Invalid PCM for track {number:02d}")
                    padding = -length % SECTOR_BYTES
                    pcm.write(bytes(padding))
                    sectors.append((length + padding) // SECTOR_BYTES)
                    pcm.seek(0)
                    with wave.open(str(wav_path), "wb") as output:
                        output.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
                        output.setnframes((length + padding) // 4)
                        while chunk := pcm.read(1024 * 1024):
                            output.writeframesraw(chunk)
                    pcm.seek(0)
                    with image.open(bin_name, "w") as output:
                        shutil.copyfileobj(pcm, output)
                if album:
                    extracted.unlink()
                cue_lines.extend([
                    f'FILE "{bin_name}" BINARY',
                    f"  TRACK {number:02d} AUDIO",
                    f'    TITLE "{title}"',
                    "    INDEX 01 00:00:00",
                ])
            if sum(sectors) > 74 * 60 * 75:
                raise ValueError("The album exceeds a 74-minute audio CD")
            image.writestr(CUE, "\r\n".join(cue_lines) + "\r\n")
            image.write(README, "README.txt")
    return sectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Album folder or purchased WAV ZIP")
    parser.add_argument("output", type=Path, help="New output folder")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("FFmpeg must be on PATH")
    if args.output.exists():
        parser.error("Choose an output folder that does not yet exist")
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
            stage = Path(temporary) / "album"
            stage.mkdir()
            sectors = make_package(args.source, stage, ffmpeg)
            stage.rename(args.output)
    except (OSError, ValueError, zipfile.BadZipFile, zipfile.LargeZipFile,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Created {args.output / ARCHIVE}")
    print("Track lengths in CD sectors:", *sectors)


if __name__ == "__main__":
    main()
