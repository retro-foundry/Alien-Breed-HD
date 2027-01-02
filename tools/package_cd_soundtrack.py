#!/usr/bin/env python3
"""Prepare an extended soundtrack CD ZIP and a drop-in Amiga WAV ZIP."""

import argparse
import shutil
import subprocess
import tempfile
import wave
import zipfile
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from .convert_cd_to_wav import extract
    from .soundtrack_album import TITLES, album_tracks
else:
    from convert_cd_to_wav import extract
    from soundtrack_album import TITLES, album_tracks


ARCHIVE = "Alien-Breed-3D_Extended-Soundtrack-CD.zip"
AMIGA_ARCHIVE = "Alien-Breed-3D_Extended-Soundtrack-HD-install.zip"
CUE = "Alien Breed 3D (Extended Soundtrack).cue"
README = Path(__file__).resolve().parents[1] / "docs" / "extended-soundtrack-readme.txt"
SECTOR_BYTES = 2352


def make_package(source, destination, ffmpeg):
    wav_dir = destination / "CD WAVs"
    wav_dir.mkdir()
    with ExitStack() as resources:
        album = None
        if source.is_dir():
            tracks = album_tracks(str(path) for path in source.iterdir() if path.is_file())
        else:
            album = resources.enter_context(zipfile.ZipFile(source))
            tracks = album_tracks(album.namelist())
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
    amiga_tracks = extract(wav_dir, destination / "data/music/extended", 28000, ffmpeg)
    with zipfile.ZipFile(destination / AMIGA_ARCHIVE, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=False) as amiga:
        for track in amiga_tracks:
            amiga.write(track, track.relative_to(destination).as_posix())
        amiga.write(README, "README.txt")
    shutil.copy2(README, destination / "README.txt")
    return sectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder or ZIP of numbered local album tracks")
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
    print(f"Created {args.output / AMIGA_ARCHIVE}")
    print("Track lengths in CD sectors:", *sectors)


if __name__ == "__main__":
    main()
