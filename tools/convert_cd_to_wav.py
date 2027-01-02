#!/usr/bin/env python3
"""Convert a local BIN/CUE image, CD image ZIP, or soundtrack album folder to Amiga WAVs."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path, PurePosixPath
from posixpath import normpath
import re
import shutil
import subprocess
import tempfile
from typing import BinaryIO, Callable
import zipfile

if __package__:
    from .package_cd_soundtrack import album_tracks
else:
    from package_cd_soundtrack import album_tracks


SECTOR_BYTES = 2352
DEFAULT_MUSIC_DIR = Path(__file__).resolve().parents[1] / "music"


@dataclass
class CueTrack:
    number: int
    mode: str
    indexes: dict[int, int] = field(default_factory=dict)


@dataclass
class CueFile:
    name: str
    kind: str
    tracks: list[CueTrack] = field(default_factory=list)


@dataclass
class AudioRange:
    number: int
    encoding: str
    offset: int
    length: int
    open_image: Callable[[], BinaryIO]


def parse_cue(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")

    files = []
    current_file = current_track = None
    last_track = 0
    for line_number, line in enumerate(text.splitlines(), 1):
        words = line.strip().split(maxsplit=1)
        if not words:
            continue
        key = words[0].upper()
        value = words[1] if len(words) == 2 else ""
        if key == "FILE":
            match = re.fullmatch(r'(?:"([^"]+)"|(\S+))\s+(\S+)', value)
            if not match or (current_file and not current_file.tracks):
                raise ValueError(f"CUE line {line_number}: invalid FILE entry or preceding file has no tracks")
            name = (match[1] or match[2]).replace("\\", "/")
            current_file = CueFile(name, match[3].upper())
            files.append(current_file)
            current_track = None
        elif key == "TRACK":
            match = re.fullmatch(r"([0-9]{1,2})\s+(\S+)", value)
            if not current_file or not match or int(match[1]) <= last_track:
                raise ValueError(f"CUE line {line_number}: expected increasing track numbers after FILE")
            last_track = int(match[1])
            current_track = CueTrack(last_track, match[2].upper())
            current_file.tracks.append(current_track)
        elif key == "INDEX":
            match = re.fullmatch(r"([0-9]{1,2})\s+([0-9]+):([0-9]{2}):([0-9]{2})", value)
            if not current_track or not match or int(match[3]) >= 60 or int(match[4]) >= 75:
                raise ValueError(f"CUE line {line_number}: invalid track index or MSF timestamp")
            index, minutes, seconds, frames = map(int, match.groups())
            if index in current_track.indexes:
                raise ValueError(f"CUE line {line_number}: duplicate INDEX {index:02d}")
            current_track.indexes[index] = (minutes * 60 + seconds) * 75 + frames

    if not files or not files[-1].tracks:
        raise ValueError("CUE must describe at least one FILE with tracks")
    return files


def audio_ranges(files, locate_image):
    ranges = []
    for image in files:
        if not any(track.mode == "AUDIO" for track in image.tracks):
            continue
        if image.kind not in {"BINARY", "MOTOROLA"}:
            raise ValueError(f"{image.name}: audio requires a BINARY or MOTOROLA raw sector file")
        if any(track.mode != "AUDIO" and not track.mode.endswith("/2352") for track in image.tracks):
            raise ValueError(f"{image.name}: mixed-mode audio requires 2352-byte sectors throughout the file")
        length, open_image = locate_image(image.name)
        sectors, leftover = divmod(length, SECTOR_BYTES)
        if leftover:
            raise ValueError(f"{image.name}: file size is not a multiple of {SECTOR_BYTES} bytes")
        previous = -1
        boundaries = []
        for track in image.tracks:
            start = track.indexes.get(1, -1)
            pregap = track.indexes.get(0, start)
            if not previous < pregap <= start < sectors:
                raise ValueError(f"{image.name}: invalid or missing INDEX 01 for track {track.number}")
            boundaries.append((pregap, start))
            previous = start
        boundaries.append((sectors, sectors))
        for index, track in enumerate(image.tracks):
            if track.mode == "AUDIO":
                start = boundaries[index][1]
                end = boundaries[index + 1][0]
                encoding = "s16le" if image.kind == "BINARY" else "s16be"
                ranges.append(AudioRange(track.number, encoding, start * SECTOR_BYTES,
                                         (end - start) * SECTOR_BYTES, open_image))
    if not ranges:
        raise ValueError("The CUE contains no CD audio tracks")
    return ranges


def read_image(source, resources):
    if source.suffix.lower() == ".cue":
        def locate(name):
            path = source.parent / name
            return path.stat().st_size, lambda: path.open("rb")

        return parse_cue(source.read_bytes()), locate

    if source.suffix.lower() == ".zip":
        archive = resources.enter_context(zipfile.ZipFile(source))
        members = {}
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            key = normpath(entry.filename.replace("\\", "/")).casefold()
            if key in members:
                raise ValueError(f"The ZIP contains more than one copy of {entry.filename!r}")
            members[key] = entry
        cues = [entry for entry in members.values() if entry.filename.lower().endswith(".cue")]
        if len(cues) != 1:
            raise ValueError("The ZIP must contain one CUE and its raw image files")
        cue = cues[0]
        parent = PurePosixPath(cue.filename.replace("\\", "/")).parent

        def locate(name):
            key = normpath((parent / name).as_posix()).casefold()
            if key not in members:
                raise ValueError(f"{cue.filename}: image file {name!r} is missing from the ZIP")
            entry = members[key]
            return entry.file_size, lambda: archive.open(entry)

        return parse_cue(archive.read(cue)), locate

    raise ValueError("Select an album folder, a .cue file, or a .zip containing the CUE and BIN files")


def wav_command(ffmpeg, input_args, destination, rate):
    return [
        ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", *input_args,
        "-map", "0:a:0", "-map_metadata", "-1",
        "-af", f"aresample={rate}:out_sample_fmt=u8:dither_method=triangular",
        "-ac", "2", "-c:a", "pcm_u8", "-f", "wav", str(destination),
    ]


def convert(track, image, destination, rate, ffmpeg):
    input_args = ["-f", track.encoding, "-ar", "44100", "-ac", "2", "-i", "pipe:0"]
    command = wav_command(ffmpeg, input_args, destination, rate)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            image.seek(track.offset)
            remaining = track.length
            while remaining:
                block = image.read(min(remaining, 256 * SECTOR_BYTES))
                if not block:
                    raise ValueError(f"Track {track.number}: image ended with {remaining} bytes left to read")
                process.stdin.write(block)
                remaining -= len(block)
            process.stdin.close()
        except BrokenPipeError as error:
            raise ValueError(f"Track {track.number}: FFmpeg closed its PCM input") from error
        if process.wait():
            raise ValueError(f"Track {track.number}: FFmpeg could not encode the audio")


def convert_album_track(source, destination, rate, ffmpeg):
    command = wav_command(ffmpeg, ["-i", str(source.resolve())], destination, rate)
    if subprocess.run(command).returncode:
        raise ValueError(f"{source.name}: FFmpeg could not convert the album track")


def extract(source, output, rate, ffmpeg):
    with ExitStack() as resources:
        is_album = source.is_dir()
        if is_album:
            album = album_tracks(path for path in source.iterdir() if path.is_file())
            numbers = sorted(album)
            edition = "extended"
        else:
            cue, locate = read_image(source, resources)
            tracks = audio_ranges(cue, locate)
            numbers = [track.number for track in tracks]
            mixed = any(track.mode != "AUDIO" for image in cue for track in image.tracks)
            edition = "cd32" if mixed else "extended"
        if output is None:
            output = DEFAULT_MUSIC_DIR / edition
        targets = [output / f"{number}.wav" for number in numbers]
        for path in targets:
            if path.exists():
                raise ValueError(f"{path} already exists. Choose a different output directory.")
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            stage = Path(temporary)
            if is_album:
                for number, target in zip(numbers, targets):
                    convert_album_track(album[number], stage / target.name, rate, ffmpeg)
            else:
                for open_image, image_tracks in groupby(tracks, key=lambda track: track.open_image):
                    with open_image() as image:
                        for track in image_tracks:
                            convert(track, image, stage / f"{track.number}.wav", rate, ffmpeg)
            written = []
            try:
                for target in targets:
                    with (stage / target.name).open("rb") as src, target.open("xb") as dst:
                        written.append(target)
                        shutil.copyfileobj(src, dst)
            except OSError:
                for target in written:
                    target.unlink()
                raise
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local CUE, BIN/CUE ZIP, or folder of numbered album tracks")
    parser.add_argument("output", type=Path, nargs="?", help="Output folder, defaults to music/cd32 or music/extended")
    parser.add_argument("--rate", type=int, default=28000, help="Sample rate in Hz, 8000-28000 (default: 28000)")
    args = parser.parse_args()
    if not 8000 <= args.rate <= 28000:
        parser.error("--rate must be between 8000 and 28000 Hz")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("FFmpeg must be on PATH")
    try:
        paths = extract(args.source, args.output, args.rate, ffmpeg)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
