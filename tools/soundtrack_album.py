"""Track order shared by the extended CD and Amiga WAV pack."""

from pathlib import Path
import re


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

    # The original album has the floppy version at 12 and Nightwatch at 13.
    if 13 in tracks:
        tracks[12] = tracks.pop(13)
    elif 12 in tracks and "floppy" in Path(tracks[12]).stem.casefold():
        raise ValueError("Add the original Nightwatch track 13 or use the complete 12-track CD edition")
    if set(tracks) != set(range(1, len(TITLES) + 1)):
        raise ValueError("Expected tracks 01-11 and Nightwatch from the original album or the CD edition")
    return tracks
