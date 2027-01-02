#!/usr/bin/env python3
"""Stage the native Amiga game, using the original raw samples and music."""
import argparse
from pathlib import Path
import shutil
import subprocess
import wave
import zipfile
from release_notice import write_release_notice

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--exe', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--ffmpeg', default='ffmpeg')
parser.add_argument('--unpacker', type=Path, required=True)
parser.add_argument('--cpu', default='68060')
parser.add_argument('--display', choices=('RTG', 'AGA'), default='RTG')
args = parser.parse_args()
source = args.source.resolve()
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
program = f'AB3D-{args.display}'
shutil.copy2(args.exe, output / program)
shutil.copy2(source / 'amiga/uae/dh0/ab3d.info', output / f'{program}.info')
shutil.copy2(source / 'ab3d.ini.template', output / 'ab3d.ini')
with (output / 'ab3d.ini').open('a', encoding='utf-8') as ini:
    ini.write('\n# Water effect: 0 = original scanline sampling, 1 = smooth refraction.\nsmooth_water=0\n')
for sub, directory in [('vectorobjects', 'amiga/vectorobjects'), ('sounds', 'amiga/sounds'),
                       ('includes', 'amiga/data/includes'), ('levels', 'amiga/data/levels'),
                       ('gfx', 'amiga/data/gfx'), ('pal', 'amiga/pal'), ('pal', 'amiga/data/pal'),
                       ('helper', 'amiga/data/helper'), ('texturemaps', 'amiga/texturemaps')]:
    shutil.copytree(source / directory, output / 'data' / sub, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('TitleScreen.png'))
# Use the game's own decoder to store the original assets losslessly expanded.
# All runtime loaders already accept their uncompressed form.
for asset in (output / 'data').rglob('*'):
    if not asset.is_file():
        continue
    with asset.open('rb') as file:
        compressed = file.read(4) == b'=SB='
    if compressed:
        unpacked = asset.with_name(asset.name + '.unpacked')
        subprocess.run([str(args.unpacker.resolve()), str(asset), str(unpacked)], check=True)
        unpacked.replace(asset)
fonts = output / 'fonts'
fonts.mkdir(exist_ok=True)
for name in ('ammo_digits.png', 'health_digits.png'):
    shutil.copy2(source / 'fonts' / name, fonts / name)
# Keep runtime filenames compatible with the 30-character FFS limit.
shutil.copy2(source / 'fonts/ascii_font/ascii_font_green_black_atlas_v2.png',
             fonts / 'ascii_font.png')
ffmpeg = shutil.which(args.ffmpeg)
if not ffmpeg:
    raise SystemExit('ffmpeg with libopenmpt is necessary to prepare the original tracker music')
for directory in ('mt', 'med'):
    for module in sorted((source / 'amiga/sounds' / directory).glob(f'*.{directory}')):
        wav = output / 'data/sounds' / directory / (module.stem + '.wav')
        current = False
        if wav.exists() and wav.stat().st_mtime >= module.stat().st_mtime:
            with wave.open(str(wav), 'rb') as rendered:
                current = (rendered.getnchannels(), rendered.getframerate(), rendered.getsampwidth()) == (2, 22050, 1)
        if not current:
            subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'libopenmpt',
                            '-i', str(module), '-ac', '2', '-ar', '22050', '-c:a', 'pcm_u8', str(wav)], check=True)
shutil.copy2(source / 'README-AMIGA.md', output / 'README-AMIGA.md')
music = output / 'data/music'
music.mkdir(parents=True, exist_ok=True)
music_readme = music / 'README.txt'
shutil.copy2(source / 'music/README.txt', music_readme)
template = 'amiga-aga-release.nfo' if args.display == 'AGA' else 'amiga-release.nfo'
version = write_release_notice(source, template, output / f'{program}.nfo', cpu=args.cpu)
print(f'Amiga {args.display} package staged at {output}')
platform = 'AGA' if args.display == 'AGA' else 'Amiga'
archive = output.parent / f'ABHD-{platform}-{args.cpu}-{version}.zip'
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as package:
    for path in sorted(output.rglob('*')):
        if path.is_file() and (music not in path.parents or path == music_readme):
            package.write(path, path.relative_to(output.parent))
print(f'Packaged {archive} ({archive.stat().st_size:,} bytes)')
