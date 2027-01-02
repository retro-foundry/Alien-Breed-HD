#!/usr/bin/env python3
"""Exercise startup failures with real DOS output and an unmodified game build."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dosbox', type=Path, required=True)
    parser.add_argument('--build-dir', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    build = args.build_dir.resolve()
    work = build / 'startup-checks'
    work.mkdir(exist_ok=True)
    deps = json.loads((root / 'build/dos-deps/toolchain.json').read_text(encoding='utf-8-sig'))
    djgpp = Path(deps['djgpp'])
    env = dict(os.environ, PATH=str(djgpp / 'bin') + os.pathsep + os.environ['PATH'])
    console = work / 'CONSOLE.EXE'
    subprocess.run([str(djgpp / 'bin/i586-pc-msdosdjgpp-gcc.exe'), '-O2', '-march=i486',
                    str(root / 'tests/dos_startup_console.c'), '-o', str(console)], env=env, check=True)
    assets = json.loads((build / 'generated/assets.json').read_text())
    wall = next(alias for name, alias in assets.items() if name.startswith('data/includes/walls/'))
    ui = next(alias for alias in assets.values()
              if (build / 'game' / alias).read_bytes()[:4] == b'ABUI')
    cases = [
        ('missing-dpmi', 4, 'sb16', 'load error: no dpmi', None),
        ('missing-wall', 4, 'sb16', 'file missing', wall),
        ('invalid-ui', 4, 'sb16', 'invalid dos ui image header', ui),
        ('invalid-floor', 4, 'sb16', 'invalid or truncated file', assets['data/includes/floortile']),
        ('invalid-level', 4, 'sb16', 'invalid or truncated file', assets['data/levels/level_a/twolev.bin']),
        ('no-sound-card', 4, 'none', 'sound blaster', None),
        ('low-memory', 3, 'sb16', 'memory', None),
    ]
    for name, memory, sound_card, expected, asset in cases:
        run = work / name
        shutil.copytree(build / 'game', run, dirs_exist_ok=True)
        for filename in ('AB3D.LOG', 'ab3d.log', 'STARTUP.LOG', 'STATUS.TXT', 'CONSOLE.TXT'):
            (run / filename).unlink(missing_ok=True)
        shutil.copy2(console, run / console.name)
        capture = 'CWSDPMI.EXE -s-\nCONSOLE.EXE'
        if name == 'missing-dpmi':
            (run / 'CWSDPMI.EXE').unlink()
            capture = ''
        elif name == 'missing-wall':
            (run / asset).unlink()
        elif name.startswith('invalid-'):
            (run / asset).write_bytes(b'invalid')
        config = run / 'startup.conf'
        config.write_text(f'''[sdl]
fullscreen=false
[mixer]
nosound=true
[dosbox]
machine=svga_s3
memsize={memory}
[cpu]
core=normal
cputype=486_slow
cycles=fixed 200000
[sblaster]
sbtype={sound_card}
sbbase=220
irq=7
dma=1
hdma=5
[dos]
xms=true
ems=false
umb=false
[autoexec]
mount c "{run}"
c:
set BLASTER=A220 I7 D1 H5 T6
set AB3D_DOS_SOUND=1
CALL ABHD.BAT --dos-bench 1 --dos-check-frontend
if not errorlevel 1 goto unexpected
echo FAILED>STATUS.TXT
goto capture
:unexpected
echo SUCCESS>STATUS.TXT
:capture
{capture}
exit
''', encoding='ascii')
        startup = None
        if os.name == 'nt':
            startup = subprocess.STARTUPINFO()
            startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = 0
        with (run / 'host.log').open('w') as log:
            subprocess.run([str(args.dosbox.resolve()), '-exit', '-conf', str(config)],
                           cwd=run, startupinfo=startup, stdout=log, stderr=subprocess.STDOUT,
                           timeout=90, check=True)
        if (run / 'STATUS.TXT').read_text().strip() != 'FAILED':
            raise RuntimeError(f'{name}: game unexpectedly succeeded')
        launcher = (run / 'STARTUP.LOG').read_text(errors='replace').lower()
        if '[game] launching abhd.exe' not in launcher:
            raise RuntimeError(f'{name}: missing launcher diagnostic; see {run}')
        entered_game = '[game] entered c startup' in launcher
        if name == 'missing-dpmi':
            if entered_game or expected not in launcher or (run / 'ab3d.log').exists():
                raise RuntimeError(f'{name}: missing loader diagnostic; see {run}')
            print(f'PASS {name}: loader diagnostic in STARTUP.LOG before C entry', flush=True)
            continue
        screen = (run / 'CONSOLE.TXT').read_text(errors='replace').lower()
        log = (run / 'ab3d.log').read_text(errors='replace').lower()
        if (not entered_game or '[dos startup] reserving the dos game heap' not in log or
                'alien breed 3d - fatal error' not in screen or expected not in screen or expected not in log):
            raise RuntimeError(f'{name}: missing visible or logged diagnostic; see {run}')
        print(f'PASS {name}: visible DOS error, log and nonzero exit', flush=True)


if __name__ == '__main__':
    main()
