#!/usr/bin/env python3
"""Run a reproducible 486 DOSBox profile in an isolated DOS 8.3 game tree."""
import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import struct
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dosbox', required=True, type=Path)
    parser.add_argument('--build-dir', default='build/dos', type=Path)
    parser.add_argument('--cycles', type=int, default=20000)
    parser.add_argument('--memory', type=int, default=4)
    parser.add_argument('--frames', type=int, default=32)
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, help='Minimum video height (defaults to the packaged INI)')
    parser.add_argument('--screen-size', type=int, choices=[40,60,80,100], default=100, help='DOS 3D view percentage')
    parser.add_argument('--screen-sizes', action='store_true', help='Check all view sizes, border copies and framebuffer reuse')
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--sound', choices=['on', 'off'], default='on')
    parser.add_argument('--no-fpu', action='store_true', help='Block x87 in CR0 and verify the software emulator before/after the game')
    parser.add_argument('--video', choices=['auto','rgb555','vga'], default='auto', help='Restrict emulated video capabilities (RGB555 requires DOSBox-X)')
    parser.add_argument('--launcher', action='store_true', help='Exercise the packaged ABHD.BAT and its automatic VGA fallback')
    parser.add_argument('--frontend', action='store_true', help='Enter the map through the real title keyboard path')
    parser.add_argument('--exercise', action='store_true', help='Check title keyboard/music, then mix shotgun/flame samples')
    parser.add_argument('--sb', choices=['sb16', 'sbpro2'], default='sb16')
    parser.add_argument('--mouse', action='store_true', help='Enable the optional DOS mouse transport')
    parser.add_argument('--turn', action='store_true', help='Hold the real right-turn key during the benchmark')
    parser.add_argument('--visible', action='store_true', help='Show the emulator window for interactive input checks')
    parser.add_argument('--fixed-ticks', action='store_true', help='Deterministic pixel comparisons only; not a performance profile')
    parser.add_argument('--render-profile', action='store_true', help='Collect detailed renderer costs (adds measurement overhead)')
    parser.add_argument('--min-fps', type=float, help='Fail if the final real-time average is below this target')
    args = parser.parse_args()
    if args.min_fps is not None and (args.fixed_ticks or not math.isfinite(args.min_fps) or args.min_fps <= 0):
        parser.error('--min-fps requires a positive target and real-time ticks')
    build = args.build_dir.resolve()
    dosbox_x = 'dosbox-x' in args.dosbox.name.lower()
    if args.video=='rgb555' and not dosbox_x:
        parser.error('--video rgb555 requires DOSBox-X')
    if args.height is None:
        packaged_ini = (build / 'generated/default.ini').read_text()
        args.height = int(re.search(r'^render_height=(\d+)$', packaged_ini, re.MULTILINE)[1])
    case = f'{args.cycles}-{args.memory}m-{args.width}x{args.height}-l{args.level}-{args.sound}'
    if args.frontend:
        case += '-frontend'
    if args.exercise:
        case += '-exercise'
    if args.sb != 'sb16':
        case += '-' + args.sb
    if args.mouse:
        case += '-mouse'
    if args.turn:
        case += '-turn'
    if args.fixed_ticks:
        case += '-fixed'
    if args.render_profile:
        case += '-rprof'
    if args.screen_size!=100:
        case += f'-view{args.screen_size}'
    if args.screen_sizes:
        case += '-views'
    if args.no_fpu:
        case += '-no-fpu'
    if args.video!='auto':case+='-'+args.video
    if args.launcher:case+='-launcher'
    run = build / 'checks' / case
    run.mkdir(parents=True, exist_ok=True)
    mapping = json.loads((build / 'generated/assets.json').read_text())
    for name in ['ABHD.EXE', 'CWSDPMI.EXE', *mapping.values()]:
        dest = run / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / 'game' / name, dest)
    if args.launcher:
        vga_mapping=json.loads((build/'generated/vga-assets.json').read_text())
        for name in ['ABHD.BAT','ABVGA.EXE',*vga_mapping.values()]:
            dest=run/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(build/'game'/name,dest)
        # Trace the real handoff after the batch's error-level guards. Child
        # freopen redirects make shell ECHO output unreliable in DOSBox.
        bat=run/'ABHD.BAT'
        bat.write_text(bat.read_text().replace('\nABVGA.EXE','\nECHO SWITCH>VGA.OK\nABVGA.EXE'),encoding='ascii')
    ini = (build / 'generated/default.ini').read_text()
    for key, value in {'render_width': args.width, 'render_height': args.height,
                       'start_level': args.level}.items():
        ini = re.sub(rf'^{key}=.*$', f'{key}={value}', ini, flags=re.M)
    if re.search(r'^dos_screen_size=',ini,re.M):
        ini=re.sub(r'^dos_screen_size=.*$',f'dos_screen_size={args.screen_size}',ini,flags=re.M)
    else:
        ini+=f'\ndos_screen_size={args.screen_size}\n'
    (run / 'AB3D.INI').write_text(ini, encoding='ascii')
    for name in ['ab3d.log', 'FRAME.BMP', 'MENU.BMP', 'MAP.BMP', 'HUD.BMP', 'KEYS.BMP',
                 'OPTIONS.BMP', 'INTRO0.BMP', 'INTRO1.BMP', 'INTRO2.BMP', 'PASS.TXT', 'SAVEGAME.BIN',
                 'HUD200.BMP', 'HUD240.BMP', 'BAR200.BMP', 'BAR240.BMP',
                 'AUTOS.BMP', 'LOAD.BMP', 'NEWGAME.BMP', 'PAUSE.BMP', 'BOOT.LOG',
                 'AUTOSAVE.BIN', 'AUTO1.BIN', 'AUTO2.BIN', 'AUTO3.BIN', 'AUTO4.BIN',
                 'FPU0.LOG', 'FPU1.LOG', 'FPUHW.LOG', 'FPUTRAP.OK', 'VGA.OK']:
        (run / name).unlink(missing_ok=True)
    for capture in run.glob('BLURB??.BIN'):
        capture.unlink()
    for name in ['HIT0.BMP','HITMAX.BMP','HITREP.BMP','HITMID.BMP','HITOFF.BMP']:
        (run / name).unlink(missing_ok=True)
    before_game=after_game=''
    if args.no_fpu:
        root=Path(__file__).resolve().parent.parent
        deps=json.loads((root/'build/dos-deps/toolchain.json').read_text(encoding='utf-8-sig'))
        djgpp=Path(deps['djgpp'])
        env=dict(os.environ,PATH=str(djgpp/'bin')+os.pathsep+os.environ['PATH'])
        subprocess.run([str(djgpp/'bin/i586-pc-msdosdjgpp-gcc.exe'),'-O2','-march=i486','-mtune=i486',
                        str(root/'tests/dos_fpu_probe.c'),'-lemu','-lm','-o',str(run/'FPUCHK.EXE')],
                       cwd=root,env=env,check=True)
        subprocess.run([str(djgpp/'bin/i586-pc-msdosdjgpp-gcc.exe'),'-O2','-march=i486','-mtune=i486',
                        str(root/'tests/dos_fpu_probe.c'),'-lm','-o',str(run/'FPUHW.EXE')],
                       cwd=root,env=env,check=True)
        # SMSW AX; OR AX,4; LMSW AX; DOS exit. BIOS-style initialization of
        # CR0.EM works around DOSBox-X's missing TS bit on task switches.
        # Staging ignores both fpu=false and CR0.EM. The negative control
        # must fail without libemu; flags and successful arithmetic alone
        # would incorrectly accept Staging as software-FPU evidence.
        (run/'FORCEEMU.COM').write_bytes(bytes.fromhex('0f01e083c8040f01f0b8004ccd21'))
        before_game='set 387=N\nFORCEEMU.COM\nCWSDPMI.EXE -s-\nFPUHW.EXE >FPUHW.LOG\nif not errorlevel 1 goto failed\necho TRAP>FPUTRAP.OK\nFORCEEMU.COM\nCWSDPMI.EXE -s-\nFPUCHK.EXE >FPU0.LOG\nif errorlevel 1 goto failed\nFORCEEMU.COM\n'
        after_game='FORCEEMU.COM\nCWSDPMI.EXE -s-\nFPUCHK.EXE >FPU1.LOG\nif errorlevel 1 goto failed\n'
        if args.launcher:
            # Test-only CPU setup between DPMI clients; DOSBox-X omits TS.
            bat=run/'ABHD.BAT'
            bat.write_text(bat.read_text().replace('CWSDPMI.EXE -s-','FORCEEMU.COM\nCWSDPMI.EXE -s-'),encoding='ascii')
    config = run / 'profile.conf'
    config.write_text(f'''[sdl]
fullscreen=false
windowresolution=original
output=texture
[render]
glshader=none
[mouse]
mouse_capture={'onclick' if args.visible else 'nomouse'}
[mixer]
nosound=true
[dosbox]
machine={'vgaonly' if args.video=='vga' else 'svga_s3'}
memsize={args.memory}
[cpu]
core=normal
cputype={'486' if dosbox_x else '486_slow'}
{('fpu=false' + chr(10)) if args.no_fpu else ''}cycles=fixed {args.cycles}
[sblaster]
sbtype={args.sb}
sbbase=220
irq=7
dma=1
hdma=5
[dos]
xms=true
ems=false
umb={'true' if dosbox_x else 'false'}
{('kernel allocation in umb=true' + chr(10) + 'private area in umb=true') if dosbox_x else ''}
{('[video]' + chr(10) + 'allow 16bpp vesa modes=false' + chr(10) + 'allow 24bpp vesa modes=false' + chr(10) + 'allow 32bpp vesa modes=false') if args.video=='rgb555' else ''}
[autoexec]
mount c "{run}"
c:
set BLASTER=A220 I7 D1 H5 T{6 if args.sb == 'sb16' else 4}
set AB3D_DOS_SOUND={1 if args.sound == 'on' else 0}
set AB3D_DOS_MOUSE={1 if args.mouse else 0}
set AB3D_DOS_BENCH_TURN={1 if args.turn else 0}
set AB3D_PROFILE_RENDER={1 if args.render_profile else 0}
set AB3D_PROFILE_RENDER_EVERY_MS=1000
{before_game}{('CWSDPMI.EXE -s-' + chr(10)) if not args.launcher else ''}
{'CALL ABHD.BAT' if args.launcher else 'ABHD.EXE'} --dos-bench {args.frames} {'--dos-check' if args.exercise else '--dos-check-frontend' if args.frontend else ''} {'--dos-fixed-ticks' if args.fixed_ticks else ''} {'--dos-check-screen-sizes' if args.screen_sizes else ''} >BOOT.LOG
if errorlevel 1 goto failed
{after_game}echo PASS>PASS.TXT
:failed
exit
''', encoding='ascii')
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    startup = None
    if os.name == 'nt' and not args.visible:
        startup = subprocess.STARTUPINFO()
        startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
    with (run / 'host.out').open('w') as out, (run / 'host.err').open('w') as err:
        # Staging otherwise keeps the shell open when a successful short check
        # exits within 1.5 seconds. Its -exit flag disables that interactive guard.
        process = subprocess.Popen([str(args.dosbox.resolve()), '-exit', '-conf', str(config)], cwd=run,
                                   stdout=out, stderr=err, creationflags=flags, startupinfo=startup)
        hide_windows = None
        if os.name == 'nt' and not args.visible:
            user32 = ctypes.WinDLL('user32', use_last_error=True)
            callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]

            @callback_type
            def hide_windows(window, _):
                owner = wintypes.DWORD()
                user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
                if owner.value == process.pid:
                    user32.ShowWindow(window, 0)
                return True
        try:
            # Full quickloads plus the expanded disk-backed canvas/UI oracles
            # run outside the timed frames. Allow additional time on slow CI hosts.
            deadline = time.monotonic() + (720 if args.exercise else 240)
            while process.poll() is None:
                if hide_windows is not None:
                    user32.EnumWindows(hide_windows, 0)
                log = (run / 'ab3d.log').read_text(errors='replace') if (run / 'ab3d.log').exists() else ''
                boot = (run / 'BOOT.LOG').read_text(errors='replace') if (run / 'BOOT.LOG').exists() else ''
                host = (run / 'host.err').read_text(errors='replace')
                if 'Exit blocked because program quit' in host and not (run / 'PASS.TXT').exists():
                    boot = (run / 'BOOT.LOG').read_text(errors='replace') if (run / 'BOOT.LOG').exists() else ''
                    raise RuntimeError(f'DOS could not start: {(boot or log)[-2000:].strip()}; see {run}')
                if any(word in (log + boot).lower() for word in ('fatal:', 'exiting due to signal', 'allocation failed', 'staging failed', 'state mismatch')):
                    raise RuntimeError(f'DOS failure; see {run}')
                if time.monotonic() > deadline:
                    raise RuntimeError(f'DOS timeout; see {run}\n{(log or boot)[-2000:]}')
                time.sleep(0.25)
            if process.returncode:
                raise RuntimeError(f'DOSBox exited {process.returncode}; see {run}')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if not (run/'ab3d.log').exists():
        if args.no_fpu and not (run/'FPUTRAP.OK').exists():
            raise SystemExit(f'Emulator did not trap x87 without libemu; use DOSBox-X with fpu=false; see {run}')
        raise SystemExit(f'DOS failed before creating its log; see {run}/BOOT.LOG')
    log = (run / 'ab3d.log').read_text()
    if '=== Exit (code 0) ===' not in log:
        raise SystemExit(f'DOS game failed: {log[-1000:].strip()}; see {run}')
    if args.video=='rgb555' and '[DOS VIDEO] hardware SDL_PIXELFORMAT_XRGB1555' not in log:
        raise SystemExit(f'RGB555 was not selected; see {run}')
    if args.video=='vga' and '[DOS VIDEO] hardware SDL_PIXELFORMAT_INDEX8 320x200' not in log:
        raise SystemExit(f'Standard VGA mode was not selected; see {run}')
    if args.launcher and args.video=='vga' and not (run/'VGA.OK').exists():
        raise SystemExit(f'Automatic VGA fallback did not run; see {run}')
    if args.launcher and args.video!='vga' and (run/'VGA.OK').exists():
        raise SystemExit(f'VGA fallback replaced a usable high-color mode; see {run}')
    if args.no_fpu:
        if not (run/'FPUTRAP.OK').exists():
            raise SystemExit(f'Emulator failed the no-libemu negative control; see {run}')
        for name in ['FPU0.LOG','FPU1.LOG']:
            probe=run/name
            if not probe.exists() or 'Software FPU traps active:' not in probe.read_text():
                raise SystemExit(f'Software FPU verification failed; see {probe}')
        if '[DOS FPU] software emulation' not in log:
            raise SystemExit(f'The game did not select software floating point; see {run}')
        if f'[DOS FPU CHECK] frame={args.frames} traps active' not in log:
            raise SystemExit(f'CPU trapping was not verified during the game; see {run}')
    if args.turn and '[DOSCHECK] benchmark camera turned from ' not in log:
        raise SystemExit(f'DOS camera-turn diagnostic did not run; see {run}')
    if not (run / 'PASS.TXT').exists() or '=== Exit (code 0) ===' not in log:
        raise SystemExit(f'DOS run failed; see {run}')
    if f'PlayTheGame: level {args.level - 1} ===' not in log or f'draws={args.frames} menu=0' not in log:
        raise SystemExit(f'DOS loaded the wrong map or skipped frames; see {run}')
    native = re.search(r'\[DOS VIDEO\] full-surface world (\d+)x(\d+)', log)
    actual_w, actual_h = (int(v) for v in native.groups()) if native else (args.width, args.height)
    view_w,view_h=actual_w*args.screen_size//100,actual_h*args.screen_size//100
    expected_rect=f'present rect {view_w}x{view_h} at ({(actual_w-view_w)//2},{(actual_h-view_h)//2})'
    if ((actual_w < args.width or actual_h < args.height) and args.video!='vga') or expected_rect not in log:
        raise SystemExit(f'DOS did not present its native resolution at 1:1; see {run}')
    if args.screen_sizes and '32 allocation-free framebuffer switches passed' not in log:
        raise SystemExit(f'DOS screen-size checks did not complete; see {run}')
    if re.search(r'audio underruns during profile=[1-9]', log):
        raise SystemExit(f'Sound Blaster audio underrun; see {run}')
    if (args.frontend or args.exercise) and 'title, streamed music and keyboard New Game passed' not in log:
        raise SystemExit(f'DOS frontend traversal missing; see {run}')
    if args.exercise:
        if 'native INDEX8 SDL surface' in log:
            for check in ['indexed palette roundtrip, 255 water/tint samples and weapon cache refresh passed',
                          'indexed UI caches preserve current palette and exact cutouts']:
                if check not in log:
                    raise SystemExit(f'DOS indexed diagnostic missing: {check}; see {run}')
        for check in ['wall texture divisions match original fixed-point expression',
                      'pixel tag buffers absent (0 bytes)',
                      'scaled weapon frames: cached pixels match original draws',
                      'level-point projection cache cases match uncached results',
                      'frame zone-order cases match linear search',
                      'four keys/underlines, 9999 FPS, crosshair and map fit 320x200/240',
                      'main/options/autosaves/load/new-game/pause menus fit 320x200/240',
                      'full-view hit flash leaves renderer/water history unchanged',
                      'all 16 level texts fit VGA 80x25 on one screen; exact glyphs, single-key dismissal and graphics restoration passed']:
            if check not in log:
                raise SystemExit(f'DOS diagnostic check missing: {check}; see {run}')
        if 'opaque grey UI images preserve exact cutout masks' not in log:
            raise SystemExit(f'DOS disabled-key rendering check failed; see {run}')
        if (run / 'INTRO0.BMP').read_bytes() != (run / 'INTRO2.BMP').read_bytes():
            raise SystemExit(f'DOS briefing changed the graphics image; see {run}')
        normal=(run/'HIT0.BMP').read_bytes();peak=(run/'HITMAX.BMP').read_bytes()
        if normal!=(run/'HITOFF.BMP').read_bytes() or peak!=(run/'HITREP.BMP').read_bytes():
            raise SystemExit(f'DOS hit flash accumulates or does not clear; see {run}')
        width,height=struct.unpack_from('<ii',normal,18);stride=(width*3+3)&~3
        def centre_colours(capture):
            offset=struct.unpack_from('<I',capture,10)[0];totals=[0,0,0]
            for y in range(20,height//2):
                for x in range(32,width-32):
                    at=offset+(height-1-y)*stride+x*3
                    for channel in range(3):totals[channel]+=capture[at+channel]
            return totals
        base=centre_colours(normal);strong=centre_colours(peak)
        middle=centre_colours((run/'HITMID.BMP').read_bytes())
        redness=lambda colour:2*colour[2]-colour[1]-colour[0]
        if not (redness(base)<redness(middle)<=redness(strong) and strong[1]<base[1] and strong[0]<base[0]):
            raise SystemExit(f'DOS hit flash does not tint the centre and fade; see {run}')
        if struct.unpack_from('<ii', (run / 'INTRO1.BMP').read_bytes(), 18) != (720, 400):
            raise SystemExit(f'DOS briefing did not capture the VGA ROM-font screen; see {run}')
        for level in range(1, 17):
            cells = (run / f'BLURB{level:02}.BIN').read_bytes()
            if len(cells) != 4000 or any(value != 7 for value in cells[1::2]):
                raise SystemExit(f'DOS level {level} briefing has invalid text memory; see {run}')
        for name in ['HUD200.BMP', 'BAR200.BMP']:
            capture = (run / name).read_bytes()
            width, height = struct.unpack_from('<ii', capture, 18)
            offset = struct.unpack_from('<I', capture, 10)[0]
            stride = (width * 3 + 3) & ~3
            if width < 320 or height < 200 or struct.unpack_from('<H', capture, 28)[0] != 24:
                raise SystemExit(f'Invalid DOS screen-fit capture: {name}')
            if any(capture[offset:offset + (height - 200) * stride]):
                raise SystemExit(f'DOS UI/map escaped the 200-line viewport: {name}; see {run}')
        for name in ['SAVEGAME.BIN', 'AUTOSAVE.BIN', 'AUTO1.BIN', 'AUTO2.BIN', 'AUTO3.BIN', 'AUTO4.BIN']:
            if (run / name).read_bytes()[:4] != b'AB3S':
                raise SystemExit(f'DOS save header check failed: {name}')
        if args.level == 4:
            # The authored Level D starting view exposes walls immediately.
            # FullSaveHeader includes automap_seen_bytes after workspace_bytes.
            # Optional UI caches must leave room for the discovered map at 4 MB.
            save = (run / 'SAVEGAME.BIN').read_bytes()
            if len(save) < 76 or struct.unpack_from('<I', save, 72)[0] == 0:
                raise SystemExit(f'DOS Level D exercise lost its discovered automap walls; see {run}')
    image = (run / 'FRAME.BMP').read_bytes()
    if '[DOS VIDEO] full-surface world' in log and struct.unpack_from('<ii', image, 18) != (actual_w, actual_h):
        raise SystemExit(f'DOS world dimensions differ from the physical screen; see {run}')
    if len(set(image[54:])) < 16:
        raise SystemExit(f'DOS capture is blank; see {run}')
    for line in log.splitlines():
        if any(tag in line for tag in ['[DOSMEM]', '[DOSPROFILE]', '[DOSPACING]', '[DOSBENCH]', '[DOS AUDIO]', '[DOSCHECK]', '[DOS FPU]', '[DOS FPU CHECK]', '[RPROF]']):
            print(line)
    if args.min_fps is not None:
        measurements = re.findall(r'\[DOSPROFILE\] n=(\d+) fps=([\d.]+)', log)
        if not measurements or int(measurements[-1][0]) != args.frames:
            raise SystemExit(f'Missing final DOS performance result; see {run}')
        fps = float(measurements[-1][1])
        if fps < args.min_fps:
            raise SystemExit(f'DOS FPS target not met: {fps:.2f} < {args.min_fps:.2f}; see {run}')
    print(f'PASS: {case}, {len(image)}-byte nonblank capture; logs in {run}')


if __name__ == '__main__':
    main()
