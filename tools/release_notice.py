"""Write plain-ASCII release notices for the retro platform packages."""
import os
import re
import subprocess


def write_release_notice(root, template, destination, **fields):
    version = os.environ.get('AB3D_RELEASE_VERSION')
    if not version:
        cmake = (root / 'CMakeLists.txt').read_text(encoding='utf-8')
        match = re.search(r'project\(ab3d1 VERSION (\d+\.\d+\.\d+)', cmake)
        if not match:
            raise SystemExit('Cannot read the project version from CMakeLists.txt')
        version = 'v' + match.group(1)
    if not re.fullmatch(r'v\d+\.\d+\.\d+(?:-[0-9A-Za-z][0-9A-Za-z.-]*)?', version):
        raise SystemExit(f'Invalid release version: {version}')
    try:
        build_id = subprocess.check_output(
            ['git', 'rev-parse', '--short=8', 'HEAD'], cwd=root,
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        build_id = 'local'
    notice = (root / 'docs' / template).read_text(encoding='ascii')
    notice = notice.format(version=version, build_id=build_id, **fields)
    if destination.suffix.lower() == '.txt':
        notice = notice.replace('\n', '\r\n')
    destination.write_bytes(notice.encode('ascii'))
    return version
