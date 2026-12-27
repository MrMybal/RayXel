"""Build the Win64 release locally after scripts/build.ps1 -Preset win64-distribution -Test."""
from pathlib import Path
import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
import zipfile

root = Path(__file__).resolve().parents[1]
build = root / 'build/win64-distribution'


def copy_tracked(source, target):
    """Stage only repository files, excluding profiles, personal presets and caches."""
    files = subprocess.check_output(['git', 'ls-files', '-z', '--', source], cwd=root)
    if not files:
        raise RuntimeError(f'No tracked assets in {source}')
    for name in files.decode('utf-8').rstrip('\0').split('\0'):
        src = root / name
        dst = target / src.relative_to(root / source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def archive(base, dest, prefix=''):
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(base.rglob('*')):
            if path.is_file():
                z.write(path, prefix + path.relative_to(base).as_posix())


def stage_runtime(dest, crt):
    dest.mkdir()
    for folder in ('Documentation', 'models'):
        copy_tracked(folder, dest / folder)
    for model in ('pt.cnd', 'rt.cnd'):
        if (dest/'models'/model).read_bytes() != (build/'models'/model).read_bytes():
            raise RuntimeError(f'Rebuild the renderer for {model}')
    if not (build/'shaders/realtime/RestirPtSunTemporal.cs.spv').is_file():
        raise RuntimeError('Missing HDRI shaders')
    shutil.copytree(build/'shaders', dest/'shaders', ignore=shutil.ignore_patterns('*.d'))
    for src in (root/'vendor/oidn/bin').glob('*.dll'):
        shutil.copyfile(build/src.name, dest/src.name)
    for dll in ('msvcp140', 'msvcp140_atomic_wait', 'vcruntime140', 'vcruntime140_1'):
        shutil.copyfile(crt/(dll+'.dll'), dest/(dll+'.dll'))
    licenses = dest/'licenses'
    copy_tracked('vendor/third_party/licenses', licenses)
    copy_tracked('vendor/cytexyr/third_party/licenses', licenses/'cytexyr')
    copy_tracked('vendor/oidn/doc', licenses/'oidn')
    shutil.copyfile(root/'LICENSE', licenses/'RayXel.LICENSE.txt')
    for src in (root/'vendor').glob('cy*/LICENSE'):
        shutil.copyfile(src, licenses/(src.parent.name+'.LICENSE.txt'))


def release(args, tmp):
    version = re.search(r'project\(RayXel VERSION ([0-9.]+)', (root/'CMakeLists.txt').read_text())[1]
    out = (args.out or root/'dist'/('v'+version)).resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'Use a new release directory: {out}')
    manifest = root/'.cyinstaller/cyinstaller.json'
    subprocess.run([args.cyinstall, 'manifest', 'validate', manifest], check=True)
    app = tmp/'RayXel'
    stage_runtime(app, args.crt)
    for name in ('rayxel_sandbox.exe', 'rayxel_cli.exe'):
        shutil.copyfile(build/name, app/name)
    copy_tracked('mods', app/'mods')
    for launcher in ('Studios', 'Live', 'CyNDL', 'CyNDL-Jeu', 'PT-Neural'):
        src = root/f'RayXel-{launcher}.cmd'
        script = src.read_bytes().replace(b'build\\win64-clang-release\\', b'')
        (app/src.name).write_bytes(script)
    notices = app/'licenses/CyInstaller'
    shutil.copytree(args.cyinstaller_source/'licenses', notices)
    shutil.copyfile(args.cyinstaller_source/'LICENSE', notices/'LICENSE.txt')
    cmd = [args.cyinstall, 'release', '--manifest', manifest, '--app-dir', app,
           '--version', version, '--out', out, '--changelog', manifest.parent/'CHANGELOG.md']
    if args.previous:
        cmd.extend(['--previous', args.previous.resolve()])
    subprocess.run(cmd, check=True)

    worker = tmp/'runtime'
    stage_runtime(worker, args.crt)
    shutil.copyfile(build/'rayxel_worker.exe', worker/'rayxel_worker.exe')
    blender = tmp/'blender'
    copy_tracked('plugins/blender/rayxel', blender)
    shutil.copytree(worker, blender/'runtime')
    archive(blender, out/'RayXel-Blender-Win64.zip')
    unreal = tmp/'unreal'
    copy_tracked('plugins/unreal/RayXel', unreal)
    shutil.copytree(worker, unreal/'Resources/Runtime')
    archive(unreal, out/'RayXel-UE-Source-Win64.zip', 'RayXel/')
    sums = []
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != 'SHA256SUMS.txt':
            with path.open('rb') as f:
                sums.append(f'{hashlib.file_digest(f, "sha256").hexdigest()}  {path.name}\n')
    (out/'SHA256SUMS.txt').write_text(''.join(sums), encoding='ascii', newline='\n')
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cyinstall', type=Path, required=True, help='Built cyinstall.exe next to cyinstall-ui.exe')
    parser.add_argument('--cyinstaller-source', type=Path, required=True, help='Matching CyInstaller checkout for notices')
    parser.add_argument('--crt', type=Path, required=True, help='Visual C++ redist x64 Microsoft.VC143.CRT folder')
    parser.add_argument('--previous', type=Path, help='Previous release update.json')
    parser.add_argument('--out', type=Path)
    with tempfile.TemporaryDirectory(dir=root/'build') as temp:
        release(parser.parse_args(), Path(temp))
