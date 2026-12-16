"""Package the Win64 editor integrations from a Release build."""
from pathlib import Path
import argparse
import shutil
import zipfile

root = Path(__file__).resolve().parents[1]
bin_dir = root / 'build/win64-clang-release'
out = root / 'dist'
out.mkdir(exist_ok=True)


def runtime(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ['rayxel_worker.exe', 'OpenImageDenoise.dll']:
        assert (bin_dir/name).is_file(), name
    for p in (bin_dir/'rayxel_worker.exe', *bin_dir.glob('*.dll')):
        if p.name.lower() != 'rayxel.dll':
            shutil.copy2(p, dest / p.name)
    for name in ('rt.cnd', 'pt.cnd'):
        if (bin_dir/'models'/name).read_bytes() != (root/'models'/name).read_bytes():
            raise RuntimeError(f'Rebuild RayXel before packaging {name}')
    shutil.copytree(root/'Documentation', dest/'Documentation', dirs_exist_ok=True)
    for folder in ('shaders', 'licenses', 'models'):
        base = root if folder == 'models' else bin_dir
        shutil.copytree(base / folder, dest / folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.d'))


def notices(dest):
    folder = dest/'licenses'
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root/'LICENSE', folder/'RayXel.LICENSE.txt')
    shutil.copytree(root/'vendor/third_party/licenses', folder, dirs_exist_ok=True)
    shutil.copytree(root/'vendor/cytexyr/third_party/licenses', folder/'cytexyr', dirs_exist_ok=True)
    for p in (root/'vendor').glob('cy*/LICENSE'):
        shutil.copy2(p, folder / (p.parent.name + '.LICENSE.txt'))


def pack(base, name, prefix=''):
    with zipfile.ZipFile(out/name, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for path in sorted(base.rglob('*')):
            if path.is_file() and not set(path.parts).intersection({'__pycache__', 'Intermediate'}) and path.suffix not in {'.pdb', '.exp', '.lib', '.pyc', '.vkcache'}:
                z.write(path, prefix + path.relative_to(base).as_posix())
    print(out/name)


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--blender', action='store_true')
    arg.add_argument('--stage-ue')
    arg.add_argument('--unreal')
    args = arg.parse_args()
    if args.blender:
        staging = root/'build/blender-addon/rayxel'
        shutil.copytree(root/'plugins/blender/rayxel', staging, dirs_exist_ok=True)
        runtime(staging/'runtime')
        notices(staging/'runtime')
        pack(staging, 'RayXel-Blender-Win64.zip')
    if args.stage_ue or args.unreal:
        version = args.stage_ue or args.unreal
        assert version in ('5.5', '5.6', '5.7', '5.8', '5.9')
        staging = root / ('build/ue-' + version) / 'Plugins/RayXel'
        if args.stage_ue:
            runtime(staging/'Resources/Runtime')
        else:
            assert (staging/'Resources/Runtime/rayxel_worker.exe').is_file()
            assert (staging/'Binaries/Win64/UnrealEditor-RayXel.dll').is_file()
            notices(staging/'Resources/Runtime')
            for p in (root/'plugins/unreal/RayXel').rglob('*'):
                if p.is_file() and (staging/p.relative_to(root/'plugins/unreal/RayXel')).read_bytes() != p.read_bytes():
                    raise RuntimeError(f'Rebuild UE {version} before packaging: {p.name} changed')
            if (staging/'Resources/Runtime/rayxel_worker.exe').read_bytes() != (bin_dir/'rayxel_worker.exe').read_bytes():
                raise RuntimeError('Staged worker does not match the current build')
            pack(staging, f'RayXel-UE-{version}-Win64.zip', 'RayXel/')
