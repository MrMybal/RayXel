"""Local fast iteration for an existing RayXel Release vendor tree. Does not touch its build."""
from pathlib import Path
import re, shutil, hashlib
root=Path(__file__).resolve().parents[1]
src=(root/'../../Rayxel/build/win64-clang-release').resolve()
build=root/'build/rx'
ninja=(build/'build.ninja').read_text()
manifest=[]
def cached(m):
    name=m[1].replace('\\','/')
    dep=src/name
    if not dep.is_file():
        return m[0]
    target=build/name
    target.parent.mkdir(exist_ok=True,parents=True)
    shutil.copy2(dep,target)
    sha=hashlib.sha256(dep.read_bytes()).hexdigest()
    assert hashlib.sha256(target.read_bytes()).hexdigest()==sha
    manifest.append(sha+' '+name)
    return 'build '+m[1]+': phony\n'
ninja=re.sub(r'^build (vendor[/\\]\S+\.lib): [^\n]+\n(?:  [^\n]*\n)*',cached,ninja,flags=re.M)
# Generated public headers were configured by CMake. No vendor object order edges are needed.
ninja=re.sub(r'^build cmake_object_order_depends_target_(?:cy|Cy)[^:]+: phony .*$',lambda m:m[0].split(':')[0]+': phony',ninja,flags=re.M)
(build/'prebuilt.ninja').write_text(ninja)
(root/'results/vendor.sha256').write_text('\n'.join(manifest)+'\n')
print(f'{len(manifest)} local Release libraries')
