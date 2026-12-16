"""Exercise CyNDOF using the packaged Blender extension and a local test scene."""
from pathlib import Path
import bpy
import numpy as np
import sys

root = Path(__file__).resolve().parents[1]
assert bpy.app.background and not bpy.data.filepath
if '--installed' in sys.argv:
    repo = next(r for r in bpy.context.preferences.extensions.repos if r.module == 'user_default')
    assert Path(repo.directory).resolve().is_relative_to((root / 'build').resolve())
    assert bpy.ops.extensions.package_install_files(
        filepath=str(root / 'dist/RayXel-Blender-Win64.zip'),
        repo=repo.module, enable_on_install=True) == {'FINISHED'}
else:
    sys.path.insert(0, str(root / 'build/blender-addon'))
    import rayxel
    rayxel.register()

bpy.ops.wm.open_mainfile(filepath=str(root / 'dist/RayXel-DOF.blend'), load_ui=False, use_scripts=False)
s = bpy.context.scene
s.render.engine = 'RAYXEL'
s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 320, 180, 100
s.render.image_settings.file_format = 'PNG'
s.rayxel.samples = 2
s.rayxel.bounces = 3
s.rayxel.oidn = False
s.rayxel.mode = '2'
s.rayxel.dof = '4'
assert s.rayxel.mode == '0'
s.rayxel.mode = '6'
assert s.rayxel.dof == '3'
s.rayxel.mode = '0'
s.camera.data.dof.aperture_fstop = .6


def render(mode):
    s.rayxel.dof = mode
    s.rayxel.lens_spp = '2'
    s.render.filepath = str(root / f'build/cyndof-blender-{mode}.png')
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    im = bpy.data.images.load(s.render.filepath, check_existing=False)
    a = np.array(im.pixels[:]).reshape(180, 320, 4)[:, :, :3]
    assert np.isfinite(a).all() and a.std() > .015
    return a


sharp = render('0')
rt = render('3')
pt = render('4')
for first, second in [(sharp, rt), (sharp, pt), (rt, pt)]:
    error = abs(first - second).mean()
    print('CyNDOF mean difference', error)
    assert error > .0001
print('RayXel Blender CyNDOF passed')
