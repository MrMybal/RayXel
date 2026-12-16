"""Rebuild the depth of field demo using the packaged extension in a factory Blender profile."""
from pathlib import Path
import bpy
import sys
import numpy as np

root = Path(__file__).resolve().parents[1]
assert bpy.app.background and not bpy.data.filepath
if '--installed' in sys.argv:
    repo = next(r for r in bpy.context.preferences.extensions.repos if r.module == 'user_default')
    assert Path(repo.directory).resolve().is_relative_to((root/'build').resolve()), repo.directory
    assert bpy.ops.extensions.package_install_files(filepath=str(root/'dist/RayXel-Blender-Win64.zip'),
        repo=repo.module, enable_on_install=True) == {'FINISHED'}
else:
    sys.path.insert(0, str(root/'build/blender-addon'))
    import rayxel
    rayxel.register()

bpy.ops.wm.open_mainfile(filepath=str(root/'dist/RayXel-Studio.blend'), load_ui=False, use_scripts=False)
bpy.context.preferences.filepaths.save_version = 0
s = bpy.context.scene
s.name = 'RayXel DOF'
s.render.engine = 'RAYXEL'
s.unit_settings.system = 'METRIC'
s.unit_settings.scale_length = .06
for o in s.objects:
    if o.type == 'LIGHT':
        o.data.energy *= s.unit_settings.scale_length ** 2

def focus(name, mat):
    target = next(o for o in s.objects if o.type == 'MESH' and o.active_material and o.active_material.name == mat
                  and len(o.data.vertices) > 1000)
    target.name = name
    return target

near = focus("01 - Terracotta", "Burnt sienna")
far = focus("02 - Jade", "Jade lacquer")
cam = s.camera.data
cam.dof.use_dof = True
cam.dof.focus_object = near
cam.dof.aperture_fstop = 1.2
s.rayxel.dof = '1'
s.rayxel.samples = 128
s.rayxel.oidn = True
s.render.filepath = "//RayXel-DOF-Physical.png"
bpy.ops.wm.save_as_mainfile(filepath=str(root/'dist/RayXel-DOF.blend'))

def render(name, mode, obj, folder='dist'):
    cam.dof.focus_object = obj
    s.rayxel.dof = mode
    s.render.filepath = str(root/folder/('RayXel-DOF-'+name+'.png'))
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    im = bpy.data.images.load(s.render.filepath, check_existing=False)
    a = np.empty(len(im.pixels),dtype=np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(im.size[1], im.size[0],4)
    assert np.isfinite(a).all() and a[:,:,:3].std()>.015
    return a[:,:,:3]

sharp = render('Off', '0', near)
for mode, label in [('1','Physical'), ('2','Realtime')]:
    image = render(label, mode, near)
    delta = abs(sharp-image)
    bg = delta[365:515,90:210].mean()
    fg = delta[42:170,235:386].mean()
    print("DOF background / focus difference", label, bg, fg, flush=True)
    assert bg > fg and bg > .006
    shifted = render(label+'-Jade', mode, far)
    assert abs(shifted-image).mean() > .003

s.render.resolution_percentage = 25
s.rayxel.samples = 8
cam.dof.focus_distance = 6.0
for pipeline in ['1','2','6']:
    s.rayxel.mode = pipeline
    for mode in ('1','2'):
        render('gpu-'+pipeline+'-'+mode, mode, None, 'build')
import base64
import json
template = (root/'scripts/dof-comparison.html').read_text(encoding='utf8')
renders = ['Off','Physical','Realtime','Physical-Jade','Realtime-Jade']
data = ['data:image/png;base64,' + base64.b64encode(
    (root/'dist'/('RayXel-DOF-'+name+'.png')).read_bytes()).decode('ascii') for name in renders]
(root/'dist/RayXel-DOF.html').write_text(template.replace('__RENDERS__', json.dumps(data)), encoding='utf8')
print('RayXel DOF smoke passed', flush=True)
