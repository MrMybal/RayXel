"""Run with blender --background --factory-startup --python-exit-code 1."""
from pathlib import Path
import bpy
import sys
import numpy as np
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'build/blender-addon'))
if '--installed' not in sys.argv:
    import rayxel
    rayxel.register()
else:
    repo = next(r for r in bpy.context.preferences.extensions.repos if r.module == 'user_default')
    assert Path(repo.directory).resolve().is_relative_to((root/'build').resolve()), repo.directory
    assert bpy.ops.extensions.package_install_files(filepath=str(root/'dist/RayXel-Blender-Win64.zip'),
        repo=repo.module, enable_on_install=True) == {'FINISHED'}

s = bpy.context.scene
s.render.engine = 'RAYXEL'
s.render.resolution_x = 320
s.render.resolution_y = 180
s.render.resolution_percentage = 100
s.render.image_settings.file_format = 'PNG'
s.rayxel.samples = 8
s.rayxel.bounces = 4
cube = bpy.data.objects['Cube']
mat = bpy.data.materials.new('Red')
mat.diffuse_color = (.8,.015,.01,1)
if mat.node_tree:
    mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = mat.diffuse_color
cube.data.materials.clear()
cube.data.materials.append(mat)
cube.modifiers.new("Bevel", "BEVEL").width = .12
s.camera.location = (0,-6,2)
s.camera.rotation_euler = (-s.camera.location).to_track_quat('-Z','Y').to_euler()
bpy.data.objects['Light'].location = (-2,-4,4)
bpy.ops.mesh.primitive_plane_add(size=10, location=(0,0,-1))
for mode in ('0','2','6'):
    s.rayxel.mode = mode
    s.rayxel.samples = 8 if mode == '0' else 24
    s.render.filepath = str(root/f'build/blender-dcc-{mode}.png')
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    im = bpy.data.images.load(s.render.filepath, check_existing=False)
    assert tuple(im.size) == (320,180)
    a = np.array(im.pixels[:]).reshape(180,320,4)
    center = a[70:110,140:180,:3].mean(axis=(0,1))
    print("RayXel result", mode, center, flush=True)
    assert np.isfinite(a).all() and a[:,:,:3].std()>.015 and center[0]>center[1]*1.3
# Force a separate direct image link to test the UVs and GPU texture upload.
s.rayxel.mode = '0'
s.rayxel.oidn = False
s.rayxel.samples = 4
img = bpy.data.images.new("Test map", width=16, height=16)
img.pixels[:] = [0.01, .85, .01, 1] * (16 * 16)
tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
tex.image = img
mat.node_tree.links.new(tex.outputs['Color'], mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
s.render.filepath = str(root/'build/blender-dcc-texture.png')
assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
im = bpy.data.images.load(s.render.filepath, check_existing=False)
center = np.array(im.pixels[:]).reshape(180,320,4)[70:110,140:180,:3].mean(axis=(0,1))
print('Image texture test', center, flush=True)
assert center[1] > center[0] * 1.6
print("RayXel Blender smoke passed", flush=True)
