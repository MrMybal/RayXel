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


def look(name):
    s.render.filepath = str(root/f'build/blender-dcc-{name}.png')
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    im = bpy.data.images.load(s.render.filepath, check_existing=False)
    return np.array(im.pixels[:]).reshape(180,320,4)[:,:,:3]


# The unit scale changes the size of the scene in metres, not the look of its lamps.
s.rayxel.samples = 32
metres = look('unit')
s.unit_settings.scale_length = .05
scaled = look('unit-scaled')
s.unit_settings.scale_length = 1
print('Unit scale', metres.mean(), scaled.mean(), flush=True)
assert abs(scaled.mean()/metres.mean()-1) < .02
# Glass takes the base color of the material.
shader = mat.node_tree.nodes.get('Principled BSDF')
mat.node_tree.links.remove(shader.inputs['Base Color'].links[0])
shader.inputs['Transmission Weight'].default_value = 1
shader.inputs['Roughness'].default_value = .05
shader.inputs['Base Color'].default_value = (.9,.05,.05,1)
glass = look('glass')[70:110,140:180].mean(axis=(0,1))
print('Colored glass', glass, flush=True)
assert glass[0] > glass[1]*1.5
# The sun of an HDRI, 45 degrees above +X, throws the shadow of the cube on the side that Cycles gives it.
cube.data.materials.clear()
bpy.data.objects['Light'].hide_render = True
s.camera.location = (0,0,12)
s.camera.rotation_euler = (0,0,0)
picture = np.full((64,128,4), .05, dtype=np.float32)
picture[47:50,63:66] = 200
hdri = bpy.data.images.new('Sun', width=128, height=64, float_buffer=True)
hdri.pixels.foreach_set(picture.ravel())
if not s.world.node_tree:
    s.world.use_nodes = True
tree = s.world.node_tree
sky, mapping, coord = (tree.nodes.new('ShaderNode'+name) for name in ('TexEnvironment', 'Mapping', 'TexCoord'))
sky.image = hdri
tree.links.new(sky.outputs['Color'], next(n for n in tree.nodes if n.type == 'BACKGROUND').inputs['Color'])
tree.links.new(coord.outputs['Generated'], mapping.inputs['Vector'])
mapping.inputs['Rotation'].default_value = (0,0,np.pi/2)
for kind, side in ((None, 'left'), ('POINT', 'top'), ('TEXTURE', 'bottom')):
    if kind:
        mapping.vector_type = kind
        tree.links.new(mapping.outputs['Vector'], sky.inputs['Vector'])
    image = look(f'hdri-{side}').mean(axis=2)
    floor = {name: float(image[90+y-6:90+y+6, 160+x-6:160+x+6].mean())
             for name, x, y in (('left',-68,0), ('right',68,0), ('bottom',0,-68), ('top',0,68))}
    print('HDRI shadow', side, floor, flush=True)
    dark = floor.pop(side)
    assert dark < .5*min(floor.values()) and max(floor.values()) < 1.2*min(floor.values())
print("RayXel Blender smoke passed", flush=True)
