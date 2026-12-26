"""Scene export only, without rendering. Run with
blender --background --factory-startup --python-exit-code 1 --python tests/dcc_blender_scene.py."""
from pathlib import Path
import importlib.util
import struct
import tempfile
import bmesh
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('rayxel_scene', root/'plugins/blender/rayxel/scene.py')
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def disc(name, segments):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=segments, radius=1)
    bm.to_mesh(mesh)
    bm.free()
    return bpy.data.objects.new(name, mesh)


# Every object of an instanced collection keeps its own geometry.
source = bpy.data.collections.new('source')
for segments in (3, 6, 12):
    source.objects.link(disc(f'disc{segments}', segments))
for i in range(2):
    empty = bpy.data.objects.new(f'copy{i}', None)
    empty.instance_type = 'COLLECTION'
    empty.instance_collection = source
    scene.collection.objects.link(empty)

# RayXel expects sRGB bytes: a stored 0.5 stays 0.5 in an sRGB image, and is encoded when it is linear data.
images = (('sRGB', False), ('Non-Color', False), ('Linear Rec.709', True))
for i, (space, is_float) in enumerate(images):
    image = bpy.data.images.new(f'image{i}', 2, 2, float_buffer=is_float)
    image.colorspace_settings.name = space
    image.pixels = [.5, .5, .5, 1]*4
    mat = bpy.data.materials.new(f'mat{i}')
    if not mat.node_tree:
        mat.use_nodes = True
    texture = mat.node_tree.nodes.new('ShaderNodeTexImage')
    texture.image = image
    mat.node_tree.links.new(texture.outputs['Color'], next(
        n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'])
    obj = disc(f'textured{i}', 4)
    obj.data.materials.append(mat)
    scene.collection.objects.link(obj)

bpy.context.view_layer.update()
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)/'scene.rxd'
    exporter.export(path, bpy.context.evaluated_depsgraph_get())
    data = path.read_bytes()
at, meshes, instances, texels = 4, [], [], []
while (op := struct.unpack_from('<I', data, at)[0]):
    if op == 1:
        vertices, indices = struct.unpack_from('<II', data, at+4)
        meshes.append(vertices)
        at += 12 + vertices*32 + indices*4
    elif op == 2:
        instances.append(struct.unpack_from('<I', data, at+4)[0])
        at += struct.calcsize('<III28fI')
    elif op == 4:
        at += 16
    elif op == 5:
        width, height = struct.unpack_from('<II', data, at+4)
        texels.append(data[at+16])
        at += 16 + width*height*4
    else:
        raise ValueError(op)
assert sorted(meshes[i] for i in instances) == [3, 3, 4, 4, 4, 6, 6, 12, 12], [meshes[i] for i in instances]
assert sorted(texels) == [128, 188, 188], texels


def sky():
    """First record of the scene: strength, angle and pixels of an HDRI, or the plain color."""
    bpy.context.view_layer.update()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'scene.rxd'
        exporter.export(path, bpy.context.evaluated_depsgraph_get())
        data = path.read_bytes()
    op, width, height = struct.unpack_from('<III', data, 4)
    if op == 4:
        return struct.unpack_from('<3f', data, 8)
    assert op == 26 and width == 2*height, (op, width, height)
    pixels = np.frombuffer(data, '<f2', width*height*4, 16).reshape(height, width, 4).astype(np.float32)
    return *struct.unpack_from('<2f', data, 16 + width*height*8), pixels


def picture(name, width, height, values, is_float=True):
    image = bpy.data.images.new(name, width, height, float_buffer=is_float)
    image.colorspace_settings.name = 'Linear Rec.709' if is_float else 'sRGB'
    image.pixels.foreach_set(np.repeat(np.asarray(values, dtype=np.float32), 4))
    return image


world = scene.world = bpy.data.worlds.new('world')
if not world.node_tree:
    world.use_nodes = True
tree = world.node_tree
background = next(n for n in tree.nodes if n.type == 'BACKGROUND')
background.inputs['Color'].default_value = (.25, .5, .75, 1)
background.inputs['Strength'].default_value = 2
assert np.allclose(sky(), (.5, 1, 1.5))
texture, mapping, coord = (tree.nodes.new('ShaderNode'+n) for n in ('TexEnvironment', 'Mapping', 'TexCoord'))
tree.links.new(texture.outputs['Color'], background.inputs['Color'])
# Blender stores the bottom row first. The brightest pixel does not fit in a half float.
values = np.array([[.5, 1, 2, 4], [8, 131008, 32, 64]])
texture.image = picture('sun', 4, 2, values.ravel())
strength, angle, pixels = sky()
assert np.allclose(pixels[:, :, 0]*strength, 2*values[::-1], rtol=1e-3) and angle == 0, (strength, pixels[:, :, 0])
# An edit of the pixels is seen.
texture.image.pixels.foreach_set(np.ones(32, dtype=np.float32))
strength, angle, pixels = sky()
assert strength == 2 and (pixels == 1).all()
tree.links.new(coord.outputs['Generated'], mapping.inputs['Vector'])
tree.links.new(mapping.outputs['Vector'], texture.inputs['Vector'])
for kind, sign in (('POINT', -1), ('TEXTURE', 1)):
    mapping.vector_type = kind
    mapping.inputs['Rotation'].default_value = (0, 0, .5)
    assert np.isclose(sky()[1], .5*sign), kind
# Other shapes keep the mean of their pixels, and sRGB pixels become linear.
texture.image = picture('odd', 30, 10, np.arange(300))
pixels = sky()[2]
assert pixels.shape == (15, 30, 4) and np.allclose(pixels[:, :, 0].mean(axis=0), 135+np.arange(30), atol=15)
texture.image = picture('bytes', 4, 2, [.5]*8, False)
assert np.allclose(sky()[2][:, :, :3], .216, atol=.002)
# Anything else falls back to the plain color of the World.
plain = [2*v for v in world.color]
mapping.inputs['Rotation'].default_value = (.5, 0, 0)
assert np.allclose(sky(), plain)
mapping.inputs['Rotation'].default_value = (0, 0, 0)
assert len(sky()) == 3 and sky()[1] == 0
texture.projection = 'MIRROR_BALL'
assert np.allclose(sky(), plain)
print('RayXel Blender scene export passed')
