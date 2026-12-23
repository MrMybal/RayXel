"""Scene export only, without rendering. Run with
blender --background --factory-startup --python-exit-code 1 --python tests/dcc_blender_scene.py."""
from pathlib import Path
import importlib.util
import struct
import tempfile
import bmesh
import bpy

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
print('RayXel Blender scene export passed')
