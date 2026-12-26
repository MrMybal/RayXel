# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluated Blender scene to RayXel's little-endian RXD2 stream."""
import math
import struct
import zlib
import numpy as np
from mathutils import Matrix, Vector


def world_matrix(scene):
    s = scene.unit_settings.scale_length if scene.unit_settings.system != 'NONE' else 1.0
    return Matrix(((s, 0, 0, 0), (0, 0, s, 0), (0, -s, 0, 0), (0, 0, 0, 1)))


def lens(scene, matrix):
    mode = int(scene.rayxel.dof)
    if not mode:
        return (0, 0.0, 0.0, 0)
    if not scene.camera or scene.camera.data.type != 'PERSP':
        raise ValueError("RayXel DOF requires a perspective scene camera")
    cam = scene.camera.data
    dof = cam.dof
    target = dof.focus_object
    distance = dof.focus_distance
    if target:
        point = target.matrix_world.translation
        if target.pose and dof.focus_subtarget:
            bone = target.pose.bones.get(dof.focus_subtarget)
            if bone:
                point = target.matrix_world @ bone.matrix.translation
        forward = (matrix.to_3x3() @ Vector((0, 0, -1))).normalized()
        distance = abs((point - matrix.translation).dot(forward))
    scale = scene.unit_settings.scale_length if scene.unit_settings.system != 'NONE' else 1.0
    optics = int(scene.rayxel.lens_spp) if mode == 4 else 0
    if mode >= 3 and not scene.rayxel.lens_temporal:
        optics |= 8
    return (mode, cam.lens * .0005 / max(.01, dof.aperture_fstop), max(.01, distance * scale), optics)


def camera(scene, matrix, vertical):
    m = world_matrix(scene) @ matrix
    rot = m.to_3x3()
    return (*m.translation, *(rot @ Vector((0, 0, -1))).normalized(),
            *(rot @ Vector((0, 1, 0))).normalized(), vertical, 1.0, *lens(scene, matrix))


def final_camera(scene):
    obj = scene.camera
    if not obj or obj.data.type != 'PERSP':
        raise ValueError("RayXel requires an active perspective camera")
    if obj.data.shift_x or obj.data.shift_y:
        raise ValueError("RayXel does not support lens shift yet")
    if scene.render.pixel_aspect_x != scene.render.pixel_aspect_y:
        raise ValueError("RayXel requires square pixels")
    frame = obj.data.view_frame(scene=scene)
    angle = 2 * math.atan(abs(frame[0].y / frame[0].z))
    return camera(scene, obj.matrix_world, math.degrees(angle))


def surface(tree, output):
    if tree:
        for node in tree.nodes:
            if node.type == output and node.is_active_output:
                links = node.inputs['Surface'].links
                return links[0].from_node if links else None


def value(node, name, fallback):
    socket = node.inputs.get(name) if node else None
    if not socket:
        return fallback
    if socket.is_linked:
        src = socket.links[0].from_node
        return src.outputs[0].default_value if src.type in {'RGB', 'VALUE'} else fallback
    return socket.default_value


def material(mat):
    color = mat.diffuse_color if mat else (0.65, 0.65, 0.65)
    metallic = mat.metallic if mat else 0
    rough = mat.roughness if mat else 0.5
    node = surface(mat.node_tree, 'OUTPUT_MATERIAL') if mat else None
    typ = node.type if node else ''
    color = value(node, 'Base Color' if typ == 'BSDF_PRINCIPLED' else 'Color', color)
    emissive = typ == 'EMISSION'
    emission = value(node, 'Emission Color', color if emissive else (0, 0, 0))
    strength = value(node, 'Strength' if emissive else 'Emission Strength', 1)
    return (*(color[:3] if not emissive else (0, 0, 0)), value(node, 'Metallic', metallic),
            value(node, 'Roughness', rough), value(node, 'IOR', 1.5),
            value(node, 'Transmission Weight', float(typ == 'BSDF_GLASS')),
            value(node, 'Coat Weight', 0), *(max(0, v * strength) for v in emission[:3]),
            value(node, 'Coat Roughness', 0.05))


def light(stream, data, m, unit):
    kind = {'SUN': 0, 'POINT': 1, 'AREA': 2, 'SPOT': 3}.get(data.type)
    if kind is None or data.energy <= 0:
        return
    sx, sy, sz = m.to_scale()
    width = max(.001, getattr(data, 'size', 1) * sx)
    height = max(.001, data.size_y * sy) if getattr(data, 'shape', '') in {'RECTANGLE', 'ELLIPSE'} else width
    # Blender's distances to a lamp are in scene units and RayXel's in metres. A sun has no distance.
    intensity = data.energy * (unit * unit if kind else 1)
    inner, outer = .9, .75
    if kind == 0:
        radius = data.angle / 2
    elif kind == 2:
        radius = 0
        intensity /= math.pi * width * height
    else:
        radius = data.shadow_soft_size * max(sx, sy, sz)
        intensity /= 4 * math.pi
        if kind == 3:
            outer = math.cos(data.spot_size * .5)
            inner = math.cos(data.spot_size * .5 * (1 - data.spot_blend))
    stream.write(struct.pack('<II18f', 3, kind, *m.translation, *(-m.col[2].xyz).normalized(),
                             *m.col[0].xyz.normalized(), *data.color, intensity, radius, width, height, inner, outer))


def encoded(image):
    """Blender gives the pixels of 8-bit images as stored: already encoded, unless they hold linear data."""
    space = image.colorspace_settings
    return not (image.is_float or space.is_data or space.name.startswith('Linear'))


def environment(background):
    """Image and rotation about the vertical axis of a World lit by an HDRI, or None for any other World."""
    links = background.inputs['Color'].links if background and background.type == 'BACKGROUND' else None
    tex = links[0].from_node if links else None
    if not tex or tex.type != 'TEX_ENVIRONMENT' or tex.projection != 'EQUIRECTANGULAR' or not tex.image:
        return None
    angle, links = 0.0, tex.inputs['Vector'].links
    if links and links[0].from_node.type == 'MAPPING':
        node = links[0].from_node
        move, turn, size = (node.inputs[name] for name in ('Location', 'Rotation', 'Scale'))
        if move.is_linked or turn.is_linked or size.is_linked or any(move.default_value) or \
                any(turn.default_value[:2]) or any(v != 1 for v in size.default_value):
            return None
        # The Texture type turns the picture. The other types turn the direction that reads it.
        angle = turn.default_value[2] * (1 if node.vector_type == 'TEXTURE' else -1)
        links = node.inputs['Vector'].links
        if not links:
            return None
    if links:
        node, name = links[0].from_node, links[0].from_socket.name
        if node.type != 'TEX_COORD' or not (name == 'Generated' or name == 'Object' and not node.object):
            return None
    return tex.image, angle


def half_floats(rgb, srgb):
    """RGBA16F pixels, twice as wide as high, and the scale that brings them back to their values."""
    if srgb:
        rgb = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    else:
        rgb = np.maximum(np.nan_to_num(rgb, copy=False, posinf=65504), 0)
    height = min(2048, max(rgb.shape[0], (rgb.shape[1]+1)//2))
    for axis, size in enumerate((height, height*2)):
        old = rgb.shape[axis]
        if old != size:  # mean of the pixels that each new one covers
            first = np.arange(size)*old//size
            count = np.maximum(1, np.diff(first, append=old))
            rgb = np.add.reduceat(rgb, first, axis=axis) / count.reshape(-1, *[1]*(2-axis)).astype(np.float32)
    # Half floats stop at 65504, less than some suns.
    scale = max(1.0, float(rgb.max())/65504)
    half = np.ones((height, height*2, 4), dtype='<f2')
    half[:, :, :3] = rgb/scale
    return half, scale


_last_sky = None


def sky(stream, image, strength, angle):
    """Writes the picture of the World. False if it has no pixels."""
    global _last_sky
    w, h = image.size
    if not w or not h or len(image.pixels) != w*h*4:
        return False
    rgba = np.empty(w*h*4, dtype=np.float32)
    image.pixels.foreach_get(rgba)
    # Any edit of the viewport exports the scene again: convert a large picture only when it changes.
    key = w, h, encoded(image), zlib.crc32(rgba)
    last = _last_sky
    if not last or last[0] != key:
        rgb = rgba.reshape(h, w, 4)[::-1, :, :3]  # RayXel starts at the top
        last = _last_sky = key, *half_floats(rgb, key[2])
    _, half, scale = last
    stream.write(struct.pack('<III', 26, half.shape[1], half.shape[0]))
    stream.write(half)
    stream.write(struct.pack('<2f', strength*scale, angle))
    return True


def base_map(stream, mat, images):
    node = surface(mat.node_tree, 'OUTPUT_MATERIAL') if mat else None
    socket = node.inputs.get('Base Color') if node else None
    if not socket or not socket.is_linked:
        return 0xffffffff
    tex = socket.links[0].from_node
    if tex.type != 'TEX_IMAGE' or not tex.image:
        return 0xffffffff
    image = tex.image
    key = image.as_pointer()
    if key not in images:
        w, h = image.size
        if not w or not h or max(w,h)>8192 or len(image.pixels) != w*h*4:
            return 0xffffffff
        # Blender image pixels and UVs both use a bottom-left origin.
        rgba = np.empty(w*h*4, dtype=np.float32)
        image.pixels.foreach_get(rgba)
        rgba = rgba.reshape(h,w,4)
        stride = max(1, math.ceil(max(w,h) / 2048))
        rgb = np.clip(rgba[::stride,::stride],0,1)
        if not encoded(image):
            rgb[:,:,:3] = np.where(rgb[:,:,:3] <= .0031308, rgb[:,:,:3]*12.92,
                                  1.055*np.power(rgb[:,:,:3],1/2.4)-.055)
        stream.write(struct.pack('<IIII', 5, rgb.shape[1], rgb.shape[0], 1))
        stream.write(np.rint(rgb*255).astype('uint8').tobytes())
        images[key] = len(images)
    return images[key]


def parts(stream, obj, first_id, reverse):
    mesh = obj.to_mesh()
    try:
        if mesh is None or not len(mesh.polygons):
            return []
        mesh.calc_loop_triangles()
        tris = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", tris.ravel())
        if reverse:
            tris = tris[:, ::-1]
        mats = np.empty(len(tris), dtype=np.int32)
        mesh.loop_triangles.foreach_get("material_index", mats)
        vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", vertices.ravel())
        loops = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        normals = np.empty((len(loops), 3), dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", normals.ravel())
        uv = np.zeros((len(loops), 2), dtype=np.float32)
        if mesh.uv_layers.active:
            mesh.uv_layers.active.uv.foreach_get('vector', uv.ravel())
        result = []
        for slot in np.unique(mats):
            indices, inv = np.unique(tris[mats == slot].ravel(), return_inverse=True)
            data = np.column_stack((vertices[loops[indices]], normals[indices], uv[indices]))
            stream.write(struct.pack('<III', 1, len(data), inv.size))
            stream.write(data.astype('<f4', copy=False).tobytes())
            stream.write(inv.astype('<u4', copy=False).tobytes())
            result.append((first_id + len(result), int(slot)))
        return result
    finally:
        if mesh is not None:
            obj.to_mesh_clear()


def export(path, depsgraph):
    scene = depsgraph.scene_eval
    transform = world_matrix(scene)
    world = scene.world
    background = surface(world.node_tree, 'OUTPUT_WORLD') if world else None
    color = value(background, 'Color', world.color if world else (0, 0, 0))
    strength = max(0, value(background, 'Strength', 1))
    hdri = environment(background)
    cache, images, next_mesh, objects = {}, {}, 0, 0
    with path.open('wb') as stream:
        stream.write(b'RXD2')
        if not hdri or not sky(stream, hdri[0], strength, hdri[1]):
            stream.write(struct.pack('<I3f', 4, *(max(0, strength*v) for v in color[:3])))
        for instance in depsgraph.object_instances:
            obj = instance.object
            if not instance.show_self or (depsgraph.mode == 'RENDER' and obj.hide_render):
                continue
            m = transform @ instance.matrix_world
            if obj.type == 'LIGHT':
                light(stream, obj.data, m, transform[0][0])
                continue
            if obj.type not in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}:
                continue
            det = m.to_3x3().determinant()
            if abs(det) < 1e-18:
                continue
            # The depsgraph reuses the address of obj from one instance to the next.
            key = (obj.original.as_pointer(), obj.data.as_pointer(), det < 0)
            if key not in cache:
                cache[key] = parts(stream, obj, next_mesh, det < 0)
                next_mesh += len(cache[key])
            objects += 1
            for mesh_id, slot in cache[key]:
                mat = obj.material_slots[slot].material if slot < len(obj.material_slots) else None
                index = base_map(stream, mat, images)
                params = material(mat)
                if index != 0xffffffff:
                    params = (1, 1, 1, *params[3:])
                stream.write(struct.pack('<III28fI', 2, mesh_id, objects,
                                         *np.asarray(m).T.ravel(), *params, index))
        stream.write(struct.pack('<I', 0))
    if not next_mesh:
        raise ValueError("No visible mesh geometry for RayXel")
