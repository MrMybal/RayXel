# SPDX-License-Identifier: GPL-3.0-or-later
import math
import time
import traceback
import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, PointerProperty
from . import bridge, scene


def changed(_self, context):
    if context.scene:
        context.scene.update_tag()
    if context.area:
        context.area.tag_redraw()


def change_dof(s, context):
    if s.dof == '4' and s.mode != '0':
        s.mode = '0'
    changed(s, context)


def change_pipeline(s, context):
    if s.mode != '0' and s.dof == '4':
        s.dof = '3'
    changed(s, context)


class RayXelProperties(bpy.types.PropertyGroup):
    mode: EnumProperty(name="Pipeline", items=[
        ('0', "Wavefront PT", "Progressive reference path tracing"),
        ('1', "ReSTIR DI / GI", "ReSTIR and CyNKP"),
        ('2', "ReSTIR PT", "Path reuse and CyNKP"),
        ('3', "CyNDL Classic", "Online neural lighting"),
        ('4', "CyNDL Quality", "Separate lighting components"),
        ('5', "CyNDL Split", "Two neural networks"),
        ('6', "CyNDL Game", "Guided indirect diffuse lighting")], default='0', update=change_pipeline)
    dof: EnumProperty(name="Profondeur de champ", items=[
        ('0', "Désactivée", "Image nette"),
        ('1', "Physical DOF", "Échantillonnage physique du diaphragme circulaire"),
        ('2', "Realtime DOF", "Flou HDR guidé par la profondeur, rayon maximal de 24 px"),
        ('3', "CyNDOF RT", "Flou neuronal sur le HDR reconstruit, compatible ReSTIR et CyNDL"),
        ('4', "CyNDOF PT", "Active Wavefront et reconstruit les rayons de la lentille, sans OIDN")],
        default='0', update=change_dof)
    lens_spp: EnumProperty(name="Rayons par pixel", items=[
        ('1', "1 spp", ""), ('2', "2 spp", ""), ('4', "4 spp", "")], default='1', update=changed)
    lens_temporal: BoolProperty(name="Historique CyNDOF", default=True, update=changed)
    samples: IntProperty(name="Samples", min=1, max=65536, default=64, update=changed)
    bounces: IntProperty(name="Rebonds", min=1, max=32, default=6, update=changed)
    oidn: BoolProperty(name="Open Image Denoise", default=True, update=changed)
    temporal: BoolProperty(name="Stabilité temporelle", default=True, update=changed)
    probes: BoolProperty(name="Grille GI", default=True, update=changed)
    details: BoolProperty(name="Cy3DGNE", default=False, update=changed)
    native: BoolProperty(name="CyNKP natif", default=False, update=changed)
    fast: BoolProperty(name="CyNKP rapide", default=False, update=changed)
    scale: EnumProperty(name="Inférence", items=[('1', 'Native', ''), ('2', '1/2', ''), ('4', '1/4', '')], default='2', update=changed)
    model: EnumProperty(name="Réseau", items=[('0', 'Lite', ''), ('1', 'Balanced', ''), ('2', 'Ultra', '')], default='1', update=changed)
    spp: IntProperty(name="Samples par point", min=1, max=32, default=1, update=changed)
    steps: IntProperty(name="Mises à jour", min=1, max=2, default=2, update=changed)
    points: IntProperty(name="Points par image", min=1, max=16384, default=4096, update=changed)
    preview: IntProperty(name="Aperçu (%)", min=10, max=100, default=50, update=changed)


class RayXelPanel(bpy.types.Panel):
    bl_idname = "RAYXEL_PT_render"
    bl_label = "RayXel"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'

    @classmethod
    def poll(cls, context):
        return context.engine == 'RAYXEL'

    def draw(self, context):
        s = context.scene.rayxel
        ui = self.layout
        ui.use_property_split = True
        ui.prop(s, "mode")
        ui.prop(s, "samples", text="Samples" if s.mode == '0' and s.dof != '4' else "Images de calcul")
        ui.prop(s, "bounces")
        ui.prop(s, "preview")
        box = ui.box()
        box.prop(s, "dof")
        if s.dof in {'3', '4'}:
            box.label(text="CyNDOF 0.1  /  Expérimental", icon='INFO')
            box.prop(s, "lens_temporal")
            if s.dof == '4':
                box.prop(s, "lens_spp")
        if s.dof != '0':
            obj = context.scene.camera
            if obj and obj.data.type == 'PERSP':
                cam = obj.data
                box.prop(cam, "lens", text="Focale (mm)")
                box.prop(cam.dof, "aperture_fstop", text="Ouverture f/")
                box.prop(cam.dof, "focus_object", text="Objet de mise au point")
                target = cam.dof.focus_object
                if not target:
                    box.prop(cam.dof, "focus_distance", text="Distance")
                elif target.pose:
                    box.prop_search(cam.dof, "focus_subtarget", target.pose, "bones", text="Os")
            else:
                box.label(text="Caméra perspective requise", icon='ERROR')
        if s.mode == '0':
            if s.dof != '4':
                ui.prop(s, "oidn")
        elif s.mode in {'1', '2'}:
            ui.prop(s, "native")
            ui.prop(s, "fast")
        else:
            for field in ("model", "scale", "points", "spp", "steps", "temporal"):
                ui.prop(s, field)
            if s.mode == '6':
                ui.prop(s, "probes")
        if s.mode != '0':
            ui.prop(s, "details")


class RayXelRender(bpy.types.RenderEngine):
    bl_idname = "RAYXEL"
    bl_label = "RayXel"
    bl_use_preview = False
    bl_use_gpu_context = False
    _view = _texture = None
    _dirty = True
    _changed = 0.0
    _wanted = None
    _failed = False

    def __del__(self):
        if self._view:
            self._view.close()

    def render(self, depsgraph):
        sc = depsgraph.scene_eval
        r = sc.render
        w = max(1, r.resolution_x * r.resolution_percentage // 100)
        h = max(1, r.resolution_y * r.resolution_percentage // 100)
        job = result = None
        try:
            if r.use_border:
                raise ValueError("Disable Render Region for RayXel")
            cam = scene.final_camera(sc)
            self.update_stats("RayXel", "Préparation de la scène")
            opts = bridge.options(sc.rayxel)
            job = bridge.View(depsgraph, (w, h), opts)
            result = self.begin_result(0, 0, w, h)
            output = result.layers[0].passes['Combined']
            last_update = 0
            job.request(cam)
            while not self.test_break():
                pixels = job.poll()
                if pixels is None:
                    time.sleep(.005)
                    continue
                done = job.frame >= opts[1]
                self.update_progress(job.frame / opts[1])
                self.update_stats("RayXel", f"{job.frame}/{opts[1]} | {job.ms:.1f} ms | {job.elapsed/1000:.2f} s")
                if done or time.monotonic() - last_update > .2:
                    output.rect = pixels.reshape(-1, 4)
                    self.update_result(result)
                    last_update = time.monotonic()
                if done:
                    print(f"[RayXel] {w}x{h} | {job.frame} | {job.elapsed:.1f} ms (render)")
                    if "OIDN:" in job.message:
                        self.report({'WARNING'}, job.message)
                    self.end_result(result)
                    result = None
                    break
                job.request(cam)
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, str(exc))
        finally:
            if result is not None:
                self.end_result(result, cancel=True)
            if job:
                job.close()

    def view_update(self, context, depsgraph):
        self._failed = False
        # The region view matrix is sent separately on every navigation.
        for change in depsgraph.updates:
            if isinstance(change.id, (bpy.types.Mesh, bpy.types.Material, bpy.types.Light,
                                      bpy.types.World, bpy.types.Collection, bpy.types.Curve)) or (
                isinstance(change.id, bpy.types.Object) and change.id.type != 'CAMERA'):
                self._dirty = True
                self._changed = time.monotonic()

    def view_draw(self, context, depsgraph):
        import gpu
        from gpu_extras.presets import draw_texture_2d
        if self._failed:
            return
        try:
            region = context.region
            v = context.region_data
            if not v.is_perspective:
                self.update_stats("RayXel", "Utiliser une vue perspective")
                return
            s = depsgraph.scene_eval.rayxel
            scale = min(s.preview / 100, 3840 / max(1, region.width), 2160 / max(1, region.height))
            size = max(1, int(region.width*scale)), max(1, int(region.height*scale))
            opts = bridge.options(s)
            cam = scene.camera(depsgraph.scene_eval, v.view_matrix.inverted(),
                               math.degrees(2*math.atan(1 / v.window_matrix[1][1])))
            if self._wanted != (size, opts):
                self._wanted = size, opts
                self._changed = time.monotonic()
            # An edit exports the scene again: wait for the end of a drag, and show the last image until the new one.
            stale = self._dirty or not self._view or self._view.size != size or self._view.options != opts
            if stale and (not self._view or time.monotonic() - self._changed > .3):
                if self._view:
                    self._view.close()
                self._view = bridge.View(depsgraph, size, opts)
                self._dirty = stale = False
                self._view.request(cam)
            if stale:
                self.tag_redraw()
            job = self._view
            if not stale and not job.pending and cam != job.last_camera:
                job.request(cam)
            if job.pending:
                pixels = job.poll()
                if pixels is not None:
                    buf = gpu.types.Buffer('FLOAT', pixels.size, pixels.ravel())
                    self._texture = gpu.types.GPUTexture(job.size, format='RGBA16F', data=buf)
                    self.update_stats("RayXel", f"{job.frame}/{opts[1]} | {job.ms:.2f} ms")
                    if not stale and (job.frame < opts[1] or cam != job.last_camera):
                        job.request(cam)
                self.tag_redraw()
            if self._texture:
                self.bind_display_space_shader(depsgraph.scene_eval)
                try:
                    draw_texture_2d(self._texture, (0, 0), region.width, region.height)
                finally:
                    self.unbind_display_space_shader()
        except Exception as exc:
            traceback.print_exc()
            self._failed = True
            if self._view:
                self._view.close()
                self._view = None
            self.update_stats("RayXel", str(exc))


classes = (RayXelProperties, RayXelRender, RayXelPanel)
_panels = []


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.rayxel = PointerProperty(type=RayXelProperties)
    for panel in bpy.types.Panel.__subclasses__():
        engines = getattr(panel, 'COMPAT_ENGINES', None)
        if engines and 'BLENDER_RENDER' in engines and 'RAYXEL' not in engines:
            engines.add('RAYXEL')
            _panels.append(panel)


def unregister():
    for panel in _panels:
        panel.COMPAT_ENGINES.discard('RAYXEL')
    _panels.clear()
    del bpy.types.Scene.rayxel
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
