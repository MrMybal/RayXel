"""Run in a separate factory Blender window. Never uses the artist's scene."""
from pathlib import Path
import bpy
import sys
import tempfile
import time
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
# Quitting saves quit.blend there: keep the session the artist may want to recover.
bpy.context.preferences.filepaths.temporary_directory = tempfile.mkdtemp(prefix='rayxel-viewport-')
sys.path.insert(0, str(root/'build/blender-addon'))
import rayxel
rayxel.register()
started = time.monotonic()
completed = []
original = rayxel.bridge.View.poll


def traced(self):
    pixels = original(self)
    if pixels is not None:
        print("Viewport image", self.size, self.frame, self.ms, flush=True)
        if self.frame >= self.options[1]:
            completed.append(pixels)
    return pixels


rayxel.bridge.View.poll = traced
stage = 0


def step():
    global stage
    area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
    space = area.spaces.active
    if time.monotonic() - started > 60:
        print("Viewport timed out", stage, flush=True)
        bpy.ops.wm.quit_blender()
        return None
    if stage == 0:
        bpy.context.scene.render.engine = 'RAYXEL'
        bpy.context.scene.rayxel.samples = 8
        space.shading.type = 'RENDERED'
        stage = 1
    elif stage == 1 and completed:
        space.region_3d.view_location += Vector((1, 0, 0))
        area.tag_redraw()
        stage = 2
    elif stage == 2 and len(completed) >= 2:
        assert abs(completed[-1] - completed[0]).mean() > .001
        scene = bpy.context.scene
        scene.camera.data.dof.aperture_fstop = .5
        scene.camera.data.dof.focus_distance = 1.0
        scene.rayxel.dof = '1'
        area.tag_redraw()
        stage = 3
    elif stage == 3 and len(completed) >= 3:
        assert abs(completed[-1] - completed[1]).mean() > .001
        bpy.context.scene.rayxel.dof = '2'
        area.tag_redraw()
        stage = 4
    elif stage == 4 and len(completed) >= 4:
        assert abs(completed[-1] - completed[1]).mean() > .001
        assert abs(completed[-1] - completed[2]).mean() > .001
        print("RayXel viewport smoke passed with physical and realtime DOF", flush=True)
        space.shading.type = 'SOLID'
        stage = 5
    elif stage == 5:
        bpy.ops.wm.quit_blender()
        return None
    return .25


bpy.app.timers.register(step, first_interval=.5)
