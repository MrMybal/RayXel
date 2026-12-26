# SPDX-License-Identifier: GPL-3.0-or-later
import mmap
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import uuid
import numpy as np
from . import scene


def options(s):
    flags = int(s.oidn) | (s.temporal << 1) | ((s.details and s.mode != '0') << 2) | (s.probes << 3)
    flags |= (s.native << 4) | (s.fast << 5)
    return (int(s.mode), s.samples, s.bounces, flags, 1, s.points, int(s.scale), s.spp,
            int(s.model), s.steps)


class View:
    process = region = directory = None
    frame = 0
    elapsed = 0.0
    message = ''
    last_camera = None
    pending = False

    def __init__(self, depsgraph, size, settings):
        self.size = w, h = size
        self.options = settings
        if w < 1 or h < 1 or w*h > 65535*128:
            raise ValueError("Choose a resolution up to 3840 x 2160")
        runtime = Path(__file__).parent / "runtime"
        exe = runtime / "rayxel_worker.exe"
        if not exe.is_file():
            raise RuntimeError("Missing RayXel runtime. Install the complete ZIP.")
        self.directory = tempfile.TemporaryDirectory(prefix="rayxel-", ignore_cleanup_errors=True)
        job = Path(self.directory.name)
        scene.export(job / "scene.rxs", depsgraph)
        name = "RayXel_" + uuid.uuid4().hex
        self.region = mmap.mmap(-1, 512 + w*h*16, tagname=name)
        struct.pack_into('<13I', self.region, 0, 0, 0, w, h, *settings[:8], os.getpid())
        struct.pack_into('<2I', self.region, 116, *settings[8:])
        self.process = subprocess.Popen([str(exe), name, str(job)], cwd=runtime,
                                        creationflags=subprocess.CREATE_NO_WINDOW)

    def request(self, cam):
        self.pending = True
        self.last_camera = cam
        struct.pack_into('<11f', self.region, 64, *cam[:11])
        struct.pack_into('<IffI', self.region, 496, *cam[11:])
        struct.pack_into('<i', self.region, 0, 1)

    def poll(self):
        state = struct.unpack_from('<i', self.region)[0]
        self.message = self.region[128:496].split(b'\0')[0].decode('utf8', errors='replace')
        if state == -1:
            raise RuntimeError(self.message)
        if self.process.poll() is not None:
            raise RuntimeError(f"RayXel worker stopped (code {self.process.returncode})")
        if state != 2:
            return None
        self.pending = False
        self.frame = struct.unpack_from('<I', self.region, 52)[0]
        self.ms, self.elapsed = struct.unpack_from('<ff', self.region, 108)
        w, h = self.size
        pixels = np.ndarray((h, w, 4), dtype='<f4', buffer=self.region, offset=512)[::-1].copy()
        pixels[:, :, 3] = 1.0
        return pixels

    def close(self):
        if self.region:
            struct.pack_into('<i', self.region, 4, 1)
            self.region.close()
            self.region = None
        if self.process:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait()
            self.process = None
        if self.directory:
            self.directory.cleanup()
            self.directory = None

    def __del__(self):
        self.close()
