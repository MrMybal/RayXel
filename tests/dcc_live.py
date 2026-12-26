"""Win64 worker regression test. Run after building rayxel_worker."""
from pathlib import Path
import mmap
import os
import struct
import subprocess
import tempfile
import time
import uuid

BIN = Path(os.environ.get('RAYXEL_BIN') or Path(__file__).resolve().parents[1] / 'build/win64-clang-release')
W, H = 128, 64
NONE = 0xffffffff


def ints(*args):
    return struct.pack(f'<{len(args)}I', *args)


def floats(*args):
    return struct.pack(f'<{len(args)}f', *args)


def transform(x=0, z=0):
    return floats(1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,z,1)


def surface(light=(0, 0, 0), image=NONE):
    return floats(1,1,1, 0,.05,1.001,0,0, *light,.05) + ints(image,NONE,NONE)


def test(folder, shared, key):
    # A red emitter behind a white pane with a transparent and an opaque half.
    mesh = ints(1, 4, 6)
    for x, y in ((-1,-1), (1,-1), (1,1), (-1,1)):
        mesh += floats(3*x, 2*y, 0, 0,0,1, .5+.5*x, .5+.5*y)
    mesh += ints(0,1,2, 0,2,3)
    source = folder / 'scene.rxs'
    source.write_bytes(ints(0x32445852) + mesh + ints(6,0,1) + transform() + surface((2,0,0))
                       + ints(4) + floats(0,0,0) + ints(0))
    stamp = source.stat().st_mtime_ns
    shared[:64] = ints(0,0,W,H,0,16,5,64, 0,1024,1,1,os.getpid(),0,0,0)
    shared[64:108] = floats(0,0,3, 0,0,-1, 0,1,0, 50,1)
    proc = subprocess.Popen([str(BIN/'rayxel_worker.exe'), key, str(folder)], cwd=BIN)

    def render(change=b'', file=False):
        if change:
            payload = ints(0x33445852) + change + ints(0)
            if file:
                (folder/'update.rxd').write_bytes(payload)
            else:
                shared[512:512+len(payload)] = payload
            shared[124:128] = ints(NONE if file else len(payload))
        for step in range(4):
            shared[:4] = ints(1)
            deadline = time.monotonic() + 60
            while shared[:4] == ints(1):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(.005)
            assert shared[:4] == ints(2), shared[128:496].split(b'\0')[0]
            assert shared[124:128] == ints(0)
            assert shared[52:56] == ints(4*(step+1)), 'accumulation did not reset'
        def sample(x):
            offset = 512 + 4*(W*(H//2)+x)
            return tuple(shared[offset:offset+3])
        return sample(W//4), sample(3*W//4)

    try:
        initial = render()
        assert all(rgb[0]>180 and rgb[0]>max(rgb[1:])+60 for rgb in initial), initial
        moved = render(ints(10,1) + transform(20))
        assert all(max(rgb)<10 for rgb in moved), moved
        # Exercise the disk path with the same records as a large crowd update.
        restored = render(ints(10,1) + transform(), file=True)
        assert restored == initial, restored
        opacity = bytes([255,255,255,0])*32 + bytes([255,255,255,255])*32
        pane = render(ints(5,64,1,0) + opacity + ints(15,0,2) + transform(z=.25) + surface(image=0))
        assert pane[0][0]>pane[1][0]+60, pane
        green = render(ints(12,2,0,14,1,0,0) + surface((0,2,0)))
        assert all(rgb[1]>180 and rgb[1]>max(rgb[0],rgb[2])+60 for rgb in green), green
        # UE opacity without refraction passes light straight through. The
        # back of the single-sided pane must not apply coverage a second time.
        thin = render(ints(20,7,0,3) + transform(z=.25) + surface(image=0))
        assert thin[0][1]>180 and max(thin[1])<10, thin
        back = bytearray(mesh)
        back[-24:] = ints(2,1,0, 3,2,0)
        reverse = render(ints(12,3,0) + back + ints(20,7,1,4) + transform(z=.25) + surface(image=0))
        assert all(rgb[1]>180 for rgb in reverse), reverse
        double_sided = render(ints(14,4,0,3) + surface(image=0))
        assert double_sided[0][1]>180 and max(double_sided[1])<10, double_sided
        # A blocker behind the camera is visible only to shadow rays.
        # Toggle the light and per-section shadow flags on the same worker.
        def light(kind=0, shadows=True, radius=0):
            return (ints(13,21,kind) + floats(0,0,2, 0,0,-1, 1,0,0, 1,1,1,
                                             4,0,1,1,.9,.75, 1,radius) + ints(int(shadows)))
        tile = ints(23,4,4,1) + bytes([230,230,230,255])*16
        lit = render(ints(12,4,0) + tile + ints(14,1,0,0) + surface(image=1) + light())
        blocked = render(ints(6,0,5) + transform(z=3.5) + surface())
        assert all(min(c)>140 for c in lit) and all(max(c)<10 for c in blocked), (lit, blocked)
        # The blocker still bounces light. Compare both routes with it in place.
        unshadowed = render(light(shadows=False))
        assert all(min(c)>140 for c in unshadowed), unshadowed
        assert render(light() + ints(14,5,0,8) + surface()) == unshadowed
        assert render(ints(12,5,0,12,5,1)) == unshadowed
        assert all(max(c)<10 for c in render(light(kind=1,radius=.5)))
        assert all(min(c)>80 for c in render(light(kind=1,radius=8)))
        # A change in sky lighting must not require another mesh or material.
        sky = ints(13,12,5,0,22,4,2) + struct.pack('<32e', *([1.0]*32))
        dark = render(sky + floats(0,0,0))
        ambient = render(sky + floats(1,1,1))
        assert all(max(c)<10 for c in dark) and all(min(c)>100 for c in ambient), (dark,ambient)
        # A non-opaque shadow candidate with 75% opacity must pass part of
        # the incident light, even when the blocker is outside the camera.
        blend = floats(0,0,0, 0,.5,1.001,.25,0, 0,0,0,.05) + ints(NONE,NONE,NONE)
        glass = render(ints(4) + floats(0,0,0) + light() + ints(12,5,0) +
                       ints(7) + mesh[4:] + ints(20,2,2,6) + transform(z=3.5) + blend)
        assert all(40 < c[0] < lit[0][0]-20 for c in glass), (glass,lit)
        # Captured extinction affects sun rays only when the light casts cloud shadows.
        sun = ints(13,21,0) + floats(0,0,2, 0,-.707107,-.707107, 1,0,0, 1,1,1,
                                     4,0,1,1,.9,.75, 1,0) + ints(1)
        def cloudy(strength):
            return (ints(25,4,2) + struct.pack('<32e', *([0,0,0,4]*8)) +
                    floats(0,0,0, 0,0,3, 500,200,strength))
        direct = render(ints(12,6,0) + sun + cloudy(0))
        attenuated = render(cloudy(1))
        assert all(min(c)>110 for c in direct) and all(max(c)<45 for c in attenuated), (direct,attenuated)
        # One continuous ribbon carries HDR vertex colors and a tinted UV profile.
        # Mutate only its endpoints and confirm that the gradient swaps sides.
        def strip(a,b):
            return (ints(24,3,3,1,1) + floats(-3,2,0, 3,2,0, 3,-2,0, -3,-2,0) +
                    struct.pack('<12e', *a,*b,0,1,1,0))
        red, blue = (4,0,0,1), (0,0,4,1)
        profile = ints(5,2,2,0) + bytes([255,0,255,255])*4
        fx = surface((1,1,1),3)[:-4] + ints(2)
        gradient = render(ints(12,1,0,13,4)+floats(0,0,0)+profile+strip(red,blue)+
                          ints(17,3,7)+transform()+fx)
        swapped = render(strip(blue,red))
        assert gradient[0][0]>gradient[0][2]+10 and gradient[1][2]>gradient[1][0]+10, gradient
        assert swapped[0][2]>swapped[0][0]+10 and swapped[1][0]>swapped[1][2]+10, swapped
        # The procedural emission map modulates a white material, including live edits.
        last = ints(12,7,0,12,1,1,14,1,0,32)+surface((2,2,2))+ints(2)
        emit = render(last)
        assert all(min(c[0],c[2])>180 and c[1]<130 for c in emit), emit
        assert source.stat().st_mtime_ns == stamp
        # A file that cannot be written is reported, and the image survives.
        def save():
            shared[60:64] = ints(1)
            shared[:4] = ints(1)
            deadline = time.monotonic() + 60
            while shared[:4] == ints(1):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(.01)
            assert shared[:4] == ints(2), shared[128:496].split(b'\0')[0]
            return struct.unpack('<I', shared[60:64])[0]
        target = folder / 'RayXel.exr'
        target.mkdir()
        assert save() == 2 and shared[128:129] != b'\0'
        target.rmdir()
        assert save() == 0 and target.stat().st_size > 1000
        assert render(last) == emit
        print('RayXel live worker passed', initial, moved, pane, green)
    finally:
        shared[4:8] = ints(1)
        proc.wait(timeout=30)


if __name__ == '__main__':
    name = 'RayXel_' + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=BIN) as directory, mmap.mmap(-1,512+4*W*H,tagname=name) as mapping:
        test(Path(directory), mapping, name)
