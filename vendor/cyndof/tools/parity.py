"""CPU-only check of the right side of the PT A/B (debug 1, first frame) against lab replay."""
import math, struct
from pathlib import Path
data=Path("build/smoke-pt/frame.exr").read_bytes()
assert struct.unpack_from("<I",data)[0]==20000630
def string(pos):
    end=data.index(b'\0',pos)
    return data[pos:end].decode(),end+1
pos=8
channels=[]
while data[pos]:
    name,pos=string(pos)
    kind,pos=string(pos)
    size=struct.unpack_from("<I",data,pos)[0];pos+=4
    if name=="channels":
        p=pos
        while data[p]:
            ch,p=string(p);channels.append(ch)
            assert struct.unpack_from("<I",data,p)[0]==2
            p+=16
    if name=="compression":assert data[pos]==0
    if name=="dataWindow":
        x0,y0,x1,y1=struct.unpack_from("<4i",data,pos)
        assert x0==y0==0
        w,h=x1+1,y1+1
    pos+=size
assert (w,h)==(256,144)
cpu=Path("build/replay.rgb32f").read_bytes()
assert len(cpu)==w*h*12
errors=[];failed=0
for offset in struct.unpack_from(f"<{h}Q",data,pos+1):
    y,n=struct.unpack_from("<II",data,offset)
    assert n==len(channels)*w*4
    for c,key in enumerate("RGB"):
        row=offset+8+channels.index(key)*4*w
        for x in range(w//2,w):
            v=struct.unpack_from("<f",data,row+4*x)[0]
            target=struct.unpack_from("<f",cpu,(y*w+x)*12+4*c)[0]
            assert math.isfinite(v) and math.isfinite(target)
            err=abs(v-target)
            errors.append(err);failed+=err>1e-4+1e-3*abs(target)
errors.sort()
print("right half, FP32 p99",errors[int(.99*len(errors))],"max",max(errors),"failures",failed)
raise SystemExit(bool(failed))
