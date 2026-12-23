"""One bounded RayXel run. Never start multiple runs or retry on error."""
import csv,hashlib,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
rx=(root/'../../Rayxel').resolve()
device=(rx/'src/rhi/vulkan/VulkanDevice.cpp').read_text()
if 'std::strcmp(props.deviceName, requiredGpu) != 0' not in device or 'RAYXEL_VULKAN_DEVICE_NAME' not in device:
    raise SystemExit("Exact filter missing")
mode=sys.argv[1] if len(sys.argv)>1 else 'pt'
if mode not in ('rt','pt'):raise SystemExit("choose rt or pt")
gpu="NVIDIA GeForce RTX 3090"
out=root/'build'/('smoke-'+mode)
out.mkdir(exist_ok=True)
exe=root/'build/rx/rayxel_cli.exe'
if not (root/'results/binaries.csv').is_file():
    raise SystemExit("Local build inventory missing. Review the device filter and record the CLI hash first.")
with (root/'results/binaries.csv').open(encoding='utf-8-sig') as inventory:
    expected=next((v['Hash'] for v in csv.DictReader(inventory) if Path(v['Path'])==exe),None)
if hashlib.sha256(exe.read_bytes()).hexdigest().upper()!=expected:
    raise SystemExit("CLI changed. Verify the exact device filter and the build before a new attempt.")
args=[str(exe),'--require-gpu',gpu,'--scene','cornell','--width','256','--height','144','--spp','1',
      '--bounces','2','--gpu-timing','--dof','neural-pt' if mode=='pt' else 'neural-realtime',
      '--dof-strict','1','--dof-debug','1','--focus','2.25','--f-stop','.35','--no-oidn',
      '--no-ppm','--no-hdr','--exr','frame.exr','--png','split.png']
if mode=='pt':args+=['--dof-export','frame.cnf']
env=dict(os.environ,RAYXEL_VULKAN_DEVICE_NAME=gpu,CYNNL_THREADS='1',OMP_NUM_THREADS='1')
log=root/'results'/('smoke-'+mode+'.log')
if log.exists():
    log=log.with_name(f"smoke-{mode}-{time.time_ns()}.log")
if any((out/name).exists() for name in ('frame.exr','split.png','frame.cnf')):
    raise SystemExit("Archive the previous capture first")
start=time.monotonic()
with log.open('xb') as stream:
    stream.write((subprocess.list2cmdline(args)+"\n").encode())
    stream.flush()
    with subprocess.Popen(args,env=env,cwd=out,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW) as p:
        try: rc=p.wait(timeout=max(0,14-(time.monotonic()-start)))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            stream.write(b"\nTimeout. Stop GPU tests.\n")
            rc=124
    stream.write(f"\nExit {rc} after {time.monotonic()-start:.3f} s\n".encode())
print(log.read_text(errors='replace')[-2400:])
print('seconds',round(time.monotonic()-start,3))
sys.exit(rc)
