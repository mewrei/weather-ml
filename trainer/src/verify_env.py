r"""Verify the weather-ML training environment (Python, CUDA, packages, sample data files)."""
import glob, os, sys, platform, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_config as cfg
import numpy as np

print("=== Python ===")
print("python", sys.version.split()[0], platform.platform())
print("executable", sys.executable)

print("\n=== PyTorch / CUDA ===")
import torch
print("torch", torch.__version__)
print("torch.version.cuda", torch.version.cuda)
print("cuda.is_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    print("capability sm_%d%d" % torch.cuda.get_device_capability(0))
    print("arch list", torch.cuda.get_arch_list())
    free, total = torch.cuda.mem_get_info()
    print("vram free %.2f GiB / total %.2f GiB" % (free / 2**30, total / 2**30))
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    c = a @ b
    torch.cuda.synchronize()
    ref = a.cpu() @ b.cpu()
    err = (c.cpu() - ref).abs().max().item()
    import time
    t0 = time.perf_counter()
    for _ in range(50):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 50
    print("matmul 1024x1024 on", c.device, "ok; max abs diff vs CPU %.2e; %.3f ms/matmul (%.2f TFLOP/s fp32)" % (err, dt * 1e3, 2 * 1024**3 / dt / 1e12))
    free2, _ = torch.cuda.mem_get_info()
    print("vram free after matmul %.2f GiB" % (free2 / 2**30))

print("\n=== Packages ===")
for mod in ["torchvision", "numpy", "scipy", "pandas", "sklearn", "lightgbm", "psutil", "pyarrow", "matplotlib", "tqdm", "xarray", "xradar", "pyart", "metpy"]:
    try:
        m = importlib.import_module(mod)
        print(f"{mod:12s} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"{mod:12s} FAILED: {type(e).__name__}: {e}")

_DATA = cfg.find_data_root("historical") or cfg.find_data_root("live")
if _DATA is None:
    print("WARNING:", cfg.data_root_help())
    _DATA = cfg.ROOT / "data"  # nothing will match; checks below report "no files"


def newest(pattern):
    files = sorted(f for f in glob.glob(str(_DATA / pattern)) if not Path(f).name.startswith("."))
    return files[-1] if files else None


def check_npz(label, path):
    print(f"\n=== {label} ===")
    print("file", path)
    if not path:
        print("  no files found (data checks skipped)")
        return
    with np.load(path) as z:
        for k in z.files:
            print(f"  {k}: shape={z[k].shape} dtype={z[k].dtype}")


check_npz("GOES .npz", newest("live/*/*/*/goes/*.npz") or newest("historical/*/goes/*.npz"))
check_npz("MRMS .npz", newest("live/*/*/*/mrms/*.npz") or newest("historical/*/mrms/*.npz"))

print(f"\n=== {cfg.NEXRAD_SITE} Level II (pre-MRMS historical events) ===")
k = sorted(glob.glob(str(_DATA / "historical" / "*" / "nexrad" / f"{cfg.NEXRAD_SITE}*"))) or \
    sorted(glob.glob(str(_DATA / "historical" / "*" / cfg.NEXRAD_SITE.lower() / f"{cfg.NEXRAD_SITE}*")))
k = [f for f in k if "_MDM" not in Path(f).name]
print("files available", len(k))
if not k:
    print("  no Level II files found (Level II checks skipped)")
    print("\nDONE")
    raise SystemExit(0)
kf = k[len(k) // 2]
print("file", kf, os.path.getsize(kf), "bytes")
with open(kf, "rb") as fh:
    print("header bytes", fh.read(12))

import pyart
radar = pyart.io.read_nexrad_archive(kf)
print("pyart", pyart.__version__, "sweeps", radar.nsweeps, "rays", radar.nrays, "gates", radar.ngates)
print("fields", list(radar.fields.keys()))
print("fixed angles", np.round(radar.fixed_angle["data"], 2).tolist())
refl = radar.fields["reflectivity"]["data"]
valid = np.ma.compressed(refl)
print("reflectivity shape", refl.shape, "valid gates", valid.size, "min %.1f max %.1f dBZ" % (valid.min(), valid.max()) if valid.size else "no valid")

import xradar as xd
dt = xd.io.open_nexradlevel2_datatree(kf)
sweeps = [n for n in dt.groups if n.startswith("/sweep_")]
print("xradar sweeps", len(sweeps))
s0 = dt[sweeps[0]].ds
if "DBZH" in s0:
    d = s0["DBZH"].values
    fin = d[np.isfinite(d)]
    print("xradar sweep_0 DBZH shape", d.shape, "finite", fin.size, ("min %.1f max %.1f dBZ" % (fin.min(), fin.max())) if fin.size else "")

from metpy.io import Level2File
l2 = Level2File(kf)
print("metpy Level2File sweeps", len(l2.sweeps), "moments in sweep0 ray0:", [x.decode() if isinstance(x, bytes) else x for x in l2.sweeps[0][0][4].keys()])
print("\nDONE")
