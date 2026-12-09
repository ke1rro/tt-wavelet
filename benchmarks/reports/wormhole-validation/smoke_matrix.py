import numpy as np, pywt, torch, ttnn, ttwt
dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0])
def first(exc):
    lines = str(exc).splitlines()
    hit = [l for l in lines if "error:" in l]
    return (hit or lines or [type(exc).__name__])[0].strip()[-160:]
x1 = np.random.default_rng(0).standard_normal(4097).astype(np.float32)
x2 = np.random.default_rng(1).standard_normal((33, 35)).astype(np.float32)
t1 = lambda v: ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(v)), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
t2 = lambda v: ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(v)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
for w in ("haar", "bior3.9", "coif17"):
    ra, rd = pywt.dwt(x1.astype(np.float64), w, mode="symmetric")
    r2 = pywt.dwt2(x2.astype(np.float64), w, mode="symmetric")
    jobs = {
        "1d fwd": lambda: ttwt.dwt(t1(x1), w, boundary_mode="symmetric"),
        "1d inv": lambda: ttwt.idwt(t1(ra.astype(np.float32)), t1(rd.astype(np.float32)), w, 4097, boundary_mode="symmetric"),
        "2d fwd": lambda: ttwt.dwt_2d(t2(x2), w, boundary_mode="symmetric"),
        "2d inv": lambda: ttwt.idwt_2d(*[t2(b.astype(np.float32)) for b in (r2[0], r2[1][1], r2[1][0], r2[1][2])], w, (33, 35), boundary_mode="symmetric"),
    }
    for name, job in jobs.items():
        try:
            job(); print(w, name, "RAN")
        except Exception as e:
            print(w, name, "ERROR:", first(e))
ttnn.close_mesh_device(dev)
