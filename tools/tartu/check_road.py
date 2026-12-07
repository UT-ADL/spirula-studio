#!/usr/bin/env python3
"""(#87) Check of a Spirula run with road rows (--init-ply-road): road rows are marked nx = 1 in the output PLY.
Every road row must be opaque (>= 0.98), flat (smallest scale = the seed's thickness), keep a seed disc's rotation
and lie on that disc's plane (< 1 mm), and their colour must have trained. Prints the numbers; exits 1 on a failure.
Usage: check_road.py <seed.ply> <output.ply> [<train.log>]
"""
import re
import sys
import numpy as np
from scipy.spatial import cKDTree


def read(path):
    with open(path, 'rb') as f:
        h = b''
        while not h.endswith(b'end_header\n'):
            h += f.readline()
    names = [l.split()[-1] for l in h.decode().split('\n') if l.startswith('property float')]
    n = int([l for l in h.decode().split('\n') if l.startswith('element vertex')][0].split()[-1])
    a = np.memmap(path, dtype='<f4', mode='r', offset=len(h), shape=(n, len(names)))
    col = {k: i for i, k in enumerate(names)}
    get = lambda keys: np.asarray(a[:, [col[k] for k in keys]], np.float64)
    return {'xyz': get(['x', 'y', 'z']), 'nx': get(['nx'])[:, 0], 'scale': get(['scale_0', 'scale_1', 'scale_2']),
            'opacity': get(['opacity'])[:, 0], 'rot': get(['rot_0', 'rot_1', 'rot_2', 'rot_3']),
            'dc': get(['f_dc_0', 'f_dc_1', 'f_dc_2']), 'n': n}


def normal(q, scale):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    cols = [np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1),
            np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1),
            np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)]
    k = np.argmin(scale, 1)
    return np.stack(cols, 0)[k, np.arange(len(k))]


sig = lambda v: 1 / (1 + np.exp(-v))
s, o = read(sys.argv[1]), read(sys.argv[2])
road = o['nx'] == 1.0
r = {k: (v[road] if isinstance(v, np.ndarray) else v) for k, v in o.items()}
nr = int(road.sum())
thick = np.exp(s['scale'].min(1)).max()
opac_min = sig(r['opacity']).min()
thin = np.exp(r['scale'].min(1))
# Ancestor: among the 16 nearest seed discs, one with the same rotation; distance to its plane.
qs = s['rot'] / np.linalg.norm(s['rot'], axis=1, keepdims=True)
qo = r['rot'] / np.linalg.norm(r['rot'], axis=1, keepdims=True)
ns = normal(s['rot'], s['scale'])
tree = cKDTree(s['xyz'])
_, nb = tree.query(r['xyz'], k=16)
same = np.abs(np.einsum('nkc,nc->nk', qs[nb], qo)) > 1 - 1e-6
dist = np.abs(np.einsum('nkc,nkc->nk', r['xyz'][:, None] - s['xyz'][nb], ns[nb]))
dist[~same] = np.inf
plane = dist.min(1)
no_anc = int(np.isinf(plane).sum())
# Colour: road rows still at a seed centre (never split) against that seed.
d0, i0 = tree.query(r['xyz'], k=1)
at_seed = d0 < 1e-6
dc_change = np.abs(r['dc'][at_seed] - s['dc'][i0[at_seed]]).mean() if at_seed.any() else float('nan')
maxs = np.exp(r['scale'].max(1))
print(f"rows: seed {s['n']}, output {o['n']}, road {nr}, non-road {o['n'] - nr}")
print(f"road rows never split (at a seed centre): {int(at_seed.sum())}; split descendants: {nr - int(at_seed.sum())}")
print(f"road opacity min {opac_min:.4f}; smallest scale min/max {thin.min()*1e3:.3f}/{thin.max()*1e3:.3f} mm "
      f"(seed thickness {thick*1e3:.3f} mm)")
print(f"road largest scale: min {maxs.min()*1e3:.1f} mm, median {np.median(maxs)*1e3:.1f} mm, "
      f"max {maxs.max()*1e3:.1f} mm")
print(f"road distance to the plane of a same-rotation seed disc: max {np.max(plane[np.isfinite(plane)])*1e3:.4f} mm, "
      f"rows without such a disc among 16 nearest: {no_anc}")
print(f"road colour (dc) mean change of never-split rows: {dc_change:.4f}")
nro = sig(o['opacity'][~road])
print("non-road opacity p10/p50/p90: " + "/".join(f"{v:.3f}" for v in np.percentile(nro, [10, 50, 90])))
if len(sys.argv) > 3:
    lines = [l for l in open(sys.argv[3], errors='replace') if l.startswith('[road]')]
    counts = [int(re.search(r'road_rows=(\d+)', l).group(1)) for l in lines]
    if counts:
        print(f"[road] log: {len(counts)} refine steps, road rows {counts[0]} -> {counts[-1]}, "
              f"never decreased: {all(b >= a for a, b in zip(counts, counts[1:]))}")
ok = (nr >= s['n'] and opac_min >= 0.98 and np.abs(thin - thick).max() < 1e-6 and no_anc == 0
      and np.max(plane) < 1e-3 and dc_change > 1e-3)
print('OK' if ok else 'NOT OK')
sys.exit(0 if ok else 1)
