# Tartu changes (branch `tartu`)

This fork adds a held road layer to `spirula train` for street-level driving
captures (the Tartu city model of the University of Tartu Autonomous Driving
Lab). Base: upstream commit `ba5be55f` ("hdr training dynamic range
improvements"). All new options are off by default; without them the
trainer runs the upstream code path. CUDA backend only, 3DGS primitives only.
Comments in the code that say "local patch (gsplat_tartu #NN)" refer to issues
of our own project.

## Commits, in the order they were developed

| Commit subject | What it adds |
| --- | --- |
| Build with CUDA 12.1 | `cudaFuncGetName` only from CUDA 12.3; older CUDA builds without kernel names in the profiler |
| Hold the --init-ply rows fixed in shape | `--init-ply-frozen`: splats read from `--init-ply` keep position, rotation, scale and opacity; only colour trains |
| Road clamp | `--road-slab` and friends: splats centred on the road surface are held opaque, thin and parallel to the road |
| Road clamp and held rows work together | the clamp skips held rows; `--init-ply-frozen` needs `--cap-max` above the PLY's rows |
| Trainable row count | split budget, dead-fraction back-off and the per-splat regulariser weights of some optimizer paths count N - held rows (see below) |
| In-plane freedom | `--init-ply-frozen-inplane`: held rows may slide, turn about their normal and resize within their plane |
| Held layer may split | `--init-ply-frozen-split` and friends: held rows split where the densify score asks for detail |
| Split ranking and start box | `--frozen-split-top-fraction` ranks held rows among themselves; splits start from the row's start size box |
| Empty band above the road | `--road-empty-top` and `--road-empty-grid`: free splats centred in a band above the road slab are made transparent every step and relocated as dead |

Side branches (not part of `tartu`, kept for the record):

- `tartu-road`: `--init-ply-road`, an earlier road-row mode replaced by the
  road clamp and the held layer.
- `tartu-sh0`: `--init-ply-frozen-sh0`, held rows keep SH bands 1-3 at zero.

## New command-line options of `spirula train`

| Option | Default | Meaning |
| --- | --- | --- |
| `--init-ply-frozen` | false | hold the rows read from `--init-ply` (rows [0, n)): geometry and opacity are restored after every step, they are never pruned, relocated, split or noised; colour trains. Refused without `--init-ply`, with `--resume`, on Vulkan, or when the PLY has `--cap-max` rows or more |
| `--road-slab <file>` | none | road grid file (format below); turns the road clamp on |
| `--road-slab-half <m>` | 0.10 | centres within this vertical distance of the cell's road height are in the slab |
| `--road-slab-thickness <m>` | 0.01 | largest thinnest scale of a slab splat |
| `--road-slab-opacity <0..1>` | 0.99 | smallest opacity of a slab splat |
| `--init-ply-frozen-inplane` | false | held rows keep their height along the start normal and their opacity, but may slide, turn about the normal and change in-plane size |
| `--init-ply-inplane-slide <m>` | 0.0125 | largest in-plane offset from the start position |
| `--init-ply-frozen-split` | false | held rows may split (needs `--init-ply-frozen` and `--init-ply-frozen-inplane`) |
| `--frozen-split-min-width <m>` | 0.02 | a held row splits only while its smaller in-plane sigma is above 2x this |
| `--frozen-split-until <step>` | 15000 | held rows split only before this step |
| `--frozen-split-cap <rows>` | 1500000 | most held rows; at least the PLY's rows and below `--cap-max`; `--cap-max` minus this is the free splats' budget |
| `--frozen-split-top-fraction <F>` | 0 | 0: a held row splits only when its score beats the free splats' bar; F > 0: the top F of the held rows by score split at each refine step |
| `--road-empty-top <m>` | 0 (off) | empty band: after every step a free splat (not a held row) whose centre lies in a road cell of the band grid, higher than `--road-slab-half` and at most this height above the cell's road height, gets opacity 1e-4 (below `--min-opacity`, so the next refine step relocates it as dead; after the last refine step it stays at 1e-4); its opacity momentum is zeroed. Needs `--road-slab`, a value above `--road-slab-half` and `--min-opacity` above 1e-4 |
| `--road-empty-grid <file>` | none | the band grid: a slab file (format below) whose road cells (height not NaN) carry the band and give its road height; default: the `--road-slab` file. Lets the band leave out cells, e.g. places with poles or parked cars |
| `--road-empty-below <m>` | 0 | gsplat_tartu #150: when above 0 the empty band reaches from this depth below the cell's road height (exclusive) to `--road-empty-top`, so it takes in the slab too: free splats there are made transparent as above; the slab clamp still runs first and held rows are never touched. 0: the band starts at `--road-slab-half` as before. Needs `--road-empty-top` |

Lengths in metres are in the dataset frame and are multiplied by Spirula's
`relative_scale`.

## Which counts use only the trainable rows

N is the number of rows in the store, H the held rows; trainable = N - H,
clamped to 1. With no held rows every count below is upstream's.

- Trainable rows: the split budget (`max_split_fraction`) and the
  dead-fraction back-off of densification; the per-splat regulariser
  weights (scale, MCMC opacity and scale, erank, quaternion norm, SH) in the
  fused projection-backward optimizer (the default path) and in
  `FusedGeometryOptim`; the SH regulariser of the colour trust-region kernels
  (`ColorOptim.cu`, linear splat colour without the fused path).
- Still all rows: the SH regulariser of the plain-Adam and quantised SH
  kernels (`FusedAppearanceOptim.cu`, divides by 3 N), and the PCA
  regulariser (`EnginePcaReg.cpp`, 1 / n over all splats). The DC
  regulariser is a per-splat weight (2 x `dc_reg` / 3) in every path and is
  not divided by any row count.

In-plane size rule of held rows: width (smaller in-plane size) >= 0.7x start
width, length (larger) <= 4x start length, area >= start area. The thin size
stays at its start value.

## Known limits

- All rows held: without `--init-ply-add-points` every row comes from the
  PLY, the trainable count clamps to 1, and the regulariser weights of the
  paths above are N times upstream's until free rows exist. The SH term then acts on the held rows' colour
  (colour always trains); with `--init-ply-frozen-inplane` the geometry terms act on them too.
- A held split keeps the parent's render (visit) counter in both children;
  upstream's split resets both halves to 0.
- Held splits are bounded by `--frozen-split-cap` and the store size only;
  progressive growth ceilings (`densify_cap_at`) limit only the free splats.
- Vulkan backend unsupported: `--init-ply-frozen` and `--road-slab` are
  refused there.

## Upstream defaults that change our recipe

Two upstream options newer than the old base (`2a04de62`) change what an
unchanged command line trains:

| Option | Default now | Old behaviour | Pass to keep the old behaviour |
| --- | --- | --- | --- |
| `--background-skybox-format` | `sv_1` (spherical Voronoi sky, `--background-sv-cells` 256) | `--background-mode skybox` trained an SH sky (`--background-sh-degree` 4) | `--background-skybox-format sh` |
| `--sh-relative-step` | true | SH steps in coefficient space | `--sh-relative-step false` |

`--sh-relative-step` acts only with linear splat colour (it is ANDed with the
resolved `splat_color_is_linear`, which follows `image_color_is_linear`,
default false; colour declared linear in an EXR or TIFF file and `--preset hdr` also make it linear); with sRGB photos and no colour flags it changes nothing.
With linear splat colour, `false` also sets `--features-sh-lr` to 1e-4
unless that option is given; pass `--features-sh-lr` explicitly to keep an
older rate.

## Road slab file

64-byte header: `b'RSLAB01\0'`, int32 `nx`, `ny`, float64 `x0`, `y0`, `cell`,
`origin[3]`; then float32 `[ny][nx][4]` = road height (NaN = not road),
normal x, y, z. Coordinates are in the dataset frame (world frame minus
`origin`).

## Logs and checks

- `[frozen_split] step held splits held_after candidates bar free_draws free n`
  is printed at every refine step with `--init-ply-frozen-split`.
- `SS_FROZEN_SPLIT_DUMP=<file>` appends one line per held-row split.
- `tools/tartu/light_split.py` checks the split factors (child length 0.6x,
  offset +-L/2.8): a split sheet of discs never lets more light through than
  the unsplit sheet. `python tools/tartu/light_split.py`, exit 1 on failure.

## Licence

Same as upstream: GPL-3.0 (see `LICENSE`). The changes are original work of
the University of Tartu Autonomous Driving Lab; no third-party code was added.
