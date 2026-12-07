# Tartu changes (branch `tartu`)

This fork adds a held road layer to `spirula train` for street-level driving
captures (the Tartu city model of the University of Tartu Autonomous Driving
Lab). Base: upstream commit `2a04de6` ("keep preview resource bounded for dense
point clouds (#410)"). All new options are off by default; without them the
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
| Trainable row count | regularisers, split budget and dead-fraction back-off count N - held rows |
| In-plane freedom | `--init-ply-frozen-inplane`: held rows may slide, turn about their normal and resize within their plane |
| Held layer may split | `--init-ply-frozen-split` and friends: held rows split where the densify score asks for detail |
| Split ranking and start box | `--frozen-split-top-fraction` ranks held rows among themselves; splits start from the row's start size box |

Side branches (not part of `tartu`, kept for the record):

- `tartu-road`: `--init-ply-road`, an earlier road-row mode replaced by the
  road clamp and the held layer.
- `tartu-sh0`: `--init-ply-frozen-sh0`, held rows keep SH bands 1-3 at zero.

## New command-line options of `spirula train`

| Option | Default | Meaning |
| --- | --- | --- |
| `--init-ply-frozen` | false | hold the rows read from `--init-ply` (rows [0, n)): geometry and opacity are restored after every step, they are never pruned, relocated, split or noised; colour trains. Refused without `--init-ply`, with `--resume`, with `--use-revised-densification false`, on Vulkan, or when the PLY has `--cap-max` rows or more |
| `--road-slab <file>` | none | road grid file (format below); turns the road clamp on |
| `--road-slab-half <m>` | 0.10 | centres within this vertical distance of the cell's road height are in the slab |
| `--road-slab-thickness <m>` | 0.01 | largest thinnest scale of a slab splat |
| `--road-slab-opacity <0..1>` | 0.99 | smallest opacity of a slab splat |
| `--init-ply-frozen-inplane` | false | held rows keep their height along the start normal and their opacity, but may slide, turn about the normal and change in-plane size |
| `--init-ply-inplane-slide <m>` | 0.0125 | largest in-plane offset from the start position |
| `--init-ply-frozen-split` | false | held rows may split (needs the two options above) |
| `--frozen-split-min-width <m>` | 0.02 | a held row splits only while its smaller in-plane sigma is above 2x this |
| `--frozen-split-until <step>` | 15000 | held rows split only before this step |
| `--frozen-split-cap <rows>` | 1500000 | most held rows; `--cap-max` minus this is the free splats' budget |
| `--frozen-split-top-fraction <F>` | 0 | 0: a held row splits only when its score beats the free splats' bar; F > 0: the top F of the held rows by score split at each refine step |

Lengths in metres are in the dataset frame and are multiplied by Spirula's
`relative_scale`.

In-plane size rule of held rows: width (smaller in-plane size) >= 0.7x start
width, length (larger) <= 4x start length, area >= start area. The thin size
stays at its start value.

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
