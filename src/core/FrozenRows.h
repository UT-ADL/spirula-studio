#pragma once

// Local patch (gsplat_tartu #87): --init-ply-frozen.
//
// Rows [0, n) of the splat store are the splats read from --init-ply. Their
// position, rotation, scale and opacity are held fixed for the whole run;
// their colour (DC and SH) trains as usual. Spirula never reorders rows
// (relocation writes into the slots of dead splats, additions go to the end),
// so one count is the whole state.
//
// How it is held: the engine keeps a device copy of the four geometry arrays
// of those rows and writes it back after every optimizer + densify pass
// (engine_restore_frozen_rows), which covers every optimizer, regulariser,
// scale clip, noise and opacity decay. The densify kernels read the count so
// that a frozen row is never chosen as dead (relocation target) and never
// drawn as a split / clone source.
//
// Local patch (gsplat_tartu #98 DR1, --init-ply-frozen-split): held rows may
// split. The count stays the whole state: a split appends its second child at
// row n and moves the free row that stood there to the end of the store
// (kernels/densify/FrozenSplit.cu), then the count grows by one. This is the
// only place rows are reordered.
#include <cstdint>

inline int64_t& frozen_rows() {
    static int64_t n = 0;
    return n;
}

// v3 (gsplat_tartu #93): the per-splat regulariser weights (divided by the
// splat count) and the densify fractions count only the trainable rows, so a
// run with held seed rows regularises and densifies the rest of the scene as a
// run without them.
inline float trainable_count(int64_t n) {
    const int64_t t = n - frozen_rows();
    return (float)(t > 0 ? t : 1);
}
