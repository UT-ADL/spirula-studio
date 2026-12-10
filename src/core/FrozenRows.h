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

// Local patch (gsplat_tartu #98): --init-ply-frozen-sh0. When set, the held
// rows' SH bands 1-3 are zero at load and are written back to zero after
// every optimizer + densify pass (engine_restore_frozen_sh0,
// kernels/densify/FrozenSh0.cu); their DC still trains.
inline bool& frozen_sh0() {
    static bool on = false;
    return on;
}

// v3 (gsplat_tartu #93): the per-splat regulariser weights (divided by the
// splat count) and the densify fractions count only the trainable rows, so a
// run with held seed rows regularises and densifies the rest of the scene as a
// run without them. Cast once from the integer, (float)(3 * trainable_rows(N))
// not 3.0f * trainable_count(N): with no held rows that is upstream's
// (float)(3 * N) to the bit, also above 2^24 splats.
inline int64_t trainable_rows(int64_t n) {
    const int64_t t = n - frozen_rows();
    return t > 0 ? t : 1;
}
inline float trainable_count(int64_t n) { return (float)trainable_rows(n); }
