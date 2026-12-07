#pragma once

// Local patch (gsplat_tartu #87): --init-ply-road.
//
// Every row of the splat store has a road flag. The rows read from --init-ply
// start flagged. A flagged row keeps its geometry and opacity in a per-row
// stored copy that is written back after every optimizer + densify pass, so
// only its colour trains. Its geometry changes only through a long-axis
// split: both halves stay flagged, keep the parent's opacity, rotation and
// thickness (scale along the disc normal) and stay on the parent's plane;
// the stored copy takes the split geometry. Flagged rows never die and are
// never relocation targets; a dead row reused as a road split's child
// becomes flagged. Rows are never reordered (relocation writes into dead
// slots, additions go to the end), so the flag follows the index.
#include <cstdint>

struct RoadRows {
    uint8_t* flag = nullptr;   // [cap]
    float* means = nullptr;    // [cap, 3]  stored copy
    float* quats = nullptr;    // [cap, 4]
    float* scales = nullptr;   // [cap, 3]  log scales
    float* opacs = nullptr;    // [cap]     logits
    int64_t cap = 0;
    // A flagged row whose largest log scale is under this is not split.
    float min_log_scale = -1e30f;
};

inline RoadRows& road_rows() {
    static RoadRows r;
    return r;
}

// Kernels in kernels/densify/RoadRows.cu. Pointers are the world arrays
// (float3 means, float4 quats, float3 log scales, float logit opacities).
// Writes the stored copy back into flagged rows of [0, n).
void road_rows_restore(int64_t n, const RoadRows& r, void* means, void* quats,
                       void* scales, void* opacs);
// Number of flagged rows in [0, n) (host readback).
int64_t road_rows_count(int64_t n, const RoadRows& r);
