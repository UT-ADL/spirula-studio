// Local patch (gsplat_tartu #93): the road clamp, --road-slab <file>.
//
// The file (road_slab step of the gsplat_tartu pipeline) is a grid of carriageway
// cells, each with the road height and the road normal, in the dataset frame.
// After every optimizer + densify pass, each splat whose centre lies within
// +-road_slab_half (m, vertical) of its cell's height gets: opacity at least
// road_slab_opacity, its thinnest scale at most road_slab_thickness (m), and
// its rotation turned (shortest turn) so that the thin axis is the normal.
// Means and colour are not touched. Splats outside the slab are not touched.
//
// Adam: when a clamp moves a value by more than one ordinary step would (a
// splat that just came into the slab), the first moment (momentum) of that
// attribute's row is zeroed, so no stale push carries on. The second moment
// and the per-splat step count stay, so the next steps are at most about the
// learning rate. (Relocation zeroes both moments and the count; the count is
// shared with means and colour, and zeroing both with the count kept makes
// steps of 3-6.5 x the learning rate.)
//
// Local patch (gsplat_tartu #125 E2): the empty band, --road-empty-top <m>.
// A free splat (not a held row) whose centre lies in a cell of the band grid
// (the slab file, or --road-empty-grid) higher than road_slab_half and at most
// road_empty_top above that cell's road height gets opacity kEmptyOpacity at
// every step, below --min-opacity, so the next refine step relocates it as
// dead; its opacity momentum is zeroed. Nothing else of it is touched.
// Local patch (gsplat_tartu #150): --road-empty-below <m> > 0 moves the
// band's bottom to that depth below the road height, so the band takes in
// the slab: (-below, top]. 0 keeps (road_slab_half, top].
#include <cuda_runtime.h>
#include "core/Tensor.h"
#include "core/Common.cuh"
#include "core/NonShQuantState.h"
#include "engine/Engine.h"
#include "engine/EngineState.h"
#include "backend/api/BackendRuntime.h"
#include "core/FrozenRows.h"

namespace {

// g1 = 0 in a 16-bit FPBO Adam row: u = g1 / (sqrt(g2) + eps) encoded as 0
// against its block's bound, log_s (g2) kept; the u word of
// kernels/densify/DensifyQuantCopy.cuh _zero_quant_non_sh_for_splat (that header
// cannot be included next to EngineState.h).
template <int PRIMS>
__device__ void zero_quant_g1(uint8_t* packed, const float4* bounds, int64_t i) {
    if (packed == nullptr || bounds == nullptr) return;
    const float4 mm = bounds[i / 256];
    const uint16_t u0 = (uint16_t)fminf(fmaxf(roundf(65535.0f * -mm.x / fmaxf(mm.y - mm.x, 1e-30f)), 0.0f), 65535.0f);
    uint16_t* p = reinterpret_cast<uint16_t*>(packed) + 2 * PRIMS * i;
    for (int k = 0; k < PRIMS; ++k) p[2 * k] = u0;
}

float4* g_cells = nullptr;
RoadSlabParams g_p;
float4* g_empty_cells = nullptr;  // #125 E2: band grid; null = band off
RoadSlabParams g_ep;

constexpr float kResetCos = 0.99984770f;   // cos 1 deg: a larger turn resets the quat momentum
constexpr float kResetStep = 0.1f;         // logit or log-scale raised / cut by more: reset
constexpr float kEmptyOpacity = 1e-4f;     // #125 E2: opacity of a splat in the empty band

template <typename T>
__device__ void zero_g1(T* g1, int64_t i) {  // fp32 rows; empty (null) with 16-bit state
    if (g1 != nullptr) g1[i] = T{};
}

__global__ void road_slab_kernel(int64_t n, const float4* __restrict__ cells, int nx, int ny,
                                 float x0, float y0, float inv_cell, float3 c, float inv_scale,
                                 float half, float floor_logit, float max_log_scale,
                                 const float3* __restrict__ means, float4* quats, float3* scales,
                                 float* opac, NonShQuantState qs, float4* g1q, float3* g1s,
                                 float* g1o, int64_t n_frozen) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n || i < n_frozen) return;  // v2: held seed rows are restored, not clamped
    const float3 m = means[i];
    const float x = m.x * inv_scale + c.x, y = m.y * inv_scale + c.y, z = m.z * inv_scale + c.z;
    const int q = (int)floorf((x - x0) * inv_cell), r = (int)floorf((y - y0) * inv_cell);
    if (q < 0 || q >= nx || r < 0 || r >= ny) return;
    const float4 cell = cells[(int64_t)r * nx + q];
    if (!(fabsf(z - cell.x) <= half)) return;  // NaN height: not carriageway
    if (!(opac[i] >= floor_logit)) {
        if (!(opac[i] >= floor_logit - kResetStep)) {
            zero_quant_g1<1>(qs.opacities_packed, qs.opacities_bounds, i);
            zero_g1(g1o, i);
        }
        opac[i] = floor_logit;
    }
    float3 s = scales[i];
    const int k = (s.y < s.x && s.y <= s.z) ? 1 : (s.z < s.x && s.z < s.y) ? 2 : 0;
    float& sk = k == 0 ? s.x : k == 1 ? s.y : s.z;
    if (!(sk <= max_log_scale)) {
        if (!(sk <= max_log_scale + kResetStep)) {
            zero_quant_g1<3>(qs.scales_packed, qs.scales_bounds, i);
            zero_g1(g1s, i);
        }
        sk = max_log_scale;
        scales[i] = s;
    }
    // Column k of the rotation of (w, x, y, z), as shaders/region.slang quat_columns.
    const float4 qv = quats[i];
    const float inv = rsqrtf(fmaxf(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w, 1e-20f));
    const float w = qv.x * inv, a = qv.y * inv, b = qv.z * inv, d = qv.w * inv;
    float3 u = k == 0 ? make_float3(1 - 2 * (b * b + d * d), 2 * (a * b + d * w), 2 * (a * d - b * w))
             : k == 1 ? make_float3(2 * (a * b - d * w), 1 - 2 * (a * a + d * d), 2 * (b * d + a * w))
                      : make_float3(2 * (a * d + b * w), 2 * (b * d - a * w), 1 - 2 * (a * a + b * b));
    const float3 nn = make_float3(cell.y, cell.z, cell.w);
    float cs = u.x * nn.x + u.y * nn.y + u.z * nn.z;
    if (cs < 0) { u = make_float3(-u.x, -u.y, -u.z); cs = -cs; }
    // Shortest turn u -> nn: r = (1 + cos, u x nn), normalised; q' = r q keeps |q|.
    float4 t = make_float4(1 + cs, u.y * nn.z - u.z * nn.y, u.z * nn.x - u.x * nn.z,
                           u.x * nn.y - u.y * nn.x);
    const float tn = rsqrtf(t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w);
    t = make_float4(t.x * tn, t.y * tn, t.z * tn, t.w * tn);
    quats[i] = make_float4(t.x * qv.x - t.y * qv.y - t.z * qv.z - t.w * qv.w,
                           t.x * qv.y + t.y * qv.x + t.z * qv.w - t.w * qv.z,
                           t.x * qv.z - t.y * qv.w + t.z * qv.x + t.w * qv.y,
                           t.x * qv.w + t.y * qv.z - t.z * qv.y + t.w * qv.x);
    if (cs < kResetCos) {
        zero_quant_g1<4>(qs.quats_packed, qs.quats_bounds, i);
        zero_g1(g1q, i);
    }
}

__global__ void road_empty_kernel(int64_t n, const float4* __restrict__ cells, int nx, int ny,
                                  float x0, float y0, float inv_cell, float3 c, float inv_scale,
                                  float lo, float hi, float dead_logit,
                                  const float3* __restrict__ means, float* opac,
                                  NonShQuantState qs, float* g1o, int64_t n_frozen) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n || i < n_frozen) return;  // held rows are never touched
    const float3 m = means[i];
    const float x = m.x * inv_scale + c.x, y = m.y * inv_scale + c.y, z = m.z * inv_scale + c.z;
    const int q = (int)floorf((x - x0) * inv_cell), r = (int)floorf((y - y0) * inv_cell);
    if (q < 0 || q >= nx || r < 0 || r >= ny) return;
    const float h = z - cells[(int64_t)r * nx + q].x;
    if (!(h > lo && h <= hi)) return;  // NaN height: not in the band
    if (opac[i] > dead_logit) {
        opac[i] = dead_logit;
        zero_quant_g1<1>(qs.opacities_packed, qs.opacities_bounds, i);
        zero_g1(g1o, i);
    }
}

}  // namespace

void engine_set_road_empty(const RoadSlabParams& p, const float* cells) {
    if (g_empty_cells) backend::device_free(g_empty_cells);
    g_empty_cells = nullptr;
    g_ep = RoadSlabParams{};
    if (p.nx <= 0 || p.ny <= 0 || cells == nullptr || !(p.empty_top > p.half)) return;
    const size_t bytes = (size_t)p.nx * p.ny * sizeof(float4);
    g_empty_cells = (float4*)backend::device_malloc_checked(bytes, "road empty band");
    CHECK_DEVICE_ERROR(cudaMemcpy(g_empty_cells, cells, bytes, cudaMemcpyHostToDevice));
    g_ep = p;
}

void engine_set_road_slab(const RoadSlabParams& p, const float* cells) {
    engine_set_road_empty({}, nullptr);  // #125 E2: the band is set after the slab
    if (g_cells) backend::device_free(g_cells);
    g_cells = nullptr;
    g_p = RoadSlabParams{};
    if (p.nx <= 0 || p.ny <= 0 || cells == nullptr) return;
    const size_t bytes = (size_t)p.nx * p.ny * sizeof(float4);
    g_cells = (float4*)backend::device_malloc_checked(bytes, "road slab");
    CHECK_DEVICE_ERROR(cudaMemcpy(g_cells, cells, bytes, cudaMemcpyHostToDevice));
    g_p = p;
}

void engine_apply_road_slab() {
    const int64_t n = engine().cur_num_splats;
    if (g_cells == nullptr || n <= 0) return;
    auto& w = engine().world;
    auto& o = engine().optim;
    NonShQuantState qs;
    if (o.non_sh_optim_bits == 16 && o.quats_quant_state_fpbo.initialized()) {
        qs.enabled = true;
        qs.quats_packed = o.quats_quant_state_fpbo.packed_ptr();
        qs.quats_bounds = o.quats_quant_state_fpbo.bounds_ptr();
        qs.scales_packed = o.scales_quant_state_fpbo.packed_ptr();
        qs.scales_bounds = o.scales_quant_state_fpbo.bounds_ptr();
        qs.opacities_packed = o.opacities_quant_state_fpbo.packed_ptr();
        qs.opacities_bounds = o.opacities_quant_state_fpbo.bounds_ptr();
    }
    const float3 c = make_float3((float)g_p.center[0], (float)g_p.center[1], (float)g_p.center[2]);
    road_slab_kernel<<<_LAUNCH_ARGS_1D(n, 256)>>>(
        n, g_cells, g_p.nx, g_p.ny, (float)g_p.x0, (float)g_p.y0, (float)(1.0 / g_p.cell), c,
        (float)(1.0 / g_p.scale), g_p.half, logf(g_p.opacity / (1.0f - g_p.opacity)),
        logf(g_p.thickness * (float)g_p.scale), w.means.data_ptr(), w.quats.data_ptr(),
        w.scales.data_ptr(), w.opacities.data_ptr(), qs, o.g1_quats.data_ptr(),
        o.g1_scales.data_ptr(), o.g1_opacities.data_ptr(), frozen_rows());
    CHECK_DEVICE_ERROR(cudaGetLastError());
    if (g_empty_cells == nullptr) return;  // #125 E2, off by default
    const float3 ce = make_float3((float)g_ep.center[0], (float)g_ep.center[1], (float)g_ep.center[2]);
    road_empty_kernel<<<_LAUNCH_ARGS_1D(n, 256)>>>(
        n, g_empty_cells, g_ep.nx, g_ep.ny, (float)g_ep.x0, (float)g_ep.y0, (float)(1.0 / g_ep.cell), ce,
        (float)(1.0 / g_ep.scale), g_ep.empty_below > 0 ? -g_ep.empty_below : g_ep.half, g_ep.empty_top,
        logf(kEmptyOpacity / (1.0f - kEmptyOpacity)),
        w.means.data_ptr(), w.opacities.data_ptr(), qs, o.g1_opacities.data_ptr(), frozen_rows());
    CHECK_DEVICE_ERROR(cudaGetLastError());
}
