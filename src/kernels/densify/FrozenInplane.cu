// Local patch (gsplat_tartu #98): --init-ply-frozen-inplane.
//
// With --init-ply-frozen the held rows [0, n) are restored to their start
// geometry after every optimizer + densify pass (engine_restore_frozen_rows).
// With this option the restore keeps only what lies out of the splat's plane;
// the plane is the one of the start rotation's thin axis (the seed's normal):
//   position  height along the start normal = start; in-plane offset from the
//             start position cut to a disc of radius `slide` (training frame);
//   rotation  the shortest turn that puts the thin axis back on the start
//             normal (|q| kept); only the turn about the normal stays free;
//   scale     thin log-scale = start; the two in-plane sizes (inplane v2,
//             owner's rule of #98): width (the smaller) >= 0.7 x start width,
//             length (the larger) <= 4 x start length, area (their product)
//             >= start area. See project_inplane_scales for the projection;
//   opacity   = start.
// Colour is not touched. The held rows stay out of densify (FrozenRows.h) and
// out of the position noise (McmcRelocation.cu revised_add_noise_3dgs_kernel).
// Adam moments are not touched: a push against a bound is undone every step.
#include <stdexcept>
#include <cuda_runtime.h>
#include "core/Tensor.h"
#include "core/Common.cuh"
#include "engine/Engine.h"
#include "backend/api/BackendRuntime.h"

namespace {

// In-plane log-scales (a, b) of one row with start (a0, b0), projected onto
//   W: min(a, b) >= lo := min(a0, b0) + log_min_width    (width  >= 0.7x)
//   L: max(a, b) <= hi := max(a0, b0) + log_max_length   (length <= 4x)
//   A: a + b     >= a0 + b0                              (area   >= 1x)
// W and L together are the box [lo, hi]^2 (min >= lo <=> both >= lo; max <= hi
// <=> both <= hi). Steps: (1) a non-finite value is reset to its start;
// (2) clamp each to [lo, hi]; (3) if the sum is below the start sum, raise
// both by half the deficit (the shortest move onto the line a + b = a0 + b0;
// b is then set to the start sum minus a, so A holds up to one rounding);
// (4) clamp to [lo, hi] again. Step 3 never leaves the box when
// log_min_width + log_max_length >= 0 (ln 0.7 + ln 4 = ln 2.8 > 0): after
// step 2 both are >= lo and the raise only raises; a raised value
// x + d/2 = (x - y + a0 + b0)/2 <= (hi - lo + a0 + b0)/2 <= hi. So step 4
// only guards rounding, and the result meets W, L and A.
// Corners of the allowed set (seeds start round, a0 = b0 = s):
//   (lo, 2s - lo)  width 0.70x, length 1.43x: thinnest shape at kept area;
//   (lo, hi)       width 0.70x, length 4x: thinnest and longest, area 2.8x;
//   (hi, hi)       4x by 4x, area 16x.
// A point below the area line is moved straight across it, so a squeezed
// round splat comes out as an ellipse of the start area, never below 0.7x.
__device__ inline void project_inplane_scales(float& a, float& b, float a0, float b0,
                                              float log_min_width, float log_max_length) {
    const float lo = fminf(a0, b0) + log_min_width;
    const float hi = fmaxf(a0, b0) + log_max_length;
    const float sum0 = a0 + b0;
    if (!isfinite(a)) a = a0;
    if (!isfinite(b)) b = b0;
    a = fminf(fmaxf(a, lo), hi);
    b = fminf(fmaxf(b, lo), hi);
    const float d = sum0 - (a + b);
    if (d > 0) {
        a += 0.5f * d;
        b = sum0 - a;
    }
    a = fminf(fmaxf(a, lo), hi);
    b = fminf(fmaxf(b, lo), hi);
}

// Column k of the rotation of the unit quaternion (w, a, b, d), as RoadSlab.cu.
__device__ float3 quat_column(float w, float a, float b, float d, int k) {
    return k == 0 ? make_float3(1 - 2 * (b * b + d * d), 2 * (a * b + d * w), 2 * (a * d - b * w))
         : k == 1 ? make_float3(2 * (a * b - d * w), 1 - 2 * (a * a + d * d), 2 * (b * d + a * w))
                  : make_float3(2 * (a * d + b * w), 2 * (b * d - a * w), 1 - 2 * (a * a + b * b));
}

__global__ void frozen_inplane_kernel(int64_t n, const float* __restrict__ cm,
                                      const float* __restrict__ cq, const float* __restrict__ cs,
                                      const float* __restrict__ co, float3* means, float4* quats,
                                      float3* scales, float* opac, float slide,
                                      float log_min_width, float log_max_length) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    // The start row (the copy is packed float arrays; float4 loads would be misaligned).
    const float3 m0 = make_float3(cm[3 * i], cm[3 * i + 1], cm[3 * i + 2]);
    const float4 q0 = make_float4(cq[4 * i], cq[4 * i + 1], cq[4 * i + 2], cq[4 * i + 3]);
    const float3 s0 = make_float3(cs[3 * i], cs[3 * i + 1], cs[3 * i + 2]);
    const int k = (s0.y < s0.x && s0.y <= s0.z) ? 1 : (s0.z < s0.x && s0.z < s0.y) ? 2 : 0;
    const float i0 = rsqrtf(fmaxf(q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w, 1e-20f));
    const float3 nn = quat_column(q0.x * i0, q0.y * i0, q0.z * i0, q0.w * i0, k);

    opac[i] = co[i];

    // Position: drop the offset along the normal, cut the in-plane offset to the disc.
    const float3 m = means[i];
    float3 dv = make_float3(m.x - m0.x, m.y - m0.y, m.z - m0.z);
    const float h = dv.x * nn.x + dv.y * nn.y + dv.z * nn.z;
    dv = make_float3(dv.x - h * nn.x, dv.y - h * nn.y, dv.z - h * nn.z);
    const float len = sqrtf(dv.x * dv.x + dv.y * dv.y + dv.z * dv.z);
    if (!(len <= slide)) {  // also NaN
        const float f = (len > 0 && isfinite(len)) ? slide / len : 0.0f;
        dv = make_float3(dv.x * f, dv.y * f, dv.z * f);
    }
    means[i] = make_float3(m0.x + dv.x, m0.y + dv.y, m0.z + dv.z);

    // Scale: thin axis held; the two in-plane axes by project_inplane_scales.
    float3 s = scales[i];
    if (k == 0) {
        s.x = s0.x;
        project_inplane_scales(s.y, s.z, s0.y, s0.z, log_min_width, log_max_length);
    } else if (k == 1) {
        s.y = s0.y;
        project_inplane_scales(s.x, s.z, s0.x, s0.z, log_min_width, log_max_length);
    } else {
        s.z = s0.z;
        project_inplane_scales(s.x, s.y, s0.x, s0.y, log_min_width, log_max_length);
    }
    scales[i] = s;

    // Rotation: shortest turn of the thin axis back onto the start normal.
    float4 qv = quats[i];
    const float qq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    if (!(qq > 1e-20f) || !isfinite(qq)) { quats[i] = q0; return; }
    const float inv = rsqrtf(qq);
    float3 u = quat_column(qv.x * inv, qv.y * inv, qv.z * inv, qv.w * inv, k);
    float c = u.x * nn.x + u.y * nn.y + u.z * nn.z;
    if (c < 0) { u = make_float3(-u.x, -u.y, -u.z); c = -c; }
    float4 t = make_float4(1 + c, u.y * nn.z - u.z * nn.y, u.z * nn.x - u.x * nn.z,
                           u.x * nn.y - u.y * nn.x);
    const float tn = rsqrtf(t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w);
    t = make_float4(t.x * tn, t.y * tn, t.z * tn, t.w * tn);
    quats[i] = make_float4(t.x * qv.x - t.y * qv.y - t.z * qv.z - t.w * qv.w,
                           t.x * qv.y + t.y * qv.x + t.z * qv.w - t.w * qv.z,
                           t.x * qv.z - t.y * qv.w + t.z * qv.x + t.w * qv.y,
                           t.x * qv.w + t.y * qv.z - t.z * qv.y + t.w * qv.x);
}

}  // namespace

void frozen_inplane_restore(int64_t n, int64_t stride, const void* copy, float3* means,
                            float4* quats, float3* scales, float* opac, float slide,
                            float log_min_width, float log_max_length) {
    if (n <= 0 || copy == nullptr) return;
    if (stride < n) throw std::runtime_error("frozen_inplane_restore: stride below the held rows");
    if (!(log_min_width <= 0.0f && log_max_length >= 0.0f && log_min_width + log_max_length >= 0.0f))
        throw std::runtime_error("frozen_inplane_restore: need ln(min width) <= 0 <= ln(max length) "
                                 "and their sum >= 0");
    const float* cm = (const float*)copy;
    const float* cq = cm + 3 * stride;  // local patch (gsplat_tartu #98 DR1): stride = n without splits
    const float* cs = cq + 4 * stride;
    const float* co = cs + 3 * stride;
    frozen_inplane_kernel<<<_LAUNCH_ARGS_1D(n, 256)>>>(n, cm, cq, cs, co, means, quats, scales,
                                                       opac, slide, log_min_width, log_max_length);
    CHECK_DEVICE_ERROR(cudaGetLastError());
}
