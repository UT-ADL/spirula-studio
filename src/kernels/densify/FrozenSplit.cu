// Local patch (gsplat_tartu #98, DR1 "dynamic road layer"): --init-ply-frozen-split.
//
// The held rows (--init-ply-frozen, with --init-ply-frozen-inplane) stay the
// prefix [0, n) of the splat store. A held row p that splits is replaced by two
// children along its longer in-plane axis u (unit, in the plane: after every
// restore the thin axis lies on the start normal):
//   child A at row p, child B at row n + j (j = its place in this step's list);
//   centres  m +- off_factor * L * u     (L = parent long size, exp of log-scale)
//   long size  len_factor * L; width, thin size, rotation, opacity unchanged
//   colour (DC, SH) copied; Adam moments of both children reset (as the second
//   half of a Spirula split); accum, visit counter, peak weight, projective
//   state copied.
// Each child's start row (the restore's reference: height along the normal,
// the normal, thin size, opacity, slide disc centre and the in-plane size rule
// width >= 0.7x, length <= 4x, area >= 1x) is the child as written here.
// Room for B: the free row at n .. n+m-1 (m = min(K, N - n)) is first moved to
// max(N, n + K) + j with its geometry, colour, accum, visit counter, peak
// weight and projective state; its Adam moments are reset (a moved free row
// restarts its moments as the second half of a Spirula split does). The free
// rows keep their count; the store grows by K.
// len_factor 0.6, off_factor 1/2.8: a uniform tiling of pitch p, sigma 0.7 p
// split along one axis becomes pitch p/2 with sigma 0.6 x 0.7 p = 0.84 x p/2
// on that axis: no more light passes than before (1.4 % worst point); mixed
// tilings (random subsets split up to four times) stay under 2 %
// (ext/spirula_roaddyn/tests/light_split.py, worst 1.76 %). With 0.5 (exact
// cover of a half tile) the junctions between split and unsplit rows let up
// to 6.6 % through.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "kernels/densify/DensifyQuantCopy.cuh"
#include "core/FrozenSplit.h"
#include "backend/api/BackendRuntime.h"

namespace {

// Column k of the rotation of the unit quaternion (w, a, b, d), as FrozenInplane.cu.
__device__ float3 fs_quat_column(float w, float a, float b, float d, int k) {
    return k == 0 ? make_float3(1 - 2 * (b * b + d * d), 2 * (a * b + d * w), 2 * (a * d - b * w))
         : k == 1 ? make_float3(2 * (a * b - d * w), 1 - 2 * (a * a + d * d), 2 * (b * d + a * w))
                  : make_float3(2 * (a * d + b * w), 2 * (b * d - a * w), 1 - 2 * (a * a + b * b));
}

__device__ inline float fs_get(const float3& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }
__device__ inline void fs_set(float3& v, int k, float x) {
    if (k == 0) v.x = x; else if (k == 1) v.y = x; else v.z = x;
}

// Adam state of row i to (0, 0), all storage layouts (Relocation.cu's dst rule).
template<typename g_sh_t3>
__device__ void fs_zero_adam(const FrozenSplitArrays& a, int64_t i) {
    if (a.g1_means) {
        a.g1_means[i] = make_float3(0.f, 0.f, 0.f);
        a.g2_means[i] = make_float3(0.f, 0.f, 0.f);
        a.g1_quats[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        a.g2_quats[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        a.g1_scales[i] = make_float3(0.f, 0.f, 0.f);
        a.g2_scales[i] = make_float3(0.f, 0.f, 0.f);
        a.g1_opacs[i] = 0.f;
        a.g2_opacs[i] = 0.f;
        a.g1_features_dc[i] = make_float3(0.f, 0.f, 0.f);
        a.g2_features_dc[i] = make_float3(0.f, 0.f, 0.f);
    }
    _zero_quant_non_sh_all(a.non_sh, i);
    if constexpr (sizeof(g_sh_t3) == sizeof(short3)) {
        _zero_quant_sh_for_splat<8>((uint8_t*)a.g1_features_sh, i, a.num_sh, a.sh_quant_bounds,
                                    a.sh_bounds_per_splat);
    } else if constexpr (sizeof(g_sh_t3) == sizeof(uchar3)) {
        _zero_quant_sh_for_splat<4>((uint8_t*)a.g1_features_sh, i, a.num_sh, a.sh_quant_bounds,
                                    a.sh_bounds_per_splat);
    } else {
        if (a.g1_features_sh) {
            g_sh_t3* g1 = (g_sh_t3*)a.g1_features_sh;
            g_sh_t3* g2 = (g_sh_t3*)a.g2_features_sh;
            for (int k = 0; k < a.num_sh; ++k) {
                g1[(int64_t)a.num_sh * i + k] = g_sh_t3{0, 0, 0};
                g2[(int64_t)a.num_sh * i + k] = g_sh_t3{0, 0, 0};
            }
        }
    }
    if (a.bias_steps) a.bias_steps[i] = 0;
}

// Everything but the Adam state and the quantized SH values, src -> dst.
__device__ void fs_copy_row(const FrozenSplitArrays& a, int64_t s, int64_t d, bool geometry) {
    if (geometry) {
        a.means[d] = a.means[s];
        a.quats[d] = a.quats[s];
        a.scales[d] = a.scales[s];
        a.opacs[d] = a.opacs[s];
    }
    a.features_dc[d] = a.features_dc[s];
    if (a.features_sh)
        for (int k = 0; k < a.num_sh; ++k)
            a.features_sh[(int64_t)a.num_sh * d + k] = a.features_sh[(int64_t)a.num_sh * s + k];
    if (a.accum) a.accum[d] = a.accum[s];
    if (a.visit) a.visit[d] = a.visit[s];
    if (a.max_weight) a.max_weight[d] = a.max_weight[s];
    if (a.projective_state) {
        a.projective_state[d] = a.projective_state[s];
        a.projective_information[d] = a.projective_information[s];
    }
}

template<typename g_sh_t3>
__global__ void fs_move_kernel(FrozenSplitArrays a, int64_t m, const int32_t* __restrict__ src,
                               const int32_t* __restrict__ dst) {
    const int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (j >= m) return;
    fs_copy_row(a, src[j], dst[j], /*geometry=*/true);
    fs_zero_adam<g_sh_t3>(a, dst[j]);
}

template<typename g_sh_t3>
__global__ void fs_split_kernel(FrozenSplitArrays a, int64_t K, const int32_t* __restrict__ parents,
                                const int32_t* __restrict__ children, float* __restrict__ cm,
                                float* __restrict__ cq, float* __restrict__ cs, float* __restrict__ co,
                                float len_factor, float off_factor) {
    const int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (j >= K) return;
    const int64_t p = parents[j], c = children[j];
    // Thin axis: the smallest start log-scale (FrozenInplane.cu's rule).
    const float3 s0 = make_float3(cs[3 * p], cs[3 * p + 1], cs[3 * p + 2]);
    const int k = (s0.y < s0.x && s0.y <= s0.z) ? 1 : (s0.z < s0.x && s0.z < s0.y) ? 2 : 0;
    const int i1 = k == 0 ? 1 : 0, i2 = k == 2 ? 1 : 2;
    float3 s = a.scales[p];
    // roaddyn2 (gsplat_tartu #98 B, far-row fix): bring the parent's two in-plane
    // log-scales back into its start box [lo0, hi0] (lo0/hi0 = smaller/larger
    // start in-plane log-scale) with its start area kept (a + b >= a0 + b0: the
    // smaller is raised; it stays in the box since sum0 - hi0 = lo0). Without
    // this the children's start rows took the parent's grown sizes (up to 4x per
    // axis), so the 4x length rule compounded each generation (DR1: lengths up
    // to 14x the seed, 2 m sigma) and the split offset L / 2.8 of a grown L moved
    // rows up to 3.3 m from their seed. With it every start row's in-plane sizes
    // stay <= the seed's, every live row <= 4x the seed (as unsplit rows), and
    // one split moves a centre <= seed sigma / 2.8.
    // The split axis is the LIVE longer in-plane axis, taken before the clamp
    // (seeds with equal in-plane sizes clamp both axes to one value, and a tie
    // after the clamp would always pick i1); the clamp then puts the larger of
    // its two values on that axis, so the live order is kept.
    const int lng = fs_get(s, i1) >= fs_get(s, i2) ? i1 : i2;
    const int sht = lng == i1 ? i2 : i1;
    {
        const float a0 = fs_get(s0, i1), b0 = fs_get(s0, i2);
        const float lo0 = fminf(a0, b0), hi0 = fmaxf(a0, b0);
        float x = fminf(fmaxf(fs_get(s, i1), lo0), hi0), y = fminf(fmaxf(fs_get(s, i2), lo0), hi0);
        if (!isfinite(x)) x = a0;
        if (!isfinite(y)) y = b0;
        const float dsum = (a0 + b0) - (x + y);
        if (dsum > 0) {
            if (x <= y) x = fminf(x + dsum, hi0); else y = fminf(y + dsum, hi0);
        }
        fs_set(s, lng, fmaxf(x, y));
        fs_set(s, sht, fminf(x, y));
    }
    const float4 q = a.quats[p];
    const float qq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    const float iq = rsqrtf(fmaxf(qq, 1e-20f));
    const float3 u = fs_quat_column(q.x * iq, q.y * iq, q.z * iq, q.w * iq, lng);
    const float L = expf(fs_get(s, lng));
    const float d = off_factor * L;
    const float3 m = a.means[p];
    const float3 mA = make_float3(m.x + d * u.x, m.y + d * u.y, m.z + d * u.z);
    const float3 mB = make_float3(m.x - d * u.x, m.y - d * u.y, m.z - d * u.z);
    fs_set(s, lng, fs_get(s, lng) + logf(len_factor));
    fs_set(s, k, fs_get(s0, k));
    const float o = co[p];
    fs_copy_row(a, p, c, /*geometry=*/false);
    a.means[p] = mA;
    a.means[c] = mB;
    a.scales[p] = s;
    a.scales[c] = s;
    a.quats[c] = q;
    a.opacs[p] = o;
    a.opacs[c] = o;
    fs_zero_adam<g_sh_t3>(a, p);
    fs_zero_adam<g_sh_t3>(a, c);
    // The children's own start rows.
    const int64_t r[2] = {p, c};
    const float3 mm[2] = {mA, mB};
    for (int t = 0; t < 2; ++t) {
        const int64_t i = r[t];
        cm[3 * i] = mm[t].x; cm[3 * i + 1] = mm[t].y; cm[3 * i + 2] = mm[t].z;
        cq[4 * i] = q.x; cq[4 * i + 1] = q.y; cq[4 * i + 2] = q.z; cq[4 * i + 3] = q.w;
        cs[3 * i] = s.x; cs[3 * i + 1] = s.y; cs[3 * i + 2] = s.z;
        co[i] = o;
    }
}

template<typename T>
void fs_launch(const FrozenSplitArrays& a, int64_t total, int64_t m, const int32_t* msrc, const int32_t* mdst,
               int64_t K, const int32_t* parents, const int32_t* children, float* copy,
               int64_t stride, float len_factor, float off_factor) {
    // total = the store after this step (N + K): every dst lies below it.
    if (m > 0) {
        fs_move_kernel<T><<<_LAUNCH_ARGS_1D(m, 256)>>>(a, m, msrc, mdst);
        CHECK_DEVICE_ERROR(cudaGetLastError());
    }
    // The moved rows' quantized SH values leave [n, n + m) before the children land there.
    _launch_densify_copy_quant_sh_value(total, m, msrc, mdst, a.sh_value_packed, a.sh_value_bounds,
                                        a.num_sh, a.num_sh_buffer, a.sh_value_bits,
                                        a.sh_value_bounds_per_splat);
    float* cm = copy;
    float* cq = cm + 3 * stride;
    float* cs = cq + 4 * stride;
    float* co = cs + 3 * stride;
    fs_split_kernel<T><<<_LAUNCH_ARGS_1D(K, 256)>>>(a, K, parents, children, cm, cq, cs, co,
                                                    len_factor, off_factor);
    CHECK_DEVICE_ERROR(cudaGetLastError());
    _launch_densify_copy_quant_sh_value(total, K, parents, children, a.sh_value_packed,
                                        a.sh_value_bounds, a.num_sh, a.num_sh_buffer,
                                        a.sh_value_bits, a.sh_value_bounds_per_splat);
}

}  // namespace

void frozen_split_launch(const FrozenSplitArrays& a, int64_t n, int64_t N, const int32_t* h_parents,
                         int64_t K, float* copy, int64_t stride, int32_t* d_idx, float len_factor,
                         float off_factor) {
    if (K <= 0) return;
    if (!(len_factor > 0.0f && len_factor < 1.0f && off_factor > 0.0f))
        throw std::runtime_error("frozen_split_launch: bad split factors");
    if (n + K > stride) throw std::runtime_error("frozen_split_launch: start block too small");
    const int64_t m = std::min<int64_t>(K, N - n);
    const int64_t dst0 = std::max<int64_t>(N, n + K);
    // Host lists: parents, children n + j, moved src n + j -> dst dst0 + j.
    std::vector<int32_t> h((size_t)(3 * K));
    for (int64_t j = 0; j < K; ++j) {
        h[(size_t)j] = h_parents[j];
        h[(size_t)(K + j)] = (int32_t)(n + j);
        h[(size_t)(2 * K + j)] = (int32_t)(dst0 + j);
    }
    backend::memcpy_sync(d_idx, h.data(), h.size() * sizeof(int32_t),
                         backend::MemcpyKind::HostToDevice);
    const int32_t* parents = d_idx;
    const int32_t* children = d_idx + K;  // also the moved rows' sources (n + j, j < m)
    const int32_t* mdst = d_idx + 2 * K;
    if      (a.sh_optim_bits == 32) fs_launch<float3>(a, N + K, m, children, mdst, K, parents, children, copy, stride, len_factor, off_factor);
    else if (a.sh_optim_bits == 8)  fs_launch<short3>(a, N + K, m, children, mdst, K, parents, children, copy, stride, len_factor, off_factor);
    else if (a.sh_optim_bits == 4)  fs_launch<uchar3>(a, N + K, m, children, mdst, K, parents, children, copy, stride, len_factor, off_factor);
    else throw std::runtime_error("frozen_split_launch: SH optim bits " + std::to_string(a.sh_optim_bits));
}
