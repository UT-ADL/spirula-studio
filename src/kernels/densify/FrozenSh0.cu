// Local patch (gsplat_tartu #98): --init-ply-frozen-sh0.
//
// With --init-ply-frozen, the held --init-ply rows [0, frozen_rows()) are the
// road seeds. This option keeps their SH bands 1-3 (f_rest) at zero for the
// whole run, so a seed's colour is its base colour (DC) only and does not
// change with the viewing direction. DC still trains. Free splats are not
// touched.
//
// How: the host seed rows' SH are zeroed before upload (TrainerCore), and
// after every optimizer + densify pass (next to engine_restore_frozen_rows)
// the SH value store of those rows is written back to zero:
//   - fp32 store (quantization_level 0): the rows are cleared with a memset;
//   - 8/16-bit store (quantization_level 1): one bound covers 256 splats
//     (FPBO layout) or 256 cells (per-cell layout). A bound whose cells all
//     belong to held rows gets bounds (0, 0) and code 0, which decodes to
//     exactly 0. The one bound that holds both held and free rows keeps its
//     bounds widened to include 0 (free cells are re-encoded only when the
//     bounds had to widen); its held cells get the code nearest 0, which
//     decodes to at most half a code step from 0 (16 bit: range / 131070).
// The SH Adam moments of held rows still accumulate but every update is
// overwritten, as with the held geometry.
#include <cuda_runtime.h>
#include "core/Tensor.h"
#include "core/Common.cuh"
#include "engine/Engine.h"
#include "engine/EngineState.h"
#include "backend/api/BackendRuntime.h"
#include "core/FrozenRows.h"

namespace {

// One CUDA block (256 threads) per bound b. fpbo: thread t owns row b*256+t and
// its R cells; per-cell layout: thread t owns cell b*256+t.
template <int BITS>
__global__ void frozen_sh0_kernel(uint8_t* __restrict__ packed, float2* __restrict__ bounds,
                                  int64_t n_frozen, int64_t n_rows, int K, bool fpbo,
                                  int64_t n_cells) {
    using Q = QuantizedTensor<BITS, 256>;
    const int64_t b = blockIdx.x;
    const int R = 3 * K;
    const ShQuantAddr a = sh_quant_addr((uint32_t)K, fpbo ? 0 : 256);
    const float2 old = bounds[b];
    // Does the bound hold any row that is not held?
    const int64_t first_free = fpbo ? n_frozen : n_frozen * R;  // unit: rows (fpbo) or cells
    const int64_t end = fpbo ? n_rows : n_rows * R;
    const bool any_free = (b + 1) * 256 > first_free && end > first_free;
    const float2 mm = any_free ? make_float2(fminf(old.x, 0.0f), fmaxf(old.y, 0.0f))
                               : make_float2(0.0f, 0.0f);
    const bool widened = any_free && (mm.x != old.x || mm.y != old.y);
    const int t = threadIdx.x;
    if (fpbo) {
        const int64_t i = b * 256 + t;
        const int64_t base = a.base(i);
        for (int c = 0; c < R; c++) {
            const int64_t idx = a.cell(base, c);
            if (idx >= n_cells) continue;
            if (i < n_frozen || !any_free) Q::encode_v(packed, idx, 0.0f, mm);
            else if (widened) Q::encode_v(packed, idx, Q::decode_v(packed, idx, old), mm);
        }
    } else {
        const int64_t idx = b * 256 + t;
        if (idx < n_cells) {
            if (idx / R < n_frozen || !any_free) Q::encode_v(packed, idx, 0.0f, mm);
            else if (widened) Q::encode_v(packed, idx, Q::decode_v(packed, idx, old), mm);
        }
    }
    __syncthreads();  // every thread has read `old` before it is replaced
    if (t == 0) bounds[b] = mm;
}

template <int BITS>
void run(QuantizedTensor<BITS, 256>& q, bool fpbo, int64_t n_frozen, int64_t n_rows, int K) {
    if (!q.initialized() || q.n_bounds <= 0) return;
    const int64_t R = 3 * (int64_t)K;
    int64_t nb = fpbo ? (n_frozen + 255) / 256 : (n_frozen * R + 255) / 256;
    if (nb > q.n_bounds) nb = q.n_bounds;
    if (nb <= 0) return;
    frozen_sh0_kernel<BITS><<<(unsigned)nb, 256, 0, (cudaStream_t)0>>>(
        q.packed_ptr(), q.bounds_ptr(), n_frozen, n_rows, K, fpbo, q.n_cells);
    CHECK_DEVICE_ERROR(cudaGetLastError());
}

}  // namespace

void engine_restore_frozen_sh0() {
    const int64_t n = frozen_rows();
    if (!frozen_sh0() || n <= 0) return;
    auto& w = engine().world;
    const int K = engine().num_sh;
    if (K <= 0) return;
    const int64_t rows = engine().cur_num_splats;
    if (!w.sh_value_quantize_enabled()) {
        if (w.features_sh.data_ptr() != nullptr)
            backend::memset_async(w.features_sh.data_ptr(), 0, (size_t)n * K * sizeof(float3));
        return;
    }
    run(w.features_sh_quant8, false, n, rows, K);
    run(w.features_sh_quant16, false, n, rows, K);
    run(w.features_sh_quant8_fpbo, true, n, rows, K);
    run(w.features_sh_quant16_fpbo, true, n, rows, K);
}
