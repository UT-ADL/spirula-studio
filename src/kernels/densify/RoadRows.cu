// RoadRows.cu -- local patch (gsplat_tartu #87), see core/RoadRows.h.

#include "kernels/densify/DensifyInternal.cuh"
#include "core/RoadRows.h"

#include <vector>

__global__ void road_rows_restore_kernel(
    int64_t n, RoadRows r,
    float3* __restrict__ means, float4* __restrict__ quats,
    float3* __restrict__ scales, float* __restrict__ opacs
) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (idx >= n || !r.flag[idx])
        return;
    means[idx] = make_float3(r.means[3*idx], r.means[3*idx+1], r.means[3*idx+2]);
    quats[idx] = make_float4(r.quats[4*idx], r.quats[4*idx+1], r.quats[4*idx+2], r.quats[4*idx+3]);
    scales[idx] = make_float3(r.scales[3*idx], r.scales[3*idx+1], r.scales[3*idx+2]);
    opacs[idx] = r.opacs[idx];
}

void road_rows_restore(int64_t n, const RoadRows& r, void* means, void* quats,
                       void* scales, void* opacs) {
    if (n <= 0 || !r.flag) return;
    road_rows_restore_kernel<<<_LAUNCH_ARGS_1D(n, 256)>>>(
        n, r, (float3*)means, (float4*)quats, (float3*)scales, (float*)opacs);
    CHECK_DEVICE_ERROR(cudaGetLastError());
}

int64_t road_rows_count(int64_t n, const RoadRows& r) {
    if (n <= 0 || !r.flag) return 0;
    std::vector<uint8_t> h((size_t)n);
    cudaMemcpy(h.data(), r.flag, (size_t)n, cudaMemcpyDeviceToHost);
    int64_t c = 0;
    for (uint8_t f : h) c += f ? 1 : 0;
    return c;
}
