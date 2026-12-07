#pragma once

// Local patch (gsplat_tartu #98 DR1): the arrays a held split touches, as raw
// pointers, and the kernel launcher (kernels/densify/FrozenSplit.cu). Kept out
// of Engine.h's include set: FrozenSplit.cu includes the densify headers, which
// cannot be included next to the projection headers Engine.h pulls in.
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include "core/NonShQuantState.h"

struct FrozenSplitArrays {
    float3* means = nullptr; float4* quats = nullptr; float3* scales = nullptr; float* opacs = nullptr;
    float3* features_dc = nullptr; float3* features_sh = nullptr;
    float3* g1_means = nullptr; float3* g2_means = nullptr; float4* g1_quats = nullptr; float4* g2_quats = nullptr;
    float3* g1_scales = nullptr; float3* g2_scales = nullptr; float* g1_opacs = nullptr; float* g2_opacs = nullptr;
    float3* g1_features_dc = nullptr; float3* g2_features_dc = nullptr;
    void* g1_features_sh = nullptr; void* g2_features_sh = nullptr;
    int sh_optim_bits = 32; int num_sh = 0; const float4* sh_quant_bounds = nullptr; bool sh_bounds_per_splat = false;
    uint8_t* sh_value_packed = nullptr; float2* sh_value_bounds = nullptr; int sh_value_bits = 32;
    bool sh_value_bounds_per_splat = false; int num_sh_buffer = 0;
    NonShQuantState non_sh;
    float2* accum = nullptr; int32_t* bias_steps = nullptr; uint32_t* visit = nullptr; float* max_weight = nullptr;
    float4* projective_state = nullptr; float* projective_information = nullptr;
};

// The kernels (copy = start block, `stride` rows per array; d_idx = device room
// for 3 x parents.size() int32).
void frozen_split_launch(const FrozenSplitArrays& a, int64_t n, int64_t N, const int32_t* h_parents,
                         int64_t K, float* copy, int64_t stride, int32_t* d_idx, float len_factor,
                         float off_factor);
