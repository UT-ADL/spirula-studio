// Engine setup entrypoints: copy splat/camera/GT inputs to device-resident pool.

#include "engine/Engine.h"
#include "engine/EngineCommon.h"
#include "engine/EngineInternal.h"
#include "engine/EngineState.h"
#include "core/FrozenRows.h"
#include "core/FrozenSplitFloor.h"  // local patch (gsplat_tartu #166)

#include <algorithm>  // local patch (gsplat_tartu #98 DR1)
#include <cmath>
#include <stdexcept>


void set_data_3dgs(
    int64_t num_splats,
    TorchTensorView means,
    TorchTensorView quats,
    TorchTensorView scales,
    TorchTensorView opacities,
    TorchTensorView features_dc,
    TorchTensorView features_sh,
    int sb_lobes
) {
    ++engine().stochastic.revision;
    int64_t max_num_splats = std::get<2>(means)[0];
    if (std::get<2>(quats)[0] != max_num_splats ||
        std::get<2>(scales)[0] != max_num_splats ||
        std::get<2>(opacities)[0] != max_num_splats ||
        std::get<2>(features_dc)[0] != max_num_splats ||
        std::get<2>(features_sh)[0] != max_num_splats)
        throw std::runtime_error("setData3DGS: max_num_splats mismatch across splat tensors");
    if (max_num_splats < num_splats)
        throw std::runtime_error("setData3DGS: tensor size smaller than num_splats");

    engine().cur_num_splats = num_splats;
    engine().max_num_splats = max_num_splats;
    DevicePool::global().set_splat_counts(engine().cur_num_splats, engine().max_num_splats);

    auto sh_shape = std::get<2>(features_sh);
    engine().num_sh = (sh_shape.size() >= 2) ? (int)sh_shape[1] : 0;
    if (sb_lobes < 0 || 2 * sb_lobes > engine().num_sh)
        throw std::runtime_error("setData3DGS: a features_sh row of " +
                                 std::to_string(engine().num_sh) +
                                 " coefficients cannot hold " +
                                 std::to_string(sb_lobes) + " lobes");
    engine().sb_lobes = sb_lobes;

    // Splats are set once and persist on device; subsequent calls are no-ops.
    if (engine().world.initialized) return;

    engine().world.means       = _hv_to_dv<float3>(PoolSlot::WorldMeans, means);
    engine().world.quats       = _hv_to_dv<float4>(PoolSlot::WorldQuats, quats);
    engine().world.scales      = _hv_to_dv<float3>(PoolSlot::WorldScales, scales);
    engine().world.opacities   = _hv_to_dv<float>(PoolSlot::WorldOpacities, opacities);
    engine().world.features_dc = _hv_to_dv<float3>(PoolSlot::WorldFeaturesDc, features_dc);
    engine().world.features_sh = _hv_to_dt2d<float3>(PoolSlot::WorldFeaturesSh, features_sh);
    engine().world.features_sh_seeded = false;
    if (const float* h = (const float*)std::get<0>(features_sh);
        h && !backend::is_device_pointer(h)) {
        const int64_t n = max_num_splats * 3 * (int64_t)engine().num_sh;
        for (int64_t i = 0; i < n && !engine().world.features_sh_seeded; i++)
            engine().world.features_sh_seeded = h[i] != 0.0f;
    }

    engine().world.initialized = true;
}



// Local patch (gsplat_tartu #87). One device block holding the frozen rows'
// means, quats, scales and opacities, in that order.
static void* g_frozen_copy = nullptr;
// Local patch (gsplat_tartu #98): in-plane freedom of the held rows.
static bool g_frozen_inplane = false;
static float g_frozen_slide = 0.0f;
// Local patch (gsplat_tartu #98 DR1): rows per array in the block (= n unless
// --init-ply-frozen-split reserved room for the held cap), the split settings
// and a device scratch of 3 x cap int32 for the split index lists.
static int64_t g_frozen_stride = 0;
static FrozenSplitSettings g_split;
static int32_t* g_split_idx = nullptr;
// Local patch (gsplat_tartu #166): per held row log(2 x max(min_width, floor)); empty = off.
static std::vector<float> g_split_floor_log;

static size_t _frozen_bytes(int64_t n) {
    return (size_t)n * (sizeof(float3) + sizeof(float4) + sizeof(float3) + sizeof(float));
}

// Copies rows [0, n) of the four geometry arrays to (to_copy) or from the block
// (array k starts at k's offset for g_frozen_stride rows).
static void _frozen_transfer(int64_t n, bool to_copy) {
    auto& w = engine().world;
    char* c = (char*)g_frozen_copy;
    void* arr[4] = {w.means.data_ptr(), w.quats.data_ptr(), w.scales.data_ptr(),
                    w.opacities.data_ptr()};
    const size_t row[4] = {sizeof(float3), sizeof(float4), sizeof(float3), sizeof(float)};
    for (int k = 0; k < 4; k++) {
        const size_t bytes = (size_t)n * row[k];
        if (to_copy)
            backend::memcpy_async(c, arr[k], bytes, backend::MemcpyKind::DeviceToDevice);
        else
            backend::memcpy_async(arr[k], c, bytes, backend::MemcpyKind::DeviceToDevice);
        c += (size_t)g_frozen_stride * row[k];
    }
}

void engine_freeze_rows(int64_t n) {
    if (g_frozen_copy) {
        backend::device_free(g_frozen_copy);
        g_frozen_copy = nullptr;
    }
    frozen_rows() = 0;
    g_frozen_inplane = false;  // local patch (gsplat_tartu #98)
    g_frozen_slide = 0.0f;
    g_frozen_stride = 0;       // local patch (gsplat_tartu #98 DR1)
    g_split = FrozenSplitSettings{};
    g_split_floor_log.clear();  // local patch (gsplat_tartu #166)
    if (g_split_idx) {
        backend::device_free(g_split_idx);
        g_split_idx = nullptr;
    }
    if (n <= 0) return;
    if (!engine().world.initialized || n > engine().cur_num_splats)
        throw std::runtime_error("engine_freeze_rows: " + std::to_string(n) +
                                 " rows asked, the splat store holds " +
                                 std::to_string(engine().cur_num_splats));
    g_frozen_copy = backend::device_malloc(_frozen_bytes(n));
    if (!g_frozen_copy) backend::throw_out_of_memory(_frozen_bytes(n), "frozen init_ply rows");
    g_frozen_stride = n;
    _frozen_transfer(n, /*to_copy=*/true);
    frozen_rows() = n;
}

void engine_set_frozen_inplane(bool on, float slide) {
    if (on && !(frozen_rows() > 0 && g_frozen_copy))
        throw std::runtime_error("engine_set_frozen_inplane: no held rows");
    if (on && !(slide >= 0.0f))
        throw std::runtime_error("engine_set_frozen_inplane: slide must be >= 0");
    g_frozen_inplane = on;
    g_frozen_slide = on ? slide : 0.0f;
}

void engine_restore_frozen_rows() {
    if (!(frozen_rows() > 0 && g_frozen_copy)) return;
    if (g_frozen_inplane) {  // local patch (gsplat_tartu #98)
        auto& w = engine().world;
        frozen_inplane_restore(frozen_rows(), g_frozen_stride, g_frozen_copy, w.means.data_ptr(),
                               w.quats.data_ptr(), w.scales.data_ptr(), w.opacities.data_ptr(),
                               g_frozen_slide, logf(0.7f), logf(4.0f));
        return;
    }
    _frozen_transfer(frozen_rows(), /*to_copy=*/false);
}

// Local patch (gsplat_tartu #98 DR1): --init-ply-frozen-split.
void engine_set_frozen_split(bool on, float min_width, int until, int64_t cap, float top_fraction) {
    if (!on) {
        g_split = FrozenSplitSettings{};
        g_split_floor_log.clear();  // local patch (gsplat_tartu #166)
        return;
    }
    const int64_t n = frozen_rows();
    if (!(n > 0 && g_frozen_copy && g_frozen_inplane))
        throw std::runtime_error("engine_set_frozen_split: needs held rows with in-plane freedom");
    if (cap < n || cap > engine().max_num_splats)
        throw std::runtime_error("engine_set_frozen_split: cap " + std::to_string(cap) +
                                 " must lie between the held rows " + std::to_string(n) +
                                 " and the splat store " + std::to_string(engine().max_num_splats));
    if (!(min_width > 0.0f) || !(top_fraction >= 0.0f && top_fraction <= 1.0f))
        throw std::runtime_error("engine_set_frozen_split: need min_width > 0, 0 <= top_fraction <= 1");
    if (cap > g_frozen_stride) {  // move the four arrays to a block with room for cap rows
        void* block = backend::device_malloc(_frozen_bytes(cap));
        if (!block) backend::throw_out_of_memory(_frozen_bytes(cap), "frozen split start rows");
        const size_t row[4] = {sizeof(float3), sizeof(float4), sizeof(float3), sizeof(float)};
        char* src = (char*)g_frozen_copy;
        char* dst = (char*)block;
        for (int k = 0; k < 4; k++) {
            backend::memcpy_async(dst, src, (size_t)n * row[k], backend::MemcpyKind::DeviceToDevice);
            src += (size_t)g_frozen_stride * row[k];
            dst += (size_t)cap * row[k];
        }
        backend::device_synchronize();
        backend::device_free(g_frozen_copy);
        g_frozen_copy = block;
        g_frozen_stride = cap;
    }
    if (!g_split_idx) {
        g_split_idx = (int32_t*)backend::device_malloc((size_t)3 * cap * sizeof(int32_t));
        if (!g_split_idx) backend::throw_out_of_memory((size_t)3 * cap * sizeof(int32_t), "frozen split indices");
    }
    g_split.on = true;
    g_split.min_width = min_width;
    g_split.until = until;
    g_split.cap = cap;
    g_split.top_fraction = top_fraction;
}

const FrozenSplitSettings& frozen_split_settings() { return g_split; }

// roaddyn2: device pointer to the start log-scales (float3 per held row) in the start block.
const float3* frozen_start_scales() {
    if (!g_frozen_copy || g_frozen_stride <= 0) return nullptr;
    return (const float3*)((const char*)g_frozen_copy +
                           (size_t)g_frozen_stride * (sizeof(float3) + sizeof(float4)));
}

int64_t frozen_split_free_cap(int64_t max_rows) {
    if (!g_split.on) return max_rows;
    return max_rows - std::max<int64_t>(0, g_split.cap - frozen_rows());
}

int64_t engine_frozen_split(const FrozenSplitArrays& a, int64_t N, const std::vector<int32_t>& parents) {
    const int64_t K = (int64_t)parents.size();
    const int64_t n = frozen_rows();
    if (K == 0 || !g_split.on) return 0;
    if (n + K > g_split.cap || N + K > engine().max_num_splats || K > n)
        throw std::runtime_error("engine_frozen_split: " + std::to_string(K) + " splits do not fit");
    frozen_split_launch(a, n, N, parents.data(), K, (float*)g_frozen_copy, g_frozen_stride,
                        g_split_idx, g_split.len_factor, g_split.off_factor);
    frozen_split_floor::inherit(g_split_floor_log, n, parents);  // local patch (gsplat_tartu #166)
    frozen_rows() = n + K;
    return K;
}

// Local patch (gsplat_tartu #166): --frozen-split-floor.
void engine_set_frozen_split_floor(const std::vector<float>& floors) {
    if (!g_split.on) throw std::runtime_error("engine_set_frozen_split_floor: held split is off");
    if ((int64_t)floors.size() != frozen_rows())
        throw std::runtime_error("engine_set_frozen_split_floor: " + std::to_string(floors.size()) +
                                 " floors for " + std::to_string(frozen_rows()) + " held rows");
    g_split_floor_log = frozen_split_floor::log_limits(floors, g_split.min_width);
    g_split_floor_log.reserve((size_t)g_split.cap);
}

const std::vector<float>& frozen_split_floor_log() { return g_split_floor_log; }

int64_t& frozen_split_floor_last_floored() {
    static int64_t v = 0;
    return v;
}

void engine_set_region(TorchTensorView program, TorchTensorView field_bvh,
                       TorchTensorView field_seeds, TorchTensorView camera_bvh,
                       TorchTensorView camera_seeds, TorchTensorView pattern,
                       float outside_weight, float outside_opacity_decay) {
    auto& r = engine().region;
    r = EngineState::Region{};
    if (std::get<0>(program) == 0) return;
    // [n, 6, 4] floats arrive as float4 rows.
    auto as_float4 = [](TorchTensorView tv) {
        if (std::get<0>(tv) == 0) return tv;
        int64_t n = 1;
        for (int64_t d : std::get<2>(tv)) n *= d;
        return TorchTensorView(std::get<0>(tv), 4, {n / 4, 4});
    };
    r.program = _hv_to_dv<float4>(PoolSlot::EngRegionProgram, as_float4(program));
    r.field_bvh = _hv_to_dv<float4>(PoolSlot::EngRegionFieldBvh, as_float4(field_bvh));
    r.field_seeds = _hv_to_dv<float4>(PoolSlot::EngRegionFieldSeeds, as_float4(field_seeds));
    r.camera_bvh = _hv_to_dv<float4>(PoolSlot::EngRegionCameraBvh, as_float4(camera_bvh));
    r.camera_seeds = _hv_to_dv<float4>(PoolSlot::EngRegionCameraSeeds, as_float4(camera_seeds));
    r.pattern = _hv_to_dv<float4>(PoolSlot::EngRegionPattern, as_float4(pattern));
    r.outside = outside_weight;
    r.opacity_decay = outside_opacity_decay;
}

void set_camera_params(
    int width,
    int height,
    std::string camera_model,
    std::string distortion,
    TorchTensorView viewmats,
    TorchTensorView intrins,
    TorchTensorView dist_coeffs
) {
    engine().camera.width = width;
    engine().camera.height = height;
    engine().camera.model = cmt(camera_model);
    engine().camera.model_str = camera_model;
    engine().camera.distortion = cdt(distortion);
    engine().camera.distortion_str = distortion;
    engine().camera.num = std::get<2>(viewmats)[0];

    if (std::get<2>(intrins)[0] != engine().camera.num ||
        std::get<2>(dist_coeffs)[0] != engine().camera.num)
        throw std::runtime_error("setCameraParams: num_cameras mismatch");

    // viewmats: PyTorch shape [C, 4, 4] -> treat as DeviceTensor2D<float4> [C, 4]
    int64_t C = std::get<2>(viewmats)[0];
    {
        uint64_t src_ptr = std::get<0>(viewmats);
        float4* ptr;
        if (_is_device_ptr((void*)src_ptr)) {
            ptr = (float4*)src_ptr;
        } else {
            ptr = DevicePool::global().acquire<float4>(PoolSlot::CamViewmats, (size_t)(C * 4));
            backend::memcpy_sync(ptr, (void*)src_ptr, C * 4 * sizeof(float4), backend::MemcpyKind::HostToDevice);
        }
        TorchTensorView dv_tv((uint64_t)ptr, 4, {C, 4LL, 4LL});
        engine().camera.viewmats = DeviceTensor2D<float4>(dv_tv);
    }
    engine().camera.intrins     = _hv_to_dv<float4>(PoolSlot::CamIntrins, intrins);
    engine().camera.dist_coeffs = _hv_to_dt2d<float>(PoolSlot::CamDistCoeffs, dist_coeffs);
}


// An 8-bit image the loss can read as it is stays 8-bit on the device, a
// quarter of the float copy. A device source is copied too: the data
// manager may reuse its buffer for the next batch while this one trains.
static TorchTensorView _upload_gt_rgb(const TorchTensorView& src) {
    const uint64_t ptr = std::get<0>(src);
    if (ptr == 0) return TorchTensorView();
    if (std::get<1>(src) != 1 || engine().color_space.image_enabled)
        return _dt3d_tv(_hv_to_dt3d_gt<float3>(src, PoolSlot::GtRgb, "rgb"));
    size_t n = 1;
    for (int64_t d : std::get<2>(src)) n *= (size_t)d;
    uint8_t* dst = DevicePool::global().acquire<uint8_t>(PoolSlot::GtRgb, n);
    backend::memcpy_sync(dst, (const void*)ptr, n, backend::MemcpyKind::Auto);
    return TorchTensorView((uint64_t)dst, 1, std::get<2>(src));
}

void set_training_data(
    TorchTensorView gt_rgb,
    TorchTensorView gt_depth,
    TorchTensorView gt_normal,
    TorchTensorView gt_alpha,
    bool input_depth_is_ray_depth
) {
    StepTimingScope timing(StepPart::Loading, StepScale::Pixels);
    engine().gt.rgb    = _upload_gt_rgb(gt_rgb);
    engine().gt.depth  = _hv_to_dt3d_gt<float>(gt_depth,   PoolSlot::GtDepth,  "depth");
    engine().gt.normal = _hv_to_dt3d_gt<float3>(gt_normal, PoolSlot::GtNormal, "normal");
    // gt_alpha: uint8 mask (0=ignore, 1=keep, 2=segment). Drives has_mask.
    engine().gt.alpha  = _hv_to_dt3d<uint8_t>(PoolSlot::GtAlpha, gt_alpha);
    engine().gt.has_gt    = (std::get<0>(gt_rgb) != 0);
    engine().gt.has_mask  = (std::get<0>(gt_alpha) != 0);

    // Linear (z) depth -> ray depth, in place on the GPU buffer, before the
    // depth bilateral grid / loss consume it. The rasterizer renders ray
    // depth, so linear supervision depth must be converted to match. Uses the
    // current camera intrinsics (set by set_camera_params just before this),
    // rescaled inside the kernel to the depth map resolution.
    if (!input_depth_is_ray_depth && engine().gt.depth.data_ptr() != nullptr) {
        linear_depth_to_ray_depth_inplace(
            engine().camera.model_str,
        engine().camera.distortion_str,
            _dv_tv(engine().camera.intrins),
            _dt2d_tv(engine().camera.dist_coeffs),
            engine().camera.width, engine().camera.height,
            engine().gt.depth
        );
    }

    // Apply image-side color space conversion (linear / wide-gamut -> sRGB)
    // in place on the freshly uploaded GT. No-op when no image color space
    // was configured.
    _engine_color_space_apply_to_gt();
}
