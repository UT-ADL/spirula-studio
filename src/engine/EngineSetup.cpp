// Engine setup entrypoints: copy splat/camera/GT inputs to device-resident pool.

#include "engine/Engine.h"
#include "engine/EngineCommon.h"
#include "engine/EngineInternal.h"
#include "engine/EngineState.h"
#include "core/FrozenRows.h"
#include "core/RoadRows.h"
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

static size_t _frozen_bytes(int64_t n) {
    return (size_t)n * (sizeof(float3) + sizeof(float4) + sizeof(float3) + sizeof(float));
}

// Copies rows [0, n) of the four geometry arrays to (to_copy) or from the block.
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
        c += bytes;
    }
}

void engine_freeze_rows(int64_t n) {
    if (g_frozen_copy) {
        backend::device_free(g_frozen_copy);
        g_frozen_copy = nullptr;
    }
    frozen_rows() = 0;
    if (n <= 0) return;
    if (!engine().world.initialized || n > engine().cur_num_splats)
        throw std::runtime_error("engine_freeze_rows: " + std::to_string(n) +
                                 " rows asked, the splat store holds " +
                                 std::to_string(engine().cur_num_splats));
    g_frozen_copy = backend::device_malloc(_frozen_bytes(n));
    if (!g_frozen_copy) backend::throw_out_of_memory(_frozen_bytes(n), "frozen init_ply rows");
    _frozen_transfer(n, /*to_copy=*/true);
    frozen_rows() = n;
}

void engine_restore_frozen_rows() {
    if (frozen_rows() > 0 && g_frozen_copy)
        _frozen_transfer(frozen_rows(), /*to_copy=*/false);
}

// Local patch (gsplat_tartu #87): road flags and stored geometry, sized for
// the whole splat store (max_num_splats; the store is never reallocated).
void engine_road_rows(int64_t n, float min_scale) {
    RoadRows& r = road_rows();
    for (void* p : {(void*)r.flag, (void*)r.means, (void*)r.quats, (void*)r.scales, (void*)r.opacs})
        if (p) backend::device_free(p);
    r = RoadRows{};
    if (n <= 0) return;
    auto& e = engine();
    if (!e.world.initialized || n > e.cur_num_splats)
        throw std::runtime_error("engine_road_rows: " + std::to_string(n) +
                                 " rows asked, the splat store holds " +
                                 std::to_string(e.cur_num_splats));
    const int64_t cap = e.max_num_splats;
    auto alloc = [&](size_t bytes) {
        void* p = backend::device_malloc(bytes);
        if (!p) backend::throw_out_of_memory(bytes, "road rows");
        return p;
    };
    RoadRows t;
    t.cap = cap;
    t.flag = (uint8_t*)alloc((size_t)cap);
    t.means = (float*)alloc((size_t)cap * 3 * sizeof(float));
    t.quats = (float*)alloc((size_t)cap * 4 * sizeof(float));
    t.scales = (float*)alloc((size_t)cap * 3 * sizeof(float));
    t.opacs = (float*)alloc((size_t)cap * sizeof(float));
    t.min_log_scale = min_scale > 0.0f ? std::log(min_scale) : -1e30f;
    backend::memset_sync(t.flag, 0, (size_t)cap);
    backend::memset_sync(t.flag, 1, (size_t)n);
    using K = backend::MemcpyKind;
    backend::memcpy_sync(t.means, e.world.means.data_ptr(), (size_t)n * 12, K::DeviceToDevice);
    backend::memcpy_sync(t.quats, e.world.quats.data_ptr(), (size_t)n * 16, K::DeviceToDevice);
    backend::memcpy_sync(t.scales, e.world.scales.data_ptr(), (size_t)n * 12, K::DeviceToDevice);
    backend::memcpy_sync(t.opacs, e.world.opacities.data_ptr(), (size_t)n * 4, K::DeviceToDevice);
    r = t;
}

void engine_restore_road_rows() {
    const RoadRows& r = road_rows();
    if (!r.flag) return;
    auto& w = engine().world;
    road_rows_restore(engine().cur_num_splats, r, w.means.data_ptr(), w.quats.data_ptr(),
                      w.scales.data_ptr(), w.opacities.data_ptr());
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
