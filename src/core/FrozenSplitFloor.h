// Local patch (gsplat_tartu #166, --frozen-split-floor): a split floor per held row.
//
// The held split (--init-ply-frozen-split, gsplat_tartu #98 DR1) lets a held row split
// while its smaller in-plane size (and that of its start row) is above 2 x the one
// global --frozen-split-min-width. With --frozen-split-floor <file> each held row also
// has its own floor (metres of the dataset frame, one float32 per PLY row, file order):
// the row splits only while both sizes are above 2 x max(global, own floor). A split
// child inherits its parent's floor. A floor of 0 = the global rule; a floor above half
// the start width = the row never splits. The per-step count of splits (held cap, store,
// max_split_fraction, top fraction) is not touched: rows that may not split are simply
// not candidates, so the same count goes to the rows that may.
//
// Host-only helpers, templated on the 3-vector type so that a plain C++ test can use
// them without CUDA (tools/tartu/frozen_split_floor_test.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace frozen_split_floor {

// The middle log-scale = the smaller in-plane size (the thin one is the smallest).
template <class V3>
inline float mid_of(const V3& v) {
    return std::max(std::min(v.x, v.y), std::min(std::max(v.x, v.y), v.z));
}

// Per-row log threshold log(2 x max(global, floor)) from floors in training units.
// Empty floors -> empty result (no per-row rule).
inline std::vector<float> log_limits(const std::vector<float>& floors, float min_width) {
    std::vector<float> out(floors.size());
    for (size_t i = 0; i < floors.size(); ++i)
        out[i] = std::log(2.0f * std::max(min_width, floors[i]));
    return out;
}

// The candidate rows and the chosen parents of one refine step, as the #98 DR1 selection
// (_frozen_split_select in EngineDensify.cpp) with one more test: with row_log (one entry
// per held row) a row is a candidate only while both its sizes are above its own limit.
// w: draw weights of rows [0, n) at least; sc / sc0: current and start log-scales of the
// held rows; bar: the weight bar (0 in the relaxed rule); room: the most splits allowed
// this step. Returns the parents, highest weight first (ties: lower row first).
// *cand_out = candidates; *floored_out = rows that pass the global rule but not their own.
template <class V3>
inline std::vector<int32_t> pick(const std::vector<float>& w, const std::vector<V3>& sc,
                                 const std::vector<V3>& sc0, int64_t n, float bar, float min_log,
                                 const std::vector<float>* row_log, int64_t room,
                                 int64_t* cand_out, int64_t* floored_out,
                                 float* lowest_out = nullptr) {
    std::vector<std::pair<float, int32_t>> cand;
    int64_t floored = 0;
    const bool per_row = row_log && !row_log->empty();
    if (per_row && (int64_t)row_log->size() < n)
        throw std::runtime_error("frozen split floor: " + std::to_string(row_log->size()) +
                                 " floors for " + std::to_string(n) + " held rows");
    for (int64_t i = 0; i < n; ++i) {
        const float wi = w[(size_t)i];
        if (!(std::isfinite(wi) && wi > 0.0f && wi >= bar)) continue;
        const float mid = mid_of(sc[(size_t)i]);
        if (!(mid > min_log)) continue;
        const float mid0 = mid_of(sc0[(size_t)i]);
        if (!(mid0 > min_log)) continue;
        if (per_row) {
            const float lim = (*row_log)[(size_t)i];
            if (!(mid > lim && mid0 > lim)) { ++floored; continue; }
        }
        cand.push_back({wi, (int32_t)i});
    }
    *cand_out = (int64_t)cand.size();
    if (floored_out) *floored_out = floored;
    std::vector<int32_t> out;
    const int64_t K = std::max<int64_t>(0, std::min<int64_t>(room, (int64_t)cand.size()));
    if (K == 0) return out;
    std::partial_sort(cand.begin(), cand.begin() + K, cand.end(),
                      [](const auto& x, const auto& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
    out.reserve((size_t)K);
    for (int64_t j = 0; j < K; ++j) out.push_back(cand[(size_t)j].second);
    if (lowest_out) *lowest_out = cand[(size_t)(K - 1)].first;
    return out;
}

// After a split of n held rows with these parents: child B of parents[j] is row n + j and
// takes the parent's entry (child A keeps row parents[j] and its entry).
inline void inherit(std::vector<float>& row_vals, int64_t n, const std::vector<int32_t>& parents) {
    if (row_vals.empty()) return;
    if ((int64_t)row_vals.size() != n)
        throw std::runtime_error("frozen split floor: " + std::to_string(row_vals.size()) +
                                 " floors for " + std::to_string(n) + " held rows before a split");
    row_vals.reserve(row_vals.size() + parents.size());
    for (int32_t p : parents) row_vals.push_back(row_vals[(size_t)p]);
}

// Reads the floor file: raw little-endian float32, one per held row (no header).
inline std::vector<float> read_file(const std::string& path, int64_t rows) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("--frozen-split-floor: cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (bytes != (long)(rows * (int64_t)sizeof(float))) {
        std::fclose(f);
        throw std::runtime_error("--frozen-split-floor: " + path + " holds " + std::to_string(bytes) +
                                 " bytes, the PLY has " + std::to_string(rows) +
                                 " held rows (want one float32 each)");
    }
    std::vector<float> v((size_t)rows);
    const size_t got = std::fread(v.data(), sizeof(float), (size_t)rows, f);
    std::fclose(f);
    if ((int64_t)got != rows) throw std::runtime_error("--frozen-split-floor: short read of " + path);
    for (float x : v)
        if (!(std::isfinite(x) && x >= 0.0f))
            throw std::runtime_error("--frozen-split-floor: values must be finite and >= 0 (m)");
    return v;
}

}  // namespace frozen_split_floor
