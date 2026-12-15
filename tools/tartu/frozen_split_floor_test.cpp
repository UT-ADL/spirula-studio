// Test of the held split floor per row (gsplat_tartu #166, src/core/FrozenSplitFloor.h).
// Plain C++ (no CUDA, no GPU):  g++ -std=c++17 -O2 -I src tools/tartu/frozen_split_floor_test.cpp && ./a.out
// 1. Without floors the selection is the pin's (1bb22b67 / i150-road-slab-sh0 8d8afc61 _frozen_split_select,
//    candidate loop and choice copied below verbatim): same parents in the same order, same candidate count and
//    lowest weight, on random inputs (NaN / zero / negative weights, random sizes, bars and room).
// 2. With floors (half the rows "pavement / grass", floor 1000 m): no such row is chosen; the count is
//    min(room, candidates that may split), so it equals the pin's count whenever those candidates fill the room.
// 3. A model of a whole run (start rows 0.2 m pitch, sigma 0.14 m, min width 0.02 m, top 1.5 % per refine step,
//    cap = half of 16 x the rows; children: long size x 0.6, floor inherited): the held count after every step is
//    the same with and without floors, no row descended from a no-split row ever splits, and the split rows'
//    count per class is printed.
// Prints PASS / FAIL lines; exit 1 on a failure.
#include "core/FrozenSplitFloor.h"

#include <cmath>
#include <cstdio>
#include <random>

struct V3 { float x, y, z; };

// ---- the pin's selection (verbatim from 8d8afc61 src/engine/EngineDensify.cpp, after the bar and the copies) ----
static std::vector<int32_t> pin_pick(const std::vector<float>& w, const std::vector<V3>& sc, const std::vector<V3>& sc0,
                                     int64_t n, float bar, float min_log, int64_t room, bool relaxed,
                                     float* bar_out, int64_t* cand_out) {
    std::vector<int32_t> out;
    auto mid_of = [](const V3& v) {
        // the middle log-scale = the smaller in-plane size (the thin one is the smallest)
        return std::max(std::min(v.x, v.y), std::min(std::max(v.x, v.y), v.z));
    };
    std::vector<std::pair<float, int32_t>> cand;
    for (int64_t i = 0; i < n; ++i) {
        const float wi = w[(size_t)i];
        if (!(std::isfinite(wi) && wi > 0.0f && wi >= bar)) continue;
        const float mid = mid_of(sc[(size_t)i]);
        if (!(mid > min_log)) continue;
        if (!(mid_of(sc0[(size_t)i]) > min_log)) continue;
        cand.push_back({wi, (int32_t)i});
    }
    *cand_out = (int64_t)cand.size();
    const int64_t K = std::max<int64_t>(0, std::min<int64_t>(room, (int64_t)cand.size()));
    if (K == 0) return out;
    std::partial_sort(cand.begin(), cand.begin() + K, cand.end(),
                      [](const auto& x, const auto& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
    out.reserve((size_t)K);
    for (int64_t j = 0; j < K; ++j) out.push_back(cand[(size_t)j].second);
    if (relaxed) *bar_out = cand[(size_t)(K - 1)].first;
    return out;
}

// the patched path as EngineDensify.cpp calls it
static std::vector<int32_t> new_pick(const std::vector<float>& w, const std::vector<V3>& sc, const std::vector<V3>& sc0,
                                     int64_t n, float bar, float min_log, const std::vector<float>& row_log,
                                     int64_t room, bool relaxed, float* bar_out, int64_t* cand_out, int64_t* floored) {
    float lowest = INFINITY;
    std::vector<int32_t> out = frozen_split_floor::pick(w, sc, sc0, n, bar, min_log, &row_log, room, cand_out,
                                                        floored, &lowest);
    if (relaxed && !out.empty()) *bar_out = lowest;
    return out;
}

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++fails;
}

int main() {
    std::mt19937 rng(166);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    const float min_w = 0.02f, min_log = std::log(2.0f * min_w);
    auto rand_scale = [&](V3& v) {  // log-scales around the start sizes (1 cm .. 30 cm), thin axis 5 mm
        v.x = std::log(0.01f + 0.29f * U(rng)); v.y = std::log(0.01f + 0.29f * U(rng)); v.z = std::log(0.005f);
        if (U(rng) < 0.3f) std::swap(v.x, v.z);
    };
    // ---- 1. no floors = the pin ----
    int same = 0, trials = 20000; long long picked = 0;
    for (int t = 0; t < trials; ++t) {
        const int64_t n = 1 + (int64_t)(U(rng) * 400);
        std::vector<float> w((size_t)n); std::vector<V3> sc((size_t)n), sc0((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            const float r = U(rng);
            w[(size_t)i] = r < 0.05f ? NAN : r < 0.15f ? 0.0f : r < 0.2f ? -r : (U(rng) < 0.2f ? 0.5f : U(rng));  // ties too
            rand_scale(sc[(size_t)i]); rand_scale(sc0[(size_t)i]);
        }
        const bool relaxed = U(rng) < 0.5f;
        const float bar = relaxed ? 0.0f : U(rng);
        const int64_t room = (int64_t)(U(rng) * n) - 3;   // also <= 0
        float b0 = INFINITY, b1 = INFINITY; int64_t c0 = 0, c1 = 0, fl = -1;
        auto a = pin_pick(w, sc, sc0, n, bar, min_log, room, relaxed, &b0, &c0);
        auto b = new_pick(w, sc, sc0, n, bar, min_log, std::vector<float>(), room, relaxed, &b1, &c1, &fl);
        same += (a == b && c0 == c1 && ((std::isinf(b0) && std::isinf(b1)) || b0 == b1) && fl == 0);
        picked += (long long)a.size();
    }
    std::printf("1. %d / %d random selections equal to the pin's (parents, order, candidates, bar); %lld parents in all\n",
                same, trials, picked);
    check(same == trials, "no floors: the selection is the pin's on every random input");

    // ---- 2. floors on half the rows ----
    int ok_class = 0, ok_count = 0, ok_total = 0, full = 0;
    for (int t = 0; t < trials; ++t) {
        const int64_t n = 2 + (int64_t)(U(rng) * 400);
        std::vector<float> w((size_t)n), floors((size_t)n); std::vector<V3> sc((size_t)n), sc0((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            w[(size_t)i] = U(rng) < 0.1f ? 0.0f : U(rng);
            rand_scale(sc[(size_t)i]); sc0[(size_t)i] = sc[(size_t)i];
            floors[(size_t)i] = (i % 2) ? 1000.0f : 0.0f;   // odd rows: pavement / grass
        }
        const std::vector<float> lg = frozen_split_floor::log_limits(floors, min_w);
        const int64_t room = 1 + (int64_t)(U(rng) * n / 4);
        float b0 = INFINITY, b1 = INFINITY; int64_t c0 = 0, c1 = 0, fl = 0;
        auto a = pin_pick(w, sc, sc0, n, 0.0f, min_log, room, true, &b0, &c0);
        auto b = new_pick(w, sc, sc0, n, 0.0f, min_log, lg, room, true, &b1, &c1, &fl);
        bool cls = true;
        for (int32_t p : b) cls &= (p % 2 == 0);
        ok_class += cls;
        ok_count += ((int64_t)b.size() == std::min<int64_t>(room, c1) && c1 + fl == c0);
        if (c1 >= room) { ++full; ok_total += (b.size() == a.size()); }
    }
    std::printf("2. %d / %d: only rows without a floor chosen; %d / %d: count = min(room, candidates) and candidates + "
                "held back = the pin's candidates; %d / %d with enough candidates: same count as the pin\n",
                ok_class, trials, ok_count, trials, ok_total, full);
    check(ok_class == trials, "floors: no row with a floor above its size is chosen");
    check(ok_count == trials, "floors: count = min(room, candidates that may split)");
    check(ok_total == full && full > 0, "floors: same count of splits as the pin when those candidates fill the room");

    // ---- 3. a whole run, modelled ----
    const int64_t n0 = 4000;                               // start rows: 0.2 m pitch, sigma 0.7 x 0.2 m
    const int64_t cap = n0 * 16 / 2;
    auto run = [&](bool floors_on, std::vector<int64_t>& counts, int64_t& split_road, int64_t& split_other,
                   bool& other_split, int64_t& other_rows_end) {
        std::vector<V3> sc((size_t)n0); std::vector<float> fl((size_t)n0), cls((size_t)n0);
        for (int64_t i = 0; i < n0; ++i) {
            sc[(size_t)i] = {std::log(0.14f), std::log(0.14f), std::log(0.005f)};
            cls[(size_t)i] = (i % 10) < 6 ? 1.0f : 2.0f;   // 60 % carriageway, 40 % pavement / grass
            fl[(size_t)i] = cls[(size_t)i] == 1.0f ? 0.0f : 1000.0f;
        }
        std::vector<float> lg = floors_on ? frozen_split_floor::log_limits(fl, min_w) : std::vector<float>();
        std::mt19937 r2(7);
        split_road = split_other = 0; other_split = false;
        for (int step = 0; step < 100; ++step) {
            const int64_t n = (int64_t)sc.size();
            counts.push_back(n);
            std::vector<float> w((size_t)n);
            for (int64_t i = 0; i < n; ++i) w[(size_t)i] = 0.01f + U(r2) * (cls[(size_t)i] == 2.0f ? 1.2f : 1.0f);  // textured ground: somewhat larger error
            const int64_t room = std::min<int64_t>(cap - n, (int64_t)std::ceil(0.015 * (double)n));
            int64_t c = 0, f = 0; float b = INFINITY;
            auto par = new_pick(w, sc, sc, n, 0.0f, min_log, lg, room, true, &b, &c, &f);
            for (int32_t p : par) {
                V3& v = sc[(size_t)p];
                if (v.x >= v.y) v.x += std::log(0.6f); else v.y += std::log(0.6f);
                sc.push_back(v); cls.push_back(cls[(size_t)p]);
                (cls[(size_t)p] == 1.0f ? split_road : split_other) += 1;
                if (floors_on && cls[(size_t)p] == 2.0f) other_split = true;
            }
            frozen_split_floor::inherit(lg, n, par);
            if (floors_on && (int64_t)lg.size() != (int64_t)sc.size()) other_split = true;   // bookkeeping broken
        }
        other_rows_end = 0;
        for (float k : cls) other_rows_end += (k == 2.0f);
    };
    std::vector<int64_t> ca, cb; int64_t ra, oa, rb, ob, enda, endb; bool xa, xb;
    run(false, ca, ra, oa, xa, enda);
    run(true, cb, rb, ob, xb, endb);
    std::printf("3. modelled run, %lld start rows, cap %lld, 100 refine steps: held rows at the end %lld (no floors) / "
                "%lld (floors); splits carriageway %lld -> %lld, pavement / grass %lld -> %lld; pavement / grass rows at "
                "the end %lld -> %lld (start %lld)\n", (long long)n0, (long long)cap, (long long)ca.back(),
                (long long)cb.back(), (long long)ra, (long long)rb, (long long)oa, (long long)ob, (long long)enda,
                (long long)endb, (long long)(n0 * 4 / 10));
    check(ca == cb, "modelled run: the held count after every refine step is the same with and without floors");
    check(!xb && ob == 0 && endb == n0 * 4 / 10, "modelled run: no pavement / grass row or descendant splits");
    check(rb == ra + oa, "modelled run: the carriageway gets every split the pavement / grass rows gave up");
    std::printf("%s: %d failure(s)\n", fails ? "FAIL" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
