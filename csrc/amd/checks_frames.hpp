// Check frames (Task 61, collector C4): display frame pacing against kernel length; included once by selftest_amd.cpp.
#pragma once

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#include <windows.h>
#include <dwmapi.h>
#pragma comment(lib, "dwmapi")
#endif

// Spins every workgroup for hold_ticks of wall clock; thread 0 stores the ticks it spun, so the host can see the spin ran.
__global__ __launch_bounds__(256) void k_amd_frames_spin(uint64_t* out, uint64_t hold_ticks) {
    const uint64_t t0 = (uint64_t)wall_clock64();
    uint64_t t = t0;
    while (t - t0 < hold_ticks) t = (uint64_t)wall_clock64();
    if (threadIdx.x == 0) out[blockIdx.x] = t - t0;
}

// DWM's cumulative counters; ok is false off Windows or when the query fails.
struct DwmSnap { bool ok = false; uint64_t dropped = 0, late = 0, composed = 0; double hz = 0; };

static DwmSnap dwm_snap() {
    DwmSnap s;
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
    DWM_TIMING_INFO t{};
    t.cbSize = sizeof t;
    if (SUCCEEDED(DwmGetCompositionTimingInfo(nullptr, &t))) {
        s.ok = true;
        s.dropped = t.cFramesDropped;
        s.late = t.cFramesLate;
        s.composed = t.cFrame;
        s.hz = t.rateRefresh.uiDenominator ? (double)t.rateRefresh.uiNumerator / t.rateRefresh.uiDenominator : 0.0;
    }
#endif
    return s;
}

// Runs back-to-back spin kernels of each length and reads DWM's dropped and late frames around each; run with a video or animation at native refresh.
static Res frames(Ctx& x) {
    constexpr int LENS[] = {8, 16, 33, 50, 100, 150};
    Res r;
    int clock_khz = 0;
    HIPCK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, x.dev));
    if (clock_khz <= 0) throw Fail{"no wall clock rate"};
    const int grid = occ_grid(x, k_amd_frames_spin, 256);
    DMem out((size_t)grid * 8);
    std::vector<uint64_t> got(grid);
    const int secs = x.minutes <= 2 ? 10 : 60;  // --minutes 2 is the quick run
    auto launch = [&](int ms) { k_amd_frames_spin<<<grid, 256>>>(out.as<uint64_t>(), (uint64_t)ms * clock_khz); HIPCK(hipGetLastError()); };
    auto spun = [&](int ms) {  // every workgroup spun at least the length asked
        HIPCK(hipMemcpy(got.data(), out.p, got.size() * 8, hipMemcpyDeviceToHost));
        return *std::min_element(got.begin(), got.end()) >= (uint64_t)ms * clock_khz;
    };
    bool spin_ok = true, all_dwm = true, animated = true;
    double max_launch = 0, hz = 0;
    std::string dr, la, co, ln;
    auto add = [](std::string& s, const std::string& v) { s += (s.empty() ? "" : ", ") + v; };
    long long safe = -1;
    bool clean = true;  // no dropped frames at this length or any shorter one
    for (int ms : LENS) {
        const DwmSnap a = dwm_snap();
        uint64_t n = 0;
        const auto end = clk::now() + std::chrono::seconds(secs);
        while (clk::now() < end) {
            const auto t0 = clk::now();
            launch(ms);
            HIPCK(hipStreamSynchronize(nullptr));
            max_launch = std::max(max_launch, since_us(t0) / 1000.0);
            ++n;
        }
        spin_ok = spin_ok && spun(ms);
        const DwmSnap b = dwm_snap();
        all_dwm = all_dwm && a.ok && b.ok;
        if (hz == 0) hz = b.hz;
        const uint64_t comp = b.composed - a.composed;
        animated = animated && comp * 2 >= (uint64_t)(secs * hz);  // a static desktop composes almost nothing
        clean = clean && a.ok && b.ok && b.dropped == a.dropped;
        if (clean) safe = ms;
        add(dr, a.ok && b.ok ? std::to_string(b.dropped - a.dropped) : "null");
        add(la, a.ok && b.ok ? std::to_string(b.late - a.late) : "null");
        add(co, a.ok && b.ok ? std::to_string(comp) : "null");
        add(ln, std::to_string(n));
    }
    x.longest = std::max(x.longest, (float)max_launch);
    // second pass: 16 ms launches flushed by event instead of sync; the host time of issuing 100
    hipEvent_t ev;
    HIPCK(hipEventCreate(&ev));
    const auto t0 = clk::now();
    for (int i = 0; i < 100; ++i) {
        launch(16);
        HIPCK(hipEventRecord(ev, nullptr));
        (void)hipEventQuery(ev);
    }
    const double flush_ms = since_us(t0) / 1000.0;
    HIPCK(hipDeviceSynchronize());
    (void)hipEventDestroy(ev);
    const bool dwm = all_dwm && hz > 0;
    r.m.i("seconds_per_length", secs).raw("lengths_ms", "[8, 16, 33, 50, 100, 150]").raw("launches", "[" + ln + "]")
        .raw("dropped", dwm ? "[" + dr + "]" : "null").raw("late", dwm ? "[" + la + "]" : "null")
        .raw("frames_composed", dwm ? "[" + co + "]" : "null").b("animated", dwm && animated).raw("safe_ms", dwm && animated && safe > 0 ? std::to_string(safe) : "null")
        .f("refresh_hz", dwm ? hz : NAN).f("max_launch_ms", max_launch).f("event_flush_ms", flush_ms).b("spin_ok", spin_ok);
    if (!dwm) r.note = "no DWM frame counters";
    else if (!animated) r.note = "needs an animated window or video at native refresh";
    r.pass = spin_ok && max_launch <= 250;
    return r;
}
