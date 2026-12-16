// Checks ntload and phase (Task 41): included once by selftest_amd.cpp after its helpers and checks.
#pragma once

typedef uint32_t u4v __attribute__((ext_vector_type(4)));  // the nontemporal builtin rejects HIP's uint4 struct

// k_amd_stream_sum with every load nontemporal; which cache bits that sets is read from the disassembly, not assumed.
__global__ __launch_bounds__(256) void k_amd_nt_stream(const u4v* p, size_t n, uint32_t* out) {
    const size_t st = (size_t)gridDim.x * 256;
    size_t i = blockIdx.x * 256ull + threadIdx.x;
    uint32_t acc = 0;
    for (; i + 3 * st < n; i += 4 * st) {
        const u4v a = __builtin_nontemporal_load(p + i), b = __builtin_nontemporal_load(p + i + st);
        const u4v c = __builtin_nontemporal_load(p + i + 2 * st), d = __builtin_nontemporal_load(p + i + 3 * st);
        acc += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w + c.x + c.y + c.z + c.w + d.x + d.y + d.z + d.w;
    }
    for (; i < n; i += st) {
        const u4v a = __builtin_nontemporal_load(p + i);
        acc += a.x + a.y + a.z + a.w;
    }
    acc = wave_sum(acc);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

// A step's state and KV traffic: read, add 1 and write back the state, then read the KV; sums to out[0] and out[1].
__global__ __launch_bounds__(256) void k_amd_state_rw(uint32_t* state, size_t state_words, const uint32_t* kv, size_t kv_words,
                                                      uint32_t* out) {
    const size_t st = (size_t)gridDim.x * 256;
    uint32_t s = 0, k = 0;
    for (size_t i = blockIdx.x * 256ull + threadIdx.x; i < state_words / 4; i += st) {
        uint4 v = reinterpret_cast<uint4*>(state)[i];
        s += v.x + v.y + v.z + v.w;
        v.x += 1; v.y += 1; v.z += 1; v.w += 1;
        reinterpret_cast<uint4*>(state)[i] = v;
    }
    for (size_t i = blockIdx.x * 256ull + threadIdx.x; i < kv_words / 4; i += st) {
        const uint4 v = reinterpret_cast<const uint4*>(kv)[i];
        k += v.x + v.y + v.z + v.w;
    }
    s = wave_sum(s);
    k = wave_sum(k);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(out, s);
        atomicAdd(out + 1, k);
    }
}

static Res ntload(Ctx& x) {
    constexpr size_t WBYTES = ((24ull << 30) / 10) & ~15ull, SBYTES = 60 * MIB, KBYTES = 20 * MIB;  // 2.4 GiB weights
    constexpr size_t SW = SBYTES / 4, KW = KBYTES / 4;
    constexpr int ROUNDS = 10;
    Res r;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < WBYTES + SBYTES + KBYTES + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    const int wg_a = occ_grid(x, k_amd_stream_sum, 256), occ_a = x.occ;
    const int wg_b = occ_grid(x, k_amd_nt_stream, 256), occ_b = x.occ;
    const int wg_s = occ_grid(x, k_amd_state_rw, 256), occ_s = x.occ;
    DMem w(WBYTES), st(SBYTES), kv(KBYTES), so(8);
    HIPCK(hipMemset(w.p, 1, w.n));
    HIPCK(hipMemset(st.p, 1, st.n));
    HIPCK(hipMemset(kv.p, 2, kv.n));
    const uint32_t want_w = (uint32_t)((WBYTES / 4) * 0x01010101ull), want_kv = (uint32_t)(KW * 0x02020202ull);
    bool ok = true;
    uint32_t launches = 0;  // state_rw launches so far; the state words are 0x01010101 + launches
    std::vector<double> ms_state[2], gbps_w[2];
    for (int round = 0; round < 2 + 2 * ROUNDS; ++round) {  // rounds 0 and 1 warm up; then A and B alternate
        const int c = round & 1;
        uint32_t got = 0, gs[2] = {0, 0};
        HIPCK(hipMemset(x.sum, 0, 4));
        float ms_w;
        if (c == 0) ms_w = timed(x, [&] { k_amd_stream_sum<<<wg_a, 256>>>(static_cast<const uint4*>(w.p), WBYTES / 16, x.sum); });
        else ms_w = timed(x, [&] { k_amd_nt_stream<<<wg_b, 256>>>(static_cast<const u4v*>(w.p), WBYTES / 16, x.sum); });
        HIPCK(hipMemcpy(&got, x.sum, 4, hipMemcpyDeviceToHost));
        HIPCK(hipMemset(so.p, 0, 8));
        const float ms_s = timed(x, [&] { k_amd_state_rw<<<wg_s, 256>>>(st.as<uint32_t>(), SW, kv.as<uint32_t>(), KW, so.as<uint32_t>()); });
        HIPCK(hipMemcpy(gs, so.p, 8, hipMemcpyDeviceToHost));
        ok = ok && got == want_w && gs[0] == (uint32_t)(SW * (0x01010101ull + launches)) && gs[1] == want_kv;
        ++launches;
        if (round >= 2) {
            ms_state[c].push_back(ms_s);
            gbps_w[c].push_back((double)WBYTES / ((double)ms_w * 1e6));
        }
    }
    const double sn = pct(ms_state[0], 0.5), sb = pct(ms_state[1], 0.5), gn = pct(gbps_w[0], 0.5), gb = pct(gbps_w[1], 0.5);
    const double state_ratio = sn / sb, weights_ratio = gb / gn;
    r.pass = ok && x.longest <= 250;
    if (!ok) r.note = "wrong sum";
    r.m.i("occ", occ_a).i("workgroups", wg_a).i("occ_nt", occ_b).i("workgroups_nt", wg_b).i("occ_state", occ_s).i("workgroups_state", wg_s)
        .i("rounds", ROUNDS).f("ms_state_after_normal", sn).f("ms_state_after_nt", sb).f("state_ratio", state_ratio)
        .f("gbps_weights_normal", gn).f("gbps_weights_nt", gb).f("weights_ratio", weights_ratio)
        .b("meets_1p3x", state_ratio >= 1.3).b("meets_weights_ok", weights_ratio >= 0.97);
    return r;
}

// Sum of the 32-bit pattern words of 256 spans starting at span i's byte offset off[i].
static uint32_t phase_want(const std::vector<uint32_t>& off, size_t span_bytes, uint32_t seed) {
    uint32_t s = 0;
    for (uint32_t o : off)
        for (size_t w = o / 4; w < (o + span_bytes) / 4; ++w) s += pat(w, seed);
    return s;
}

// Workgroup i sums span i: thread t reads every 256th 16-byte word from word t.
__global__ __launch_bounds__(256) void k_amd_phase_read(const char* base, const uint32_t* off, size_t span16, uint32_t* out) {
    const uint4* p = reinterpret_cast<const uint4*>(base + off[blockIdx.x]);
    uint32_t acc = 0;
#pragma unroll 6
    for (size_t e = threadIdx.x; e < span16; e += 256) {
        const uint4 a = p[e];
        acc += a.x + a.y + a.z + a.w;
    }
    acc = wave_sum(acc);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, acc);
}

static Res phase(Ctx& x) {
    constexpr int SPANS = 256, LAYOUTS = 3, LAUNCHES = 10;
    constexpr size_t SPAN = 1204224, STRIDE = 1208320;  // one IQ3_XXS expert (12,288 blocks of 98 B); a slot of 295 pages
    constexpr uint32_t SEED = 505;
    const char* const names[LAYOUTS] = {"same", "spread16", "random"};
    Res r;
    size_t fr = 0, tot = 0;
    HIPCK(hipMemGetInfo(&fr, &tot));
    if (fr < SPANS * STRIDE + (size_t)q4amd::VRAM_RESERVE_MIB * MIB) throw Fail{"not enough free VRAM"};
    (void)occ_grid(x, k_amd_phase_read, 256);
    std::vector<uint32_t> off[LAYOUTS], want(LAYOUTS);
    for (int l = 0; l < LAYOUTS; ++l) {
        for (uint32_t i = 0; i < SPANS; ++i) {
            const uint32_t ph = l == 0 ? 0 : l == 1 ? (i % 16) * 256 : (mix32(i) % 16) * 256;
            off[l].push_back((uint32_t)(i * STRIDE + ph));
        }
        want[l] = phase_want(off[l], SPAN, SEED);
    }
    DMem buf(SPANS * STRIDE), doff(LAYOUTS * SPANS * 4);
    for (int l = 0; l < LAYOUTS; ++l) HIPCK(hipMemcpy(doff.as<uint32_t>() + l * SPANS, off[l].data(), SPANS * 4, hipMemcpyHostToDevice));
    fill(x, buf.p, buf.n, SEED);
    bool ok = true;
    std::vector<double> gbps[LAYOUTS];
    std::vector<double> same_ms;
    for (int rep = -1; rep < LAUNCHES; ++rep)  // rep -1 warms up
        for (int l = 0; l < LAYOUTS; ++l) {
            uint32_t got = 0;
            HIPCK(hipMemset(x.sum, 0, 4));
            const float ms = timed(x, [&] {
                k_amd_phase_read<<<SPANS, 256>>>(buf.as<const char>(), doff.as<uint32_t>() + l * SPANS, SPAN / 16, x.sum);
            });
            HIPCK(hipMemcpy(&got, x.sum, 4, hipMemcpyDeviceToHost));
            ok = ok && got == want[l];
            if (rep < 0) continue;
            gbps[l].push_back((double)SPANS * SPAN / ((double)ms * 1e6));
            if (l == 0) same_ms.push_back(ms);
        }
    std::sort(same_ms.begin(), same_ms.end());
    const double noise = 100.0 * (same_ms[8] / same_ms[1] - 1.0);
    double g[LAYOUTS];
    for (int l = 0; l < LAYOUTS; ++l) g[l] = pct(gbps[l], 0.5);
    const double gain = 100.0 * (std::max(g[1], g[2]) / g[0] - 1.0);
    r.pass = ok && x.longest <= 250;
    if (!ok) r.note = "wrong sum";
    r.m.i("occ", x.occ).i("workgroups", SPANS).i("launches", LAUNCHES);
    for (int l = 0; l < LAYOUTS; ++l) r.m.f(("gbps_" + std::string(names[l])).c_str(), g[l]);
    r.m.f("gain_pct", gain).f("noise_pct", noise).b("meets_5pct", gain >= 5 && gain > 2 * noise);
    return r;
}
