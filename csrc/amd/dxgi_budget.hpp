// The HIP device's DXGI video-memory budget (Windows); include after hip_runtime.h and <cstring>.
#pragma once

// host pass only: the device pass never sees DXGI or its library pragma
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi")
#endif

// The HIP device's DXGI adapter: same LUID, or with an all-zero LUID the AMD adapter with the most dedicated memory.
struct DxgiBudget {
    const char* match = "none";  // luid, vendor or none
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
    IDXGIAdapter3* a = nullptr;
    explicit DxgiBudget(const hipDeviceProp_t& p) {
        IDXGIFactory1* f = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f)))) return;
        const char zero[sizeof(LUID)] = {};
        const bool by_luid = std::memcmp(p.luid, zero, sizeof zero) != 0;
        SIZE_T most = 0;
        IDXGIAdapter1* ad = nullptr;
        for (UINT i = 0; SUCCEEDED(f->EnumAdapters1(i, &ad)); ++i) {
            DXGI_ADAPTER_DESC1 d{};
            IDXGIAdapter3* a3 = nullptr;
            const bool hit = SUCCEEDED(ad->GetDesc1(&d)) && (by_luid ? std::memcmp(&d.AdapterLuid, p.luid, sizeof zero) == 0
                                                                  : d.VendorId == 0x1002 && d.DedicatedVideoMemory > most);
            if (hit && SUCCEEDED(ad->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3)))) {
                if (a) a->Release();
                a = a3;
                most = d.DedicatedVideoMemory;
                match = by_luid ? "luid" : "vendor";
            }
            ad->Release();
        }
        f->Release();
    }
    ~DxgiBudget() { if (a) a->Release(); }
    // Local segment budget and current usage in bytes; false when there is no adapter or the query fails.
    bool query(uint64_t& budget, uint64_t& usage) const {
        DXGI_QUERY_VIDEO_MEMORY_INFO m{};
        if (!a || FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m))) return false;
        budget = m.Budget;
        usage = m.CurrentUsage;
        return true;
    }
#else
    explicit DxgiBudget(const hipDeviceProp_t&) {}
    bool query(uint64_t&, uint64_t&) const { return false; }
#endif
    DxgiBudget(const DxgiBudget&) = delete;
    DxgiBudget& operator=(const DxgiBudget&) = delete;
};
