// VEGAM pilot data: N random positions from every game, compact 520-byte records, spread at random over shards.
#include <zlib.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
namespace fs = std::filesystem;
#pragma pack(push, 1)
struct Lc0V6 {
    uint32_t version;           // 0
    uint32_t format;            // 4
    float    policy[1858];      // 8
    uint8_t  planes[104][8];    // 7440
    uint8_t  rights[4];         // 8272
    uint8_t  stm;               // 8276
    uint8_t  clock;             // 8277
    uint8_t  flags;             // 8278
    int8_t   old_result;        // 8279
    float    root_q;            // 8280
    float    best_q;            // 8284
    float    root_d;            // 8288
    float    best_d;            // 8292
    float    root_m;            // 8296
    float    best_m;            // 8300
    float    plies_left;        // 8304
    float    result_q;          // 8308
    float    result_d;          // 8312
    float    played_q;          // 8316
    float    played_d;          // 8320
    float    played_m;          // 8324
    float    orig_q;            // 8328
    float    orig_d;            // 8332
    float    orig_m;            // 8336
    uint32_t visits;            // 8340
    uint16_t played_idx;        // 8344
    uint16_t best_idx;          // 8346
    float    policy_kld;        // 8348
    float    q_st;              // 8352
};
#pragma pack(pop)

static_assert(sizeof(Lc0V6) == 8356);
static uint8_t BIT_REV[256];

static void init_bit_rev() {
    for (int v = 0; v < 256; ++v) {
        uint8_t r = 0;
        for (int b = 0; b < 8; ++b)
            if (v & (1 << b))
                r |= uint8_t(1 << (7 - b));
        BIT_REV[v] = r;
    }
}

static inline uint64_t decode_plane(const uint8_t row[8]) {
    uint64_t out = 0;
    for (int i = 0; i < 8; ++i)
        out |= uint64_t(BIT_REV[row[i]]) << (i * 8);
    return out;
}

static bool gunzip_buffer(const uint8_t* src, size_t srcLen, std::vector<uint8_t>& out) {
    out.clear();
    z_stream zs{};
    if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK)
        return false;
    zs.next_in  = const_cast<Bytef*>(src);
    zs.avail_in = static_cast<uInt>(srcLen);

    uint8_t buf[65536];
    int     ret = Z_OK;
    while (ret == Z_OK) {
        zs.next_out  = buf;
        zs.avail_out = sizeof(buf);
        ret          = inflate(&zs, Z_NO_FLUSH);
        if (ret != Z_OK && ret != Z_STREAM_END) {
            inflateEnd(&zs);
            return false;
        }
        size_t have = sizeof(buf) - zs.avail_out;
        out.insert(out.end(), buf, buf + have);
    }
    inflateEnd(&zs);
    return ret == Z_STREAM_END;
}

static uint64_t parse_octal(const char* p, size_t len) {
    uint64_t v = 0;
    for (size_t i = 0; i < len; ++i) {
        if (p[i] == '\0' || p[i] == ' ')
            continue;
        if (p[i] < '0' || p[i] > '7')
            break;
        v = (v << 3) | uint64_t(p[i] - '0');
    }
    return v;
}


#pragma pack(push, 1)
struct V {
    uint64_t occ[8]; uint8_t pcs[8][16];
    uint8_t rep, hist, stm, clock, rights[4], flags, n, best, played;
    int16_t best_q, best_d, result_q, result_d, root_q, root_d, orig_q, orig_d, played_q, played_d;
    uint16_t plies_left; uint32_t visits; uint16_t pad;
    uint16_t mv[72], p[72];
};
#pragma pack(pop)
static_assert(sizeof(V) == 520);
static int16_t i16(float x) { return std::isfinite(x) && std::fabs(x) <= 1.001f ? int16_t(std::lrintf(std::clamp(x, -1.f, 1.f) * 32000)) : int16_t(-32768); }
static std::atomic<uint64_t> games{0}, kept{0}, odd{0}, many{0}, noorig{0}, bad{0};
static bool pack(const Lc0V6& r, V& v) {
    std::memset(&v, 0, sizeof v);
    for (int h = 0; h < 8; ++h) {
        int at[64]; std::fill(at, at + 64, -1); uint64_t occ = 0;
        for (int k = 0; k < 12; ++k) for (uint64_t b = decode_plane(r.planes[h * 13 + k]); b; b &= b - 1) { int s = std::countr_zero(b); at[s] = (k / 6) * 8 + k % 6; occ |= 1ULL << s; }
        if (std::popcount(occ) > 32) return false;
        v.occ[h] = occ; int i = 0; for (uint64_t b = occ; b; b &= b - 1, ++i) v.pcs[h][i >> 1] |= uint8_t(at[std::countr_zero(b)] << (4 * (i & 1)));
        if (occ) v.hist = uint8_t(h + 1); if (decode_plane(r.planes[h * 13 + 12])) v.rep |= uint8_t(1 << h);
    }
    // classical castling only: king on e, rook on its corner
    uint64_t K = decode_plane(r.planes[5]), k = decode_plane(r.planes[11]), R = decode_plane(r.planes[3]), q = decode_plane(r.planes[9]);
    const int rs[4] = {0, 7, 56, 63};
    for (int j = 0; j < 4; ++j) { v.rights[j] = r.rights[j]; if (r.rights[j] > 1) { ++odd; return false; } if (r.rights[j] && (!((j < 2 ? K >> 4 : k >> 60) & 1) || !(((j < 2 ? R : q) >> rs[j]) & 1))) { ++odd; return false; } }
    v.stm = r.stm; v.clock = r.clock; v.flags = r.flags; int n = 0; v.best = v.played = 255; double m = 0;
    for (int i = 0; i < 1858; ++i) if (r.policy[i] >= 0) {
        if (n == 72) { ++many; return false; }
        if (i == r.best_idx) v.best = uint8_t(n); if (i == r.played_idx) v.played = uint8_t(n);
        v.mv[n] = uint16_t(i); v.p[n++] = uint16_t(std::lrintf(std::min(1.f, r.policy[i]) * 65535)); m += r.policy[i];
    }
    if (!n || std::fabs(m - 1) > 1e-3) return false;
    v.n = uint8_t(n); v.best_q = i16(r.best_q); v.best_d = i16(r.best_d); v.result_q = i16(r.result_q); v.result_d = i16(r.result_d); v.root_q = i16(r.root_q); v.root_d = i16(r.root_d);
    v.orig_q = i16(r.orig_q); v.orig_d = i16(r.orig_d); v.played_q = i16(r.played_q); v.played_d = i16(r.played_d); v.plies_left = uint16_t(std::clamp(r.plies_left, 0.f, 60000.f)); v.visits = r.visits;
    if (v.orig_q == -32768) ++noorig;
    return v.best_q != -32768 && v.best_d != -32768;
}
int main(int c, char** a) {
    init_bit_rev(); fs::path in = a[1], out = a[2]; int nt = std::atoi(a[3]), per = std::atoi(a[4]); std::vector<fs::path> t;
    for (auto& e : fs::directory_iterator(in)) { auto n = e.path().filename().string(); if (n.ends_with(".tar") && n.find("2020") == n.npos && n.find("2021") == n.npos) t.push_back(e.path()); }
    std::sort(t.begin(), t.end()); constexpr int S = 8; std::ofstream f[S + 1]; std::mutex mx[S + 1];
    for (int i = 0; i <= S; ++i) f[i].open(out / (i < S ? "train_" + std::to_string(i) + ".bin" : "val.bin"), std::ios::binary);
    std::atomic<size_t> next{0}; std::vector<std::thread> w;
    for (int id = 0; id < nt; ++id) w.emplace_back([&] {
        std::vector<V> buf[S + 1]; std::vector<uint8_t> gz, raw; char h[512];
        auto flush = [&](int i) { std::lock_guard<std::mutex> l(mx[i]); f[i].write((char*)buf[i].data(), buf[i].size() * sizeof(V)); buf[i].clear(); };
        for (size_t ti; (ti = next++) < t.size();) {
            bool val = ti % 50 == 25; FILE* fp = std::fopen(t[ti].c_str(), "rb"); if (!fp) continue; std::mt19937_64 rng(77 + ti);
            while (std::fread(h, 1, 512, fp) == 512 && h[0]) {
                uint64_t z = parse_octal(h + 124, 12); size_t pz = (z + 511) / 512 * 512, nl = strnlen(h, 100);
                if (!((h[156] == '0' || !h[156]) && z && nl > 3 && !std::memcmp(h + nl - 3, ".gz", 3))) { std::fseek(fp, long(pz), SEEK_CUR); continue; }
                gz.resize(pz); if (std::fread(gz.data(), 1, pz, fp) != pz) break;
                ++games; if (!gunzip_buffer(gz.data(), z, raw) || raw.size() % sizeof(Lc0V6) || raw.empty()) { ++bad; continue; }
                auto* r = (const Lc0V6*)raw.data(); size_t n = raw.size() / sizeof(Lc0V6); if (r->version != 6 || r->format != 1) { ++odd; continue; }
                std::vector<uint32_t> ids(n); for (size_t i = 0; i < n; ++i) ids[i] = uint32_t(i);
                for (int k = 0; k < per && k < int(n); ++k) { std::swap(ids[k], ids[k + rng() % (n - k)]); V v; if (!pack(r[ids[k]], v)) continue; int i = val ? S : int(rng() % S); buf[i].push_back(v); ++kept; if (buf[i].size() >= 2048) flush(i); }
            }
            std::fclose(fp);
        }
        for (int i = 0; i <= S; ++i) flush(i);
    });
    for (auto& x : w) x.join();
    std::cout << "games " << games << " kept " << kept << " skipped: odd-castling/960 " << odd << " >72 moves " << many << " bad " << bad << " | without orig_q " << noorig << "\n";
}
