// Lc0 archives (V6 and V7 records) -> mixed 520-byte VEGAM records, while downloads are still running.
//   vprep SPOOL OUT [--threads N --every N --min-visits N --shard N --open N --max-ready N --val-every ARCHIVES --max-val N --focus MIN,SLOPE --keep --seed N]
// About one position in `every` is taken from each game, spread over the game, each at most once. Record packing is the pilots' own code.
#define main vx_main
#include "vx.cpp"
#undef main
#include <chrono>
#include <set>
int main(int c, char** a) {
    if (c < 3) { fprintf(stderr, "vprep SPOOL OUT [options]\n"); return 1; } init_bit_rev(); fs::path in = a[1], out = a[2]; int nt = 4, every = 6, open = 12, ready = 40, vale = 200, minv = 100; uint64_t shard = 400'000, maxval = 400'000, seed = 1; bool keep = false; double fmin = 1, fslope = 0;
    for (int i = 3; i < c; ++i) { std::string o = a[i]; if (o == "--keep") { keep = true; continue; } if (i + 1 >= c) { fprintf(stderr, "missing value for %s\n", o.c_str()); return 1; } const char* v = a[++i]; double x = atof(v);
        if (o == "--threads") nt = int(x); else if (o == "--every") every = int(x); else if (o == "--min-visits") minv = int(x); else if (o == "--shard") shard = uint64_t(x); else if (o == "--open") open = int(x); else if (o == "--max-ready") ready = int(x); else if (o == "--val-every") vale = int(x); else if (o == "--max-val") maxval = uint64_t(x); else if (o == "--seed") seed = uint64_t(x); else if (o == "--focus") { if (sscanf(v, "%lf,%lf", &fmin, &fslope) != 2) return 1; } else { fprintf(stderr, "unknown option %s\n", o.c_str()); return 1; } }
    fs::create_directories(out); for (auto& e : fs::directory_iterator(out)) if (e.path().extension() == ".tmp") { fprintf(stderr, "%s holds unfinished files from another run; use an empty folder\n", out.c_str()); return 1; }
    struct Sh { FILE* f = nullptr; int id = 0; uint64_t n = 0, cap = 0; std::mutex m; }; std::vector<Sh> sh(open); std::atomic<int> ids{0}; std::atomic<bool> fail{false}; std::atomic<uint64_t> tars{0}, recs{0}, lowv{0}, vals{0}, cut{0}, focus{0}; std::mutex qm, vm; std::set<std::string> taken;
    auto nm = [&](int i, bool t) { char b[40]; snprintf(b, 40, "s%06d.bin%s", i, t ? ".tmp" : ""); return out / b; };
    auto start = [&](Sh& s) { s.id = ids++; s.n = 0; s.f = fopen(nm(s.id, true).c_str(), "wb"); if (!s.f) fail = true; }; auto finish = [&](Sh& s) { if (!s.f) return; if (fclose(s.f)) fail = true; s.f = nullptr; if (s.n && !fail) fs::rename(nm(s.id, true), nm(s.id, false)); else fs::remove(nm(s.id, true)); };
    for (int i = 0; i < open; ++i) { start(sh[i]); sh[i].cap = std::max<uint64_t>(1, shard * (i + 1) / open); } FILE* vf = vale ? fopen((out / "val.bin.tmp").c_str(), "wb") : nullptr;
    auto count_ready = [&] { int n = 0; std::error_code ec; for (auto& e : fs::directory_iterator(out, ec)) { auto s = e.path().filename().string(); n += s[0] == 's' && e.path().extension() == ".bin"; } return n; };
    auto t0 = std::chrono::steady_clock::now(); auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto next = [&](fs::path& p) { for (;;) { if (fail) return false; bool done = fs::exists(in / "DONE"); { std::lock_guard<std::mutex> l(qm); std::error_code ec; std::vector<fs::path> f; for (auto& e : fs::directory_iterator(in, ec)) if (e.path().extension() == ".tar" && !taken.count(e.path().filename())) f.push_back(e.path()); std::sort(f.begin(), f.end()); if (!f.empty()) { p = f[0]; taken.insert(p.filename()); return true; } } if (done || keep) return false; std::this_thread::sleep_for(std::chrono::milliseconds(250)); } };
    std::vector<std::thread> w; for (int id = 0; id < nt; ++id) w.emplace_back([&] {
        std::vector<std::vector<V>> buf(open); std::vector<V> vb; std::vector<uint8_t> gz, raw; char h[512]; fs::path p;
        auto flush = [&](int i) { auto& s = sh[i]; auto& B = buf[i]; std::lock_guard<std::mutex> l(s.m); size_t o = 0; while (o < B.size() && !fail) { size_t k = std::min<uint64_t>(B.size() - o, s.cap - s.n); if (fwrite(&B[o], sizeof(V), k, s.f) != k) { fprintf(stderr, "write failed (disk full?)\n"); fail = true; } s.n += k; o += k; if (s.n >= s.cap) { finish(s); s.cap = shard; if (!fail) start(s); } } B.clear(); };
        while (next(p)) {
            const uint64_t hs = std::hash<std::string>{}(p.filename().string()) * 0x9E3779B97F4A7C15ULL >> 20; const bool val = vale && hs % vale == 0; std::mt19937_64 rng(hs ^ seed * 1000003); FILE* fp = fopen(p.c_str(), "rb"); if (!fp) { ++cut; continue; }
            for (;;) {
                size_t got = fread(h, 1, 512, fp); if (got == 0 || (got == 512 && !h[0])) break; if (got != 512) { ++cut; break; }
                uint64_t z = parse_octal(h + 124, 12), pz = (z + 511) / 512 * 512; size_t nl = strnlen(h, 100); if (z > (64u << 20)) { ++cut; break; }
                if (!((h[156] == '0' || !h[156]) && z && nl > 3 && !memcmp(h + nl - 3, ".gz", 3))) { fseek(fp, long(pz), SEEK_CUR); continue; }
                gz.resize(pz); if (fread(gz.data(), 1, pz, fp) != pz) { ++cut; break; } ++games;
                if (!gunzip_buffer(gz.data(), z, raw) || raw.size() < 8356) { ++bad; continue; }
                uint32_t ver, fmt; memcpy(&ver, raw.data(), 4); memcpy(&fmt, raw.data() + 4, 4); const size_t L = ver == 7 ? 8396 : 8356; if ((ver != 6 && ver != 7) || raw.size() % L) { ++bad; continue; } if (fmt != 1) { ++odd; continue; }
                const size_t n = raw.size() / L; recs += n; Lc0V6 r;
                for (size_t i = rng() % every; i < n; i += every) {   // one from every block of `every` moves, at a random place in the block
                    size_t j = i - i % every + rng() % every; if (j >= n) continue; memcpy(&r, raw.data() + j * L, sizeof r); if (int(r.visits) < minv) { ++lowv; continue; }
                    if (fmin < 1 && std::isfinite(r.orig_q) && r.policy_kld > 0) { double t = (6. * std::fabs(r.best_q - r.orig_q) + r.policy_kld) / 9.5; if (double(rng() >> 11) * 0x1p-53 >= fmin + fslope * t) { ++focus; continue; } }   // Lc0 trainer's "diff focus"
                    V v; if (!pack(r, v)) continue; if (val) { vb.push_back(v); continue; } int k = int(rng() % open); buf[k].push_back(v); ++kept; if (buf[k].size() >= 512) flush(k);
                }
                if (fail) break;
            }
            fclose(fp); ++tars; if (!keep) fs::remove(p);
            if (val) { std::lock_guard<std::mutex> l(vm); if (vf) { if (fwrite(vb.data(), sizeof(V), vb.size(), vf) != vb.size()) fail = true; vals += vb.size(); if (vals >= maxval) { fclose(vf); vf = nullptr; if (!fail) fs::rename(out / "val.bin.tmp", out / "val.bin"); } } vb.clear(); }
            while (!fail && ready && count_ready() >= ready) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        for (int i = 0; i < open; ++i) flush(i);
    });
    std::atomic<bool> over{false}; std::thread rpt([&] { int s = 0; while (!over) { std::this_thread::sleep_for(std::chrono::milliseconds(250)); if (++s % 120 == 0) fprintf(stderr, "[vprep] %.0f s: %lu archives, %.1fM positions read, %.2fM kept (%.1fk/s), %d files ready\n", secs(), tars.load(), recs / 1e6, kept / 1e6, kept / 1e3 / secs(), count_ready()); } });
    for (auto& t : w) t.join(); over = true; rpt.join(); for (auto& s : sh) finish(s); if (vf) { fclose(vf); if (!fail) fs::rename(out / "val.bin.tmp", out / "val.bin"); }
    if (!fail) if (FILE* e = fopen((out / "END").c_str(), "wb")) fclose(e);   // tells the trainer that no more data will come
    printf("%s archives %lu games %lu positions %lu kept %lu validation %lu | too few searches %lu, 960 or odd castling %lu, over 72 moves %lu, unreadable games %lu, cut archives %lu, focus %lu, without raw value %lu | %.1f s, %.0fk read/s\n", fail ? "FAILED" : "OK", tars.load(), games.load(), recs.load(), kept.load(), vals.load(), lowv.load(), odd.load(), many.load(), bad.load(), cut.load(), focus.load(), noorig.load(), secs(), recs / 1e3 / secs()); return fail;
}
