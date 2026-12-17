#include "tracks_io.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace tsa {

namespace {

#pragma pack(push, 1)
struct Header {            // 32 bytes, see Tracks.save_bin()
    char     magic[4];
    uint32_t version;
    uint64_t n;
    double   fps;
    uint32_t units;
    uint32_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(Header) == 32, "header layout must match the Python writer");

struct FileCloser {
    void operator()(FILE* f) const { if (f) std::fclose(f); }
};

template <typename T>
void read_column(FILE* f, std::vector<T>& out, uint64_t n, const char* name) {
    out.resize(n);
    if (n && std::fread(out.data(), sizeof(T), n, f) != n)
        throw std::runtime_error(std::string("truncated file while reading column ") + name);
}

}  // namespace

Tracks load_tracks_bin(const std::string& path) {
    std::unique_ptr<FILE, FileCloser> f(std::fopen(path.c_str(), "rb"));
    if (!f) throw std::runtime_error("cannot open " + path);

    Header h{};
    if (std::fread(&h, sizeof h, 1, f.get()) != 1 || std::memcmp(h.magic, "TSAT", 4) != 0)
        throw std::runtime_error(path + " is not a TSAT track file");
    if (h.version != 1) throw std::runtime_error("unsupported TSAT version");

    Tracks tr;
    tr.fps = h.fps;
    tr.meters = (h.units == 1);
    // Column order has to match tsa.tracks.COLUMNS
    read_column(f.get(), tr.frame, h.n, "frame");
    read_column(f.get(), tr.t, h.n, "t");
    read_column(f.get(), tr.track_id, h.n, "track_id");
    read_column(f.get(), tr.cls, h.n, "cls");
    read_column(f.get(), tr.x, h.n, "x");
    read_column(f.get(), tr.y, h.n, "y");
    read_column(f.get(), tr.w, h.n, "w");
    read_column(f.get(), tr.h, h.n, "h");
    read_column(f.get(), tr.angle, h.n, "angle");
    return tr;
}

std::vector<FrameRange> frame_ranges(const Tracks& tr) {
    std::vector<FrameRange> out;
    const size_t n = tr.size();
    size_t a = 0;
    while (a < n) {
        size_t b = a + 1;
        while (b < n && tr.frame[b] == tr.frame[a]) ++b;
        out.push_back({tr.frame[a], tr.t[a], a, b});
        a = b;
    }
    return out;
}

}  // namespace tsa
