// Reads the binary track table saved by tsa.tracks.Tracks.save_bin().
//
// Same layout as the Python side and the GPU: one array per field, rows
// sorted by (frame, track_id), so each frame is one continuous range of rows.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tsa {

struct Tracks {
    std::vector<int32_t> frame;
    std::vector<double>  t;
    std::vector<int32_t> track_id;
    std::vector<int16_t> cls;
    std::vector<float>   x, y, w, h, angle;
    double fps = 30.0;
    bool   meters = false;   // units: true = m, false = px

    size_t size() const { return frame.size(); }
};

// Rows [begin, end) of one frame
struct FrameRange {
    int32_t frame;
    double  t;
    size_t  begin, end;
};

Tracks load_tracks_bin(const std::string& path);   // throws std::runtime_error
std::vector<FrameRange> frame_ranges(const Tracks& tr);

}  // namespace tsa
