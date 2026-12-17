// Maps tracker IDs (which keep going up and have gaps) to small slot numbers
// that get reused.
//
// Why: everything about a track lives in flat arrays indexed by slot, which is
// easy on the cache and is exactly what a GPU kernel wants (thread i works on
// slot i). ByteTrack IDs just keep growing, so indexing arrays by ID would
// waste a ton of memory. Freed slots get reused instead.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace tsa {

class SlotMap {
public:
    // Returns the slot for `id`, making a new one if needed. `created` tells the
    // caller to set up the slot's state
    int32_t acquire(int32_t id, bool& created) {
        auto it = id_to_slot_.find(id);
        if (it != id_to_slot_.end()) { created = false; return it->second; }
        created = true;
        int32_t slot;
        if (!free_.empty()) { slot = free_.back(); free_.pop_back(); }
        else { slot = static_cast<int32_t>(slot_id_.size()); slot_id_.push_back(-1); }
        slot_id_[slot] = id;
        id_to_slot_.emplace(id, slot);
        return slot;
    }

    int32_t find(int32_t id) const {
        auto it = id_to_slot_.find(id);
        return it == id_to_slot_.end() ? -1 : it->second;
    }

    void release(int32_t slot) {
        id_to_slot_.erase(slot_id_[slot]);
        slot_id_[slot] = -1;
        free_.push_back(slot);
    }

    // Most slots ever used at once, so per-slot arrays need to be this big
    size_t capacity() const { return slot_id_.size(); }
    size_t active() const { return id_to_slot_.size(); }
    int32_t id_of(int32_t slot) const { return slot_id_[slot]; }   // -1 if free

private:
    std::unordered_map<int32_t, int32_t> id_to_slot_;
    std::vector<int32_t> slot_id_;
    std::vector<int32_t> free_;
};

}  // namespace tsa
