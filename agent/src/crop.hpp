// Port of server/training/crop.py and the box decoding in
// server/inference/detector.py: which square of a 640x360 frame a crop model
// sees. The resizes copy Pillow's and OpenCV's 8-bit arithmetic, because the
// training crops were made with them.
#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <vector>

#include "motion.hpp"

namespace burrowd {

struct Box {
    float left, top, right, bottom;
};

struct Square {
    int left, top, side;
    bool operator==(const Square&) const = default;
};

// 640x360 RGB24 -> size x size RGB24, scaled to fit and centered on gray, as
// ImageOps.pad with BILINEAR.
std::vector<std::uint8_t> letterbox(std::span<const std::uint8_t> scene, int size);

// Raw YOLO output [5, anchors] (center, size, score) -> boxes in model input
// pixels, best score first, after non-maximum suppression.
std::vector<Box> rabbit_boxes(std::span<const float> prediction, float threshold = 0.15f);

// Follows one rabbit from past frames only. The rule is in training/crop.py.
class RabbitCrop {
public:
    // The square for the next frame, or nullopt for the full frame.
    std::optional<Square> update(const std::vector<Box>& boxes);

private:
    float x_ = kSceneWidth / 2.0f;
    float y_ = kSceneHeight / 2.0f;
    std::deque<float> sides_;
    int misses_ = 0;
};

// The square, or the whole scene, as 224x224 RGB24. Matches cv2.resize with
// INTER_LINEAR.
std::vector<std::uint8_t> crop_scene(std::span<const std::uint8_t> scene,
                                     const std::optional<Square>& square);

}  // namespace burrowd
