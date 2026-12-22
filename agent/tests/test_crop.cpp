#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <optional>
#include <vector>

#include "crop.hpp"

using namespace burrowd;

namespace {

// The same scene, made with numpy, went through Pillow and cv2 for the
// expected hashes below.
std::vector<std::uint8_t> scene() {
    std::vector<std::uint8_t> out;
    out.reserve(kSceneBytes);
    for (int y = 0; y < kSceneHeight; ++y) {
        for (int x = 0; x < kSceneWidth; ++x) {
            for (int c = 0; c < 3; ++c) {
                out.push_back(static_cast<std::uint8_t>(x * 7 + y * 13 + c * 50 + x * y % 97));
            }
        }
    }
    return out;
}

std::uint64_t fnv1a(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = 0xcbf29ce484222325;
    for (const auto b : bytes) hash = (hash ^ b) * 0x100000001b3;
    return hash;
}

Box at(float x, float y, float side = 60) {
    return {x - side / 2, y - side / 2, x + side / 2, y + side / 2};
}

}  // namespace

TEST_CASE("the resizes match Pillow 13.0.0 and OpenCV 5.0.0 exactly") {
    CHECK(fnv1a(letterbox(scene(), 512)) == 0xc5157a0367169e43);
    CHECK(fnv1a(crop_scene(scene(), std::nullopt)) == 0x2d97ab9820cf3344);
    CHECK(fnv1a(crop_scene(scene(), Square{100, 50, 150})) == 0x087466c9fffde824);
    CHECK(fnv1a(crop_scene(scene(), Square{100, 50, 300})) == 0x6d3388b413b42718);
}

TEST_CASE("rabbit_boxes orders by score and drops duplicates and weak boxes") {
    // Columns are anchors: a rabbit, a better box on it, another rabbit, noise.
    const std::vector<float> prediction = {
        100, 102, 300, 10,  // center x
        100, 101, 200, 10,  // center y
        40,  40,  80,  10,  // width
        40,  44,  20,  10,  // height
        .6f, .9f, .2f, .1f,
    };
    const auto boxes = rabbit_boxes(prediction);
    REQUIRE(boxes.size() == 2);
    CHECK(boxes[0].left == 82);
    CHECK(boxes[0].bottom == 123);
    CHECK(boxes[1].left == 260);
    CHECK(boxes[1].bottom == 210);
}

// The cases in server/tests/training/test_crop.py test_follow.
TEST_CASE("RabbitCrop follows one rabbit, holds through misses, then falls back") {
    RabbitCrop follow;
    CHECK(follow.update({}) == std::nullopt);
    CHECK(follow.update({at(60, 60), at(300, 200)}) == Square{255, 155, 90});
    const Square held{295, 155, 90};
    CHECK(follow.update({at(340, 200), at(180, 200)}) == held);
    for (int i = 0; i < 8; ++i) CHECK(follow.update({}) == held);
    CHECK(follow.update({}) == std::nullopt);
    const auto corner = follow.update({at(635, 355)});
    REQUIRE(corner);
    CHECK(corner->left + corner->side == kSceneWidth);
    CHECK(corner->top + corner->side == kSceneHeight);
}
