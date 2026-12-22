#include "crop.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

namespace burrowd {

namespace {

constexpr float kContext = 1.5f;
constexpr float kMinSide = 80;
constexpr int kHistory = 8;

// Pillow's triangle filter weights for one axis, in 22-bit fixed point.
struct Weights {
    int first;
    std::vector<int> values;
};

std::vector<Weights> pillow_weights(int in, int out) {
    const double scale = static_cast<double>(in) / out;
    const double support = std::max(scale, 1.0);
    std::vector<Weights> result;
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - support + 0.5));
        const int last = std::min(in, static_cast<int>(center + support + 0.5));
        std::vector<double> w;
        for (int x = first; x < last; ++x) {
            w.push_back(std::max(0.0, 1.0 - std::abs((x - center + 0.5) / support)));
        }
        const double total = std::accumulate(w.begin(), w.end(), 0.0);
        Weights weights{first, {}};
        for (const double v : w) {
            weights.values.push_back(static_cast<int>(0.5 + v / total * (1 << 22)));
        }
        result.push_back(std::move(weights));
    }
    return result;
}

// cv2's source pixels and 11-bit weight of the second one, for one axis. At the
// edges cv2 clamps the pixels but keeps the weight.
struct Tap {
    int index;
    int next;
    int weight;
};

std::vector<Tap> cv_taps(int in) {
    const double scale = static_cast<double>(in) / kFrameSide;
    std::vector<Tap> taps;
    for (int i = 0; i < kFrameSide; ++i) {
        const auto at = static_cast<float>((i + 0.5) * scale - 0.5);
        const float below = std::floor(at);
        const int index = static_cast<int>(below);
        taps.push_back({std::clamp(index, 0, in - 1), std::clamp(index + 1, 0, in - 1),
                        static_cast<int>(std::lrint((at - below) * 2048))});
    }
    return taps;
}

}  // namespace

std::vector<std::uint8_t> letterbox(std::span<const std::uint8_t> scene, int size) {
    const int height =
        static_cast<int>(std::lrint(static_cast<double>(kSceneHeight) / kSceneWidth * size));
    const auto columns = pillow_weights(kSceneWidth, size);
    const auto rows = pillow_weights(kSceneHeight, height);

    std::vector<std::uint8_t> wide(static_cast<std::size_t>(size) * kSceneHeight * 3);
    for (int y = 0; y < kSceneHeight; ++y) {
        for (int x = 0; x < size; ++x) {
            const auto& [first, values] = columns[x];
            for (int c = 0; c < 3; ++c) {
                int sum = 1 << 21;
                for (std::size_t k = 0; k < values.size(); ++k) {
                    sum += scene[(y * kSceneWidth + first + k) * 3 + c] * values[k];
                }
                wide[(y * size + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::clamp(sum >> 22, 0, 255));
            }
        }
    }

    std::vector<std::uint8_t> out(static_cast<std::size_t>(size) * size * 3, 114);
    const int top = static_cast<int>(std::lrint((size - height) * 0.5));
    for (int y = 0; y < height; ++y) {
        const auto& [first, values] = rows[y];
        for (int i = 0; i < size * 3; ++i) {
            int sum = 1 << 21;
            for (std::size_t k = 0; k < values.size(); ++k) {
                sum += wide[(first + k) * size * 3 + i] * values[k];
            }
            out[static_cast<std::size_t>(top + y) * size * 3 + i] =
                static_cast<std::uint8_t>(std::clamp(sum >> 22, 0, 255));
        }
    }
    return out;
}

std::vector<Box> rabbit_boxes(std::span<const float> prediction, float threshold) {
    const std::size_t anchors = prediction.size() / 5;
    const auto scores = prediction.subspan(4 * anchors);
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < anchors; ++i) {
        if (scores[i] >= threshold) order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });

    std::vector<Box> selected;
    std::vector<float> areas;
    for (const std::size_t i : order) {
        const float x = prediction[i], y = prediction[anchors + i];
        const float w = prediction[2 * anchors + i], h = prediction[3 * anchors + i];
        const Box box{x - w / 2, y - h / 2, x + w / 2, y + h / 2};
        bool duplicate = false;
        for (std::size_t j = 0; j < selected.size() && !duplicate; ++j) {
            const Box& s = selected[j];
            const float overlap =
                std::max(0.0f, std::min(s.right, box.right) - std::max(s.left, box.left)) *
                std::max(0.0f, std::min(s.bottom, box.bottom) - std::max(s.top, box.top));
            duplicate = overlap > 0.5f * (areas[j] + w * h - overlap);
        }
        if (duplicate) continue;
        selected.push_back(box);
        areas.push_back(w * h);
    }
    return selected;
}

std::optional<Square> RabbitCrop::update(const std::vector<Box>& boxes) {
    if (boxes.empty()) {
        ++misses_;
    } else {
        const auto distance = [&](const Box& b) {
            return std::hypot((b.left + b.right) / 2 - x_, (b.top + b.bottom) / 2 - y_);
        };
        const Box& box = *std::min_element(
            boxes.begin(), boxes.end(),
            [&](const Box& a, const Box& b) { return distance(a) < distance(b); });
        sides_.push_back(std::max(box.right - box.left, box.bottom - box.top));
        if (sides_.size() > kHistory) sides_.pop_front();
        x_ = (box.left + box.right) / 2;
        y_ = (box.top + box.bottom) / 2;
        misses_ = 0;
    }
    if (sides_.empty() || misses_ > kHistory) return std::nullopt;

    std::vector<float> sorted(sides_.begin(), sides_.end());
    std::sort(sorted.begin(), sorted.end());
    const std::size_t middle = sorted.size() / 2;
    const float median =
        sorted.size() % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
    const int side =
        static_cast<int>(std::clamp(kContext * median, kMinSide, static_cast<float>(kSceneHeight)));
    const auto corner = [&](float center, int limit) {
        return static_cast<int>(
            std::clamp(center - side / 2.0f, 0.0f, static_cast<float>(limit - side)));
    };
    return Square{corner(x_, kSceneWidth), corner(y_, kSceneHeight), side};
}

std::vector<std::uint8_t> crop_scene(std::span<const std::uint8_t> scene,
                                     const std::optional<Square>& square) {
    const int left = square ? square->left : 0;
    const int top = square ? square->top : 0;
    const auto columns = cv_taps(square ? square->side : kSceneWidth);
    const auto rows = cv_taps(square ? square->side : kSceneHeight);
    const auto across = [&](int y, const Tap& x, int c) {
        const std::size_t row = static_cast<std::size_t>(top + y) * kSceneWidth + left;
        return scene[(row + x.index) * 3 + c] * (2048 - x.weight) +
               scene[(row + x.next) * 3 + c] * x.weight;
    };
    std::vector<std::uint8_t> out;
    out.reserve(kFrameBytes);
    for (const Tap& y : rows) {
        for (const Tap& x : columns) {
            for (int c = 0; c < 3; ++c) {
                const int upper = ((2048 - y.weight) * (across(y.index, x, c) >> 4)) >> 16;
                const int lower = (y.weight * (across(y.next, x, c) >> 4)) >> 16;
                out.push_back(static_cast<std::uint8_t>((upper + lower + 2) >> 2));
            }
        }
    }
    return out;
}

}  // namespace burrowd
