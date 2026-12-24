// Port of server/inference/{backbone,temporal_head,predictor,deployment}.py
// and shared/frames.normalize: ONNX Runtime sessions, the embedding ring
// buffer, softmax, and the promoted-model checks the agent runs at boot.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "crop.hpp"

namespace burrowd {

// Model classes in output-axis order. Mirrors server/shared/labels.py LABELS;
// tests/test_labels.cpp fails if the two drift.
inline const std::vector<std::string> kLabels = {
    "feeding", "grooming", "locomotion", "locomotion_rapid", "resting_lying", "resting_sitting",
};
inline const std::vector<std::string> kRestingLabels = {"resting_lying", "resting_sitting"};

// uint8 HWC RGB 224x224 -> float32 CHW, ImageNet mean/std, same op order as
// shared/frames.normalize.
std::vector<float> normalize(std::span<const std::uint8_t> frame);

// What the decision loop needs from a predictor. A fake implements it in tests.
class FramePredictor {
public:
    virtual ~FramePredictor() = default;
    // Embed one raw frame and push it into the window. Returns class
    // probabilities once the window is full, else nullopt.
    virtual std::optional<std::vector<float>> push_frame(std::span<const std::uint8_t> frame) = 0;
    virtual std::size_t window_fill() const = 0;
    virtual void clear() = 0;
};

// The fields of models/promoted.json the agent uses.
struct PromotedModel {
    std::vector<std::string> labels;
    int window = 0;
    double frame_seconds = 0;
    bool crop = false;  // view "crop": the model sees RabbitCrop's square, not the full frame
};

// Reads <models_dir>/promoted.json. Throws std::runtime_error when it is
// missing, its labels differ from kLabels, its view is not "full" or
// "crop", or its window or frame_seconds is not positive.
PromotedModel read_promoted(const std::filesystem::path& models_dir);

// The single-class YOLO export behind RabbitCrop (server/inference/detector.py).
class RabbitDetector {
public:
    explicit RabbitDetector(const std::filesystem::path& path);
    ~RabbitDetector();

    // scene: 640x360 RGB24. Boxes are in scene pixels, best score first.
    std::vector<Box> detect(std::span<const std::uint8_t> scene);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// backbone_fp32.onnx + head.onnx behind FramePredictor. With a detector,
// push_frame takes 640x360 frames and embeds the crop around one rabbit.
// Without one it takes 224x224 frames.
class OnnxPredictor : public FramePredictor {
public:
    OnnxPredictor(const std::filesystem::path& backbone, const std::filesystem::path& head,
                  int window, const std::optional<std::filesystem::path>& detector = std::nullopt);
    ~OnnxPredictor() override;

    std::optional<std::vector<float>> push_frame(std::span<const std::uint8_t> frame) override;
    std::size_t window_fill() const override;
    void clear() override;

    // Whether the last frame was cropped around a rabbit. nullopt without a detector.
    std::optional<bool> rabbit_in_view() const;
    int num_classes() const;  // last dim of the head's output shape
    std::vector<float> embed(std::span<const float> pixel_values);  // [3,224,224] -> [1280]
    std::vector<float> classify(const std::vector<std::vector<float>>& window);  // -> logits

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<float> softmax(std::span<const float> logits);

}  // namespace burrowd
