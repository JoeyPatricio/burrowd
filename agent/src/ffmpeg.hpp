// One ffmpeg process with three outputs (raw frames at two sizes on stdout,
// rolling WebM segments, MJPEG live view on fd 3), supervised and restarted
// after an unexpected exit.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace burrowd {

struct CaptureConfig {
    std::string ffmpeg_path;
    std::string camera_format;  // v4l2 | lavfi
    std::string camera_input;
    std::string camera_size;
    std::string camera_fps;
    double frame_interval = 1.5;
    int segment_secs = 12;
    std::filesystem::path seg_dir;
};

// One camera frame at both sizes, RGB24 and row-major.
struct CameraFrame {
    std::vector<std::uint8_t> scene;   // 640x360, the size recordings are saved at
    std::vector<std::uint8_t> square;  // 224x224, for motion and full-frame models
};

// Golden-tested against FfmpegCapture._build_args (tests/fixtures/ffmpeg_args.json).
std::vector<std::string> build_args(const CaptureConfig& config);

struct CaptureTiming {
    std::chrono::milliseconds restart_delay{5000};
    std::chrono::milliseconds stop_timeout{5000};
};

class FfmpegCapture {
public:
    using Clock = std::chrono::steady_clock;
    // Runs on the frame consumer thread, one call at a time. Frames that
    // arrive while it runs are dropped except the newest. demuxed_at is when
    // the reader finished the frame.
    using FrameHandler = std::function<void(CameraFrame frame, Clock::time_point demuxed_at)>;
    // Runs on the live-view sender thread, one call at a time. JPEGs from fd 3
    // that arrive while it runs are dropped except the newest.
    using JpegHandler = std::function<void(std::string jpeg)>;

    FfmpegCapture(CaptureConfig config, FrameHandler on_frame, JpegHandler on_jpeg,
                  CaptureTiming timing = {});
    ~FfmpegCapture();  // stop_and_wait()

    FfmpegCapture(const FfmpegCapture&) = delete;
    FfmpegCapture& operator=(const FfmpegCapture&) = delete;

    // Creates seg_dir, spawns ffmpeg, and starts the reader, consumer and
    // supervisor threads. Throws if the spawn fails.
    void start();

    // Pause: SIGTERM ffmpeg, SIGKILL after stop_timeout, reap, then join every
    // thread including a frame or JPEG handler that is mid-call. No restart
    // follows. Safe to call more than once and while start() is running.
    void stop_and_wait();

    std::uint64_t frames_dropped() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace burrowd
