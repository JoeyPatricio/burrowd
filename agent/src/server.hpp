// HTTP to the FastAPI server, plus the clip harvesting and alert uploads
// built on it.
#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "decision.hpp"

namespace burrowd {

struct HttpResponse {
    int status = 0;
    std::string body;
    nlohmann::json json() const;  // throws on a non-JSON body
};

// Sends X-Agent-Token on every request, 10s timeouts. Transport failures
// throw std::runtime_error, as httpx raises. Thread-safe: requests on one
// instance are serialized, so the live-view relay gets its own instance and
// never waits behind a clip upload.
class ServerClient {
public:
    ServerClient(std::string base_url, std::string token);  // throws if token is empty
    ~ServerClient();

    void verify();  // GET /api/auth/check; throws unless {"authed": true}
    HttpResponse get(const std::string& path);
    HttpResponse post_json(const std::string& path, const nlohmann::json& body);
    // POST /api/stream/frame. Drops frames over 2MB without sending.
    void post_live_frame(std::string_view jpeg);
    // POST /api/recordings, multipart: video=("clip.webm", bytes, video/webm)
    // and a "source" form field when given.
    HttpResponse post_recording(std::string_view webm, const std::optional<std::string>& source);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::mutex mu_;
};

struct SegmentInfo {
    std::string name;
    double mtime = 0.0;  // seconds since epoch
};

// *.webm in dir, oldest first. Missing dir or a file vanishing mid-listing
// is not an error.
std::vector<SegmentInfo> segments_by_mtime(const std::filesystem::path& dir);

struct ClipOptions {
    std::filesystem::path seg_dir;
    double clip_segment_secs = 8;
};

// The segment queue, uploads and pruning. The frame thread queues clips and
// alerts while the drain thread uploads. `now` is wall clock seconds,
// injected for tests.
class Clips {
public:
    Clips(ClipOptions options, ServerClient& client);

    void queue_clip(double motion_level, std::string source = "clipping");
    // Uploads the segment being written untagged once it closes, then sends the
    // label suggestion and email. Takes over a clip already queued for it.
    void queue_alert(double motion_level, const Alert& alert);
    void drain_once(double now);
    void prune(double now, double cutoff_age_sec = 600);
    void clear_queue();         // mode change or resume: keeps pending alerts
    void reset_budget_block();  // mode change
    bool has_pending() const;

private:
    struct Pending {
        std::string name;
        std::optional<std::string> source;  // none for alerts
        double motion;
        std::size_t id;
        std::optional<Alert> alert;
    };

    void queue_segment(double motion_level, std::optional<std::string> source,
                       std::optional<Alert> alert);
    std::optional<std::string> upload_segment(const std::string& name,
                                              const std::optional<std::string>& source);
    void send_alert(const Alert& alert, const std::string& filename);

    ClipOptions options_;
    ServerClient& client_;
    mutable std::mutex mu_;
    std::vector<Pending> pending_;
    std::vector<std::pair<std::string, double>> clipped_;  // (name, mtime rounded to 3dp)
    bool budget_blocked_ = false;
    std::size_t next_pending_id_ = 0;
    std::mutex drain_mu_;
};

}  // namespace burrowd
