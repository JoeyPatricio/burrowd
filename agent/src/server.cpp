#include "server.hpp"

#include <httplib.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "log.hpp"

namespace burrowd {

namespace {

bool truthy(const nlohmann::json& v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v != 0;
    if (v.is_string()) return !v.get_ref<const std::string&>().empty();
    return !v.empty();
}

std::string display(const nlohmann::json& v) {
    return v.is_null() ? "None" : v.is_string() ? v.get<std::string>() : v.dump();
}

std::string motion_text(double v) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(1) << v;
    return s.str();
}

void timeouts(httplib::Client& c) {
    c.set_connection_timeout(10);
    c.set_read_timeout(10);
    c.set_write_timeout(10);
}

HttpResponse response(httplib::Result r) {
    if (!r) throw std::runtime_error(httplib::to_string(r.error()));
    return {r->status, r->body};
}

double rounded(double t) { return std::nearbyint(t * 1000) / 1000; }
}  // namespace

nlohmann::json HttpResponse::json() const { return nlohmann::json::parse(body); }
struct ServerClient::Impl {
    httplib::Client client;
    explicit Impl(const std::string& url) : client(url) {}
};
ServerClient::ServerClient(std::string url, std::string token) {
    if (token.empty())
        throw std::runtime_error(
            "AGENT_TOKEN not set in data/.env — the agent cannot authenticate");
    impl_ = std::make_unique<Impl>(url);
    impl_->client.set_default_headers({{"X-Agent-Token", token}});
    timeouts(impl_->client);
}

ServerClient::~ServerClient() = default;
void ServerClient::verify() {
    auto r = get("/api/auth/check");
    if (r.status != 200 || !truthy(r.json().value("authed", nlohmann::json())))
        throw std::runtime_error("AGENT_TOKEN rejected by server — check data/.env on both sides");
}

HttpResponse ServerClient::get(const std::string& p) {
    std::lock_guard lock(mu_);
    return response(impl_->client.Get(p));
}

HttpResponse ServerClient::post_json(const std::string& p, const nlohmann::json& b) {
    std::lock_guard lock(mu_);
    return response(impl_->client.Post(p, b.dump(), "application/json"));
}

void ServerClient::post_live_frame(std::string_view b) {
    if (b.size() > 2 * 1024 * 1024) return;
    std::lock_guard lock(mu_);
    response(impl_->client.Post("/api/stream/frame", b.data(), b.size(), "image/jpeg"));
}

HttpResponse ServerClient::post_recording(std::string_view b,
                                          const std::optional<std::string>& source) {
    httplib::UploadFormDataItems items = {{"video", std::string(b), "clip.webm", "video/webm"}};
    if (source) items.push_back({"source", *source, "", ""});
    std::lock_guard lock(mu_);
    return response(impl_->client.Post("/api/recordings", items));
}

std::vector<SegmentInfo> segments_by_mtime(const std::filesystem::path& dir) {
    std::vector<SegmentInfo> segs;
    std::error_code ec;
    std::filesystem::directory_iterator it(dir, ec);
    if (ec == std::errc::no_such_file_or_directory) return segs;
    if (ec) throw std::filesystem::filesystem_error("list segments", dir, ec);
    for (const auto& e : it) {
        if (!e.path().filename().string().ends_with(".webm")) continue;
        struct stat st{};
        if (::stat(e.path().c_str(), &st)) {
            if (errno == ENOENT) continue;
            throw std::system_error(errno, std::generic_category(), e.path().string());
        }
        segs.push_back({e.path().filename().string(),
                        static_cast<double>(st.st_mtim.tv_sec) + st.st_mtim.tv_nsec / 1e9});
    }
    // On tmpfs a closed segment and its successor can share an mtime to the
    // nanosecond, and readdir lists newest first. Break ties by segment number
    // (shorter name first, so seg-99999 < seg-100000) or the empty successor
    // sorts as the latest finished segment and uploads as a blank clip.
    std::sort(segs.begin(), segs.end(), [](const auto& a, const auto& b) {
        if (a.mtime != b.mtime) return a.mtime < b.mtime;
        if (a.name.size() != b.name.size()) return a.name.size() < b.name.size();
        return a.name < b.name;
    });
    return segs;
}

Clips::Clips(ClipOptions o, ServerClient& c) : options_(std::move(o)), client_(c) {}

std::optional<std::string> Clips::upload_segment(const std::string& name,
                                                 const std::optional<std::string>& source) {
    std::ifstream in(options_.seg_dir / name, std::ios::binary);
    if (!in) {
        log("  segment " + name + " unreadable (" + std::strerror(errno) + ") — skipping upload");
        return {};
    }
    std::ostringstream data;
    data << in.rdbuf();
    if (in.bad()) {
        log("  segment " + name + " unreadable (read error) — skipping upload");
        return {};
    }
    if (data.view().empty()) {
        log("  empty segment " + name + " skipped");
        return {};
    }
    auto r = client_.post_recording(data.str(), source);
    if (r.status == 507) {
        std::lock_guard lock(mu_);
        if (!budget_blocked_) {
            budget_blocked_ = true;
            nlohmann::json reason;
            try {
                reason = r.json().value("reason", nlohmann::json());
            } catch (const nlohmann::json::exception&) {
            }
            log(std::string("  ") +
                (source == "clipping" ? "Clipping stopped" : "Motion capture refused") +
                " by the server: " + (truthy(reason) ? display(reason) : "budget reached"));
        }
        return {};
    }
    if (r.status != 200) {
        log("  upload failed: " + std::to_string(r.status));
        return {};
    }
    {
        std::lock_guard lock(mu_);
        budget_blocked_ = false;
    }
    return r.json().at("filename").get<std::string>();
}

void Clips::send_alert(const Alert& a, const std::string& f) {
    log("  ↑ Uploaded clip " + f + " → suggested " + a.label + " (review in Label Studio)");
    try {
        client_.post_json("/api/labels/" + f + "/suggest", {{"label", a.label}});
    } catch (const std::exception&) {
    }  // Suggestions are best effort.
    auto result =
        client_
            .post_json("/api/notify",
                       {{"label", a.label}, {"confidence", a.confidence}, {"filename", f}})
            .json();
    auto reason = result.value("reason", nlohmann::json());
    if (!truthy(reason)) reason = result.value("error", nlohmann::json());
    log("  ✉ Email: " +
        (truthy(result.value("sent", nlohmann::json())) ? "sent" : display(reason)));
}

void Clips::queue_clip(double m, std::string source) { queue_segment(m, std::move(source), {}); }

void Clips::queue_alert(double m, const Alert& a) { queue_segment(m, {}, a); }

void Clips::queue_segment(double m, std::optional<std::string> source, std::optional<Alert> alert) {
    auto segs = segments_by_mtime(options_.seg_dir);
    if (segs.empty()) {
        log("  (no segment being written yet — skipping clip)");
        return;
    }
    const auto& s = segs.back();
    std::lock_guard lock(mu_);
    auto queued = std::find_if(pending_.begin(), pending_.end(),
                               [&](const auto& p) { return p.name == s.name; });
    if (queued != pending_.end()) {
        if (alert && !queued->alert) {
            queued->source.reset();
            queued->alert = std::move(alert);
        }
        return;
    }
    auto key = std::pair{s.name, rounded(s.mtime)};
    // An alert goes out even if its segment closed and uploaded just now.
    if (!alert && std::find(clipped_.begin(), clipped_.end(), key) != clipped_.end()) return;
    const std::string kind = alert ? "Alert" : "Clip";
    pending_.push_back({s.name, std::move(source), m, next_pending_id_++, std::move(alert)});
    log("  ⧗ " + kind + " queued (motion=" + motion_text(m) + ") — waiting for " + s.name +
        " to close");
}

void Clips::drain_once(double now) {
    std::lock_guard drain_lock(drain_mu_);
    std::vector<Pending> pending;
    double settle;
    {
        std::lock_guard lock(mu_);
        pending = pending_;
        settle = options_.clip_segment_secs * 1.5;
    }
    auto segs = segments_by_mtime(options_.seg_dir);
    for (auto& p : pending) {
        auto s =
            std::find_if(segs.begin(), segs.end(), [&](const auto& s) { return s.name == p.name; });
        bool vanished = s == segs.end();
        // A slow encoder can leave the active file empty past the settle timeout.
        // Only Clipping Mode flushes a stalled final segment without a successor.
        if (!vanished && s->name == segs.back().name &&
            (p.source != "clipping" || now - s->mtime <= settle))
            continue;
        {
            std::lock_guard lock(mu_);
            auto entry = std::find_if(pending_.begin(), pending_.end(),
                                      [&](const auto& e) { return e.id == p.id; });
            if (entry == pending_.end()) continue;
            // Consume before network I/O. Failed uploads stay consumed, while
            // clips queued during this pass retain their own identities. Take
            // the live entry: an alert may have joined it since the snapshot.
            p = std::move(*entry);
            pending_.erase(entry);
            if (!vanished) clipped_.emplace_back(p.name, rounded(s->mtime));
        }
        if (vanished) {
            log("  (queued segment " + p.name + " vanished — dropping clip)");
            continue;
        }
        try {
            auto f = upload_segment(p.name, p.source);
            if (f && p.alert)
                send_alert(*p.alert, *f);
            else if (f)
                log("  ↑ Clip " + *f + " saved unlabeled (motion=" + motion_text(p.motion) +
                    ") — review in Label Studio");
        } catch (const std::exception& e) {
            log("  clip drain error: " + std::string(e.what()));
        }
    }
    std::lock_guard lock(mu_);
    if (clipped_.size() > 500) clipped_.clear();
}

void Clips::prune(double now, double age) {
    try {
        for (const auto& s : segments_by_mtime(options_.seg_dir))
            if (now - s.mtime > age) std::filesystem::remove(options_.seg_dir / s.name);
    } catch (const std::system_error&) {
        // Pruning is best effort. The next pass retries.
    }
}

void Clips::clear_queue() {
    std::lock_guard lock(mu_);
    // The restarted ffmpeg's first segment closes an alert's segment, so the
    // alert can still go out.
    std::erase_if(pending_, [](const auto& p) { return !p.alert; });
    clipped_.clear();
}

void Clips::reset_budget_block() {
    std::lock_guard lock(mu_);
    budget_blocked_ = false;
}

bool Clips::has_pending() const {
    std::lock_guard lock(mu_);
    return !pending_.empty();
}
}  // namespace burrowd
