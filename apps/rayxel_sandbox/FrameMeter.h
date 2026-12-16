#pragma once

#include <chrono>
#include <cstdio>

namespace rayxel::app {

// Count completed presentations over wall time. Rendering time excludes
// presentation waits, the interactive frame limiter and interpolated presents.
struct FrameMeter {
    using Clock = std::chrono::steady_clock;
    double renderMs = 0, renderFps = 0, presentFps = 0;

    void reset() { *this = {}; }

    void present(Clock::time_point now, double stepMs, bool extraFrame) {
        if (!started_) {
            // The first present supplies no interval and can include cold startup.
            started_ = true;
            start_ = now;
            renderMs = stepMs;
            return;
        }
        ++rendered_;
        presented_ += extraFrame ? 2 : 1;
        totalMs_ += stepMs;
        const double seconds = std::chrono::duration<double>(now - start_).count();
        if (seconds < 0.5) {
            if (renderFps == 0) renderMs = stepMs;
            return;
        }
        renderMs = totalMs_ / rendered_;
        renderFps = rendered_ / seconds;
        presentFps = presented_ / seconds;
        start_ = now;
        totalMs_ = 0;
        rendered_ = presented_ = 0;
    }

    template<std::size_t N>
    void format(char (&out)[N], bool visible, bool finished, double totalRenderMs) const {
        if (!visible) out[0] = '\0';
        else if (finished) std::snprintf(out, N, "%.1f ms total | 0 FPS | ", totalRenderMs);
        else if (renderFps == 0) std::snprintf(out, N, "%.2f ms | -- FPS | ", renderMs);
        else if (presentFps > renderFps)
            std::snprintf(out, N, "%.2f ms | %.1f FPS (%.1f rendus) | ", renderMs, presentFps, renderFps);
        else std::snprintf(out, N, "%.2f ms | %.1f FPS | ", renderMs, presentFps);
    }

private:
    bool started_ = false;
    Clock::time_point start_{};
    double totalMs_ = 0;
    unsigned rendered_ = 0, presented_ = 0;
};

} // namespace rayxel::app
