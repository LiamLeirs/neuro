#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#ifdef __linux__
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace neuro::detail {

class ProgressBar {
public:
    explicit ProgressBar(std::string label, std::size_t total, std::ostream& out = std::cout)
        : label_(std::move(label)), total_(total), out_(out), start_(Clock::now()),
          last_update_(start_) {}

    void update(std::size_t completed, std::size_t processed_samples = 0,
                std::optional<double> loss = std::nullopt) {
        if (finished_) {
            return;
        }

        completed_ = std::min(completed, total_);
        processed_samples_ = processed_samples;
        loss_ = loss;

        const auto now = Clock::now();

        if (rendered_ && completed_ < total_ && now - last_update_ < UPDATE_INTERVAL) {
            return;
        }

        render(now);
    }

    void finish() {
        if (finished_) {
            return;
        }

        render(Clock::now());
        out_ << '\n' << std::flush;
        finished_ = true;
    }

private:
    using Clock = std::chrono::steady_clock;

    static constexpr std::size_t MAX_BAR_WIDTH = 30;
    static constexpr std::size_t MIN_BAR_WIDTH = 5;

    static constexpr auto UPDATE_INTERVAL = std::chrono::milliseconds(100);

    std::string label_;
    std::size_t total_;
    std::ostream& out_;

    std::size_t completed_ = 0;
    std::size_t processed_samples_ = 0;
    std::size_t previous_width_ = 0;

    std::optional<double> loss_;

    Clock::time_point start_;
    Clock::time_point last_update_;

    bool rendered_ = false;
    bool finished_ = false;

    bool isTerminal() const {
#ifdef __linux__
        return &out_ == &std::cout && isatty(STDOUT_FILENO);
#else
        return false;
#endif
    }

    std::size_t terminalWidth() const {
#ifdef __linux__
        if (isTerminal()) {
            struct winsize size{};

            if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_col > 0) {
                return size.ws_col;
            }
        }
#endif

        return 80;
    }

    static std::string formatDuration(double seconds) {
        const auto duration = static_cast<long long>(std::max(0.0, seconds));

        const auto hours = duration / 3600;
        const auto minutes = (duration % 3600) / 60;
        const auto remaining_seconds = duration % 60;

        std::ostringstream stream;
        stream << std::setfill('0');

        if (hours > 0) {
            stream << std::setw(2) << hours << ':';
        }

        stream << std::setw(2) << minutes << ':' << std::setw(2) << remaining_seconds;

        return stream.str();
    }

    std::string formatLine(double elapsed, double fraction, std::size_t bar_width,
                           bool show_throughput, bool show_elapsed, bool show_loss) const {
        std::ostringstream stream;

        stream << label_ << ' ' << completed_ << '/' << total_;

        if (bar_width > 0) {
            const auto filled = static_cast<std::size_t>(fraction * bar_width);

            stream << " [" << std::string(filled, '=') << std::string(bar_width - filled, '.')
                   << ']';
        }

        stream << ' ' << std::fixed << std::setprecision(1) << std::setw(5) << fraction * 100.0
               << '%';

        if (show_loss && loss_) {
            stream << " | Loss: " << std::setprecision(4) << *loss_;
        }

        if (show_throughput && processed_samples_ > 0 && elapsed > 0.0) {
            const double throughput = static_cast<double>(processed_samples_) / elapsed;

            stream << " | " << std::setprecision(1) << throughput << " samples/s";
        }

        if (show_elapsed) {
            stream << " | " << formatDuration(elapsed);
        }

        stream << " | ETA: ";

        if (completed_ == total_) {
            stream << "00:00";
        } else if (completed_ == 0) {
            stream << "--:--";
        } else {
            const double eta = elapsed / static_cast<double>(completed_) *
                               static_cast<double>(total_ - completed_);

            stream << formatDuration(eta);
        }

        return stream.str();
    }

    void render(Clock::time_point now) {
        const double elapsed = std::chrono::duration<double>(now - start_).count();

        const double fraction =
            total_ == 0 ? 1.0 : static_cast<double>(completed_) / static_cast<double>(total_);

        std::string line = formatLine(elapsed, fraction, MAX_BAR_WIDTH, true, true, true);

        if (isTerminal()) {
            const auto max_width = terminalWidth() - 1;

            std::size_t bar_width = MAX_BAR_WIDTH;
            bool show_throughput = true;
            bool show_elapsed = true;
            bool show_loss = true;

            while (line.size() > max_width) {
                if (bar_width > MIN_BAR_WIDTH) {
                    --bar_width;
                } else if (show_elapsed) {
                    show_elapsed = false;
                } else if (show_throughput) {
                    show_throughput = false;
                } else if (bar_width > 0) {
                    bar_width = 0;
                } else if (show_loss) {
                    show_loss = false;
                } else {
                    line.resize(max_width);
                    break;
                }

                line = formatLine(elapsed, fraction, bar_width, show_throughput, show_elapsed,
                                  show_loss);
            }

            // Return to the beginning and clear the entire line.
            out_ << "\r\033[2K" << line;
        } else {
            out_ << '\r' << line;

            if (previous_width_ > line.size()) {
                out_ << std::string(previous_width_ - line.size(), ' ');
            }
        }

        out_ << std::flush;

        previous_width_ = line.size();
        last_update_ = now;
        rendered_ = true;
    }
};

} // namespace neuro::detail