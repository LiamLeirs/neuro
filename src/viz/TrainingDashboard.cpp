#include "neuro/viz/TrainingDashboard.hpp"

#include "neuro/viz/LivePlot.hpp"
#include "neuro/viz/Plot.hpp"

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace neuro::viz {

namespace {

struct MetricSeries {
    std::vector<double> epochs;
    std::vector<double> values;
};

using SeriesMap = std::map<std::string, MetricSeries>;

struct PlotWindow {
    std::unique_ptr<LivePlot> window;
    bool closed = false;
};

} // namespace

struct TrainingDashboard::Impl {
    int width;
    int height;

    std::mutex mutex;

    SeriesMap series;

    bool dirty = false;

    std::atomic<bool> closed{false};

    // Accessed exclusively by the GUI thread.
    std::map<std::string, PlotWindow> windows;

    Impl(int width, int height) : width(width), height(height) {}
};

TrainingDashboard::TrainingDashboard(int width, int height) {
    if (!available()) {
        throw std::runtime_error("Training visualization requires "
                                 "NEURO_ENABLE_FORGE=ON and "
                                 "NEURO_ENABLE_SVG_RASTERIZATION=ON");
    }

    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Dashboard dimensions must be positive");
    }

    impl_ = std::make_unique<Impl>(width, height);
}

TrainingDashboard::~TrainingDashboard() = default;

bool TrainingDashboard::available() noexcept {
#if NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION
    return true;
#else
    return false;
#endif
}

void TrainingDashboard::publish(std::uint64_t epoch, const std::map<std::string, double>& results) {

    if (impl_->closed.load()) {
        return;
    }

    std::lock_guard lock(impl_->mutex);

    for (const auto& [name, value] : results) {
        auto& series = impl_->series[name];

        series.epochs.push_back(static_cast<double>(epoch));

        series.values.push_back(value);
    }

    impl_->dirty = true;
}

void TrainingDashboard::render() {
    if (impl_->closed.load()) {
        return;
    }

    SeriesMap snapshot;
    bool updated = false;

    {
        std::lock_guard lock(impl_->mutex);

        if (impl_->dirty) {
            snapshot = impl_->series;
            impl_->dirty = false;
            updated = true;
        }
    }

    if (updated) {
        for (const auto& [name, series] : snapshot) {

            // Validation metrics are plotted alongside
            // their corresponding training metrics.
            if (name.starts_with("val_")) {
                continue;
            }

            auto& entry = impl_->windows[name];

            if (entry.closed) {
                continue;
            }

            const std::string title = name == "lr" ? "Learning Rate" : name;

            if (!entry.window) {
                entry.window =
                    std::make_unique<LivePlot>(impl_->width, impl_->height, "Neuro - " + title);
            }

            if (entry.window->isClosed()) {
                entry.window.reset();
                entry.closed = true;
                continue;
            }

            Plot plot;

            plot.addSeries(series.epochs, series.values,
                           name == "lr" ? "Learning Rate" : "Training")
                .title(title)
                .xlabel("Epoch")
                .ylabel(title);

            if (const auto it = snapshot.find("val_" + name); it != snapshot.end()) {

                plot.addSeries(it->second.epochs, it->second.values, "Validation");
            }

            entry.window->update(plot);
        }
    }

    bool any_open = false;

    for (auto& [name, entry] : impl_->windows) {
        if (!entry.window) {
            continue;
        }

        if (entry.window->isClosed()) {
            entry.window.reset();
            entry.closed = true;
            continue;
        }

        entry.window->render();
        any_open = true;
    }

    if (!impl_->windows.empty() && !any_open) {
        impl_->closed.store(true);
    }
}

bool TrainingDashboard::isClosed() const noexcept {
    return impl_->closed.load();
}

} // namespace neuro::viz