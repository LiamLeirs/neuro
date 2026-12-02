#pragma once

#include <memory>
#include <string>

namespace neuro::viz {

class Plot;

class LivePlot {
public:
    explicit LivePlot(int width = 1000, int height = 700,
                      const std::string& title = "Neuro Live Plot");

    ~LivePlot();

    LivePlot(const LivePlot&) = delete;
    LivePlot& operator=(const LivePlot&) = delete;

    LivePlot(LivePlot&&) = delete;
    LivePlot& operator=(LivePlot&&) = delete;

    void update(const Plot& plot);

    void render();

    bool isClosed() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace neuro::viz