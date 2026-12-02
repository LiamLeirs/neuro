#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>

namespace neuro::viz {

class TrainingDashboard {
public:
    explicit TrainingDashboard(int width = 1000, int height = 700);

    ~TrainingDashboard();

    TrainingDashboard(const TrainingDashboard&) = delete;
    TrainingDashboard& operator=(const TrainingDashboard&) = delete;

    TrainingDashboard(TrainingDashboard&&) = delete;
    TrainingDashboard& operator=(TrainingDashboard&&) = delete;

    // Called by the training thread.
    void publish(std::uint64_t epoch, const std::map<std::string, double>& results);

    // Called by the main thread.
    void render();

    [[nodiscard]] bool isClosed() const noexcept;

    [[nodiscard]] static bool available() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace neuro::viz