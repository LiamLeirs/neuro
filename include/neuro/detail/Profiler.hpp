#pragma once

#include <arrayfire.h>
#include <chrono>
#include <functional>
#include <type_traits>
#include <utility>

namespace neuro::detail {

class Profiler {
public:
    explicit Profiler(bool enabled) noexcept : enabled_(enabled) {}

    [[nodiscard]] bool enabled() const noexcept {
        return enabled_;
    }

    void synchronize() const {
        if (enabled_) {
            af::sync();
        }
    }

    template <typename Function, typename Boundary>
    auto measure(double& duration, Function&& function, Boundary&& boundary) const {
        using Result = std::invoke_result_t<Function>;

        if (!enabled_) {
            return std::invoke(std::forward<Function>(function));
        }

        const auto start = Clock::now();

        if constexpr (std::is_void_v<Result>) {
            std::invoke(std::forward<Function>(function));

            std::invoke(std::forward<Boundary>(boundary));
            af::sync();

            accumulate(duration, start);
        } else {
            auto result = std::invoke(std::forward<Function>(function));

            std::invoke(std::forward<Boundary>(boundary), result);

            af::sync();

            accumulate(duration, start);

            return result;
        }
    }

    template <typename Function> auto measure(double& duration, Function&& function) const {
        return measure(duration, std::forward<Function>(function), [](auto&&...) {});
    }

private:
    using Clock = std::chrono::steady_clock;

    bool enabled_;

    static void accumulate(double& duration, Clock::time_point start) noexcept {
        duration += std::chrono::duration<double>(Clock::now() - start).count();
    }
};

} // namespace neuro::detail