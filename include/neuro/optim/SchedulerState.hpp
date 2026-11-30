#pragma once
#include <cstdint>
#include <map>
#include <string>

namespace neuro {

struct SchedulerState {
    std::string type;
    std::map<std::string, double> scalars;
    std::map<std::string, std::uint64_t> integers;
};

} // namespace neuro