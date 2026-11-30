#pragma once

#include "neuro/nn/Module.hpp"

#include <filesystem>

namespace neuro {

void save(const nn::StateDict& state, const std::filesystem::path& path);

nn::StateDict load(const std::filesystem::path& path);

} // namespace neuro