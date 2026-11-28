#pragma once

#include "neuro/Tensor.hpp"

#include <memory>
#include <string>
#include <vector>

namespace neuro::nn {

class Module {
public:
    virtual Tensor forward(const Tensor& input) const = 0;
    Tensor operator()(const Tensor& input) const {
        return forward(input);
    };
    virtual std::vector<Tensor> parameters() const {
        return {};
    };
    virtual ~Module() = default;
    virtual void train(bool mode = true) {
        training_ = mode;
    };
    void eval() {
        train(false);
    };
    bool isTraining() const noexcept {
        return training_;
    };

    Module() = default;

    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;

    Module(Module&&) noexcept = default;
    Module& operator=(Module&&) noexcept = default;

protected:
    Module* registerModule(std::string name, std::unique_ptr<Module> module);

    template <typename T, typename... Args>
        requires std::derived_from<T, Module>
    T* registerModule(std::string name, Args&&... args) {
        auto module = std::make_unique<T>(std::forward<Args>(args)...);

        return static_cast<T*>(registerModule(std::move(name), std::move(module)));
    }

    struct NamedModule {
        std::string name;
        std::unique_ptr<Module> module;
    };

    const std::vector<NamedModule>& children() const noexcept {
        return modules_;
    }

private:
    bool training_ = true;
    std::vector<NamedModule> modules_;
};

} // namespace neuro::nn