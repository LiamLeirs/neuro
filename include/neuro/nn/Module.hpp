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

    std::vector<Tensor> parameters() const {
        std::vector<Tensor> params = {};
        for (const auto& param : parameters_) {
            params.push_back(param.tensor);
        }
        for (const auto& child : modules_) {
            auto child_params = child.module->parameters();
            params.insert(params.end(), child_params.begin(), child_params.end());
        }

        return params;
    }

    std::vector<std::pair<std::string, Tensor>> namedParameters() const {
        std::vector<std::pair<std::string, Tensor>> named_params;

        for (const auto& param : parameters_) {
            named_params.emplace_back(param.name, param.tensor);
        }

        for (const auto& child : modules_) {
            auto child_params = child.module->namedParameters();

            for (const auto& [name, tensor] : child_params) {
                named_params.emplace_back(child.name + "." + name, tensor);
            }
        }

        return named_params;
    }

    virtual ~Module() = default;
    virtual void train(bool mode = true) {
        training_ = mode;
        for (auto& child : modules_) {
            child.module->train(mode);
        }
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

    Tensor registerParameter(std::string name, Tensor parameter);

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
    struct NamedParameter {
        std::string name;
        Tensor tensor;
    };

    void validateRegistrationName(const std::string& name) const;

    bool training_ = true;
    std::vector<NamedModule> modules_;
    std::vector<NamedParameter> parameters_;
};

} // namespace neuro::nn