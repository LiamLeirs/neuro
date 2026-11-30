#pragma once

#include "neuro/Tensor.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace neuro::nn {

using StateDict = std::map<std::string, Tensor>;

class Module {
public:
    virtual Tensor forward(const Tensor& input) const = 0;

    Tensor operator()(const Tensor& input) const {
        return forward(input);
    };

    std::vector<Tensor> parameters() const;

    std::vector<std::pair<std::string, Tensor>> namedParameters(bool recurse = true) const {
        std::vector<std::pair<std::string, Tensor>> result;
        collectNamedTensors(&Module::parameters_, "", result, recurse);
        return result;
    }

    std::vector<std::pair<std::string, Tensor>> namedBuffers(bool recurse = true) const {
        std::vector<std::pair<std::string, Tensor>> result;
        collectNamedTensors(&Module::buffers_, "", result, recurse);
        return result;
    }

    std::vector<std::pair<std::string, const Module*>> namedChildren() const {
        std::vector<std::pair<std::string, const Module*>> result;
        result.reserve(modules_.size());

        for (const auto& child : modules_) {
            result.emplace_back(child.name, child.module.get());
        }

        return result;
    }

    virtual std::string typeName() const {
        return "Module";
    }

    StateDict stateDict() const;

    /// Restores registered parameters and buffers from a compatible state.
    /// Must not be called while a pending backward pass depends on these tensors.
    void loadStateDict(const StateDict& state);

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

    Tensor registerBuffer(std::string name, Tensor buffer);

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
    struct NamedTensor {
        std::string name;
        Tensor tensor;
    };

    void collectNamedTensors(const std::vector<NamedTensor> Module::* registry,
                             const std::string& prefix,
                             std::vector<std::pair<std::string, Tensor>>& result,
                             bool recurse) const;

    void validateRegistrationName(const std::string& name) const;

    void validateStateDict(const StateDict& state) const;

    bool training_ = true;
    std::vector<NamedModule> modules_;
    std::vector<NamedTensor> parameters_;
    std::vector<NamedTensor> buffers_;
};

} // namespace neuro::nn