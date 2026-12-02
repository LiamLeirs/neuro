#pragma once

#include "neuro/Tensor.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace neuro::nn {

class HookHandle;
class Module;

using StateDict = std::map<std::string, Tensor>;
using HookCallback = std::function<void(const Module&, const Tensor&, const Tensor&)>;
using HookRegistry = std::map<std::size_t, HookCallback>;

class Module {
public:
    virtual Tensor forward(const Tensor& input) const = 0;

    Tensor operator()(const Tensor& input) const {

        Tensor output = forward(input);

        if (forward_hooks_) {
            for (const auto& [id, callback] : *forward_hooks_) {
                callback(*this, input, output);
            }
        }

        return output;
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

    /// Returns immediate registered child modules.
    std::vector<std::pair<std::string, Module*>> namedChildren();

    /// Returns all modules recursively in depth-first registration order.
    /// The root module is included with an empty name.
    /// Returned pointers are non-owning.
    std::vector<std::pair<std::string, Module*>> namedModules();

    std::vector<std::pair<std::string, const Module*>> namedModules() const;

    /// Retrieves a submodule using a dot-separated hierarchical path.
    /// An empty path returns the current module.
    /// Throws std::invalid_argument if the path is invalid or not found.
    Module& getSubmodule(const std::string& path);

    const Module& getSubmodule(const std::string& path) const;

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

    /// Registers a callback executed after each forward pass
    /// through operator().
    /// Hooks execute in registration order.
    /// Destroying the returned handle does not remove the hook.
    /// Modifying the hook registry during hook execution
    /// is unsupported.
    /// Hook registration and removal are not thread-safe.
    HookHandle registerForwardHook(HookCallback callback);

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

    template <typename ModuleType>
    static void collectNamedModules(ModuleType* module, const std::string& prefix,
                                    std::vector<std::pair<std::string, ModuleType*>>& result) {

        result.emplace_back(prefix, module);

        for (const auto& [name, child] : module->namedChildren()) {
            const auto child_prefix = prefix.empty() ? name : prefix + "." + name;

            collectNamedModules(child, child_prefix, result);
        }
    }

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
    std::shared_ptr<HookRegistry> forward_hooks_;
    std::size_t next_hook_id_ = 0;
};

class HookHandle {
public:
    void remove() {
        if (auto registry = registry_.lock()) {
            registry->erase(id_);
        }
    }

private:
    friend class Module;

    HookHandle(const std::shared_ptr<HookRegistry>& registry, std::size_t id)
        : registry_(registry), id_(id) {}

    std::weak_ptr<HookRegistry> registry_;
    std::size_t id_;
};

} // namespace neuro::nn