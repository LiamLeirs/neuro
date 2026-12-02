#pragma once

#include <cstddef>
#include <functional>
#include <memory>

namespace neuro {

class HookHandle {
public:
    template <typename Registry>
    HookHandle(const std::shared_ptr<Registry>& registry, std::size_t id)
        : remove_fn_([weak = std::weak_ptr<Registry>(registry), id]() {
              if (auto locked = weak.lock()) {
                  locked->erase(id);
              }
          }) {}

    void remove() {
        if (remove_fn_) {
            remove_fn_();
        }
    }

private:
    std::function<void()> remove_fn_;
};

} // namespace neuro