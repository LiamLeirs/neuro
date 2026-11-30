#pragma once

#include <af/array.h>
#include <af/gfor.h>

namespace neuro::detail {

inline af::array broadcast(const af::array& lhs, const af::array& rhs, af::batchFunc_t func) {
    const bool previous = af::gforGet();

    try {
        return af::batchFunc(lhs, rhs, func);
    } catch (...) {
        af::gforSet(previous);
        throw;
    }
}

} // namespace neuro::detail