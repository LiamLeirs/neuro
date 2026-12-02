#include "neuro/Tensor.hpp"
#include "neuro/viz/FeatureMaps.hpp"

#include <arrayfire.h>

using namespace neuro;

int main() {
    Tensor activations(af::randu(1, 32, 32, 32, f32));

    viz::showFeatureMaps(activations, 0, 16);

    return 0;
}