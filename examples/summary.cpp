#include "neuro/nn/Summary.hpp"

#include "neuro/models/blocks/ResidualBlock.hpp"

#include <iostream>

int main() {
    using namespace neuro;

    std::cout << "\nIdentity shortcut:\n\n";

    models::blocks::ResidualBlock identity(64);
    nn::summary(identity);

    std::cout << "\nProjection shortcut:\n\n";

    models::blocks::ResidualBlock projection(64, 128, 2);
    nn::summary(projection);

    return 0;
}