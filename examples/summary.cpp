#include "neuro/nn/Summary.hpp"

#include "neuro/models/ResNet.hpp"

int main() {
    using namespace neuro;

    {
        models::ResNet18 model(1000);
        nn::summary(model);
    }

    {
        models::ResNet18 model(10, models::ResNetStem::CIFAR);
        nn::summary(model);
    }

    {
        models::ResNet34 model(1000);
        nn::summary(model);
    }

    {
        models::ResNet34 model(10, models::ResNetStem::CIFAR);
        nn::summary(model);
    }

    return 0;
}