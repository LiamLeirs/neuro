#include "neuro/GradMode.hpp"
#include "neuro/Serialization.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/data/CIFAR10Dataset.hpp"
#include "neuro/interpret/GradCAM.hpp"
#include "neuro/models/ResNet.hpp"
#include "neuro/viz/Heatmap.hpp"
#include "neuro/viz/Image.hpp"

#include <array>
#include <arrayfire.h>
#include <iostream>
#include <string>
#include <vector>

// Include the serialization header used in your
// existing ResNet18 training example.

using namespace neuro;

namespace {

const std::array<std::string, 10> CLASS_NAMES = {
    "Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"};

const Tensor MEAN({0.4914f, 0.4822f, 0.4465f});
const Tensor STD({0.2470f, 0.2435f, 0.2616f});

const std::vector<std::string> TARGET_LAYERS = {"stages.0.1", "stages.1.1", "stages.2.1",
                                                "stages.3.1"};
Tensor normalize(const Tensor& image) {
    const auto dims = image.shape();

    af::array mean = af::moddims(MEAN.data(), af::dim4(1, 3, 1, 1));

    af::array std = af::moddims(STD.data(), af::dim4(1, 3, 1, 1));

    af::array normalized = (image.data() - af::tile(mean, dims[0], 1, dims[2], dims[3])) /
                           af::tile(std, dims[0], 1, dims[2], dims[3]);

    return Tensor(normalized, false);
}

std::size_t predict(nn::Module& model, const Tensor& image) {
    NoGradGuard guard;

    auto logits = model(image);

    af::array values;
    af::array indices;

    af::max(values, indices, logits.data(), 1);

    return indices.as(u32).scalar<unsigned>();
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "Usage: resnet18_gradcam "
                      << "<checkpoint> <test_batch> [sample_index]\n";

            return 1;
        }

        const std::string checkpoint_path = argv[1];
        const std::string dataset_path = argv[2];

        const std::size_t sample_index = argc > 3 ? std::stoull(argv[3]) : 0;

        // ==================== Model ====================

        models::ResNet18 model(10, models::ResNetStem::CIFAR);

        model.loadStateDict(load(checkpoint_path));
        model.eval();

        std::cout << "Loaded ResNet18 checkpoint: " << checkpoint_path << '\n';

        // ==================== Dataset ====================

        CIFAR10Dataset dataset(std::vector<std::string>{dataset_path});

        const std::vector<std::size_t> indices = {sample_index};

        auto sample = dataset.getBatch(indices);

        // Expected shape: (1, 3, 32, 32)
        Tensor image = sample.first;

        Tensor normalized = normalize(image);

        const auto ground_truth =
            static_cast<std::size_t>(sample.second.data().as(u32).scalar<unsigned>());
        // ==================== Prediction ====================

        const auto predicted = predict(model, normalized);

        std::cout << "\nSample: " << sample_index << '\n';
        std::cout << "Ground truth: " << CLASS_NAMES.at(ground_truth) << '\n';

        std::cout << "Prediction:   " << CLASS_NAMES.at(predicted) << '\n';

        std::cout << "Correct:      " << (predicted == ground_truth ? "Yes" : "No") << "\n\n";

        // ==================== Grad-CAM ====================

        af::array overlays = image.data();

        for (const auto& layer : TARGET_LAYERS) {
            std::cout << "Generating Grad-CAM for " << layer << "...\n";

            interpret::GradCAM cam(model, layer);
            Tensor heatmap = cam.generate(normalized, predicted);

            std::cout << "  Heatmap resolution: " << heatmap.shape()[2] << " x "
                      << heatmap.shape()[3] << '\n';

            Tensor overlay = viz::overlayHeatmap(image, heatmap, 0.5f, viz::Colormap::Jet);

            overlays = af::join(0, overlays, overlay.data());
        }

        // ==================== Visualization ====================

        viz::showImages(Tensor(overlays, false), 2, 3);

        return 0;

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}