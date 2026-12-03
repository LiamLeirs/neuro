#include "neuro/GradMode.hpp"
#include "neuro/Serialization.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/data/CIFAR10Dataset.hpp"
#include "neuro/interpret/GradCAM.hpp"
#include "neuro/interpret/LayerCAM.hpp"
#include "neuro/models/ResNet.hpp"
#include "neuro/viz/Heatmap.hpp"
#include "neuro/viz/Image.hpp"

#include <array>
#include <arrayfire.h>
#include <iostream>
#include <string>
#include <vector>

using namespace neuro;

namespace {

const std::array<std::string, 10> CLASS_NAMES = {
    "Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"};

const std::vector<std::string> TARGET_LAYERS = {"stages.0.1", "stages.1.1", "stages.2.1",
                                                "stages.3.1"};

constexpr float OVERLAY_ALPHA = 0.5f;
constexpr auto COLORMAP = viz::Colormap::Jet;

Tensor normalize(const Tensor& image) {
    const Tensor mean({0.4914f, 0.4822f, 0.4465f});
    const Tensor stddev({0.2470f, 0.2435f, 0.2616f});

    const auto dims = image.shape();

    af::array means = af::moddims(mean.data(), af::dim4(1, 3, 1, 1));

    af::array stds = af::moddims(stddev.data(), af::dim4(1, 3, 1, 1));

    af::array normalized = (image.data() - af::tile(means, dims[0], 1, dims[2], dims[3])) /
                           af::tile(stds, dims[0], 1, dims[2], dims[3]);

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

template <typename CAM>
af::array generateOverlays(nn::Module& model, const Tensor& image, const Tensor& normalized,
                           std::size_t class_index, const std::string& method_name) {

    af::array overlays = image.data();

    std::cout << "\nGenerating " << method_name << "...\n";

    for (const auto& layer : TARGET_LAYERS) {
        CAM cam(model, layer);

        Tensor heatmap = cam.generate(normalized, class_index);

        std::cout << "  " << layer << ": " << heatmap.shape()[2] << " x " << heatmap.shape()[3]
                  << '\n';

        Tensor overlay = viz::overlayHeatmap(image, heatmap, OVERLAY_ALPHA, COLORMAP);

        overlays = af::join(0, overlays, overlay.data());
    }

    return overlays;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "Usage: resnet18_cam_comparison "
                      << "<checkpoint> <test_batch> "
                      << "[sample_index] [class_index]\n";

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

        Tensor image = sample.first;
        Tensor normalized = normalize(image);

        const auto ground_truth =
            static_cast<std::size_t>(sample.second.data().as(u32).scalar<unsigned>());

        // ==================== Prediction ====================

        const auto predicted = predict(model, normalized);

        const std::size_t target_class = argc > 4 ? std::stoull(argv[4]) : predicted;

        if (target_class >= CLASS_NAMES.size()) {
            throw std::out_of_range("Invalid target class");
        }

        std::cout << "\nSample:       " << sample_index << '\n';
        std::cout << "Ground truth: " << CLASS_NAMES.at(ground_truth) << '\n';
        std::cout << "Prediction:   " << CLASS_NAMES.at(predicted) << '\n';
        std::cout << "Target class: " << CLASS_NAMES.at(target_class) << '\n';
        std::cout << "Correct:      " << (predicted == ground_truth ? "Yes" : "No") << '\n';

        // ==================== Grad-CAM ====================

        af::array gradcam_overlays = generateOverlays<interpret::GradCAM>(model, image, normalized,
                                                                          target_class, "Grad-CAM");

        // ==================== Layer-CAM ====================

        af::array layercam_overlays = generateOverlays<interpret::LayerCAM>(
            model, image, normalized, target_class, "Layer-CAM");

        // ==================== Visualization ====================

        af::array comparison = af::join(0, gradcam_overlays, layercam_overlays);

        std::cout << "\nDisplaying CAM comparison\n";
        std::cout << "  Top row:    Grad-CAM\n";
        std::cout << "  Bottom row: Layer-CAM\n";
        std::cout << "  Columns: Original, Stage 1, Stage 2, "
                  << "Stage 3, Stage 4\n";

        viz::showImages(Tensor(comparison, false), 2, static_cast<int>(TARGET_LAYERS.size() + 1));

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}