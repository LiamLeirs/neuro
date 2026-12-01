#include "neuro/Serialization.hpp"
#include "neuro/Trainer.hpp"
#include "neuro/data/CIFAR10Dataset.hpp"
#include "neuro/data/DataLoader.hpp"
#include "neuro/data/TransformDataset.hpp"
#include "neuro/data/transforms/Compose.hpp"
#include "neuro/data/transforms/Normalize.hpp"
#include "neuro/data/transforms/RandomCrop.hpp"
#include "neuro/data/transforms/RandomHorizontalFlip.hpp"
#include "neuro/metrics/Accuracy.hpp"
#include "neuro/models/ResNet.hpp"
#include "neuro/nn/Summary.hpp"
#include "neuro/nn/loss/CrossEntropyLoss.hpp"
#include "neuro/optim/AdamW.hpp"
#include "neuro/optim/CosineAnnealingLR.hpp"
#include "neuro/training/ModelCheckpoint.hpp"
#include "neuro/viz/Plot.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

using namespace neuro;
using namespace transforms;

int main(int argc, char** argv) {
    constexpr std::size_t BATCH_SIZE = 64;
    constexpr std::size_t NUM_EPOCHS = 100;
    constexpr double LR = 1e-3;
    constexpr double MIN_LR = 1e-5;
    constexpr double WEIGHT_DECAY = 1e-4;

    const bool smoke_test = argc > 1 && std::string_view(argv[1]) == "--smoke";

    const std::size_t epochs = smoke_test ? 1 : NUM_EPOCHS;

    const std::string directory = "data/cifar10/";

    const std::filesystem::path output_dir =
        smoke_test ? "results/resnet18_smoke" : "results/resnet18";

    std::filesystem::create_directories(output_dir);

    const auto checkpoint_path = output_dir / "best_model.neuro";

    // Dataset
    std::vector<std::string> train_files;

    for (int i = 1; i <= 4; ++i) {
        train_files.push_back(directory + "data_batch_" + std::to_string(i) + ".bin");
    }

    CIFAR10Dataset train_dataset(train_files);
    CIFAR10Dataset val_dataset({directory + "data_batch_5.bin"});
    CIFAR10Dataset test_dataset({directory + "test_batch.bin"});

    // Preprocessing and augmentation
    const std::vector<float> mean{0.4914f, 0.4822f, 0.4465f};
    const std::vector<float> stddev{0.2470f, 0.2435f, 0.2616f};

    TransformDataset train(train_dataset, Compose(RandomCrop(32, 32, 4), RandomHorizontalFlip(0.5),
                                                  Normalize(mean, stddev)));

    TransformDataset val(val_dataset, Normalize(mean, stddev));
    TransformDataset test(test_dataset, Normalize(mean, stddev));

    DataLoader train_loader(train, BATCH_SIZE, true);
    DataLoader val_loader(val, BATCH_SIZE, false);
    DataLoader test_loader(test, BATCH_SIZE, false);

    // Model
    models::ResNet18 model(10, models::ResNetStem::CIFAR);

    nn::summary(model);

    // Training configuration
    nn::CrossEntropyLoss criterion;

    AdamW optim(model.parameters(), LR, 0.9, 0.999, 1e-8, WEIGHT_DECAY);

    CosineAnnealingLR scheduler(optim, NUM_EPOCHS, MIN_LR);

    ModelCheckpoint checkpoint(checkpoint_path, PlateauMode::Max);

    Trainer trainer(model, optim, criterion);

    trainer.setVerbosity(Verbosity::Batch);
    trainer.setProfiling(true);

    trainer.addMetric<metrics::Accuracy>("accuracy");
    trainer.setScheduler(scheduler);
    trainer.setCheckpoint(checkpoint, "val_accuracy");

    std::cout << "\nTraining configuration\n"
              << "----------------------\n"
              << "Model:           ResNet18 (CIFAR)\n"
              << "Batch size:      " << BATCH_SIZE << '\n'
              << "Epochs:          " << epochs << '\n'
              << "Optimizer:       AdamW\n"
              << "Learning rate:   " << LR << '\n'
              << "Weight decay:    " << WEIGHT_DECAY << '\n'
              << "Scheduler:       CosineAnnealingLR\n"
              << "Minimum LR:      " << MIN_LR << '\n'
              << "Checkpoint:      " << checkpoint_path << '\n'
              << "Smoke test:      " << (smoke_test ? "Yes" : "No") << "\n\n";

    // Training
    const auto start = std::chrono::steady_clock::now();

    const auto history = trainer.fit(train_loader, val_loader, epochs);

    const auto end = std::chrono::steady_clock::now();

    const double elapsed_seconds = std::chrono::duration<double>(end - start).count();

    if (history.empty()) {
        std::cerr << "No training epochs completed.\n";
        return 1;
    }

    // Identify best epoch
    const auto best =
        std::max_element(history.begin(), history.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.at("val_accuracy") < rhs.at("val_accuracy");
        });

    const auto best_epoch = std::distance(history.begin(), best) + 1;

    // Save the final training state before restoring best weights
    saveCheckpoint(trainer.stateDict(), output_dir / "training_checkpoint.neuro");

    // Restore best validation checkpoint
    model.loadStateDict(load(checkpoint_path));

    // Final evaluation
    const auto results = trainer.evaluate(test_loader);

    // Training curves
    viz::Plot plot;

    plot.addSeries(history, "loss", "Training")
        .addSeries(history, "val_loss", "Validation")
        .title("ResNet18 - CIFAR-10 Loss")
        .xlabel("Epoch")
        .ylabel("Loss")
        .save((output_dir / "loss.svg").string());

    plot.clear()
        .addSeries(history, "accuracy", "Training")
        .addSeries(history, "val_accuracy", "Validation")
        .title("ResNet18 - CIFAR-10 Accuracy")
        .xlabel("Epoch")
        .ylabel("Accuracy")
        .save((output_dir / "accuracy.svg").string());

    plot.clear()
        .addSeries(history, "lr", "Learning rate")
        .title("ResNet18 - Learning Rate")
        .xlabel("Epoch")
        .ylabel("Learning Rate")
        .save((output_dir / "lr.svg").string());

    // Experiment results
    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\n========================================\n"
              << "          Training results\n"
              << "========================================\n"
              << "Completed epochs:    " << history.size() << '\n'
              << "Training time:       " << elapsed_seconds / 60.0 << " minutes\n"
              << "Time per epoch:      " << elapsed_seconds / history.size() << " seconds\n"
              << "Best epoch:          " << best_epoch << '\n'
              << "Best val accuracy:   " << best->at("val_accuracy") * 100.0 << "%\n"
              << "Best val loss:       " << best->at("val_loss") << '\n'
              << "Test accuracy:       " << results.at("accuracy") * 100.0 << "%\n"
              << "Test loss:           " << results.at("loss") << '\n'
              << "========================================\n"
              << "\nResults saved to: " << output_dir << '\n';

    return 0;
}