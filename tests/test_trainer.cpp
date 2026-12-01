#include "neuro/GradMode.hpp"
#include "neuro/Serialization.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/Trainer.hpp"
#include "neuro/data/DataLoader.hpp"
#include "neuro/data/TensorDataset.hpp"
#include "neuro/metrics/Metric.hpp"
#include "neuro/nn/BatchNorm1D.hpp"
#include "neuro/nn/Linear.hpp"
#include "neuro/nn/Sequential.hpp"
#include "neuro/nn/loss/MSELoss.hpp"
#include "neuro/optim/ReduceLROnPlateau.hpp"
#include "neuro/optim/SGD.hpp"
#include "neuro/optim/StepLR.hpp"
#include "neuro/training/ModelCheckpoint.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace neuro;

namespace {

class MutableMetric : public metrics::Metric {
public:
    explicit MutableMetric(const double& value) : value_(value) {}

    void update(const Tensor&, const Tensor&) override {}

    double compute() const override {
        return value_;
    }

    void reset() override {}

private:
    const double& value_;
};

// Counts the number of samples processed.
// Useful for verifying metric lifecycle management.
class SampleCountMetric : public metrics::Metric {
public:
    void update(const Tensor& predictions, const Tensor& targets) override {
        count_ += predictions.shape()[0];
    }

    double compute() const override {
        return static_cast<double>(count_);
    }

    void reset() override {
        count_ = 0;
    }

private:
    std::size_t count_ = 0;
};

// Verifies that metric updates run without gradient tracking.
class GradModeMetric : public metrics::Metric {
public:
    void update(const Tensor& predictions, const Tensor& targets) override {
        if (GradMode::isEnabled()) {
            enabled_count_++;
        }
    }

    double compute() const override {
        return static_cast<double>(enabled_count_);
    }

    void reset() override {
        enabled_count_ = 0;
    }

private:
    std::size_t enabled_count_ = 0;
};

// Tests forwarding constructor arguments through addMetric().
class ConfigurableMetric : public metrics::Metric {
public:
    explicit ConfigurableMetric(double value) : value_(value) {}

    void update(const Tensor&, const Tensor&) override {}

    double compute() const override {
        return value_;
    }

    void reset() override {}

private:
    double value_;
};

class TrainerTest : public ::testing::Test {
protected:
    // Regression dataset: y = 2x + 1.
    TensorDataset dataset{
        std::vector<Tensor>{Tensor{0.0f}, Tensor{1.0f}, Tensor{2.0f}, Tensor{3.0f}, Tensor{4.0f}},
        std::vector<Tensor>{Tensor{1.0f}, Tensor{3.0f}, Tensor{5.0f}, Tensor{7.0f}, Tensor{9.0f}}};

    DataLoader loader{dataset, 2, false};

    nn::Linear model{1, 1};
    nn::MSELoss criterion;
    SGD optim{model.parameters(), 0.01};

    Trainer trainer{model, optim, criterion, TrainerConfig{.verbosity = Verbosity::Silent}};

    // Copies parameter values to CPU memory.
    std::vector<std::vector<float>> snapshotParameters() {
        std::vector<std::vector<float>> snapshots;

        for (const auto& param : model.parameters()) {
            std::vector<float> values(param.data().elements());
            param.data().as(f32).host(values.data());
            snapshots.push_back(std::move(values));
        }

        return snapshots;
    }

    // Copies gradient values to CPU memory.
    std::vector<std::vector<float>> snapshotGradients() {
        std::vector<std::vector<float>> snapshots;

        for (const auto& param : model.parameters()) {
            std::vector<float> values(param.grad().elements());
            param.grad().as(f32).host(values.data());
            snapshots.push_back(std::move(values));
        }

        return snapshots;
    }
};

class TrainerCheckpointTest : public TrainerTest {
protected:
    std::filesystem::path directory;
    std::filesystem::path path;

    void SetUp() override {
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();

        directory = std::filesystem::temp_directory_path() /
                    ("neuro_trainer_checkpoint_" + std::to_string(timestamp));

        std::filesystem::create_directory(directory);
        path = directory / "best.neuro";
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
    }

    std::vector<std::vector<float>> snapshotCheckpoint() {
        const auto state = load(path);

        std::vector<std::vector<float>> snapshots;

        for (const auto& [name, param] : model.namedParameters()) {
            const auto& tensor = state.at(name);

            std::vector<float> values(tensor.data().elements());
            tensor.data().as(f32).host(values.data());

            snapshots.push_back(std::move(values));
        }

        return snapshots;
    }
};

class ScopedOutputCapture {
public:
    ScopedOutputCapture() : previous_(std::cout.rdbuf(stream_.rdbuf())) {}

    ~ScopedOutputCapture() {
        std::cout.rdbuf(previous_);
    }

    ScopedOutputCapture(const ScopedOutputCapture&) = delete;
    ScopedOutputCapture& operator=(const ScopedOutputCapture&) = delete;

    std::string str() const {
        return stream_.str();
    }

private:
    std::ostringstream stream_;
    std::streambuf* previous_;
};

} // namespace

// ============================================================
// Constructor
// ============================================================

TEST_F(TrainerTest, AcceptsValidCriterion) {
    EXPECT_NO_THROW(Trainer(model, optim, criterion));
}

TEST_F(TrainerTest, RejectsEmptyCriterion) {
    LossFunction empty;

    EXPECT_THROW(Trainer(model, optim, empty), std::invalid_argument);
}

TEST_F(TrainerTest, AcceptsLambdaCriterion) {
    LossFunction loss = [](const Tensor& predictions, const Tensor& targets) {
        return (predictions - targets).abs().mean();
    };

    EXPECT_NO_THROW(Trainer(model, optim, loss));
}

// ============================================================
// Metric registration
// ============================================================

TEST_F(TrainerTest, RegistersMetricThroughUniquePointer) {
    trainer.addMetric("samples", std::make_unique<SampleCountMetric>());

    auto results = trainer.evaluate(loader);

    EXPECT_TRUE(results.contains("samples"));
    EXPECT_DOUBLE_EQ(results.at("samples"), 5.0);
}

TEST_F(TrainerTest, RegistersMetricThroughTemplate) {
    trainer.addMetric<SampleCountMetric>("samples");

    auto results = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(results.at("samples"), 5.0);
}

TEST_F(TrainerTest, RegistersMultipleMetrics) {
    trainer.addMetric<SampleCountMetric>("samples");
    trainer.addMetric<GradModeMetric>("grad_mode");

    auto results = trainer.evaluate(loader);

    EXPECT_EQ(results.size(), 3u);
    EXPECT_TRUE(results.contains("loss"));
    EXPECT_TRUE(results.contains("samples"));
    EXPECT_TRUE(results.contains("grad_mode"));
}

TEST_F(TrainerTest, RejectsEmptyMetricName) {
    EXPECT_THROW(trainer.addMetric<SampleCountMetric>(""), std::invalid_argument);
}

TEST_F(TrainerTest, RejectsNullMetric) {
    EXPECT_THROW(trainer.addMetric("invalid", nullptr), std::invalid_argument);
}

TEST_F(TrainerTest, RejectsDuplicateMetricName) {
    trainer.addMetric<SampleCountMetric>("samples");

    EXPECT_THROW(trainer.addMetric<SampleCountMetric>("samples"), std::invalid_argument);
}

TEST_F(TrainerTest, RejectsReservedLossName) {
    EXPECT_THROW(trainer.addMetric<SampleCountMetric>("loss"), std::invalid_argument);
}

TEST_F(TrainerTest, FailedRegistrationPreservesExistingMetric) {
    trainer.addMetric<ConfigurableMetric>("custom", 42.0);

    EXPECT_THROW(trainer.addMetric<ConfigurableMetric>("custom", 99.0), std::invalid_argument);

    auto results = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(results.at("custom"), 42.0);
}

TEST_F(TrainerTest, ForwardsMetricConstructorArguments) {
    trainer.addMetric<ConfigurableMetric>("custom", 42.5);

    auto results = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(results.at("custom"), 42.5);
}

TEST_F(TrainerTest, ForwardsLvalueConstructorArgument) {
    double value = 17.5;

    trainer.addMetric<ConfigurableMetric>("custom", value);

    auto results = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(results.at("custom"), 17.5);
}

// ============================================================
// Training
// ============================================================

TEST_F(TrainerTest, TrainingUpdatesParameters) {
    auto before = snapshotParameters();

    trainer.fit(loader, 1);

    auto after = snapshotParameters();

    EXPECT_NE(before, after);
}

TEST_F(TrainerTest, TrainingReducesLoss) {
    double initial_loss = trainer.evaluate(loader).at("loss");

    trainer.fit(loader, 10);

    double final_loss = trainer.evaluate(loader).at("loss");

    EXPECT_LT(final_loss, initial_loss);
}

TEST_F(TrainerTest, TrainingProducesFiniteLoss) {
    auto history = trainer.fit(loader, 5);

    for (const auto& epoch : history) {
        EXPECT_TRUE(std::isfinite(epoch.at("loss")));
        EXPECT_GE(epoch.at("loss"), 0.0);
    }
}

TEST_F(TrainerTest, ZeroEpochsDoesNotModifyParameters) {
    auto before = snapshotParameters();

    auto history = trainer.fit(loader, 0);

    EXPECT_TRUE(history.empty());
    EXPECT_EQ(before, snapshotParameters());
}

// ============================================================
// Training history
// ============================================================

TEST_F(TrainerTest, HistoryContainsOneEntryPerEpoch) {
    auto history = trainer.fit(loader, 5);

    EXPECT_EQ(history.size(), 5u);
}

TEST_F(TrainerTest, HistoryContainsLoss) {
    auto history = trainer.fit(loader, 3);

    for (const auto& epoch : history) {
        EXPECT_TRUE(epoch.contains("loss"));
    }
}

TEST_F(TrainerTest, HistoryContainsRegisteredMetrics) {
    trainer.addMetric<SampleCountMetric>("samples");

    auto history = trainer.fit(loader, 3);

    for (const auto& epoch : history) {
        EXPECT_TRUE(epoch.contains("loss"));
        EXPECT_TRUE(epoch.contains("samples"));
        EXPECT_DOUBLE_EQ(epoch.at("samples"), 5.0);
    }
}

TEST_F(TrainerTest, HistoryIsIndependentBetweenFitCalls) {
    auto first_history = trainer.fit(loader, 3);
    auto second_history = trainer.fit(loader, 2);

    EXPECT_EQ(first_history.size(), 3u);
    EXPECT_EQ(second_history.size(), 2u);
}

TEST_F(TrainerTest, HistoryWorksWithoutRegisteredMetrics) {
    auto history = trainer.fit(loader, 2);

    for (const auto& epoch : history) {
        EXPECT_EQ(epoch.size(), 2u);
        EXPECT_TRUE(epoch.contains("loss"));
        EXPECT_DOUBLE_EQ(epoch.at("lr"), 0.01);
    }
}

// ============================================================
// Evaluation
// ============================================================

TEST_F(TrainerTest, EvaluationReturnsLoss) {
    auto results = trainer.evaluate(loader);

    EXPECT_TRUE(results.contains("loss"));
    EXPECT_TRUE(std::isfinite(results.at("loss")));
    EXPECT_GE(results.at("loss"), 0.0);
}

TEST_F(TrainerTest, EvaluationDoesNotModifyParameters) {
    auto before = snapshotParameters();

    trainer.evaluate(loader);

    EXPECT_EQ(before, snapshotParameters());
}

TEST_F(TrainerTest, EvaluationDoesNotModifyGradients) {
    trainer.fit(loader, 1);

    auto before = snapshotGradients();

    trainer.evaluate(loader);

    EXPECT_EQ(before, snapshotGradients());
}

TEST_F(TrainerTest, RepeatedEvaluationProducesSameLoss) {
    auto first = trainer.evaluate(loader);
    auto second = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(first.at("loss"), second.at("loss"));
}

TEST_F(TrainerTest, EvaluationReturnsSampleWeightedLoss) {
    // The dataset contains five samples with batch size two.
    // The last batch contains only one sample.
    double total_loss = 0.0;
    std::size_t total_samples = 0;

    {
        NoGradGuard guard;

        for (auto [x, y] : loader) {
            Tensor output = model(x);
            Tensor loss = criterion(output, y);

            std::size_t batch_size = x.shape()[0];

            total_loss += loss.data().as(f64).scalar<double>() * batch_size;

            total_samples += batch_size;
        }
    }

    double expected_loss = total_loss / total_samples;

    auto results = trainer.evaluate(loader);

    EXPECT_NEAR(results.at("loss"), expected_loss, 1e-6);
}

// ============================================================
// Metric lifecycle
// ============================================================

TEST_F(TrainerTest, MetricsResetBetweenTrainingEpochs) {
    trainer.addMetric<SampleCountMetric>("samples");

    auto history = trainer.fit(loader, 3);

    for (const auto& epoch : history) {
        EXPECT_DOUBLE_EQ(epoch.at("samples"), 5.0);
    }
}

TEST_F(TrainerTest, MetricsResetBetweenEvaluations) {
    trainer.addMetric<SampleCountMetric>("samples");

    auto first = trainer.evaluate(loader);
    auto second = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(first.at("samples"), 5.0);
    EXPECT_DOUBLE_EQ(second.at("samples"), 5.0);
}

TEST_F(TrainerTest, MetricsResetBetweenTrainingAndEvaluation) {
    trainer.addMetric<SampleCountMetric>("samples");

    trainer.fit(loader, 3);

    auto results = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(results.at("samples"), 5.0);
}

TEST_F(TrainerTest, MetricsResetBetweenEvaluationAndTraining) {
    trainer.addMetric<SampleCountMetric>("samples");

    trainer.evaluate(loader);

    auto history = trainer.fit(loader, 1);

    EXPECT_DOUBLE_EQ(history.front().at("samples"), 5.0);
}

// ============================================================
// Gradient mode
// ============================================================

TEST_F(TrainerTest, TrainingMetricUpdatesDisableGradMode) {
    trainer.addMetric<GradModeMetric>("grad_mode");

    auto history = trainer.fit(loader, 2);

    for (const auto& epoch : history) {
        EXPECT_DOUBLE_EQ(epoch.at("grad_mode"), 0.0);
    }
}

TEST_F(TrainerTest, EvaluationMetricUpdatesDisableGradMode) {
    trainer.addMetric<GradModeMetric>("grad_mode");

    auto results = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(results.at("grad_mode"), 0.0);
}

TEST_F(TrainerTest, EvaluationDisablesGradModeDuringLoss) {
    bool grad_enabled = false;

    LossFunction checking_loss = [&](const Tensor& predictions, const Tensor& targets) {
        grad_enabled |= GradMode::isEnabled();

        return criterion(predictions, targets);
    };

    Trainer checking_trainer(model, optim, checking_loss, {.verbosity = Verbosity::Silent});

    checking_trainer.evaluate(loader);

    EXPECT_FALSE(grad_enabled);
}

TEST_F(TrainerTest, EvaluationRestoresGradMode) {
    bool previous = GradMode::isEnabled();

    trainer.evaluate(loader);

    EXPECT_EQ(GradMode::isEnabled(), previous);
}

TEST_F(TrainerTest, EvaluationPreservesDisabledGradMode) {
    NoGradGuard guard;

    trainer.evaluate(loader);

    EXPECT_FALSE(GradMode::isEnabled());
}

TEST_F(TrainerTest, TrainingRestoresGradModeAfterMetricUpdates) {
    trainer.addMetric<GradModeMetric>("grad_mode");

    bool previous = GradMode::isEnabled();

    trainer.fit(loader, 2);

    EXPECT_EQ(GradMode::isEnabled(), previous);
}

TEST_F(TrainerTest, EvaluationRestoresGradModeAfterException) {
    LossFunction throwing_loss = [](const Tensor&, const Tensor&) -> Tensor {
        throw std::runtime_error("Loss failed");
    };

    Trainer throwing_trainer(model, optim, throwing_loss, {.verbosity = Verbosity::Silent});

    bool previous = GradMode::isEnabled();

    EXPECT_THROW(throwing_trainer.evaluate(loader), std::runtime_error);

    EXPECT_EQ(GradMode::isEnabled(), previous);
}

// ============================================================
// Logging
// ============================================================

TEST_F(TrainerTest, SilentModeProducesNoOutput) {
    testing::internal::CaptureStdout();

    auto history = trainer.fit(loader, 2);

    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_TRUE(output.empty());
    EXPECT_EQ(history.size(), 2u);
}

TEST_F(TrainerTest, VerboseModePrintsEpochResults) {
    Trainer verbose_trainer(model, optim, criterion, {.verbosity = Verbosity::Epoch});

    testing::internal::CaptureStdout();

    verbose_trainer.fit(loader, 2);

    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("Epoch [1/2]"), std::string::npos);
    EXPECT_NE(output.find("Epoch [2/2]"), std::string::npos);
    EXPECT_NE(output.find("loss"), std::string::npos);
}

TEST_F(TrainerTest, VerboseModePrintsRegisteredMetrics) {
    Trainer verbose_trainer(model, optim, criterion, {.verbosity = Verbosity::Epoch});

    verbose_trainer.addMetric<SampleCountMetric>("samples");

    testing::internal::CaptureStdout();

    verbose_trainer.fit(loader, 1);

    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("samples"), std::string::npos);
}

TEST_F(TrainerTest, EvaluationDoesNotPrint) {
    Trainer verbose_trainer(model, optim, criterion, {.verbosity = Verbosity::Epoch});

    testing::internal::CaptureStdout();

    verbose_trainer.evaluate(loader);

    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_TRUE(output.empty());
}

TEST_F(TrainerTest, VerboseDefaultsToTrue) {
    Trainer default_trainer(model, optim, criterion);

    testing::internal::CaptureStdout();

    default_trainer.fit(loader, 1);

    std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("Epoch [1/1]"), std::string::npos);
}

TEST_F(TrainerTest, HistoryContainsValidationMetrics) {
    TensorDataset val_dataset{std::vector<Tensor>{Tensor{5.0f}, Tensor{6.0f}},
                              std::vector<Tensor>{Tensor{11.0f}, Tensor{13.0f}}};

    DataLoader val_loader{val_dataset, 2, false};

    trainer.addMetric<SampleCountMetric>("samples");

    auto history = trainer.fit(loader, val_loader, 3);

    ASSERT_EQ(history.size(), 3u);

    for (const auto& epoch : history) {
        EXPECT_TRUE(std::isfinite(epoch.at("loss")));
        EXPECT_TRUE(std::isfinite(epoch.at("val_loss")));

        EXPECT_DOUBLE_EQ(epoch.at("samples"), 5.0);
        EXPECT_DOUBLE_EQ(epoch.at("val_samples"), 2.0);
        EXPECT_DOUBLE_EQ(epoch.at("lr"), 0.01);
    }
}

TEST_F(TrainerTest, HistoryWithoutValidationOmitsValidationMetrics) {
    trainer.addMetric<SampleCountMetric>("samples");

    auto history = trainer.fit(loader, 2);

    for (const auto& epoch : history) {
        EXPECT_FALSE(epoch.contains("val_loss"));
        EXPECT_FALSE(epoch.contains("val_samples"));
    }
}

TEST_F(TrainerTest, FinalValidationLossMatchesEvaluation) {
    auto history = trainer.fit(loader, loader, 3);
    auto evaluation = trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(history.back().at("val_loss"), evaluation.at("loss"));
}

TEST_F(TrainerTest, ValidationSwitchesModelAndGradientModes) {
    std::vector<bool> training_modes;
    std::vector<bool> gradient_modes;

    LossFunction checking_loss = [&](const Tensor& predictions, const Tensor& targets) {
        training_modes.push_back(model.isTraining());
        gradient_modes.push_back(GradMode::isEnabled());

        return criterion(predictions, targets);
    };

    Trainer checking_trainer(model, optim, checking_loss, {.verbosity = Verbosity::Silent});

    checking_trainer.fit(loader, loader, 2);

    // Three training batches followed by three validation batches.
    const std::vector<bool> expected{true, true, true, false, false, false,
                                     true, true, true, false, false, false};

    EXPECT_EQ(training_modes, expected);
    EXPECT_EQ(gradient_modes, expected);
}

TEST_F(TrainerTest, RejectsReservedHistoryMetricNames) {
    for (const auto* name : {"lr", "val_loss", "val_accuracy", "val_"}) {
        EXPECT_THROW(trainer.addMetric<SampleCountMetric>(name), std::invalid_argument);
    }
}

TEST_F(TrainerTest, EpochSchedulerStepsAfterEachEpoch) {
    StepLR scheduler(optim, 2, 0.5);

    trainer.setScheduler(scheduler);

    auto history = trainer.fit(loader, 4);

    ASSERT_EQ(history.size(), 4u);

    EXPECT_DOUBLE_EQ(history[0].at("lr"), 0.01);
    EXPECT_DOUBLE_EQ(history[1].at("lr"), 0.01);
    EXPECT_DOUBLE_EQ(history[2].at("lr"), 0.005);
    EXPECT_DOUBLE_EQ(history[3].at("lr"), 0.005);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.0025);
}

TEST_F(TrainerTest, EpochSchedulerStepsOnceDespiteValidation) {
    StepLR scheduler(optim, 1, 0.5);

    trainer.setScheduler(scheduler);

    auto history = trainer.fit(loader, loader, 3);

    EXPECT_DOUBLE_EQ(history[0].at("lr"), 0.01);
    EXPECT_DOUBLE_EQ(history[1].at("lr"), 0.005);
    EXPECT_DOUBLE_EQ(history[2].at("lr"), 0.0025);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.00125);
}

TEST_F(TrainerTest, SchedulerStatePersistsBetweenFitCalls) {
    StepLR scheduler(optim, 2, 0.5);

    trainer.setScheduler(scheduler);

    trainer.fit(loader, 1);
    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.01);

    trainer.fit(loader, 1);
    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.005);
}

TEST_F(TrainerTest, ZeroEpochsDoesNotStepScheduler) {
    StepLR scheduler(optim, 1, 0.5);

    trainer.setScheduler(scheduler);

    auto history = trainer.fit(loader, 0);

    EXPECT_TRUE(history.empty());
    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.01);
}

TEST_F(TrainerTest, EvaluationDoesNotStepScheduler) {
    StepLR scheduler(optim, 1, 0.5);

    trainer.setScheduler(scheduler);

    trainer.evaluate(loader);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.01);
}

TEST_F(TrainerTest, RejectsSchedulerWithDifferentOptimizer) {
    SGD other_optimizer(model.parameters(), 0.01);
    StepLR scheduler(other_optimizer, 1, 0.5);

    EXPECT_THROW(trainer.setScheduler(scheduler), std::invalid_argument);
}

TEST_F(TrainerTest, FailedRegistrationPreservesExistingScheduler) {
    StepLR scheduler(optim, 1, 0.5);
    trainer.setScheduler(scheduler);

    SGD other_optimizer(model.parameters(), 0.01);
    StepLR invalid_scheduler(other_optimizer, 1, 0.1);

    EXPECT_THROW(trainer.setScheduler(invalid_scheduler), std::invalid_argument);

    trainer.fit(loader, 1);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.005);
    EXPECT_DOUBLE_EQ(other_optimizer.learningRate(), 0.01);
}

TEST_F(TrainerTest, PlateauSchedulerMonitorsTrainingMetric) {
    trainer.addMetric<ConfigurableMetric>("score", 0.5);

    ReduceLROnPlateau scheduler(optim, PlateauMode::Max, 0.5, 0);

    trainer.setScheduler(scheduler, "score");

    auto history = trainer.fit(loader, 3);

    EXPECT_DOUBLE_EQ(history[0].at("lr"), 0.01);
    EXPECT_DOUBLE_EQ(history[1].at("lr"), 0.01);
    EXPECT_DOUBLE_EQ(history[2].at("lr"), 0.005);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.0025);
}

TEST_F(TrainerTest, PlateauSchedulerMonitorsValidationMetric) {
    trainer.addMetric<ConfigurableMetric>("score", 0.5);

    ReduceLROnPlateau scheduler(optim, PlateauMode::Max, 0.5, 0);

    trainer.setScheduler(scheduler, "val_score");

    auto history = trainer.fit(loader, loader, 3);

    EXPECT_DOUBLE_EQ(history[0].at("lr"), 0.01);
    EXPECT_DOUBLE_EQ(history[1].at("lr"), 0.01);
    EXPECT_DOUBLE_EQ(history[2].at("lr"), 0.005);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.0025);
}

TEST_F(TrainerTest, PlateauSchedulerUsesSelectedMetric) {
    trainer.addMetric<SampleCountMetric>("samples");

    TensorDataset val_dataset{std::vector<Tensor>{Tensor{5.0f}, Tensor{6.0f}},
                              std::vector<Tensor>{Tensor{11.0f}, Tensor{13.0f}}};

    DataLoader val_loader{val_dataset, 2, false};

    ReduceLROnPlateau scheduler(optim, PlateauMode::Max, 0.5, 0);

    trainer.setScheduler(scheduler, "val_samples");

    trainer.fit(loader, val_loader, 1);

    // Validation sample count increases from two to five.
    trainer.fit(loader, loader, 1);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.01);

    // Validation sample count decreases from five to two.
    trainer.fit(loader, val_loader, 1);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.005);
}

TEST_F(TrainerTest, PlateauSchedulerAcceptsDefaultValidationLoss) {
    ReduceLROnPlateau scheduler(optim);

    trainer.setScheduler(scheduler);

    EXPECT_NO_THROW(trainer.fit(loader, loader, 2));
}

TEST_F(TrainerTest, PlateauSchedulerAcceptsTrainingLoss) {
    ReduceLROnPlateau scheduler(optim);

    trainer.setScheduler(scheduler, "loss");

    EXPECT_NO_THROW(trainer.fit(loader, 2));
}

TEST_F(TrainerTest, PlateauSchedulerRejectsMissingValidationLoader) {
    ReduceLROnPlateau scheduler(optim);

    trainer.setScheduler(scheduler);

    auto before = snapshotParameters();

    EXPECT_THROW(trainer.fit(loader, 2), std::invalid_argument);

    EXPECT_EQ(before, snapshotParameters());
    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.01);
}

TEST_F(TrainerTest, PlateauSchedulerRejectsUnknownMonitorsBeforeTraining) {
    ReduceLROnPlateau scheduler(optim);

    auto before = snapshotParameters();

    for (const auto* monitor : {"unknown", "accuracy", "val_unknown", "lr", "val_lr"}) {

        trainer.setScheduler(scheduler, monitor);

        EXPECT_THROW(trainer.fit(loader, loader, 2), std::invalid_argument);

        EXPECT_EQ(before, snapshotParameters());
        EXPECT_DOUBLE_EQ(optim.learningRate(), 0.01);
    }
}

TEST_F(TrainerTest, PlateauSchedulerRejectsEmptyMonitor) {
    ReduceLROnPlateau scheduler(optim);

    EXPECT_THROW(trainer.setScheduler(scheduler, ""), std::invalid_argument);
}

TEST_F(TrainerTest, PlateauSchedulerRejectsDifferentOptimizer) {
    SGD other_optimizer(model.parameters(), 0.01);
    ReduceLROnPlateau scheduler(other_optimizer);

    EXPECT_THROW(trainer.setScheduler(scheduler), std::invalid_argument);
}

TEST_F(TrainerTest, PlateauSchedulerReplacesEpochScheduler) {
    StepLR epoch_scheduler(optim, 1, 0.5);
    ReduceLROnPlateau plateau_scheduler(optim, PlateauMode::Min, 0.1, 0);

    trainer.addMetric<ConfigurableMetric>("score", 1.0);

    trainer.setScheduler(epoch_scheduler);
    trainer.setScheduler(plateau_scheduler, "score");

    trainer.fit(loader, 2);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.001);
}

TEST_F(TrainerTest, EpochSchedulerReplacesPlateauScheduler) {
    StepLR epoch_scheduler(optim, 1, 0.5);
    ReduceLROnPlateau plateau_scheduler(optim);

    // The default plateau monitor requires validation.
    trainer.setScheduler(plateau_scheduler);
    trainer.setScheduler(epoch_scheduler);

    // No validation loader is needed after replacement.
    EXPECT_NO_THROW(trainer.fit(loader, 2));

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.0025);
}

TEST_F(TrainerTest, ClearSchedulerDetachesEpochScheduler) {
    StepLR scheduler(optim, 1, 0.5);

    trainer.setScheduler(scheduler);
    trainer.fit(loader, 1);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.005);

    trainer.clearScheduler();
    trainer.fit(loader, 2);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.005);
}

TEST_F(TrainerTest, ClearSchedulerDetachesPlateauScheduler) {
    ReduceLROnPlateau scheduler(optim);

    trainer.setScheduler(scheduler);
    trainer.clearScheduler();

    EXPECT_NO_THROW(trainer.fit(loader, 2));

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.01);
}

TEST_F(TrainerTest, FailedPlateauRegistrationPreservesExistingScheduler) {
    StepLR epoch_scheduler(optim, 1, 0.5);
    ReduceLROnPlateau plateau_scheduler(optim);

    trainer.setScheduler(epoch_scheduler);

    EXPECT_THROW(trainer.setScheduler(plateau_scheduler, ""), std::invalid_argument);

    trainer.fit(loader, 1);

    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.005);
}

TEST_F(TrainerTest, EarlyStoppingTerminatesTraining) {
    optim.setLearningRate(0.0);

    EarlyStopping stopping(PlateauMode::Min, 2);
    trainer.setEarlyStopping(stopping, "loss");

    auto history = trainer.fit(loader, 10);

    EXPECT_EQ(history.size(), 3u);
    EXPECT_TRUE(stopping.shouldStop());
}

TEST_F(TrainerTest, EarlyStoppingMonitorsValidationLoss) {
    optim.setLearningRate(0.0);

    EarlyStopping stopping(PlateauMode::Min, 2);
    trainer.setEarlyStopping(stopping);

    auto history = trainer.fit(loader, loader, 10);

    ASSERT_EQ(history.size(), 3u);
    EXPECT_TRUE(history.back().contains("val_loss"));
    EXPECT_TRUE(stopping.shouldStop());
}

TEST_F(TrainerTest, EarlyStoppingSupportsCustomMetrics) {
    trainer.addMetric<SampleCountMetric>("sample_count");

    EarlyStopping stopping(PlateauMode::Max, 2);
    trainer.setEarlyStopping(stopping, "sample_count");

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 3u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_DOUBLE_EQ(history.back().at("sample_count"), 5.0);
}

TEST_F(TrainerTest, EarlyStoppingPersistsAcrossFitCalls) {
    optim.setLearningRate(0.0);

    EarlyStopping stopping(PlateauMode::Min, 2);
    trainer.setEarlyStopping(stopping, "loss");

    EXPECT_EQ(trainer.fit(loader, 2).size(), 2u);
    EXPECT_FALSE(stopping.shouldStop());

    EXPECT_EQ(trainer.fit(loader, 10).size(), 1u);
    EXPECT_TRUE(stopping.shouldStop());

    EXPECT_TRUE(trainer.fit(loader, 10).empty());
}

TEST_F(TrainerTest, ResetAllowsTrainingToResume) {
    optim.setLearningRate(0.0);

    EarlyStopping stopping(PlateauMode::Min, 1);
    trainer.setEarlyStopping(stopping, "loss");

    ASSERT_EQ(trainer.fit(loader, 10).size(), 2u);

    stopping.reset();

    EXPECT_EQ(trainer.fit(loader, 10).size(), 2u);
    EXPECT_TRUE(stopping.shouldStop());
}

TEST_F(TrainerTest, ClearingEarlyStoppingAllowsTrainingToResume) {
    optim.setLearningRate(0.0);

    EarlyStopping stopping(PlateauMode::Min, 1);
    trainer.setEarlyStopping(stopping, "loss");

    ASSERT_EQ(trainer.fit(loader, 10).size(), 2u);

    trainer.clearEarlyStopping();

    EXPECT_EQ(trainer.fit(loader, 5).size(), 5u);
    EXPECT_TRUE(stopping.shouldStop());
}

TEST_F(TrainerTest, EvaluationDoesNotUpdateEarlyStopping) {
    optim.setLearningRate(0.0);

    EarlyStopping stopping(PlateauMode::Min, 1);
    trainer.setEarlyStopping(stopping, "loss");

    trainer.fit(loader, 1);

    trainer.evaluate(loader);
    trainer.evaluate(loader);

    EXPECT_FALSE(stopping.shouldStop());
    EXPECT_EQ(trainer.fit(loader, 5).size(), 1u);
    EXPECT_TRUE(stopping.shouldStop());
}

TEST_F(TrainerTest, ZeroEpochsDoesNotUpdateEarlyStopping) {
    optim.setLearningRate(0.0);

    EarlyStopping stopping(PlateauMode::Min, 1);
    trainer.setEarlyStopping(stopping, "loss");

    EXPECT_TRUE(trainer.fit(loader, 0).empty());
    EXPECT_FALSE(stopping.shouldStop());

    EXPECT_EQ(trainer.fit(loader, 10).size(), 2u);
}

TEST_F(TrainerTest, EarlyStoppingWorksWithEpochScheduler) {
    optim.setLearningRate(0.01);

    StepLR scheduler(optim, 1, 0.5);
    EarlyStopping stopping(PlateauMode::Min, 2, 1e10);

    trainer.setScheduler(scheduler);
    trainer.setEarlyStopping(stopping, "loss");

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 3u);
    EXPECT_TRUE(stopping.shouldStop());

    EXPECT_NEAR(history[0].at("lr"), 0.01, 1e-10);
    EXPECT_NEAR(history[1].at("lr"), 0.005, 1e-10);
    EXPECT_NEAR(history[2].at("lr"), 0.0025, 1e-10);

    EXPECT_NEAR(optim.learningRate(), 0.00125, 1e-10);
}

TEST_F(TrainerTest, EarlyStoppingWorksWithPlateauScheduler) {
    optim.setLearningRate(0.01);

    ReduceLROnPlateau scheduler(optim, PlateauMode::Min, 0.5, 0, 1e10);

    EarlyStopping stopping(PlateauMode::Min, 2, 1e10);

    trainer.setScheduler(scheduler, "loss");
    trainer.setEarlyStopping(stopping, "val_loss");

    auto history = trainer.fit(loader, loader, 10);

    ASSERT_EQ(history.size(), 3u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_NEAR(optim.learningRate(), 0.0025, 1e-10);
}

TEST_F(TrainerTest, EarlyStoppingRejectsEmptyMonitor) {
    EarlyStopping stopping;

    EXPECT_THROW(trainer.setEarlyStopping(stopping, ""), std::invalid_argument);
}

TEST_F(TrainerTest, EarlyStoppingRejectsUnknownMetric) {
    EarlyStopping stopping;

    trainer.setEarlyStopping(stopping, "unknown");

    EXPECT_THROW(trainer.fit(loader, 5), std::invalid_argument);
}

TEST_F(TrainerTest, EarlyStoppingRequiresValidationLoader) {
    EarlyStopping stopping;

    trainer.setEarlyStopping(stopping);

    EXPECT_THROW(trainer.fit(loader, 5), std::invalid_argument);
}

TEST_F(TrainerTest, EarlyStoppingRestoresBestParameters) {
    trainer.addMetric<ConfigurableMetric>("score", 1.0);

    EarlyStopping stopping(PlateauMode::Min, 2);
    trainer.setEarlyStopping(stopping, "score", true);

    ASSERT_EQ(trainer.fit(loader, 1).size(), 1u);

    const auto best = snapshotParameters();

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 2u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_EQ(snapshotParameters(), best);
}

TEST_F(TrainerTest, EarlyStoppingRetainsFinalParametersByDefault) {
    trainer.addMetric<ConfigurableMetric>("score", 1.0);

    EarlyStopping stopping(PlateauMode::Min, 2);
    trainer.setEarlyStopping(stopping, "score");

    trainer.fit(loader, 1);

    const auto best = snapshotParameters();

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 2u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_NE(snapshotParameters(), best);
}

TEST_F(TrainerTest, EarlyStoppingDoesNotRestoreBeforeStopping) {
    trainer.addMetric<ConfigurableMetric>("score", 1.0);

    EarlyStopping stopping(PlateauMode::Min, 3);
    trainer.setEarlyStopping(stopping, "score", true);

    trainer.fit(loader, 1);

    const auto best = snapshotParameters();

    trainer.fit(loader, 1);

    EXPECT_FALSE(stopping.shouldStop());
    EXPECT_NE(snapshotParameters(), best);

    trainer.fit(loader, 2);

    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_EQ(snapshotParameters(), best);
}

TEST_F(TrainerTest, EarlyStoppingReplacesBestSnapshotOnImprovement) {
    double score = 1.0;

    trainer.addMetric<MutableMetric>("score", score);

    EarlyStopping stopping(PlateauMode::Min, 2);
    trainer.setEarlyStopping(stopping, "val_score", true);

    trainer.fit(loader, loader, 1);

    const auto first_best = snapshotParameters();

    score = 0.5;
    trainer.fit(loader, loader, 1);

    const auto second_best = snapshotParameters();

    ASSERT_NE(first_best, second_best);

    score = 0.8;
    auto history = trainer.fit(loader, loader, 10);

    ASSERT_EQ(history.size(), 2u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_EQ(snapshotParameters(), second_best);
}

TEST_F(TrainerTest, EarlyStoppingSafelyHandlesMissingSnapshot) {
    trainer.addMetric<ConfigurableMetric>("score", 1.0);

    EarlyStopping stopping(PlateauMode::Min, 1);

    // Establish a best metric before attaching to the trainer.
    stopping.step(0.5);

    trainer.setEarlyStopping(stopping, "score", true);

    const auto before = snapshotParameters();

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 1u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_NE(snapshotParameters(), before);
}

TEST_F(TrainerTest, ClearingEarlyStoppingDiscardsBestSnapshot) {
    trainer.addMetric<ConfigurableMetric>("score", 1.0);

    EarlyStopping stopping(PlateauMode::Min, 1);
    trainer.setEarlyStopping(stopping, "score", true);

    trainer.fit(loader, 1);

    const auto old_best = snapshotParameters();

    trainer.clearEarlyStopping();
    trainer.fit(loader, 1);

    ASSERT_NE(snapshotParameters(), old_best);

    trainer.setEarlyStopping(stopping, "score", true);

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 1u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_NE(snapshotParameters(), old_best);
}

TEST_F(TrainerTest, ReconfiguringEarlyStoppingDiscardsBestSnapshot) {
    trainer.addMetric<ConfigurableMetric>("score", 1.0);

    EarlyStopping stopping(PlateauMode::Min, 1);
    trainer.setEarlyStopping(stopping, "score", true);

    trainer.fit(loader, 1);

    const auto old_best = snapshotParameters();

    trainer.setEarlyStopping(stopping, "score", true);

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 1u);
    EXPECT_TRUE(stopping.shouldStop());
    EXPECT_NE(snapshotParameters(), old_best);
}

TEST_F(TrainerTest, EarlyStoppingRestoresParametersAndBuffers) {
    nn::Sequential network(nn::Linear(1, 4), nn::BatchNorm1D(4), nn::Linear(4, 1));

    DataLoader batch_loader(dataset, 5, false);

    SGD optimizer(network.parameters(), 0.01);

    Trainer local_trainer(network, optimizer, criterion, {.verbosity = Verbosity::Silent});

    local_trainer.addMetric<ConfigurableMetric>("score", 1.0);

    EarlyStopping stopping(PlateauMode::Min, 2);
    local_trainer.setEarlyStopping(stopping, "score", true);

    local_trainer.fit(batch_loader, 1);

    const auto best = network.stateDict();

    ASSERT_FALSE(network.namedBuffers().empty());

    local_trainer.fit(batch_loader, 1);

    const auto intermediate = network.stateDict();

    bool buffers_changed = false;

    for (const auto& [name, buffer] : network.namedBuffers()) {
        std::vector<float> expected(buffer.data().elements());
        std::vector<float> actual(buffer.data().elements());

        best.at(name).data().host(expected.data());
        intermediate.at(name).data().host(actual.data());

        buffers_changed |= expected != actual;
    }

    ASSERT_TRUE(buffers_changed);

    auto history = local_trainer.fit(batch_loader, 10);

    ASSERT_EQ(history.size(), 1u);
    EXPECT_TRUE(stopping.shouldStop());

    const auto restored = network.stateDict();

    ASSERT_EQ(restored.size(), best.size());

    for (const auto& [name, tensor] : best) {
        SCOPED_TRACE(name);

        std::vector<float> expected(tensor.data().elements());
        std::vector<float> actual(tensor.data().elements());

        tensor.data().host(expected.data());
        restored.at(name).data().host(actual.data());

        EXPECT_EQ(actual, expected);
    }
}

TEST_F(TrainerCheckpointTest, SavesModelAfterTrainingEpoch) {
    ModelCheckpoint checkpoint(path);

    trainer.setCheckpoint(checkpoint, "loss");

    auto history = trainer.fit(loader, 1);

    ASSERT_EQ(history.size(), 1u);
    ASSERT_TRUE(std::filesystem::exists(path));

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), history.front().at("loss"));

    EXPECT_EQ(snapshotCheckpoint(), snapshotParameters());
}

TEST_F(TrainerCheckpointTest, MonitorsValidationLossByDefault) {
    ModelCheckpoint checkpoint(path);

    trainer.setCheckpoint(checkpoint);

    auto history = trainer.fit(loader, loader, 1);

    ASSERT_EQ(history.size(), 1u);
    ASSERT_TRUE(std::filesystem::exists(path));

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), history.front().at("val_loss"));

    EXPECT_EQ(snapshotCheckpoint(), snapshotParameters());
}

TEST_F(TrainerCheckpointTest, PreservesAndReplacesBestCheckpointAcrossFits) {
    double score = 1.0;

    trainer.addMetric<MutableMetric>("score", score);

    ModelCheckpoint checkpoint(path, PlateauMode::Min);
    trainer.setCheckpoint(checkpoint, "val_score");

    trainer.fit(loader, loader, 1);

    const auto first_best = snapshotParameters();

    ASSERT_EQ(snapshotCheckpoint(), first_best);

    score = 2.0;
    trainer.fit(loader, loader, 2);

    EXPECT_NE(snapshotParameters(), first_best);
    EXPECT_EQ(snapshotCheckpoint(), first_best);
    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 1.0);

    score = 0.5;
    trainer.fit(loader, loader, 1);

    const auto second_best = snapshotParameters();

    EXPECT_NE(second_best, first_best);
    EXPECT_EQ(snapshotCheckpoint(), second_best);
    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 0.5);
}

TEST_F(TrainerCheckpointTest, RejectsInvalidMonitorsBeforeTraining) {
    ModelCheckpoint checkpoint(path);

    const auto before = snapshotParameters();

    EXPECT_THROW(trainer.setCheckpoint(checkpoint, ""), std::invalid_argument);

    for (const auto* monitor : {"unknown", "val_unknown", "lr", "val_lr"}) {
        SCOPED_TRACE(monitor);

        trainer.setCheckpoint(checkpoint, monitor);

        EXPECT_THROW(trainer.fit(loader, loader, 2), std::invalid_argument);

        EXPECT_EQ(snapshotParameters(), before);
        EXPECT_FALSE(checkpoint.best().has_value());
        EXPECT_FALSE(std::filesystem::exists(path));
    }
}

TEST_F(TrainerCheckpointTest, RejectsMissingValidationLoader) {
    ModelCheckpoint checkpoint(path);

    trainer.setCheckpoint(checkpoint);

    const auto before = snapshotParameters();

    EXPECT_THROW(trainer.fit(loader, 2), std::invalid_argument);

    EXPECT_EQ(snapshotParameters(), before);
    EXPECT_FALSE(checkpoint.best().has_value());
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(TrainerCheckpointTest, ClearingCheckpointPreservesItsState) {
    double score = 1.0;

    trainer.addMetric<MutableMetric>("score", score);

    ModelCheckpoint checkpoint(path);
    trainer.setCheckpoint(checkpoint, "val_score");

    trainer.fit(loader, loader, 1);

    const auto best = snapshotCheckpoint();

    trainer.clearCheckpoint();

    score = 0.5;

    // Validation is no longer required.
    trainer.fit(loader, 2);

    EXPECT_NE(snapshotParameters(), best);
    EXPECT_EQ(snapshotCheckpoint(), best);
    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 1.0);

    trainer.setCheckpoint(checkpoint, "val_score");

    score = 2.0;
    trainer.fit(loader, loader, 1);

    // Reattaching must not reset the checkpoint.
    EXPECT_EQ(snapshotCheckpoint(), best);
    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 1.0);
}

TEST_F(TrainerCheckpointTest, EvaluationAndZeroEpochsDoNotSaveCheckpoint) {
    ModelCheckpoint checkpoint(path);

    trainer.setCheckpoint(checkpoint);

    trainer.evaluate(loader);

    EXPECT_TRUE(trainer.fit(loader, loader, 0).empty());

    EXPECT_FALSE(checkpoint.best().has_value());
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(TrainerCheckpointTest, SavesBeforeEarlyStoppingRestoresWeights) {
    double score = 1.0;

    trainer.addMetric<MutableMetric>("score", score);

    EarlyStopping stopping(PlateauMode::Min, 1);
    ModelCheckpoint checkpoint(path, PlateauMode::Max);

    trainer.setEarlyStopping(stopping, "score", true);
    trainer.setCheckpoint(checkpoint, "score");

    trainer.fit(loader, 1);

    const auto first_epoch = snapshotParameters();

    score = 2.0;

    auto history = trainer.fit(loader, 10);

    ASSERT_EQ(history.size(), 1u);
    EXPECT_TRUE(stopping.shouldStop());

    // EarlyStopping restores the first epoch.
    EXPECT_EQ(snapshotParameters(), first_epoch);

    // ModelCheckpoint saves the second epoch.
    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 2.0);
    EXPECT_NE(snapshotCheckpoint(), first_epoch);
}

TEST_F(TrainerCheckpointTest, ValidatesCheckpointEvenWhenAlreadyStopped) {
    EarlyStopping stopping(PlateauMode::Min, 1);

    stopping.step(1.0);
    stopping.step(2.0);

    ASSERT_TRUE(stopping.shouldStop());

    ModelCheckpoint checkpoint(path);

    trainer.setEarlyStopping(stopping, "loss");
    trainer.setCheckpoint(checkpoint);

    EXPECT_THROW(trainer.fit(loader, 1), std::invalid_argument);

    EXPECT_FALSE(checkpoint.best().has_value());
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(TrainerCheckpointTest, LogsSuccessfulCheckpointOnly) {
    Trainer verbose_trainer(model, optim, criterion, {.verbosity = Verbosity::Epoch});

    verbose_trainer.addMetric<ConfigurableMetric>("score", 1.0);

    ModelCheckpoint checkpoint(path);
    verbose_trainer.setCheckpoint(checkpoint, "score");

    testing::internal::CaptureStdout();

    verbose_trainer.fit(loader, 3);

    const auto output = testing::internal::GetCapturedStdout();

    const std::string message = "Saved best model checkpoint";
    const auto first = output.find(message);

    ASSERT_NE(first, std::string::npos);

    EXPECT_EQ(output.find(message, first + message.size()), std::string::npos);
}

// ============================================================
// Batch progress reporting
// ============================================================

TEST_F(TrainerTest, BatchVerbosityDisplaysTrainingProgress) {
    trainer.setVerbosity(Verbosity::Batch);

    ScopedOutputCapture capture;

    auto history = trainer.fit(loader, 1);

    const auto output = capture.str();

    ASSERT_EQ(history.size(), 1u);

    EXPECT_NE(output.find("Epoch 1/1 Training 0/3"), std::string::npos);

    EXPECT_NE(output.find("Epoch 1/1 Training 3/3"), std::string::npos);

    EXPECT_NE(output.find("100.0%"), std::string::npos);

    EXPECT_NE(output.find("Epoch [1/1]"), std::string::npos);
}

TEST_F(TrainerTest, BatchVerbosityDisplaysValidationProgress) {
    trainer.setVerbosity(Verbosity::Batch);

    ScopedOutputCapture capture;

    auto history = trainer.fit(loader, loader, 1);

    const auto output = capture.str();

    ASSERT_EQ(history.size(), 1u);

    EXPECT_NE(output.find("Epoch 1/1 Training 3/3"), std::string::npos);

    EXPECT_NE(output.find("Epoch 1/1 Validation 3/3"), std::string::npos);

    EXPECT_TRUE(history.front().contains("val_loss"));
}

TEST_F(TrainerTest, BatchVerbosityDisplaysStandaloneEvaluation) {
    trainer.setVerbosity(Verbosity::Batch);

    ScopedOutputCapture capture;

    const auto results = trainer.evaluate(loader);
    const auto output = capture.str();

    EXPECT_NE(output.find("Evaluation 3/3"), std::string::npos);

    EXPECT_NE(output.find("100.0%"), std::string::npos);

    EXPECT_EQ(output.find("Epoch ["), std::string::npos);

    EXPECT_TRUE(results.contains("loss"));
}

TEST_F(TrainerTest, BatchVerbosityDisplaysLossAndThroughput) {
    trainer.setVerbosity(Verbosity::Batch);

    ScopedOutputCapture capture;

    trainer.fit(loader, 1);

    const auto output = capture.str();

    EXPECT_NE(output.find("Loss:"), std::string::npos);

    EXPECT_NE(output.find("samples/s"), std::string::npos);

    EXPECT_NE(output.find("ETA:"), std::string::npos);
}

TEST_F(TrainerTest, EpochVerbosityDoesNotDisplayBatchProgress) {
    trainer.setVerbosity(Verbosity::Epoch);

    ScopedOutputCapture capture;

    trainer.fit(loader, loader, 1);

    const auto output = capture.str();

    EXPECT_NE(output.find("Epoch [1/1]"), std::string::npos);

    EXPECT_EQ(output.find("Training 3/3"), std::string::npos);

    EXPECT_EQ(output.find("Validation 3/3"), std::string::npos);

    EXPECT_EQ(output.find("samples/s"), std::string::npos);
}

TEST_F(TrainerTest, SilentVerbositySuppressesAllProgress) {
    trainer.setVerbosity(Verbosity::Silent);

    ScopedOutputCapture capture;

    trainer.fit(loader, loader, 1);
    trainer.evaluate(loader);

    EXPECT_TRUE(capture.str().empty());
}

TEST_F(TrainerTest, VerbosityCanBeChangedBetweenFits) {
    {
        trainer.setVerbosity(Verbosity::Batch);

        ScopedOutputCapture capture;

        trainer.fit(loader, 1);

        EXPECT_NE(capture.str().find("Training 3/3"), std::string::npos);
    }

    {
        trainer.setVerbosity(Verbosity::Silent);

        ScopedOutputCapture capture;

        trainer.fit(loader, 1);

        EXPECT_TRUE(capture.str().empty());
    }

    {
        trainer.setVerbosity(Verbosity::Epoch);

        ScopedOutputCapture capture;

        trainer.fit(loader, 1);

        EXPECT_NE(capture.str().find("Epoch [1/1]"), std::string::npos);

        EXPECT_EQ(capture.str().find("Training 3/3"), std::string::npos);
    }
}

TEST_F(TrainerTest, BatchVerbosityWithZeroEpochsProducesNoOutput) {
    trainer.setVerbosity(Verbosity::Batch);

    ScopedOutputCapture capture;

    auto history = trainer.fit(loader, loader, 0);

    EXPECT_TRUE(history.empty());
    EXPECT_TRUE(capture.str().empty());
}

TEST_F(TrainerTest, VerbosityDoesNotChangeEvaluationResults) {
    trainer.addMetric<SampleCountMetric>("samples");

    trainer.setVerbosity(Verbosity::Silent);
    const auto silent_results = trainer.evaluate(loader);

    trainer.setVerbosity(Verbosity::Epoch);
    const auto epoch_results = trainer.evaluate(loader);

    trainer.setVerbosity(Verbosity::Batch);

    ScopedOutputCapture capture;

    const auto batch_results = trainer.evaluate(loader);

    EXPECT_EQ(silent_results, epoch_results);
    EXPECT_EQ(silent_results, batch_results);
}

TEST_F(TrainerTest, VerbosityDoesNotChangeTrainingResults) {
    const auto initial_state = trainer.stateDict();

    trainer.setVerbosity(Verbosity::Silent);

    const auto silent_history = trainer.fit(loader, 2);
    const auto silent_parameters = snapshotParameters();

    trainer.loadStateDict(initial_state);
    trainer.setVerbosity(Verbosity::Batch);

    ScopedOutputCapture capture;

    const auto batch_history = trainer.fit(loader, 2);
    const auto batch_parameters = snapshotParameters();

    EXPECT_EQ(silent_history, batch_history);
    EXPECT_EQ(silent_parameters, batch_parameters);
}

// ============================================================
// Training phase profiling
// ============================================================

namespace {

void expectValidProfile(const TrainingProfile& profile, bool training, std::size_t batches,
                        std::size_t samples) {
    EXPECT_EQ(profile.batches, batches);
    EXPECT_EQ(profile.samples, samples);

    double total = 0.0;
    double percentage = 0.0;
    for (double duration : {profile.data_loading, profile.zero_grad, profile.forward, profile.loss,
                            profile.backward, profile.optimizer_step, profile.metrics}) {
        EXPECT_TRUE(std::isfinite(duration));
        EXPECT_GE(duration, 0.0);
        total += duration;
        percentage += profile.percentage(duration);
    }
    EXPECT_TRUE(std::isfinite(profile.total()));
    EXPECT_DOUBLE_EQ(profile.total(), total);
    EXPECT_NEAR(percentage, total > 0.0 ? 100.0 : 0.0, 1e-9);

    if (!training) {
        EXPECT_DOUBLE_EQ(profile.zero_grad, 0.0);
        EXPECT_DOUBLE_EQ(profile.backward, 0.0);
        EXPECT_DOUBLE_EQ(profile.optimizer_step, 0.0);
    }
}

} // namespace

TEST_F(TrainerTest, ProfilingDisabledByDefault) {
    EXPECT_FALSE(trainer.profilingEnabled());
    trainer.setVerbosity(Verbosity::Epoch);
    ScopedOutputCapture capture;
    trainer.fit(loader, loader, 1);
    trainer.evaluate(loader);
    EXPECT_TRUE(trainer.profilingHistory().empty());
    EXPECT_FALSE(trainer.lastEvaluationProfile().has_value());
    EXPECT_EQ(capture.str().find("profile"), std::string::npos);
}

TEST_F(TrainerTest, SilentProfilingCollectsWithoutPrinting) {
    trainer.setProfiling(true);
    ScopedOutputCapture capture;
    trainer.fit(loader, 2);
    trainer.evaluate(loader);
    EXPECT_TRUE(capture.str().empty());
    ASSERT_EQ(trainer.profilingHistory().size(), 2u);
    for (const auto& epoch : trainer.profilingHistory()) {
        expectValidProfile(epoch.training, true, 3, 5);
        EXPECT_FALSE(epoch.validation.has_value());
    }
    ASSERT_TRUE(trainer.lastEvaluationProfile().has_value());
    expectValidProfile(*trainer.lastEvaluationProfile(), false, 3, 5);
}

TEST_F(TrainerTest, ProfilingCanBeEnabledThroughConfig) {
    Trainer local(model, optim, criterion, {.verbosity = Verbosity::Silent, .profiling = true});
    EXPECT_TRUE(local.profilingEnabled());
    local.fit(loader, 1);
    EXPECT_EQ(local.profilingHistory().size(), 1u);
}

TEST_F(TrainerTest, ProfilingSeparatesTrainingAndValidation) {
    DataLoader validation_loader(dataset, 5, false);
    trainer.setProfiling(true);
    const auto history = trainer.fit(loader, validation_loader, 2);
    ASSERT_EQ(trainer.profilingHistory().size(), history.size());
    ASSERT_EQ(history.size(), 2u);
    for (const auto& epoch : trainer.profilingHistory()) {
        expectValidProfile(epoch.training, true, 3, 5);
        ASSERT_TRUE(epoch.validation.has_value());
        expectValidProfile(*epoch.validation, false, 1, 5);
    }
    EXPECT_FALSE(trainer.lastEvaluationProfile().has_value());
}

TEST_F(TrainerTest, ProfilingHistoryResetsBetweenFits) {
    trainer.setProfiling(true);
    trainer.fit(loader, 3);
    ASSERT_EQ(trainer.profilingHistory().size(), 3u);
    trainer.fit(loader, 1);
    ASSERT_EQ(trainer.profilingHistory().size(), 1u);
    trainer.fit(loader, 0);
    EXPECT_TRUE(trainer.profilingHistory().empty());
    trainer.fit(loader, 1);
    trainer.setProfiling(false);
    trainer.fit(loader, 1);
    EXPECT_TRUE(trainer.profilingHistory().empty());
}

TEST_F(TrainerTest, StandaloneEvaluationProfileIsReplacedAndCleared) {
    trainer.setProfiling(true);
    trainer.fit(loader, 1);
    trainer.evaluate(loader);
    ASSERT_TRUE(trainer.lastEvaluationProfile().has_value());
    expectValidProfile(*trainer.lastEvaluationProfile(), false, 3, 5);
    DataLoader single_batch(dataset, 5, false);
    trainer.evaluate(single_batch);
    ASSERT_TRUE(trainer.lastEvaluationProfile().has_value());
    expectValidProfile(*trainer.lastEvaluationProfile(), false, 1, 5);
    EXPECT_EQ(trainer.profilingHistory().size(), 1u);
    trainer.setProfiling(false);
    trainer.evaluate(loader);
    EXPECT_FALSE(trainer.lastEvaluationProfile().has_value());
}

TEST_F(TrainerTest, ProfilingReportsRespectVerbosity) {
    trainer.setProfiling(true);
    for (auto verbosity : {Verbosity::Epoch, Verbosity::Batch}) {
        trainer.setVerbosity(verbosity);
        ScopedOutputCapture capture;
        trainer.fit(loader, loader, 1);
        trainer.evaluate(loader);
        const auto output = capture.str();
        EXPECT_NE(output.find("Epoch 1/1 Training profile"), std::string::npos);
        EXPECT_NE(output.find("Epoch 1/1 Validation profile"), std::string::npos);
        EXPECT_NE(output.find("Evaluation profile"), std::string::npos);
        EXPECT_NE(output.find("Total measured time"), std::string::npos);
        EXPECT_EQ(output.find("Training 3/3") != std::string::npos, verbosity == Verbosity::Batch);
    }
}

TEST_F(TrainerTest, ProfilingDoesNotChangeTrainingResults) {
    trainer.addMetric<SampleCountMetric>("samples");
    const auto initial = trainer.stateDict();
    const auto baseline = trainer.fit(loader, loader, 2);
    const auto expected = snapshotParameters();
    trainer.loadStateDict(initial);
    trainer.setProfiling(true);
    const auto actual = trainer.fit(loader, loader, 2);
    ASSERT_EQ(actual.size(), baseline.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        ASSERT_EQ(actual[i].size(), baseline[i].size());
        for (const auto& [name, value] : baseline[i]) {
            ASSERT_TRUE(actual[i].contains(name));
            EXPECT_NEAR(actual[i].at(name), value, 1e-5 * (1.0 + std::abs(value)));
        }
    }
    const auto parameters = snapshotParameters();
    ASSERT_EQ(parameters.size(), expected.size());
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        ASSERT_EQ(parameters[i].size(), expected[i].size());
        for (std::size_t j = 0; j < parameters[i].size(); ++j) {
            EXPECT_NEAR(parameters[i][j], expected[i][j], 1e-6);
        }
    }
}

TEST_F(TrainerTest, ProfilingDoesNotChangeEvaluationResultsOrState) {
    trainer.fit(loader, 1);
    const auto parameters = snapshotParameters();
    const auto gradients = snapshotGradients();
    const auto baseline = trainer.evaluate(loader);
    trainer.setProfiling(true);
    const auto actual = trainer.evaluate(loader);
    EXPECT_NEAR(actual.at("loss"), baseline.at("loss"), 1e-6);
    EXPECT_EQ(snapshotParameters(), parameters);
    EXPECT_EQ(snapshotGradients(), gradients);
}

TEST_F(TrainerTest, ProfilingIncludesEarlyStoppingEpoch) {
    optim.setLearningRate(0.0);
    EarlyStopping stopping(PlateauMode::Min, 2);
    trainer.setEarlyStopping(stopping, "loss");
    trainer.setProfiling(true);
    const auto history = trainer.fit(loader, 10);
    ASSERT_EQ(history.size(), 3u);
    EXPECT_EQ(trainer.profilingHistory().size(), history.size());
    EXPECT_TRUE(trainer.fit(loader, 10).empty());
    EXPECT_TRUE(trainer.profilingHistory().empty());
}

TEST(TrainingProfileTest, EmptyProfileHasZeroTotalAndPercentage) {
    const TrainingProfile profile;
    EXPECT_DOUBLE_EQ(profile.total(), 0.0);
    EXPECT_DOUBLE_EQ(profile.percentage(0.0), 0.0);
}

TEST(TrainingProfileTest, ComputesTotalAndPercentage) {
    TrainingProfile profile;
    profile.forward = 2.0;
    profile.backward = 6.0;
    EXPECT_DOUBLE_EQ(profile.total(), 8.0);
    EXPECT_DOUBLE_EQ(profile.percentage(profile.forward), 25.0);
    EXPECT_DOUBLE_EQ(profile.percentage(profile.backward), 75.0);
}
