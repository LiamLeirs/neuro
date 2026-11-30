#include "neuro/Serialization.hpp"
#include "neuro/nn/Linear.hpp"
#include "neuro/training/ModelCheckpoint.hpp"

#include <chrono>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace neuro;
using namespace neuro::nn;

class ModelCheckpointTest : public testing::Test {
protected:
    std::filesystem::path directory;
    std::filesystem::path path;

    Linear model{1, 1};

    void SetUp() override {
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();

        directory = std::filesystem::temp_directory_path() /
                    ("neuro_checkpoint_test_" + std::to_string(timestamp));

        std::filesystem::create_directory(directory);
        path = directory / "best.neuro";
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
    }

    void setWeight(float value) {
        model.weight().copyFrom(Tensor({value}));
    }

    float savedWeight() {
        return load(path).at("weight").data().scalar<float>();
    }
};

TEST_F(ModelCheckpointTest, FirstObservationSavesModel) {
    ModelCheckpoint checkpoint(path);
    setWeight(2.0f);

    EXPECT_FALSE(checkpoint.best().has_value());
    EXPECT_FALSE(std::filesystem::exists(path));

    EXPECT_TRUE(checkpoint.step(1.0, model));

    ASSERT_TRUE(checkpoint.best().has_value());
    EXPECT_DOUBLE_EQ(*checkpoint.best(), 1.0);
    EXPECT_TRUE(std::filesystem::is_regular_file(path));
    EXPECT_FLOAT_EQ(savedWeight(), 2.0f);
}

TEST_F(ModelCheckpointTest, SavesOnlyImprovingMetricsInMinMode) {
    ModelCheckpoint checkpoint(path, PlateauMode::Min);

    setWeight(1.0f);
    EXPECT_TRUE(checkpoint.step(5.0, model));

    setWeight(2.0f);
    EXPECT_TRUE(checkpoint.step(3.0, model));

    setWeight(3.0f);
    EXPECT_FALSE(checkpoint.step(4.0, model));
    EXPECT_FALSE(checkpoint.step(3.0, model));

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 3.0);
    EXPECT_FLOAT_EQ(savedWeight(), 2.0f);
}

TEST_F(ModelCheckpointTest, SavesOnlyImprovingMetricsInMaxMode) {
    ModelCheckpoint checkpoint(path, PlateauMode::Max);

    setWeight(1.0f);
    EXPECT_TRUE(checkpoint.step(0.5, model));

    setWeight(2.0f);
    EXPECT_TRUE(checkpoint.step(0.8, model));

    setWeight(3.0f);
    EXPECT_FALSE(checkpoint.step(0.7, model));
    EXPECT_FALSE(checkpoint.step(0.8, model));

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 0.8);
    EXPECT_FLOAT_EQ(savedWeight(), 2.0f);
}

TEST_F(ModelCheckpointTest, RespectsImprovementThreshold) {
    for (auto mode : {PlateauMode::Min, PlateauMode::Max}) {
        SCOPED_TRACE(static_cast<int>(mode));

        ModelCheckpoint checkpoint(path, mode, 0.25);

        const double direction = mode == PlateauMode::Min ? -1.0 : 1.0;

        setWeight(1.0f);
        EXPECT_TRUE(checkpoint.step(1.0, model));

        setWeight(2.0f);

        // Improvement smaller than the threshold.
        EXPECT_FALSE(checkpoint.step(1.0 + direction * 0.125, model));

        // Improvement exactly equal to the threshold.
        EXPECT_FALSE(checkpoint.step(1.0 + direction * 0.25, model));

        EXPECT_DOUBLE_EQ(checkpoint.best().value(), 1.0);
        EXPECT_FLOAT_EQ(savedWeight(), 1.0f);

        // Improvement exceeding the threshold.
        EXPECT_TRUE(checkpoint.step(1.0 + direction * 0.5, model));

        EXPECT_DOUBLE_EQ(checkpoint.best().value(), 1.0 + direction * 0.5);

        EXPECT_FLOAT_EQ(savedWeight(), 2.0f);
    }
}

TEST_F(ModelCheckpointTest, SavesIndependentModelState) {
    ModelCheckpoint checkpoint(path);

    setWeight(2.0f);
    model.bias().copyFrom(Tensor({3.0f}));

    ASSERT_TRUE(checkpoint.step(1.0, model));

    setWeight(5.0f);
    model.bias().copyFrom(Tensor({6.0f}));

    Linear restored(1, 1);
    restored.loadStateDict(load(path));

    EXPECT_FLOAT_EQ(restored.weight().data().scalar<float>(), 2.0f);
    EXPECT_FLOAT_EQ(restored.bias().data().scalar<float>(), 3.0f);
}

TEST_F(ModelCheckpointTest, ResetPreservesFileAndClearsBestMetric) {
    ModelCheckpoint checkpoint(path);

    setWeight(1.0f);
    ASSERT_TRUE(checkpoint.step(1.0, model));

    checkpoint.reset();

    EXPECT_FALSE(checkpoint.best().has_value());
    EXPECT_TRUE(std::filesystem::exists(path));
    EXPECT_FLOAT_EQ(savedWeight(), 1.0f);

    setWeight(2.0f);

    // A worse metric is accepted after resetting.
    EXPECT_TRUE(checkpoint.step(5.0, model));

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 5.0);
    EXPECT_FLOAT_EQ(savedWeight(), 2.0f);
}

TEST_F(ModelCheckpointTest, RejectsInvalidConfiguration) {
    EXPECT_THROW(ModelCheckpoint(std::filesystem::path{}), std::invalid_argument);

    EXPECT_THROW(ModelCheckpoint(path, static_cast<PlateauMode>(99)), std::invalid_argument);

    for (double threshold : {-0.1, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(ModelCheckpoint(path, PlateauMode::Min, threshold), std::invalid_argument);
    }
}

TEST_F(ModelCheckpointTest, RejectsNonFiniteMetrics) {
    ModelCheckpoint checkpoint(path);

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (double metric : {inf, -inf, nan}) {
        EXPECT_THROW(checkpoint.step(metric, model), std::invalid_argument);
    }

    EXPECT_FALSE(checkpoint.best().has_value());
    EXPECT_FALSE(std::filesystem::exists(path));

    setWeight(1.0f);
    ASSERT_TRUE(checkpoint.step(2.0, model));

    setWeight(2.0f);

    for (double metric : {inf, -inf, nan}) {
        EXPECT_THROW(checkpoint.step(metric, model), std::invalid_argument);
    }

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 2.0);
    EXPECT_FLOAT_EQ(savedWeight(), 1.0f);
}

TEST_F(ModelCheckpointTest, FailedInitialSaveDoesNotUpdateBest) {
    const auto missing_directory = directory / "missing";
    const auto checkpoint_path = missing_directory / "best.neuro";

    ModelCheckpoint checkpoint(checkpoint_path);

    EXPECT_THROW(checkpoint.step(1.0, model), std::runtime_error);

    EXPECT_FALSE(checkpoint.best().has_value());

    std::filesystem::create_directory(missing_directory);

    // The same metric must still be accepted.
    EXPECT_TRUE(checkpoint.step(1.0, model));

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 1.0);
    EXPECT_TRUE(std::filesystem::exists(checkpoint_path));
}

TEST_F(ModelCheckpointTest, FailedReplacementDoesNotUpdateBest) {
    ModelCheckpoint checkpoint(path);

    setWeight(1.0f);
    ASSERT_TRUE(checkpoint.step(5.0, model));

    // Force the next atomic replacement to fail.
    std::filesystem::remove(path);
    std::filesystem::create_directory(path);

    setWeight(2.0f);

    EXPECT_THROW(checkpoint.step(3.0, model), std::filesystem::filesystem_error);

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 5.0);

    std::filesystem::remove(path);

    // The failed improvement can be retried.
    EXPECT_TRUE(checkpoint.step(3.0, model));

    EXPECT_DOUBLE_EQ(checkpoint.best().value(), 3.0);
    EXPECT_FLOAT_EQ(savedWeight(), 2.0f);
}