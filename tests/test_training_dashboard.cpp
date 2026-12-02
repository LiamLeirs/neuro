#include "neuro/viz/TrainingDashboard.hpp"

#include <gtest/gtest.h>
#include <stdexcept>

using namespace neuro::viz;

TEST(TrainingDashboardTest, InvalidWidth) {
    if (!TrainingDashboard::available()) {
        GTEST_SKIP();
    }

    EXPECT_THROW(TrainingDashboard(0, 700), std::invalid_argument);
}

TEST(TrainingDashboardTest, InvalidHeight) {
    if (!TrainingDashboard::available()) {
        GTEST_SKIP();
    }

    EXPECT_THROW(TrainingDashboard(1000, -1), std::invalid_argument);
}

TEST(TrainingDashboardTest, InitiallyOpen) {
    if (!TrainingDashboard::available()) {
        GTEST_SKIP();
    }

    TrainingDashboard dashboard;

    EXPECT_FALSE(dashboard.isClosed());
}

TEST(TrainingDashboardTest, PublishMetrics) {
    if (!TrainingDashboard::available()) {
        GTEST_SKIP();
    }

    TrainingDashboard dashboard;

    EXPECT_NO_THROW(dashboard.publish(1, {{"loss", 1.5},
                                          {"val_loss", 1.7},
                                          {"accuracy", 0.6},
                                          {"val_accuracy", 0.55},
                                          {"lr", 0.001}}));

    EXPECT_NO_THROW(dashboard.publish(2, {{"loss", 1.2},
                                          {"val_loss", 1.4},
                                          {"accuracy", 0.7},
                                          {"val_accuracy", 0.65},
                                          {"lr", 0.0009}}));
}

TEST(TrainingDashboardTest, DisabledVisualization) {
    if (TrainingDashboard::available()) {
        GTEST_SKIP();
    }

    EXPECT_THROW(TrainingDashboard(), std::runtime_error);
}