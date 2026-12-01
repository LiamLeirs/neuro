#include "neuro/detail/ProgressBar.hpp"

#include <gtest/gtest.h>
#include <sstream>
#include <string>

using neuro::detail::ProgressBar;

TEST(ProgressBarTest, InitialProgress) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(0);

    const auto output = out.str();

    EXPECT_NE(output.find("Training 0/10"), std::string::npos);
    EXPECT_NE(output.find("0.0%"), std::string::npos);
    EXPECT_NE(output.find("ETA: --:--"), std::string::npos);
}

TEST(ProgressBarTest, CompletedProgress) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(10);
    progress.finish();

    const auto output = out.str();

    EXPECT_NE(output.find("Training 10/10"), std::string::npos);
    EXPECT_NE(output.find("100.0%"), std::string::npos);
    EXPECT_NE(output.find("ETA: 00:00"), std::string::npos);

    ASSERT_FALSE(output.empty());
    EXPECT_EQ(output.back(), '\n');
}

TEST(ProgressBarTest, ZeroTotal) {
    std::ostringstream out;
    ProgressBar progress("Training", 0, out);

    progress.update(0);
    progress.finish();

    EXPECT_NE(out.str().find("0/0"), std::string::npos);
    EXPECT_NE(out.str().find("100.0%"), std::string::npos);
}

TEST(ProgressBarTest, ClampsCompletedBatches) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(100);

    EXPECT_NE(out.str().find("10/10"), std::string::npos);
    EXPECT_NE(out.str().find("100.0%"), std::string::npos);
}

TEST(ProgressBarTest, DisplaysRunningLoss) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(5, 320, 1.23456);

    EXPECT_NE(out.str().find("Loss: 1.2346"), std::string::npos);
}

TEST(ProgressBarTest, LossIsOptional) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(5);

    EXPECT_EQ(out.str().find("Loss:"), std::string::npos);
}

TEST(ProgressBarTest, FinishIsIdempotent) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(10);
    progress.finish();

    const auto previous = out.str();

    progress.finish();

    EXPECT_EQ(out.str(), previous);
}

TEST(ProgressBarTest, UpdatesAfterFinishAreIgnored) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(10);
    progress.finish();

    const auto previous = out.str();

    progress.update(5, 320, 2.0);

    EXPECT_EQ(out.str(), previous);
}

TEST(ProgressBarTest, FinishPreservesIncompleteProgress) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(3);
    progress.finish();

    EXPECT_NE(out.str().find("3/10"), std::string::npos);
    EXPECT_EQ(out.str().find("100.0%"), std::string::npos);
}

TEST(ProgressBarTest, FinishRendersLatestState) {
    std::ostringstream out;
    ProgressBar progress("Training", 10, out);

    progress.update(1, 64, 2.0);
    progress.update(2, 128, 1.5);
    progress.finish();

    EXPECT_NE(out.str().find("2/10"), std::string::npos);
    EXPECT_NE(out.str().find("Loss: 1.5000"), std::string::npos);
}

TEST(ProgressBarTest, PreservesStreamFormatting) {
    std::ostringstream out;

    out.precision(8);

    const auto flags = out.flags();
    const auto precision = out.precision();

    ProgressBar progress("Training", 10, out);
    progress.update(5, 320, 1.23456);
    progress.finish();

    EXPECT_EQ(out.flags(), flags);
    EXPECT_EQ(out.precision(), precision);
}