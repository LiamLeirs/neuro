#include "neuro/detail/SvgRasterizer.hpp"

#include <arrayfire.h>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <vector>

using namespace neuro::detail;

namespace {

// ==================== Test Helpers ====================

const std::string RED_SVG = R"(
<svg xmlns="http://www.w3.org/2000/svg"
     width="100" height="100"
     viewBox="0 0 100 100">
    <rect width="100" height="100" fill="#ff0000"/>
</svg>
)";

struct RGB {
    std::uint8_t r;
    std::uint8_t g;
    std::uint8_t b;
};

RGB getPixel(const af::array& image, int x, int y) {
    const auto dims = image.dims();

    const auto height = dims[0];
    const auto width = dims[1];

    const auto plane = static_cast<std::size_t>(height * width);

    std::vector<std::uint8_t> pixels(image.elements());

    image.host(pixels.data());

    const auto index = static_cast<std::size_t>(y + height * x);

    return {pixels[index], pixels[index + plane], pixels[index + 2 * plane]};
}

void expectPixel(const af::array& image, int x, int y, RGB expected) {
    const auto actual = getPixel(image, x, y);

    EXPECT_EQ(actual.r, expected.r);
    EXPECT_EQ(actual.g, expected.g);
    EXPECT_EQ(actual.b, expected.b);
}

} // namespace

// ==================== Output Properties ====================

TEST(SvgRasterizerTest, OutputShape) {
    const auto image = rasterizeSvg(RED_SVG, 120, 80);

    EXPECT_EQ(image.dims()[0], 80);
    EXPECT_EQ(image.dims()[1], 120);
    EXPECT_EQ(image.dims()[2], 3);
    EXPECT_EQ(image.dims()[3], 1);
}

TEST(SvgRasterizerTest, OutputType) {
    const auto image = rasterizeSvg(RED_SVG, 100, 100);

    EXPECT_EQ(image.type(), u8);
}

TEST(SvgRasterizerTest, SolidRed) {
    const auto image = rasterizeSvg(RED_SVG, 100, 100);

    expectPixel(image, 0, 0, {255, 0, 0});
    expectPixel(image, 50, 50, {255, 0, 0});
    expectPixel(image, 99, 99, {255, 0, 0});
}

// ==================== Image Orientation ====================

TEST(SvgRasterizerTest, ImageOrientation) {
    const std::string svg = R"(
    <svg xmlns="http://www.w3.org/2000/svg"
         width="120" height="80"
         viewBox="0 0 120 80">

        <rect x="0" y="0"
              width="60" height="40"
              fill="#ff0000"/>

        <rect x="60" y="0"
              width="60" height="40"
              fill="#00ff00"/>

        <rect x="0" y="40"
              width="60" height="40"
              fill="#0000ff"/>

        <rect x="60" y="40"
              width="60" height="40"
              fill="#ffff00"/>
    </svg>
    )";

    const auto image = rasterizeSvg(svg, 120, 80);

    // Top-left: red
    expectPixel(image, 30, 20, {255, 0, 0});

    // Top-right: green
    expectPixel(image, 90, 20, {0, 255, 0});

    // Bottom-left: blue
    expectPixel(image, 30, 60, {0, 0, 255});

    // Bottom-right: yellow
    expectPixel(image, 90, 60, {255, 255, 0});
}

// ==================== Transparency ====================

TEST(SvgRasterizerTest, TransparentBackground) {
    const std::string svg = R"(
    <svg xmlns="http://www.w3.org/2000/svg"
         width="100" height="100"
         viewBox="0 0 100 100">
        <rect x="25" y="25"
              width="50" height="50"
              fill="#ff0000"/>
    </svg>
    )";

    const auto image = rasterizeSvg(svg, 100, 100);

    expectPixel(image, 10, 10, {255, 255, 255});
    expectPixel(image, 50, 50, {255, 0, 0});
    expectPixel(image, 90, 90, {255, 255, 255});
}

TEST(SvgRasterizerTest, PartialTransparency) {
    const std::string svg = R"(
    <svg xmlns="http://www.w3.org/2000/svg"
         width="100" height="100"
         viewBox="0 0 100 100">
        <rect width="100" height="100"
              fill="#ff0000"
              fill-opacity="0.5"/>
    </svg>
    )";

    const auto image = rasterizeSvg(svg, 100, 100);
    const auto pixel = getPixel(image, 50, 50);

    EXPECT_EQ(pixel.r, 255);

    // Allow minor differences due to alpha rounding.
    EXPECT_NEAR(static_cast<int>(pixel.g), 128, 1);
    EXPECT_NEAR(static_cast<int>(pixel.b), 128, 1);
}

// ==================== Scaling ====================

TEST(SvgRasterizerTest, ScalesToRequestedDimensions) {
    const auto image = rasterizeSvg(RED_SVG, 200, 200);

    EXPECT_EQ(image.dims()[0], 200);
    EXPECT_EQ(image.dims()[1], 200);

    expectPixel(image, 0, 0, {255, 0, 0});
    expectPixel(image, 100, 100, {255, 0, 0});
    expectPixel(image, 199, 199, {255, 0, 0});
}

TEST(SvgRasterizerTest, PreservesAspectRatio) {
    const auto image = rasterizeSvg(RED_SVG, 200, 100);

    // The square SVG should be centered horizontally.
    expectPixel(image, 25, 50, {255, 255, 255});
    expectPixel(image, 100, 50, {255, 0, 0});
    expectPixel(image, 175, 50, {255, 255, 255});
}

// ==================== Error Handling ====================

TEST(SvgRasterizerTest, InvalidSvg) {
    EXPECT_THROW(rasterizeSvg("This is not an SVG document", 100, 100), std::runtime_error);
}

TEST(SvgRasterizerTest, MalformedSvg) {
    EXPECT_THROW(rasterizeSvg("<svg><rect></svg>", 100, 100), std::runtime_error);
}

TEST(SvgRasterizerTest, EmptySvg) {
    EXPECT_THROW(rasterizeSvg("", 100, 100), std::invalid_argument);
}

TEST(SvgRasterizerTest, ZeroDimensions) {
    EXPECT_THROW(rasterizeSvg(RED_SVG, 0, 100), std::invalid_argument);

    EXPECT_THROW(rasterizeSvg(RED_SVG, 100, 0), std::invalid_argument);
}

TEST(SvgRasterizerTest, NegativeDimensions) {
    EXPECT_THROW(rasterizeSvg(RED_SVG, -100, 100), std::invalid_argument);

    EXPECT_THROW(rasterizeSvg(RED_SVG, 100, -100), std::invalid_argument);
}