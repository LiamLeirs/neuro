
#include "TestUtils.hpp"
#include "neuro/Tensor.hpp"

#include <arrayfire.h>
#include <gtest/gtest.h>
#include <initializer_list>
#include <stdexcept>
#include <vector>

using namespace neuro;
using neuro::testing::expectArrayNear;

using Matrix = std::initializer_list<std::initializer_list<float>>;

// ==================== Constructors ====================

TEST(Tensor, VectorConstruction) {
    Tensor x({1.0f, 2.0f, 3.0f}, true);

    expectArrayNear(x.data(), af::dim4(3), {1, 2, 3});

    EXPECT_TRUE(x.requires_grad());
}

TEST(Tensor, MatrixConstruction) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}}, true);

    expectArrayNear(x.data(), af::dim4(2, 3), {1, 4, 2, 5, 3, 6});
}

TEST(Tensor, ArrayFireConstruction) {
    af::array data = af::constant(5.0f, 2, 3);

    Tensor x(data, false);

    expectArrayNear(x.data(), af::dim4(2, 3), {5, 5, 5, 5, 5, 5});

    EXPECT_FALSE(x.requires_grad());
}

TEST(Tensor, InitialGradientIsZero) {
    Tensor x({1.0f, 2.0f, 3.0f}, true);

    expectArrayNear(x.grad(), af::dim4(3), {0, 0, 0});
}

TEST(Tensor, InvalidMatrixConstruction) {
    EXPECT_THROW((Tensor(Matrix{{1, 2}, {3}})), std::invalid_argument);
}

// ==================== Tensor Arithmetic ====================

TEST(TensorArithmetic, Addition) {
    Tensor a({1, 2, 3});
    Tensor b({4, 5, 6});

    Tensor result = a + b;

    expectArrayNear(result.data(), af::dim4(3), {5, 7, 9});
}

TEST(TensorArithmetic, Subtraction) {
    Tensor a({5, 7, 9});
    Tensor b({1, 2, 3});

    Tensor result = a - b;

    expectArrayNear(result.data(), af::dim4(3), {4, 5, 6});
}

TEST(TensorArithmetic, Multiplication) {
    Tensor a({2, 3, 4});
    Tensor b({5, 6, 7});

    Tensor result = a * b;

    expectArrayNear(result.data(), af::dim4(3), {10, 18, 28});
}

TEST(TensorArithmetic, Division) {
    Tensor a({10, 20, 30});
    Tensor b({2, 4, 5});

    Tensor result = a / b;

    expectArrayNear(result.data(), af::dim4(3), {5, 5, 6});
}

// ==================== Scalar Arithmetic ====================

TEST(TensorScalar, Addition) {
    Tensor x({1, 2, 3});

    expectArrayNear((x + 2.0).data(), af::dim4(3), {3, 4, 5});

    expectArrayNear((2.0 + x).data(), af::dim4(3), {3, 4, 5});
}

TEST(TensorScalar, Subtraction) {
    Tensor x({1, 2, 3});

    expectArrayNear((x - 2.0).data(), af::dim4(3), {-1, 0, 1});

    expectArrayNear((10.0 - x).data(), af::dim4(3), {9, 8, 7});
}

TEST(TensorScalar, Multiplication) {
    Tensor x({1, 2, 3});

    expectArrayNear((x * 3.0).data(), af::dim4(3), {3, 6, 9});

    expectArrayNear((3.0 * x).data(), af::dim4(3), {3, 6, 9});
}

TEST(TensorScalar, Division) {
    Tensor x({2, 4, 8});

    expectArrayNear((x / 2.0).data(), af::dim4(3), {1, 2, 4});

    expectArrayNear((16.0 / x).data(), af::dim4(3), {8, 4, 2});
}

// ==================== Matrix Operations ====================

TEST(TensorMatrix, Matmul) {
    Tensor a(Matrix{{1, 2}, {3, 4}});

    Tensor b(Matrix{{5, 6}, {7, 8}});

    Tensor result = a.matmul(b);

    // [[19,22],
    //  [43,50]]
    expectArrayNear(result.data(), af::dim4(2, 2), {19, 43, 22, 50});
}

TEST(TensorMatrix, Transpose) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}});

    Tensor result = x.transpose();

    expectArrayNear(result.data(), af::dim4(3, 2), {1, 2, 3, 4, 5, 6});
}

// ==================== Reductions ====================

TEST(TensorReduction, SumAll) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}});

    Tensor result = x.sum();

    EXPECT_NEAR(result.data().scalar<float>(), 21.0f, 1e-5f);
}

TEST(TensorReduction, SumDimensionZero) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}});

    Tensor result = x.sum(0);

    expectArrayNear(result.data(), af::dim4(1, 3), {5, 7, 9});
}

TEST(TensorReduction, SumDimensionOne) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}});

    Tensor result = x.sum(1);

    expectArrayNear(result.data(), af::dim4(2, 1), {6, 15});
}

// ==================== Indexing ====================

TEST(TensorIndexing, ValidIndex) {
    Tensor x({10, 20, 30});

    Tensor result = x[1];

    EXPECT_NEAR(result.data().scalar<float>(), 20.0f, 1e-5f);
}

TEST(TensorIndexing, NegativeIndex) {
    Tensor x({10, 20, 30});

    EXPECT_THROW(x[-1], std::out_of_range);
}

TEST(TensorIndexing, OutOfBounds) {
    Tensor x({10, 20, 30});

    EXPECT_THROW(x[3], std::out_of_range);
}

TEST(TensorIndexing, MatrixIndexingRejected) {
    Tensor x(Matrix{{1, 2}, {3, 4}});

    EXPECT_THROW(x[0], std::invalid_argument);
}

// ==================== Gradient Tracking ====================

TEST(TensorGradTracking, BothDisabled) {
    Tensor a({1, 2, 3}, false);
    Tensor b({4, 5, 6}, false);

    EXPECT_FALSE((a + b).requires_grad());
}

TEST(TensorGradTracking, OneEnabled) {
    Tensor a({1, 2, 3}, true);
    Tensor b({4, 5, 6}, false);

    EXPECT_TRUE((a + b).requires_grad());
}

TEST(TensorGradTracking, BothEnabled) {
    Tensor a({1, 2, 3}, true);
    Tensor b({4, 5, 6}, true);

    EXPECT_TRUE((a * b).requires_grad());
}

TEST(TensorReduction, MeanVector) {
    Tensor x({1, 2, 3, 4});

    Tensor result = x.mean();

    EXPECT_NEAR(result.data().scalar<float>(), 2.5f, 1e-5f);
}

TEST(TensorReduction, MeanMatrix) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}});

    Tensor result = x.mean();

    EXPECT_NEAR(result.data().scalar<float>(), 3.5f, 1e-5f);
}

TEST(TensorReduction, MeanDimensionZero) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}});

    Tensor result = x.mean(0);

    expectArrayNear(result.data(), af::dim4(1, 3), {2.5f, 3.5f, 4.5f});
}

TEST(TensorReduction, MeanDimensionOne) {
    Tensor x(Matrix{{1, 2, 3}, {4, 5, 6}});

    Tensor result = x.mean(1);

    expectArrayNear(result.data(), af::dim4(2, 1), {2.0f, 5.0f});
}

TEST(TensorReduction, MeanPreservesGradientTracking) {
    Tensor x(Matrix{{1, 2}, {3, 4}}, true);

    EXPECT_TRUE(x.mean().requires_grad());
    EXPECT_TRUE(x.mean(0).requires_grad());
    EXPECT_TRUE(x.mean(1).requires_grad());
}

TEST(TensorReduction, MeanWithoutGradientTracking) {
    Tensor x(Matrix{{1, 2}, {3, 4}}, false);

    EXPECT_FALSE(x.mean().requires_grad());
    EXPECT_FALSE(x.mean(0).requires_grad());
    EXPECT_FALSE(x.mean(1).requires_grad());
}

TEST(TensorReduction, SumInvalidDimension) {
    Tensor x(Matrix{{1, 2}, {3, 4}});

    EXPECT_THROW(x.sum(-1), std::out_of_range);
    EXPECT_THROW(x.sum(4), std::out_of_range);
}

TEST(TensorReduction, MeanInvalidDimension) {
    Tensor x(Matrix{{1, 2}, {3, 4}});

    EXPECT_THROW(x.mean(-1), std::out_of_range);
    EXPECT_THROW(x.mean(4), std::out_of_range);
}

TEST(TensorReduction, MeanSingletonDimension) {
    Tensor x(Matrix{{1, 2}, {3, 4}});

    Tensor result = x.mean(2);

    expectArrayNear(result.data(), af::dim4(2, 2), {1, 3, 2, 4});
}

TEST(TensorTest, CopyFromUpdatesSharedHandles) {
    Tensor a({1.0f, 2.0f}, true);
    Tensor b = a;
    Tensor source({3.0f, 4.0f});

    a.copyFrom(source);

    EXPECT_FLOAT_EQ(b.data()(0).scalar<float>(), 3.0f);
    EXPECT_FLOAT_EQ(b.data()(1).scalar<float>(), 4.0f);
    EXPECT_TRUE(a.requires_grad());
    EXPECT_TRUE(b.requires_grad());
}

TEST(TensorTest, CopyFromPreservesSourceIndependence) {
    Tensor source({1.0f, 2.0f});
    Tensor destination({0.0f, 0.0f});

    destination.copyFrom(source);
    source.copyFrom(Tensor({3.0f, 4.0f}));

    EXPECT_FLOAT_EQ(destination.data()(0).scalar<float>(), 1.0f);
    EXPECT_FLOAT_EQ(destination.data()(1).scalar<float>(), 2.0f);
}

TEST(TensorTest, CopyFromPreservesGradients) {
    Tensor destination({1.0f, 2.0f}, true);

    (destination * 3.0).sum().backward();

    destination.copyFrom(Tensor({4.0f, 5.0f}));

    EXPECT_FLOAT_EQ(destination.grad()(0).scalar<float>(), 3.0f);
    EXPECT_FLOAT_EQ(destination.grad()(1).scalar<float>(), 3.0f);
    EXPECT_TRUE(destination.requires_grad());
}

TEST(TensorTest, CopyFromDoesNotCreateAutogradDependencies) {
    Tensor source({1.0f, 2.0f}, true);
    Tensor destination({0.0f, 0.0f}, true);

    destination.copyFrom(source);
    destination.sum().backward();

    EXPECT_FLOAT_EQ(af::sum<float>(source.grad()), 0.0f);
    EXPECT_FLOAT_EQ(af::sum<float>(destination.grad()), 2.0f);
}

TEST(TensorTest, CopyFromPreservesDisabledGradientTracking) {
    Tensor source({1.0f, 2.0f}, true);
    Tensor destination({0.0f, 0.0f});

    destination.copyFrom(source);

    EXPECT_FALSE(destination.requires_grad());
}

TEST(TensorTest, CopyFromRejectsEmptyTensors) {
    Tensor empty;
    Tensor valid({1.0f});

    EXPECT_THROW(empty.copyFrom(valid), std::invalid_argument);
    EXPECT_THROW(valid.copyFrom(empty), std::invalid_argument);
}

TEST(TensorTest, CopyFromRejectsShapeMismatch) {
    Tensor destination({1.0f, 2.0f});
    Tensor source({3.0f, 4.0f, 5.0f});

    EXPECT_THROW(destination.copyFrom(source), std::invalid_argument);

    EXPECT_FLOAT_EQ(destination.data()(0).scalar<float>(), 1.0f);
    EXPECT_FLOAT_EQ(destination.data()(1).scalar<float>(), 2.0f);
}

TEST(TensorTest, CopyFromRejectsDtypeMismatch) {
    Tensor destination(af::constant(1, 2, f32));
    Tensor source(af::constant(2, 2, f64));

    EXPECT_THROW(destination.copyFrom(source), std::invalid_argument);
}

TEST(TensorTest, CopyFromSupportsSelfCopy) {
    Tensor tensor({1.0f, 2.0f}, true);

    tensor.copyFrom(tensor);

    EXPECT_FLOAT_EQ(tensor.data()(0).scalar<float>(), 1.0f);
    EXPECT_FLOAT_EQ(tensor.data()(1).scalar<float>(), 2.0f);
    EXPECT_TRUE(tensor.requires_grad());
}