add_executable(neuro_linear_regression linear_regression.cpp)
add_executable(neuro_mnist mnist.cpp)
add_executable(neuro_xor xor.cpp)
add_executable(neuro_cnn mnist_cnn.cpp)
add_executable(neuro_cifar10 cifar10_cnn.cpp)
add_executable(neuro_resnet cifar10_resnet18.cpp)
add_executable(summary summary.cpp)

target_link_libraries(neuro_linear_regression PRIVATE Neuro::Neuro)
target_link_libraries(neuro_mnist PRIVATE Neuro::Neuro)
target_link_libraries(neuro_xor PRIVATE Neuro::Neuro)
target_link_libraries(neuro_cnn PRIVATE Neuro::Neuro)
target_link_libraries(neuro_cifar10 PRIVATE Neuro::Neuro)
target_link_libraries(summary PRIVATE Neuro::Neuro)
target_link_libraries(neuro_resnet PRIVATE Neuro::Neuro)

add_executable(feature_maps feature_maps.cpp)
target_link_libraries(feature_maps PRIVATE Neuro::Neuro)

add_executable(resnet18_gradcam resnet18_gradcam.cpp)

add_executable(
    resnet18_cam_comparison
    resnet18_cam_comparison.cpp
)

target_link_libraries(
    resnet18_cam_comparison
    PRIVATE Neuro::Neuro
)

target_link_libraries(resnet18_gradcam PRIVATE Neuro::Neuro)

if(NEURO_BUILD_BENCHMARKS)
    add_executable(benchmark conv2d_benchmark.cpp)
    target_link_libraries(benchmark PRIVATE Neuro::Neuro)
endif()