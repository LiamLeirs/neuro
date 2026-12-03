add_executable(neuro_tests
    test_slicing.cpp
    test_tensor.cpp
    test_autograd.cpp
    test_broadcasting.cpp
    test_optim.cpp
    test_dataloader.cpp
    test_index_select.cpp
    test_linear.cpp
    test_activation.cpp
    test_sequential.cpp
    test_adam.cpp
    test_losses.cpp
    test_datasets.cpp
    test_stacking.cpp
    test_mnist.cpp
    test_grad_mode.cpp
    test_tensor_argmax.cpp
    test_accuracy.cpp
    test_mean.cpp
    test_trainer.cpp
    test_reshape.cpp
    test_reorder.cpp
    test_flatten.cpp
    test_conv2d.cpp
    test_conv2d_module.cpp
    test_maxpool2d.cpp
    test_avgpool2d.cpp
    test_global_avgpool2d.cpp
    test_cifar10.cpp
    test_svg_document.cpp
    test_plot.cpp
    test_module_mode.cpp
    test_dropout.cpp
    test_variance_sqrt.cpp
    test_batchnorm1d.cpp
    test_batchnorm2d.cpp
    test_compose.cpp
    test_transform_dataset.cpp
    test_normalize.cpp
    test_flip.cpp
    test_where.cpp
    test_random_horizontal_flip.cpp
    test_pad.cpp
    test_crop.cpp
    test_crop_batch.cpp
    test_random_crop.cpp
    test_lr_schedulers.cpp
    test_reduce_lr_on_plateau.cpp
    test_early_stopping.cpp
    test_module.cpp
    test_serialization.cpp
    test_model_checkpoint.cpp
    test_optimizer_state.cpp
    test_scheduler_state.cpp
    test_training_checkpoint.cpp
    test_trainer_checkpoint.cpp
    test_residual_block.cpp
    test_model_summary.cpp
    test_resnet.cpp
    test_progress_bar.cpp
    test_image.cpp
    test_training_dashboard.cpp
    test_module_hooks.cpp
    test_module_discovery.cpp
    test_gradient_accumulation.cpp
    test_tensor_hooks.cpp
    test_activation_capture.cpp
    test_feature_maps.cpp
    test_model_state_guard.cpp
test_gradcam.cpp
test_set_grad.cpp
test_heatmap.cpp
test_layercam.cpp
)

if(NEURO_ENABLE_CUDNN)
    target_sources(neuro_tests PRIVATE
        test_cudnn_conv2d.cpp
    )
endif()

# Optional SVG rasterization tests
if(NEURO_ENABLE_SVG_RASTERIZATION)
    target_sources(neuro_tests PRIVATE
        test_svg_rasterizer.cpp
    )
endif()

target_precompile_headers(neuro_tests PRIVATE
    <gtest/gtest.h>
    <arrayfire.h>
)

target_compile_options(neuro_tests PRIVATE
    $<$<CONFIG:Release>:-O0>
)

target_link_libraries(neuro_tests
    PRIVATE
        Neuro::Neuro
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(neuro_tests
    DISCOVERY_MODE PRE_TEST
)
