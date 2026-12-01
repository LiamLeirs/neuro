#include "neuro/Trainer.hpp"

#include "neuro/GradMode.hpp"
#include "neuro/detail/ProgressBar.hpp"
#include "neuro/metrics/Mean.hpp"
#include "neuro/training/TrainingCheckpoint.hpp"

#include <cstddef>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>

namespace neuro {
Trainer::Trainer(nn::Module& model, Optimizer& optim, LossFunction criterion, TrainerConfig config)
    : model_(model), optim_(optim), criterion_(std::move(criterion)), config_(config) {
    if (!criterion_) {
        throw std::invalid_argument("Provided criterion is invalid");
    }
}

TrainingHistory Trainer::fit(DataLoader& loader, std::size_t num_epochs) {
    return fitImpl(loader, nullptr, num_epochs);
}

TrainingHistory Trainer::fit(DataLoader& train_loader, DataLoader& val_loader,
                             std::size_t num_epochs) {
    return fitImpl(train_loader, &val_loader, num_epochs);
}

TrainingHistory Trainer::fitImpl(DataLoader& train_loader, DataLoader* val_loader,
                                 std::size_t num_epochs) {

    TrainingHistory history;

    if (model_checkpoint_) {
        validateMonitor(checkpoint_monitor_, val_loader != nullptr);
    }

    if (plateau_scheduler_) {
        validateMonitor(scheduler_monitor_, val_loader != nullptr);
    }

    if (early_stopping_) {
        validateMonitor(early_stopping_monitor_, val_loader != nullptr);
        if (early_stopping_->shouldStop()) {
            return history;
        }
    }

    history.reserve(num_epochs);

    for (std::size_t epoch = 0; epoch < num_epochs; epoch++) {

        if (completed_epochs_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("Completed epoch counter overflow");
        }

        const double current_lr = optim_.learningRate();

        const std::string epoch_label =
            "Epoch " + std::to_string(epoch + 1) + "/" + std::to_string(num_epochs);

        MetricResults results = trainEpoch(train_loader, epoch_label + " Training");

        results["lr"] = current_lr;

        if (val_loader) {
            MetricResults val_results = evaluateImpl(*val_loader, epoch_label + " Validation");

            for (const auto& [name, value] : val_results) {
                results["val_" + name] = value;
            }
        }

        if (scheduler_) {
            scheduler_->step();
        } else if (plateau_scheduler_) {
            plateau_scheduler_->step(results.at(scheduler_monitor_));
        }

        bool checkpoint_saved = false;

        if (model_checkpoint_) {
            checkpoint_saved = model_checkpoint_->step(results.at(checkpoint_monitor_), model_);
        }

        if (early_stopping_) {
            const bool improved = early_stopping_->step(results.at(early_stopping_monitor_));
            if (improved && restore_best_weights_) {
                best_state_ = model_.stateDict();
            }
        }

        if (config_.verbosity != Verbosity::Silent) {
            std::cout << "Epoch [" << epoch + 1 << "/" << num_epochs << "]";
            for (const auto& [name, value] : results) {
                std::cout << " - " << name << ": " << value << " ";
            }
            std::cout << '\n';

            if (checkpoint_saved) {
                std::cout << "Saved best model checkpoint\n";
            }
        }

        history.push_back(std::move(results));
        completed_epochs_ += 1;

        if (early_stopping_ && early_stopping_->shouldStop()) {
            if (config_.verbosity != Verbosity::Silent) {
                std::cout << "Early stopping triggered\n";
            }
            if (restore_best_weights_ && best_state_) {
                model_.loadStateDict(*best_state_);
                if (config_.verbosity != Verbosity::Silent) {
                    std::cout << "Restored best model weights\n";
                }
            }
            break;
        }
    }
    return history;
}

TrainingCheckpoint Trainer::stateDict() const {
    TrainingCheckpoint checkpoint;
    checkpoint.epoch = completed_epochs_;
    checkpoint.model = model_.stateDict();
    checkpoint.optimizer = optim_.stateDict();
    if (scheduler_) {
        checkpoint.scheduler = scheduler_->stateDict();
    } else if (plateau_scheduler_) {
        checkpoint.scheduler = plateau_scheduler_->stateDict();
    }
    return checkpoint;
}

void Trainer::loadStateDict(const TrainingCheckpoint& checkpoint) {
    const bool has_scheduler = scheduler_ != nullptr || plateau_scheduler_ != nullptr;

    if (checkpoint.scheduler.has_value() != has_scheduler) {
        throw std::invalid_argument("Mismatch between checkpoint and trainer schedulers");
    }

    if (checkpoint.scheduler) {
        const auto current_state =
            scheduler_ ? scheduler_->stateDict() : plateau_scheduler_->stateDict();

        if (checkpoint.scheduler->type != current_state.type) {
            throw std::invalid_argument("Mismatch between checkpoint and trainer scheduler types");
        }
    }

    model_.loadStateDict(checkpoint.model);
    optim_.loadStateDict(checkpoint.optimizer);

    if (scheduler_) {
        scheduler_->loadStateDict(*checkpoint.scheduler);
    } else if (plateau_scheduler_) {
        plateau_scheduler_->loadStateDict(*checkpoint.scheduler);
    }

    completed_epochs_ = checkpoint.epoch;
    best_state_.reset();
}

std::uint64_t Trainer::completedEpochs() const noexcept {
    return completed_epochs_;
}

MetricResults Trainer::trainEpoch(DataLoader& loader, const std::string& label) {
    model_.train();

    metrics::Mean mean;
    resetMetrics();

    std::optional<detail::ProgressBar> progress;

    std::size_t completed_batches = 0;
    std::size_t processed_samples = 0;

    if (config_.verbosity == Verbosity::Batch) {
        progress.emplace(label, loader.numBatches());
        progress->update(0);
    }

    for (auto [x, y] : loader) {
        optim_.zeroGrad();

        Tensor output = model_(x);
        Tensor loss = criterion_(output, y);

        loss.backward();
        optim_.step();

        const std::size_t batch_size = x.shape()[0];

        mean.update(loss, batch_size);
        updateMetrics(output, y);

        if (progress) {
            processed_samples += batch_size;

            progress->update(++completed_batches, processed_samples, mean.compute());
        }
    }

    auto results = computeMetrics();
    results["loss"] = mean.compute();

    if (progress) {
        progress->finish();
    }

    return results;
}

MetricResults Trainer::evaluate(DataLoader& loader) {
    return evaluateImpl(loader, "Evaluation");
}

MetricResults Trainer::evaluateImpl(DataLoader& loader, const std::string& label) {
    model_.eval();

    metrics::Mean mean;
    NoGradGuard guard;

    resetMetrics();

    std::optional<detail::ProgressBar> progress;

    std::size_t completed_batches = 0;
    std::size_t processed_samples = 0;

    if (config_.verbosity == Verbosity::Batch) {
        progress.emplace(label, loader.numBatches());
        progress->update(0);
    }

    for (auto [x, y] : loader) {
        const std::size_t batch_size = x.shape()[0];

        Tensor output = model_(x);
        Tensor loss = criterion_(output, y);

        mean.update(loss, batch_size);
        updateMetrics(output, y);

        if (progress) {
            processed_samples += batch_size;

            progress->update(++completed_batches, processed_samples, mean.compute());
        }
    }

    auto results = computeMetrics();
    results["loss"] = mean.compute();

    if (progress) {
        progress->finish();
    }

    return results;
}

void Trainer::addMetric(std::string metric_name, std::unique_ptr<metrics::Metric> metric) {
    if (metric_name.empty() || !metric) {
        throw std::invalid_argument("Invalid metric supplied");
    }
    if (metrics_.contains(metric_name)) {
        throw std::invalid_argument("Metric already added");
    }
    if (metric_name == "loss") {
        throw std::invalid_argument("Trainer tracks loss internally");
    }
    if (metric_name == "lr") {
        throw std::invalid_argument("Trainer tracks learning rate internally");
    }
    if (metric_name.starts_with("val_")) {
        throw std::invalid_argument("Trainer tracks validation metrics internally");
    }
    metrics_.emplace(std::move(metric_name), std::move(metric));
};

void Trainer::resetMetrics() {
    for (auto& [name, metric] : metrics_) {
        metric->reset();
    }
}

void Trainer::updateMetrics(const Tensor& predictions, const Tensor& targets) {
    NoGradGuard guard;

    for (auto& [name, metric] : metrics_) {
        metric->update(predictions, targets);
    }
}

MetricResults Trainer::computeMetrics() const {
    MetricResults results;
    for (auto& [name, metric] : metrics_) {
        results[name] = metric->compute();
    }
    return results;
}

void Trainer::setScheduler(LRScheduler& scheduler) {
    if (&scheduler.optimizer() != &optim_) {
        throw std::invalid_argument("Scheduler and trainer optimizers differ");
    }
    plateau_scheduler_ = nullptr;
    scheduler_ = &scheduler;
    scheduler_monitor_.clear();
}

void Trainer::setScheduler(ReduceLROnPlateau& scheduler, std::string monitor) {
    if (&scheduler.optimizer() != &optim_) {
        throw std::invalid_argument("Scheduler and trainer optimizers differ");
    }
    if (monitor.empty()) {
        throw std::invalid_argument("Monitor metric is empty");
    }
    plateau_scheduler_ = &scheduler;
    scheduler_monitor_ = std::move(monitor);
    scheduler_ = nullptr;
}

/// Configures early stopping using the specified monitored metric.
/// When restore_best_weights is enabled, the best observed model
/// parameters and buffers are restored when early stopping triggers.
/// Optimizer and scheduler states are not restored.
/// Restoration requires a snapshot captured by this trainer.
/// Use a fresh EarlyStopping instance when enabling restoration.
void Trainer::setEarlyStopping(EarlyStopping& early_stopping, std::string monitor,
                               bool restore_best_weights) {
    if (monitor.empty()) {
        throw std::invalid_argument("Monitor metric is empty");
    }
    early_stopping_ = &early_stopping;
    early_stopping_monitor_ = std::move(monitor);
    restore_best_weights_ = restore_best_weights;
    best_state_.reset();
}

void Trainer::clearEarlyStopping() noexcept {
    early_stopping_ = nullptr;
    early_stopping_monitor_.clear();
    restore_best_weights_ = false;
    best_state_.reset();
}

void Trainer::setCheckpoint(ModelCheckpoint& checkpoint, std::string monitor) {
    if (monitor.empty()) {
        throw std::invalid_argument("Monitor metric is empty");
    }
    model_checkpoint_ = &checkpoint;
    checkpoint_monitor_ = std::move(monitor);
}

void Trainer::clearCheckpoint() noexcept {
    model_checkpoint_ = nullptr;
    checkpoint_monitor_.clear();
}

void Trainer::clearScheduler() noexcept {
    scheduler_ = nullptr;
    plateau_scheduler_ = nullptr;
    scheduler_monitor_.clear();
}

void Trainer::validateMonitor(const std::string& monitor, bool has_validation) const {
    std::string metric = monitor;

    if (metric.starts_with("val_")) {
        if (!has_validation) {
            throw std::invalid_argument("No validation loader present");
        }

        metric = metric.substr(4);
    }

    if (metric != "loss" && !metrics_.contains(metric)) {
        throw std::invalid_argument("Metric not tracked in trainer");
    }
}

} // namespace neuro