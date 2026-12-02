#pragma once

#include "neuro/Tensor.hpp"
#include "neuro/data/DataLoader.hpp"
#include "neuro/metrics/Metric.hpp"
#include "neuro/nn/Module.hpp"
#include "neuro/optim/LRScheduler.hpp"
#include "neuro/optim/Optimizer.hpp"
#include "neuro/optim/ReduceLROnPlateau.hpp"
#include "neuro/training/EarlyStopping.hpp"
#include "neuro/training/ModelCheckpoint.hpp"
#include "neuro/training/TrainingProfile.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace neuro {

using MetricResults = std::map<std::string, double>;
using TrainingHistory = std::vector<MetricResults>;
using LossFunction = std::function<Tensor(const Tensor&, const Tensor&)>;

enum class Verbosity { Silent, Epoch, Batch };

namespace viz {
class TrainingDashboard;
}

struct TrainerConfig {
    Verbosity verbosity = Verbosity::Epoch;
    bool profiling = false;
    bool live_visualization = false;
    bool keep_visualization_open = true;
};

class Trainer {
public:
    Trainer(nn::Module& model, Optimizer& optim, LossFunction criterion, TrainerConfig config = {});

    TrainingHistory fit(DataLoader& loader, std::size_t num_epochs);

    TrainingHistory fit(DataLoader& train_loader, DataLoader& val_loader, std::size_t num_epochs);

    MetricResults evaluate(DataLoader& loader);

    void addMetric(std::string metric_name, std::unique_ptr<metrics::Metric> metric);

    template <typename MetricType, typename... Args>
        requires std::derived_from<MetricType, metrics::Metric>
    void addMetric(std::string name, Args&&... args) {
        addMetric(std::move(name), std::make_unique<MetricType>(std::forward<Args>(args)...));
    }

    void setScheduler(LRScheduler& scheduler);

    void setVerbosity(Verbosity verbosity) noexcept {
        config_.verbosity = verbosity;
    }

    void setScheduler(ReduceLROnPlateau& scheduler, std::string monitor = "val_loss");

    void clearScheduler() noexcept;

    void setEarlyStopping(EarlyStopping& early_stopping, std::string monitor = "val_loss",
                          bool restore_best_weights = false);

    void clearEarlyStopping() noexcept;

    void setCheckpoint(ModelCheckpoint& checkpoint, std::string monitor = "val_loss");

    void clearCheckpoint() noexcept;

    TrainingCheckpoint stateDict() const;

    void loadStateDict(const TrainingCheckpoint& checkpoint);

    std::uint64_t completedEpochs() const noexcept;

    void setProfiling(bool enabled) noexcept {
        config_.profiling = enabled;
    }

    [[nodiscard]] bool profilingEnabled() const noexcept {
        return config_.profiling;
    }

    [[nodiscard]] const std::vector<EpochProfile>& profilingHistory() const noexcept {
        return profiling_history_;
    }

    [[nodiscard]] const std::optional<TrainingProfile>& lastEvaluationProfile() const noexcept {
        return last_evaluation_profile_;
    }

    void setLiveVisualization(bool enabled, bool keep_open = true) noexcept {
        config_.live_visualization = enabled;
        config_.keep_visualization_open = keep_open;
    }

    [[nodiscard]] bool liveVisualizationEnabled() const noexcept {
        return config_.live_visualization;
    }

private:
    nn::Module& model_;
    Optimizer& optim_;
    LossFunction criterion_;
    TrainerConfig config_;
    std::map<std::string, std::unique_ptr<metrics::Metric>> metrics_;
    bool restore_best_weights_ = false;
    std::optional<nn::StateDict> best_state_;

    std::vector<EpochProfile> profiling_history_;

    std::optional<TrainingProfile> last_evaluation_profile_;

    void resetMetrics();

    MetricResults trainEpoch(DataLoader& loader, const std::string& label,
                             TrainingProfile& profile);

    MetricResults evaluateImpl(DataLoader& loader, const std::string& label,
                               TrainingProfile& profile);

    void updateMetrics(const Tensor& predictions, const Tensor& targets);

    MetricResults computeMetrics() const;

    TrainingHistory fitImpl(DataLoader& train_loader, DataLoader* val_loader,
                            std::size_t num_epochs, viz::TrainingDashboard* dashboard = nullptr);

    TrainingHistory fitWithVisualization(DataLoader& train_loader, DataLoader* val_loader,
                                         std::size_t num_epochs);

    LRScheduler* scheduler_ = nullptr;

    ReduceLROnPlateau* plateau_scheduler_ = nullptr;

    std::string scheduler_monitor_;

    void validateMonitor(const std::string& monitor, bool has_validation) const;

    EarlyStopping* early_stopping_ = nullptr;

    std::string early_stopping_monitor_;

    ModelCheckpoint* model_checkpoint_ = nullptr;

    std::string checkpoint_monitor_;

    std::uint64_t completed_epochs_ = 0;
};

} // namespace neuro