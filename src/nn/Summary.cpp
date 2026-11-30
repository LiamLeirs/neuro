#include "neuro/nn/Summary.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <string>

namespace neuro::nn {

namespace {

ModuleSummary summarizeModule(const Module& module, const std::string& name, ModelSummary& totals) {
    ModuleSummary summary;
    summary.registration_name = name;
    summary.type_name = module.typeName();

    for (const auto& [name, tensor] : module.namedParameters(false)) {
        if (tensor.requires_grad()) {
            summary.trainable_params += tensor.data().elements();
        } else {
            summary.non_trainable_params += tensor.data().elements();
        }
    }

    for (const auto& [name, tensor] : module.namedBuffers(false)) {
        summary.buffer_elements += tensor.data().elements();
    }

    totals.trainable_params += summary.trainable_params;
    totals.non_trainable_params += summary.non_trainable_params;
    totals.buffer_elements += summary.buffer_elements;

    for (const auto& [name, child] : module.namedChildren()) {
        summary.children.emplace_back(summarizeModule(*child, name, totals));
    }

    return summary;
}

std::string formatCount(std::size_t count) {
    std::string result = std::to_string(count);

    for (std::size_t pos = result.size(); pos > 3;) {
        pos -= 3;
        result.insert(pos, ",");
    }

    return result;
}

struct SummaryRow {
    std::string name;
    std::string type;
    std::string trainable;
    std::string non_trainable;
    std::string buffers;
};

void collectRows(const ModuleSummary& module, const std::string& prefix, bool is_last, bool is_root,
                 std::vector<SummaryRow>& rows) {
    std::string name;

    if (is_root) {
        name = module.registration_name.empty() ? "(root)" : module.registration_name;
    } else {
        name = prefix + (is_last ? "`-- " : "|-- ") + module.registration_name;
    }

    rows.push_back({name, module.type_name, formatCount(module.trainable_params),
                    formatCount(module.non_trainable_params), formatCount(module.buffer_elements)});

    const std::string child_prefix = is_root ? "" : prefix + (is_last ? "    " : "|   ");

    for (std::size_t i = 0; i < module.children.size(); ++i) {
        collectRows(module.children[i], child_prefix, i + 1 == module.children.size(), false, rows);
    }
}

} // namespace

ModelSummary summarize(const Module& model) {
    ModelSummary summary;
    summary.root_module = summarizeModule(model, "", summary);
    return summary;
}

std::string formatSummary(const ModelSummary& summary) {
    std::vector<SummaryRow> rows;
    collectRows(summary.root_module, "", true, true, rows);

    std::size_t name_width = 6;
    std::size_t type_width = 4;
    std::size_t trainable_width = 9;
    std::size_t non_trainable_width = 13;
    std::size_t buffer_width = 7;

    for (const auto& row : rows) {
        name_width = std::max(name_width, row.name.size());
        type_width = std::max(type_width, row.type.size());
        trainable_width = std::max(trainable_width, row.trainable.size());
        non_trainable_width = std::max(non_trainable_width, row.non_trainable.size());
        buffer_width = std::max(buffer_width, row.buffers.size());
    }

    const std::size_t table_width =
        name_width + type_width + trainable_width + non_trainable_width + buffer_width + 12;

    const std::string separator(table_width, '-');
    const std::string border(table_width, '=');

    std::ostringstream out;

    const auto writeRow = [&](const SummaryRow& row) {
        out << std::left << std::setw(name_width) << row.name << " | " << std::setw(type_width)
            << row.type << " | " << std::right << std::setw(trainable_width) << row.trainable
            << " | " << std::setw(non_trainable_width) << row.non_trainable << " | "
            << std::setw(buffer_width) << row.buffers << '\n';
    };

    out << border << '\n';
    out << "Model summary: " << summary.root_module.type_name << '\n';
    out << border << '\n';

    writeRow({"Module", "Type", "Trainable", "Non-trainable", "Buffers"});

    out << separator << '\n';

    for (const auto& row : rows) {
        writeRow(row);
    }

    out << separator << '\n';

    out << "Total parameters:         "
        << formatCount(summary.trainable_params + summary.non_trainable_params) << '\n';

    out << "Trainable parameters:     " << formatCount(summary.trainable_params) << '\n';

    out << "Non-trainable parameters: " << formatCount(summary.non_trainable_params) << '\n';

    out << "Buffer elements:          " << formatCount(summary.buffer_elements) << '\n';

    out << border << '\n';

    return out.str();
}

void summary(const Module& model, std::ostream& out) {
    out << formatSummary(summarize(model));
}

} // namespace neuro::nn