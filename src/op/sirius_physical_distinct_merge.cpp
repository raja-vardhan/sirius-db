/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "op/sirius_physical_distinct_merge.hpp"

#include "data/data_batch_utils.hpp"
#include "log/logging.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/stream_compaction.hpp>

#include <nvtx3/nvtx3.hpp>

#include <numeric>

namespace sirius {
namespace op {

sirius_physical_distinct_merge::sirius_physical_distinct_merge(
  sirius_physical_distinct* distinct_op)
  : sirius_physical_distinct_merge(distinct_op->types, distinct_op->estimated_cardinality)
{
  child_op = distinct_op;
}

sirius_physical_distinct_merge::sirius_physical_distinct_merge(
  duckdb::vector<duckdb::LogicalType> types, duckdb::idx_t estimated_cardinality)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::MERGE_DISTINCT, std::move(types), estimated_cardinality),
    child_op(nullptr)
{
}

std::unique_ptr<operator_data> sirius_physical_distinct_merge::get_next_task_input_data()
{
  std::lock_guard<std::mutex> lg(lock);
  if (current_partition_index < ports.begin()->second->repo->num_partitions()) {
    std::vector<std::shared_ptr<cucascade::data_batch>> input_batch;
    bool found_batch = true;
    while (found_batch) {
      auto batch = ports.begin()->second->repo->pop_data_batch(
        cucascade::batch_state::task_created, current_partition_index);
      if (batch) {
        input_batch.push_back(std::move(batch));
      } else {
        found_batch = false;
      }
    }
    current_partition_index++;
    if (input_batch.empty()) { return nullptr; }
    return std::make_unique<operator_data>(input_batch);
  }
  return nullptr;
}

std::unique_ptr<operator_data> sirius_physical_distinct_merge::execute(
  const operator_data& input_data, rmm::cuda_stream_view stream)
{
  nvtx3::scoped_range nvtx_range{"sirius_physical_distinct_merge::execute"};
  const auto& input_batches = input_data.get_data_batches();

  if (input_batches.empty()) {
    throw std::runtime_error("Expected at least one input batch for distinct merge operator");
  }

  auto& memory_space = *input_batches[0]->get_memory_space();
  auto mr            = memory_space.get_default_allocator();

  // Fast path: single batch is already locally distinct — no further dedup needed.
  if (input_batches.size() == 1) {
    return std::make_unique<operator_data>(input_data);
  }

  // Concatenate all locally-distinct partition batches.
  std::vector<cudf::table_view> table_views;
  table_views.reserve(input_batches.size());
  for (auto& batch : input_batches) {
    table_views.push_back(get_cudf_table_view(*batch));
  }
  auto concatenated = cudf::concatenate(table_views, stream, mr);

  auto num_cols = concatenated->num_columns();
  std::vector<cudf::size_type> key_indices(num_cols);
  std::iota(key_indices.begin(), key_indices.end(), 0);

  auto distinct_result = cudf::distinct(concatenated->view(),
                                        key_indices,
                                        cudf::duplicate_keep_option::KEEP_ANY,
                                        cudf::null_equality::EQUAL,
                                        cudf::nan_equality::ALL_EQUAL,
                                        stream,
                                        mr);

  SIRIUS_LOG_DEBUG("sirius_physical_distinct_merge: {} -> {} rows after global dedup",
                   concatenated->num_rows(),
                   distinct_result->num_rows());

  auto result = sirius::make_data_batch(std::move(distinct_result), memory_space);
  return std::make_unique<operator_data>(
    std::vector<std::shared_ptr<::cucascade::data_batch>>{result});
}

}  // namespace op
}  // namespace sirius
