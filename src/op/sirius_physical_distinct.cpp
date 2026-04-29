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

#include "op/sirius_physical_distinct.hpp"

#include "data/data_batch_utils.hpp"
#include "log/logging.hpp"

#include <cudf/stream_compaction.hpp>

#include <nvtx3/nvtx3.hpp>

#include <numeric>

namespace sirius {
namespace op {

sirius_physical_distinct::sirius_physical_distinct(duckdb::vector<duckdb::LogicalType> types,
                                                   duckdb::idx_t estimated_cardinality)
  : sirius_physical_operator(SiriusPhysicalOperatorType::DISTINCT,
                             std::move(types),
                             estimated_cardinality)
{
}

std::unique_ptr<operator_data> sirius_physical_distinct::execute(
  const operator_data& input_data, rmm::cuda_stream_view stream)
{
  nvtx3::scoped_range nvtx_range{"sirius_physical_distinct::execute"};
  const auto& input_batches = input_data.get_data_batches();
  std::vector<std::shared_ptr<cucascade::data_batch>> results;

  for (auto& batch : input_batches) {
    auto input_table = get_cudf_table_view(*batch);
    auto num_cols    = input_table.num_columns();

    if (input_table.num_rows() == 0) {
      results.push_back(batch);
      continue;
    }

    std::vector<cudf::size_type> key_indices(num_cols);
    std::iota(key_indices.begin(), key_indices.end(), 0);

    auto mr              = batch->get_memory_space()->get_default_allocator();
    auto distinct_result = cudf::distinct(input_table,
                                          key_indices,
                                          cudf::duplicate_keep_option::KEEP_ANY,
                                          cudf::null_equality::EQUAL,
                                          cudf::nan_equality::ALL_EQUAL,
                                          stream,
                                          mr);

    SIRIUS_LOG_DEBUG("sirius_physical_distinct: {} -> {} rows after local dedup",
                     input_table.num_rows(),
                     distinct_result->num_rows());
    results.push_back(make_data_batch(std::move(distinct_result), *batch->get_memory_space()));
  }

  return std::make_unique<operator_data>(results);
}

}  // namespace op
}  // namespace sirius
