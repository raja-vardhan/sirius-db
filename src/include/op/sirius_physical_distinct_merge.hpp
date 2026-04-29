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

#pragma once

#include "op/sirius_physical_distinct.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"

namespace sirius {
namespace op {

// Merge step for SELECT DISTINCT: concatenates locally-deduped partitions and applies a
// final cudf::drop_duplicates across the merged table.
class sirius_physical_distinct_merge : public sirius_physical_partition_consumer_operator {
 public:
  static constexpr const SiriusPhysicalOperatorType TYPE =
    SiriusPhysicalOperatorType::MERGE_DISTINCT;

 public:
  explicit sirius_physical_distinct_merge(sirius_physical_distinct* distinct_op);

  sirius_physical_distinct_merge(duckdb::vector<duckdb::LogicalType> types,
                                 duckdb::idx_t estimated_cardinality);

  sirius_physical_operator* child_op;
  sirius_physical_operator* get_child_op() const { return child_op; }

  std::size_t current_partition_index = 0;

  bool is_source() const override { return true; }

  duckdb::OrderPreservationType source_order() const override
  {
    return duckdb::OrderPreservationType::NO_ORDER;
  }

  bool is_sink() const override { return true; }

  bool sink_order_dependent() const override { return false; }

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         rmm::cuda_stream_view stream) override;
};

}  // namespace op
}  // namespace sirius
