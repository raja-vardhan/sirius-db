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

#include "duckdb/function/aggregate/distributive_function_utils.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "op/sirius_physical_distinct.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_projection.hpp"
#include "planner/sirius_physical_plan_generator.hpp"

namespace sirius::planner {

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalDistinct& op)
{
  D_ASSERT(op.children.size() == 1);
  auto plan = create_plan(*op.children[0]);

  auto& distinct_targets = op.distinct_targets;
  D_ASSERT(!distinct_targets.empty());

  auto& child_types = plan->types;
  duckdb::idx_t group_count = distinct_targets.size();

  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> groups;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> aggregates;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> projections;
  duckdb::vector<duckdb::LogicalType> aggregate_types;
  duckdb::unordered_map<duckdb::idx_t, duckdb::idx_t> group_by_references;

  // Each distinct_target becomes a GROUP BY key.
  for (duckdb::idx_t i = 0; i < distinct_targets.size(); i++) {
    auto& target = distinct_targets[i];
    if (target->GetExpressionType() == duckdb::ExpressionType::BOUND_REF) {
      auto& bound_ref = target->Cast<duckdb::BoundReferenceExpression>();
      group_by_references[bound_ref.index] = i;
    }
    aggregate_types.push_back(target->return_type);
    groups.push_back(std::move(target));
  }

  // requires_projection is true when the aggregate output order differs from
  // the original child output order (e.g. DISTINCT ON, or out-of-order groups).
  bool requires_projection = (child_types.size() != group_count);

  // For each output column of the child: either reference its group directly,
  // or add a FIRST() aggregate to carry it through (DISTINCT ON case only).
  for (duckdb::idx_t i = 0; i < child_types.size(); i++) {
    auto logical_type = child_types[i];
    auto entry        = group_by_references.find(i);
    if (entry != group_by_references.end()) {
      auto group_index = entry->second;
      projections.push_back(
        duckdb::make_uniq<duckdb::BoundReferenceExpression>(logical_type, group_index));
      if (group_index != i) { requires_projection = true; }
    } else {
      // Column is not a distinct target: carry it via FIRST() (DISTINCT ON case).
      if (op.distinct_type == duckdb::DistinctType::DISTINCT && op.order_by) {
        throw duckdb::InternalException(
          "Entry that is not a group, but not a DISTINCT ON aggregate");
      }
      auto bound = duckdb::make_uniq<duckdb::BoundReferenceExpression>(logical_type, i);
      duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> first_children;
      first_children.push_back(std::move(bound));

      duckdb::FunctionBinder function_binder(context);
      auto first_aggregate = function_binder.BindAggregateFunction(
        duckdb::FirstFunctionGetter::GetFunction(logical_type),
        std::move(first_children),
        nullptr,
        duckdb::AggregateType::NON_DISTINCT);
      first_aggregate->order_bys = op.order_by ? op.order_by->Copy() : nullptr;

      projections.push_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(
        logical_type, group_count + aggregates.size()));
      aggregate_types.push_back(logical_type);
      aggregates.push_back(std::move(first_aggregate));
      requires_projection = true;
    }
  }

  // Wrap the child in a projection that exposes group columns and aggregate inputs
  // as flat BoundReferenceExpressions (same pattern as create_plan(LogicalAggregate)).
  plan = extract_aggregate_expressions(std::move(plan), aggregates, groups, nullptr);

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> sink;

  if (aggregates.empty()) {
    // Plain SELECT DISTINCT: use cudf::drop_duplicates directly — cheaper than groupby.
    sink = duckdb::make_uniq_base<sirius::op::sirius_physical_operator,
                                  sirius::op::sirius_physical_distinct>(aggregate_types,
                                                                        op.estimated_cardinality);
  } else {
    // DISTINCT ON: carry non-distinct columns via FIRST() — requires grouped aggregate.
    sink = duckdb::make_uniq_base<sirius::op::sirius_physical_operator,
                                  sirius::op::sirius_physical_grouped_aggregate>(
      context,
      aggregate_types,
      std::move(aggregates),
      std::move(groups),
      op.estimated_cardinality);
  }
  sink->children.push_back(std::move(plan));

  if (!requires_projection) { return sink; }

  // Add a projection to restore the original column order expected by the parent.
  auto proj = duckdb::make_uniq<sirius::op::sirius_physical_projection>(
    op.types, std::move(projections), sink->estimated_cardinality);
  proj->children.push_back(std::move(sink));
  return std::move(proj);
}

}  // namespace sirius::planner
