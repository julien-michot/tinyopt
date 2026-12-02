// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include <tinyopt/optimize_parallel.h>

#include "options.h"

using namespace tinyopt;
using namespace tinyopt::benchmark;

TEST_CASE("OptimizeParallel autodiff tuple accumulation overhead", "[benchmark][parallel]") {
  constexpr Index kFactorCount = 128;
  Vector<double, 8> target;
  target << 2.0, -0.8, 0.4, 1.0, -1.3, 1.1, -0.5, 0.9;
  const auto vector_factor = [&](Index, const auto& value) {
    return (value - target).eval();
  };
  const auto tuple_factor = [&](Index, const auto& value) {
    auto block = [&](Index i) {
      return (value.template segment<1>(i) - target.template segment<1>(i)).eval();
    };
    return Residuals(block(0), block(1), block(2), block(3), block(4), block(5), block(6),
                     block(7));
  };
  Options options = CreateOptions();
  options.num_threads = 1;
  auto optimize_vector = [&] {
    Vector<double, 8> value = Vector<double, 8>::Zero();
    return OptimizeParallel(value, kFactorCount, vector_factor, options);
  };
  auto optimize_tuple = [&] {
    Vector<double, 8> value = Vector<double, 8>::Zero();
    return OptimizeParallel(value, kFactorCount, tuple_factor, options);
  };

  const Summary vector_result = optimize_vector();
  const Summary tuple_result = optimize_tuple();
  REQUIRE(vector_result.Succeeded());
  REQUIRE(tuple_result.Succeeded());
  REQUIRE(vector_result.Converged());
  REQUIRE(tuple_result.Converged());
  REQUIRE(tuple_result.final_cost.cost ==
          Catch::Approx(vector_result.final_cost.cost).margin(1e-10));

  BENCHMARK("single vector residual") { return optimize_vector().final_cost.cost; };
  BENCHMARK("equivalent eight-block tuple") { return optimize_tuple().final_cost.cost; };
}

TEST_CASE("OptimizeParallel autodiff mixed robust residual tuples", "[benchmark][parallel]") {
  constexpr Index kFactorCount = 128;
  Vector<double, 8> target;
  target << 2.0, -0.8, 0.4, 1.0, -1.3, 1.1, -0.5, 0.9;
  auto factor = [&](Index index, const auto& value) {
    auto block = [&](Index i) {
      return (value.template segment<1>(i) - target.template segment<1>(i)).eval();
    };
    const double huber_delta = 0.25 + 0.02 * static_cast<double>(index % 4);
    return Residuals(
        losses::Huber(block(0), huber_delta), losses::Cauchy(block(1), 0.35),
        losses::Tukey(block(2), 0.7), losses::Truncated(block(3), 0.25),
        losses::Arctan(block(4), 0.35), losses::GemanMcClure(block(5), 0.5),
        losses::BlakeZisserman(block(6), 0.45), losses::Welsch(block(7), 0.45),
        losses::PseudoHuber(block(0), 0.45), losses::Fair(block(1), 0.45),
        losses::HuberizedL1L2(block(2), 0.2, 0.6), losses::Hampel(block(3), 0.45),
        losses::LogCosh(block(4), 0.45), losses::Barron(block(5), 1.0, 0.45),
        (value - target).eval());
  };
  Options options = CreateOptions();
  options.num_threads = 8;
  auto optimize = [&] {
    Vector<double, 8> value = Vector<double, 8>::Zero();
    return OptimizeParallel(value, kFactorCount, factor, options);
  };

  const Summary result = optimize();
  REQUIRE(result.Succeeded());
  REQUIRE(result.Converged());
  REQUIRE(std::isfinite(result.final_cost.cost));

  BENCHMARK("mixed robust residual tuples") { return optimize().final_cost.cost; };
}
