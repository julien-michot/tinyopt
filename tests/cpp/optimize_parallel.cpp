// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <utility>

#include <tinyopt/optimize_parallel.h>
#include <tinyopt/diff/gradient_check.h>

using namespace tinyopt;

#ifndef TINYOPT_DISABLE_AUTODIFF
TEST_CASE("OptimizeParallel autodifferentiates scalar residual factors") {
  constexpr Index kFactorCount = 128;
  const Vec2 target(1.0, -2.0);
  Vec2 initial = Vec2::Zero();
  auto factor = [&](Index index, const auto& value) {
    const Index coordinate = index % 2;
    return value[coordinate] - target[coordinate];
  };
  auto cost = [&](const Vec2& value, auto& gradient) {
    double total = 0.0;
    for (Index index = 0; index < kFactorCount; ++index) {
      const Index coordinate = index % 2;
      const double residual = value[coordinate] - target[coordinate];
      if constexpr (!traits::is_nullptr_v<decltype(gradient)>)
        gradient[coordinate] += residual;
      total += 0.5 * residual * residual;
    }
    return total;
  };
  REQUIRE(diff::CheckGradient(initial, cost, 1e-5, diff::Method::kCentral, false));

  auto optimize = [&](std::uint16_t num_threads) {
    Vec2 value = initial;
    Options options(Options::Solver::LevenbergMarquardt);
    options.num_threads = num_threads;
    options.stop.max_iters = 20;
    options.exp.measure_time = false;
    options.exp.save_history = false;
    options.log.enable = false;
    const Summary summary = OptimizeParallel(value, kFactorCount, factor, options);
    REQUIRE(summary.Succeeded());
    REQUIRE(summary.Converged());
    REQUIRE((value - target).norm() < 1e-6);
    return std::pair{value, summary.final_cost.cost};
  };

  const auto [serial_value, serial_cost] = optimize(1);
  const auto [parallel_value, parallel_cost] = optimize(4);
  REQUIRE((parallel_value - serial_value).norm() < 1e-12);
  REQUIRE(parallel_cost == Catch::Approx(serial_cost).margin(1e-12));
}

TEST_CASE("OptimizeParallel autodifferentiates vector residual factors") {
  constexpr Index kFactorCount = 64;
  const Vec2 target(1.0, -2.0);
  Vec2 initial = Vec2::Zero();
  auto factor = [&](Index, const auto& value) { return (value - target).eval(); };
  auto cost = [&](const Vec2& value, auto& gradient) {
    const Vec2 residual = value - target;
    if constexpr (!traits::is_nullptr_v<decltype(gradient)>)
      gradient.noalias() += kFactorCount * residual;
    return 0.5 * kFactorCount * residual.squaredNorm();
  };
  REQUIRE(diff::CheckGradient(initial, cost, 1e-5, diff::Method::kCentral, false));

  Options options(Options::Solver::LevenbergMarquardt);
  options.num_threads = 4;
  options.stop.max_iters = 20;
  options.exp.measure_time = false;
  options.exp.save_history = false;
  options.log.enable = false;
  const Summary summary = OptimizeParallel(initial, kFactorCount, factor, options);
  REQUIRE(summary.Succeeded());
  REQUIRE(summary.Converged());
  REQUIRE((initial - target).norm() < 1e-6);
}

TEST_CASE("OptimizeParallel autodifferentiates mixed robust residual tuples") {
  constexpr Index kFactorCount = 32;
  Vector<double, 8> target;
  target << 2.0, -0.8, 0.4, 1.0, -1.3, 1.1, -0.5, 0.9;
  const Vector<double, 8> initial = Vector<double, 8>::Zero();
  constexpr std::array<double, 7> deltas = {0.25, 0.35, 0.7, 0.25, 0.35, 0.5, 0.45};
  auto factor = [&](Index index, const auto& value) {
    auto block = [&](Index i) {
      return (value.template segment<1>(i) - target.template segment<1>(i)).eval();
    };
    const double huber_delta = 0.25 + 0.02 * static_cast<double>(index % 4);
    return Residuals(
        losses::Huber(block(0), huber_delta), losses::Cauchy(block(1), deltas[1]),
        losses::Tukey(block(2), deltas[2]), losses::Truncated(block(3), deltas[3]),
        losses::Arctan(block(4), deltas[4]), losses::GemanMcClure(block(5), deltas[5]),
        losses::BlakeZisserman(block(6), deltas[6]), (value - target).eval());
  };
  auto loss_terms = [&](const Vector<double, 8>& value, Index index) {
    std::array<std::pair<double, double>, 7> terms;
    const auto residual = value - target;
    const double huber_delta = 0.25 + 0.02 * static_cast<double>(index % 4);
    terms[0] = losses::Huber(residual[0] * residual[0], huber_delta * huber_delta, true);
    terms[1] = losses::Cauchy(residual[1] * residual[1], deltas[1] * deltas[1], true);
    terms[2] = losses::Tukey(residual[2] * residual[2], deltas[2] * deltas[2], true);
    terms[3] = losses::Truncated(residual[3] * residual[3], deltas[3] * deltas[3], true);
    terms[4] = losses::Arctan(residual[4] * residual[4], deltas[4] * deltas[4], true);
    terms[5] = losses::GemanMcClure(residual[5] * residual[5], deltas[5] * deltas[5], true);
    terms[6] =
        losses::BlakeZisserman(residual[6] * residual[6], deltas[6] * deltas[6], true);
    return terms;
  };
  auto objective = [&](const Vector<double, 8>& value, auto& gradient) {
    double total = 0.0;
    for (Index index = 0; index < kFactorCount; ++index) {
      const auto residual = value - target;
      const auto terms = loss_terms(value, index);
      if constexpr (!traits::is_nullptr_v<decltype(gradient)>) {
        for (Index i = 0; i < 7; ++i)
          gradient[i] += terms[static_cast<std::size_t>(i)].second * residual[i];
        gradient += residual;
      }
      for (const auto& term : terms) total += 0.5 * term.first;
      total += 0.5 * residual.squaredNorm();
    }
    return total;
  };
  REQUIRE(diff::CheckGradient(initial, objective, 1e-5, diff::Method::kCentral, false));

  auto expected_cost = [&](const Vector<double, 8>& value) {
    double total = 0.0;
    for (Index index = 0; index < kFactorCount; ++index) {
      const auto residual = value - target;
      for (const auto& term : loss_terms(value, index)) total += term.first;
      total += residual.squaredNorm();
    }
    return total;
  };
  auto optimize = [&](std::uint16_t num_threads) {
    Vector<double, 8> value = initial;
    Options options(Options::Solver::LevenbergMarquardt);
    options.num_threads = num_threads;
    options.stop.max_iters = 100;
    options.exp.measure_time = false;
    options.exp.save_history = false;
    options.log.enable = false;
    const Summary summary = OptimizeParallel(value, kFactorCount, factor, options);
    REQUIRE(summary.Succeeded());
    REQUIRE(summary.Converged());
    REQUIRE(summary.final_cost.cost == Catch::Approx(expected_cost(value)).margin(1e-8));
    return std::pair{value, summary.final_cost.cost};
  };

  const auto [serial_value, serial_cost] = optimize(1);
  const auto [parallel_value, parallel_cost] = optimize(4);
  REQUIRE((parallel_value - serial_value).norm() < 1e-8);
  REQUIRE(parallel_cost == Catch::Approx(serial_cost).margin(1e-8));
}

#endif

TEST_CASE("OptimizeParallel accumulates sparse Hessians across workers") {
  constexpr Index kFactorCount = 128;
  VecX target(4);
  target << 1.0, -2.0, 0.5, 3.0;
  const VecX initial = VecX::Zero(4);
  auto factor = [&](Index index, const VecX& value, VecX& gradient, SparseMat& hessian) {
    const Index coordinate = index % target.size();
    const double residual = value[coordinate] - target[coordinate];
    gradient[coordinate] += residual;
    hessian.coeffRef(coordinate, coordinate) += 1.0;
    return Cost(0.5 * residual * residual, 1);
  };
  auto cost = [&](const VecX& value, auto& gradient) {
    double total = 0.0;
    for (Index index = 0; index < kFactorCount; ++index) {
      const Index coordinate = index % target.size();
      const double residual = value[coordinate] - target[coordinate];
      if constexpr (!traits::is_nullptr_v<decltype(gradient)>)
        gradient[coordinate] += residual;
      total += 0.5 * residual * residual;
    }
    return total;
  };
  REQUIRE(diff::CheckGradient(initial, cost, 1e-5, diff::Method::kCentral, false));

  auto optimize = [&](std::uint16_t num_threads) {
    VecX value = initial;
    Options options(Options::Solver::LevenbergMarquardt);
    options.num_threads = num_threads;
    options.stop.max_iters = 20;
    options.exp.measure_time = false;
    options.exp.save_history = false;
    options.log.enable = false;
    const Summary summary = OptimizeParallel(value, kFactorCount, factor, options);
    REQUIRE(summary.Succeeded());
    REQUIRE(summary.Converged());
    REQUIRE((value - target).norm() < 1e-6);
    return std::pair{value, summary.final_cost.cost};
  };

  const auto [serial_value, serial_cost] = optimize(1);
  const auto [parallel_value, parallel_cost] = optimize(4);
  REQUIRE((parallel_value - serial_value).norm() < 1e-12);
  REQUIRE(parallel_cost == Catch::Approx(serial_cost).margin(1e-12));
}

TEST_CASE("OptimizeParallel accumulates block-sparse Hessians across workers") {
  constexpr Index kFactorCount = 128;
  VecX target(5);
  target << 1.0, -2.0, 0.5, 3.0, -1.0;
  const VecX initial = VecX::Zero(5);
  using Hessian = BlockSparseMatrix<double, 2, 3>;
  auto factor = [&](Index index, const VecX& value, VecX& gradient, Hessian& hessian) {
    const Index coordinate = index % target.size();
    const double residual = value[coordinate] - target[coordinate];
    gradient[coordinate] += residual;
    if (coordinate < 2) {
      hessian.block<2, 2>(0, 0)(coordinate, coordinate) += 1.0;
    } else {
      hessian.block<3, 3>(0, 0)(coordinate - 2, coordinate - 2) += 1.0;
    }
    return Cost(0.5 * residual * residual, 1);
  };
  auto cost = [&](const VecX& value, auto& gradient) {
    double total = 0.0;
    for (Index index = 0; index < kFactorCount; ++index) {
      const Index coordinate = index % target.size();
      const double residual = value[coordinate] - target[coordinate];
      if constexpr (!traits::is_nullptr_v<decltype(gradient)>)
        gradient[coordinate] += residual;
      total += 0.5 * residual * residual;
    }
    return total;
  };
  REQUIRE(diff::CheckGradient(initial, cost, 1e-5, diff::Method::kCentral, false));

  auto optimize = [&](std::uint16_t num_threads) {
    VecX value = initial;
    Options options(Options::Solver::LevenbergMarquardt);
    options.num_threads = num_threads;
    options.stop.max_iters = 20;
    options.exp.measure_time = false;
    options.exp.save_history = false;
    options.log.enable = false;
    const Summary summary = OptimizeParallel(value, kFactorCount, factor, options);
    REQUIRE(summary.Succeeded());
    REQUIRE(summary.Converged());
    REQUIRE((value - target).norm() < 1e-6);
    return std::pair{value, summary.final_cost.cost};
  };

  const auto [serial_value, serial_cost] = optimize(1);
  const auto [parallel_value, parallel_cost] = optimize(4);
  REQUIRE((parallel_value - serial_value).norm() < 1e-12);
  REQUIRE(parallel_cost == Catch::Approx(serial_cost).margin(1e-12));
}

TEST_CASE("OptimizeParallel accumulates runtime block-sparse Hessians across workers") {
  constexpr Index kFactorCount = 128;
  VecX target(4);
  target << 1.0, -2.0, 0.5, 3.0;
  const VecX initial = VecX::Zero(4);
  using Hessian = BlockSparseMatX<double>;
  auto factor = [&](Index index, const VecX& value, VecX& gradient, Hessian& hessian) {
    if (hessian.block_sizes().empty()) {
      SparseMat pattern(value.size(), value.size());
      hessian = Hessian(std::move(pattern), {2}, {2});
    }
    const Index coordinate = index % target.size();
    const double residual = value[coordinate] - target[coordinate];
    gradient[coordinate] += residual;
    hessian.toSparse().coeffRef(coordinate, coordinate) += 1.0;
    return Cost(0.5 * residual * residual, 1);
  };
  auto cost = [&](const VecX& value, auto& gradient) {
    double total = 0.0;
    for (Index index = 0; index < kFactorCount; ++index) {
      const Index coordinate = index % target.size();
      const double residual = value[coordinate] - target[coordinate];
      if constexpr (!traits::is_nullptr_v<decltype(gradient)>)
        gradient[coordinate] += residual;
      total += 0.5 * residual * residual;
    }
    return total;
  };
  REQUIRE(diff::CheckGradient(initial, cost, 1e-5, diff::Method::kCentral, false));

  auto optimize = [&](std::uint16_t num_threads) {
    VecX value = initial;
    Options options(Options::Solver::LevenbergMarquardt);
    options.num_threads = num_threads;
    options.stop.max_iters = 20;
    options.exp.measure_time = false;
    options.exp.save_history = false;
    options.log.enable = false;
    const Summary summary = OptimizeParallel(value, kFactorCount, factor, options);
    REQUIRE(summary.Succeeded());
    REQUIRE(summary.Converged());
    REQUIRE((value - target).norm() < 1e-6);
    return std::pair{value, summary.final_cost.cost};
  };

  const auto [serial_value, serial_cost] = optimize(1);
  const auto [parallel_value, parallel_cost] = optimize(4);
  REQUIRE((parallel_value - serial_value).norm() < 1e-12);
  REQUIRE(parallel_cost == Catch::Approx(serial_cost).margin(1e-12));
}
