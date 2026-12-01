// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#include <tinyopt/optimize_parallel.h>
#include <tinyopt/params_wrapper.h>
#include <tinyopt/tinyopt.h>
#include <tinyopt/diff/gradient_check.h>

#include <algorithm>
#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "tutorial_common.h"

using Catch::Approx;
using namespace tinyopt;

TEST_CASE("tinyopt_tutorial_compile_examples") {
  Vec2f fixed_point = Vec2f::Zero();
  auto fixed_summary =
      tinyopt::Optimize(fixed_point, [](const auto &x) { return (x - Vec2f(1.0f, 2.0f)).eval(); });
  REQUIRE(fixed_summary.Succeeded());

  std::vector<float> dynamic_values(3, 0.0f);
  auto vector_summary =
      tinyopt::Optimize(dynamic_values, [](const auto &x) { return x[0] + x[1] + x[2] - 3.0f; });
  REQUIRE(vector_summary.Succeeded());

  std::array<Vec3, 2> landmarks{Vec3::Zero(), Vec3::Ones()};
  static_assert(traits::params_trait<decltype(landmarks)>::Dims == 6);
  traits::params_trait<decltype(landmarks)>::plus_eq(landmarks, Vector<double, 6>::Ones());

  double scalar_x = 4.0;
  auto scalar_objective = [](const auto &x) { return (x - 2.0) * (x - 2.0); };
  auto scalar_summary = tinyopt::Optimize(scalar_x, scalar_objective);
  REQUIRE(scalar_summary.Succeeded());

  Vec2 residual_x = Vec2::Zero();
  const Vec2 residual_target(3.0, -2.0);
  auto residuals = [&](const auto &value) { return (value - residual_target).eval(); };
  auto residual_summary = tinyopt::Optimize(residual_x, residuals);
  REQUIRE(residual_summary.Succeeded());

  auto loss = [&](const auto &value, auto &grad, auto &hessian) {
    const Vec2 residual = value - residual_target;
    const Mat2 J = Mat2::Identity();
    if constexpr (!traits::is_nullptr_v<decltype(grad)>) {
      grad.noalias() = J.transpose() * residual;
    }
    if constexpr (!traits::is_nullptr_v<decltype(hessian)>) {
      hessian.noalias() = J.transpose() * J;
    }
    return 0.5 * residual.squaredNorm();
  };
  auto optimizer = lm::Optimizer<Mat2>{};
  const auto manual_summary = optimizer(residual_x, loss);
  REQUIRE(manual_summary.Succeeded());

  // Test the bounds API with a simple 2D least-squares problem.
  Vec2 bounded_x = Vec2::Zero();
  Options bounded_options;
  bounded_options.stop.max_iters = 1;
  double max_bounded_step = 0.0;
  bounded_options.stop.step_callback = [&](const auto& step, bool) {
    for (Index i = 0; i < step.size(); ++i) {
      max_bounded_step = std::max(max_bounded_step, std::abs(static_cast<double>(step[i])));
    }
    return false;
  };
  lm::Optimizer<Mat2> bounded_optimizer(bounded_options);
  bounded_optimizer.setBounds(Vec2(-1.0, -0.5), Vec2(1.0, 0.5));
  const auto bounded_summary = bounded_optimizer(bounded_x, loss);
  REQUIRE(bounded_summary.Succeeded());
  REQUIRE(max_bounded_step <= 1.0);

  // Test the factor-accumulation API with a simple 2D least-squares problem.
  Vec2 factored_x = Vec2::Zero();
  const Vec2 factored_target(1.0, -2.0);
  constexpr Index kFactorCount = 64;
  auto factor = [&](Index index, const Vec2 &value, Vec2 &gradient, Mat2 &hessian) {
    const Index coordinate = index % 2;
    const double residual = value[coordinate] - factored_target[coordinate];
    gradient[coordinate] += residual;
    hessian(coordinate, coordinate) += 1.0;
    return Cost(0.5 * residual * residual, 1);
  };
  auto factor_accumulator = [&](const Vec2 &value, auto &gradient) {
    double total = 0.0;
    for (Index i = 0; i < kFactorCount; ++i) {
      const Index coordinate = i % 2;
      const double residual = value[coordinate] - factored_target[coordinate];
      if constexpr (!traits::is_nullptr_v<decltype(gradient)>) gradient[coordinate] += residual;
      total += 0.5 * residual * residual;
    }
    return total;
  };
  REQUIRE(diff::CheckGradient(factored_x, factor_accumulator, 1e-5, diff::Method::kCentral, false));
  Options factor_options;
  factor_options.num_threads = 4;
  const auto factors_summary = OptimizeParallel(factored_x, kFactorCount, factor, factor_options);
  REQUIRE(factors_summary.Succeeded());
  REQUIRE(factors_summary.Converged());
  REQUIRE((factored_x - factored_target).norm() < 1e-6);

#ifndef TINYOPT_DISABLE_AUTODIFF
  Vec2 autodiff_factored_x = Vec2::Zero();
  auto residual_factor = [&](Index, const auto &value) {
    const auto measurement = (value - factored_target).eval();
    const auto prior = (value - factored_target).eval();
    return Residuals(losses::Huber(measurement, 10.0), losses::Cauchy(prior, 10.0));
  };
  const auto autodiff_factors_summary =
      OptimizeParallel(autodiff_factored_x, kFactorCount, residual_factor, factor_options);
  REQUIRE(autodiff_factors_summary.Succeeded());
  REQUIRE(autodiff_factors_summary.Converged());
  REQUIRE((autodiff_factored_x - factored_target).norm() < 1e-6);
#endif

  using BlockHessian = BlockSparseMatrix<double, 2>;
  Vec4 block_factored_x = Vec4::Zero();
  const Vec4 block_factored_target(1.0, -2.0, 0.5, 3.0);
  auto block_factor = [&](Index index, const Vec4& value, VecX& gradient,
                          BlockHessian& hessian) {
    const Index block = index % 2;
    const Vec2 residual =
        value.template segment<2>(2 * block) - block_factored_target.template segment<2>(2 * block);
    gradient.template segment<2>(2 * block).noalias() += residual;
    hessian.template block<2, 2>(block, block).diagonal().array() += 1.0;
    return Cost(0.5 * residual.squaredNorm(), 2);
  };
  const auto block_factors_summary =
      OptimizeParallel(block_factored_x, kFactorCount, block_factor, factor_options);
  REQUIRE(block_factors_summary.Succeeded());
  REQUIRE(block_factors_summary.Converged());
  REQUIRE((block_factored_x - block_factored_target).norm() < 1e-6);

  // Test the serial factor-accumulation API with a simple 2D least-squares problem.
  Vec2 serial_factored_x = Vec2::Zero();
  Options serial_factor_options;
  const auto serial_factors_summary =
      OptimizeParallel(serial_factored_x, kFactorCount, factor, serial_factor_options);
  REQUIRE(serial_factors_summary.Succeeded());
  REQUIRE(serial_factors_summary.Converged());
  REQUIRE((serial_factored_x - factored_x).norm() < 1e-12);
  REQUIRE(factors_summary.final_cost.cost == Approx(serial_factors_summary.final_cost.cost).margin(1e-12));

  Options svd_options;
  svd_options.linear.method = LinearSolverMethod::SVD;
  svd_options.linear.svd_relative_threshold = 1e-8;
  svd_options.exp.save_history = false;
  svd_options.exp.measure_time = false;
  REQUIRE(svd_options.linear.method == LinearSolverMethod::SVD);
  REQUIRE(svd_options.linear.svd_relative_threshold == Approx(1e-8));
  REQUIRE_FALSE(svd_options.exp.save_history);
  REQUIRE_FALSE(svd_options.exp.measure_time);
  REQUIRE(svd_options.num_threads == 1);

  Vec2 center(5.0, 1.0);
  Vec2 scale(2.0, 3.0);
  auto multi_summary = tinyopt::Optimize(
      center, scale, [&](const auto &c, const auto &s) { return (c - s).eval(); });
  REQUIRE(multi_summary.Succeeded());

  Landmark2D<double> landmark;
  auto custom_summary = tinyopt::Optimize(
      landmark, [](const auto &value) { return (value.position - Vec2(1.0, 2.0)).eval(); });
  REQUIRE(custom_summary.Succeeded());

  Pose2<double> pose;
  ParamsWrapper<Pose2<double> &> wrapped_pose(pose);
  auto wrapped_summary = tinyopt::Optimize(wrapped_pose, [&](const auto &p) {
    Vector<typename std::decay_t<decltype(p.params)>::Scalar, 4> residuals;
    residuals.template head<2>() = p.params.translation - Vec2(2.0, -1.0);
    residuals.template tail<2>() = p.params.orientation - Vec2(0.8, 0.6);
    return residuals;
  });
  REQUIRE(wrapped_summary.Succeeded());
  REQUIRE((pose.translation - Vec2(2.0, -1.0)).norm() == Approx(0.0).margin(1e-5));
  REQUIRE((pose.orientation - Vec2(0.8, 0.6)).norm() == Approx(0.0).margin(1e-5));
}
