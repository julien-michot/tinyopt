// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <iostream>
#include <utility>

#if CATCH2_VERSION == 2
#include <catch2/catch.hpp>
#else
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#endif

#include <tinyopt/diff/auto_diff.h>
#include <tinyopt/log.h>
#include <tinyopt/losses/robust_norms.h>
#include <tinyopt/tinyopt.h>

using Catch::Approx;
using namespace tinyopt;
using namespace tinyopt::losses;

#define LOSS_WRAPPER(name, func, expected_code)                                             \
  struct name {                                                                             \
    explicit name(double _th) : th2{_th * _th} {}                                           \
    auto operator()(double n2, bool export_jac) const { return func(n2, th2, export_jac); } \
    template <typename T>                                                                   \
    auto operator()(const T &x) const {                                                     \
      if constexpr (traits::is_matrix_or_array_v<T>)                                        \
        return func(SquaredL2(x), th2);                                                     \
      else                                                                                  \
        return func(x, th2);                                                                \
    }                                                                                       \
    template <typename T>                                                                   \
    auto operator()(const T &x, bool export_jac) const {                                    \
      if constexpr (traits::is_matrix_or_array_v<T>)                                        \
        return func(SquaredL2(x, export_jac), th2);                                         \
      else                                                                                  \
        return func(x, th2);                                                                \
    }                                                                                       \
    double expected(double n2) const {                                                      \
      const double th = std::sqrt(th2);                                                     \
      const double n = std::sqrt(n2);                                                       \
      (void)n;                                                                              \
      (void)th;                                                                             \
      return ((expected_code));                                                             \
    }                                                                                       \
    const double th2 = 0;                                                                   \
  };

// Ok, let's define all the robust norms

LOSS_WRAPPER(TruncatedWrapper, Truncated, n > th ? th2 : n2);
LOSS_WRAPPER(HuberWrapper, Huber, n > th ? (2.0 * th * n - th2) : n2);
LOSS_WRAPPER(TukeyWrapper, Tukey, n > th ? th2 : (th2 * (1.0 - std::pow(1.0 - n2 / th2, 3.0))));
LOSS_WRAPPER(ArctanWrapper, Arctan, th *std::atan2(n2, th));
LOSS_WRAPPER(CauchyWrapper, Cauchy, th2 *std::log(1.0 + n2 / th2));
LOSS_WRAPPER(GemanMcClureWrapper, GemanMcClure, n2 / (n2 + th2));
LOSS_WRAPPER(BlakeZissermanWrapper, BlakeZisserman, -log(exp(-n2) + exp(-th2)));
LOSS_WRAPPER(WelschWrapper, Welsch, th2 *(1.0 - std::exp(-n2 / th2)));
LOSS_WRAPPER(PseudoHuberWrapper, PseudoHuber,
             th2 *(std::sqrt(1.0 + n2 / th2) - 1.0));
LOSS_WRAPPER(FairWrapper, Fair,
             2.0 * th * n - 2.0 * th2 * std::log1p(n / th));
LOSS_WRAPPER(LogCoshWrapper, LogCosh, th2 *std::log(std::cosh(n / th)));

struct HuberizedL1L2Wrapper {
  explicit HuberizedL1L2Wrapper(double threshold) : c1(threshold), c2(2.0 * threshold) {}

  auto operator()(double n2, bool export_jac) const {
    return HuberizedL1L2(n2, c1 * c1, c2 * c2, export_jac);
  }
  template <typename T>
  auto operator()(const T &x) const {
    if constexpr (traits::is_matrix_or_array_v<T>)
      return HuberizedL1L2(SquaredL2(x), c1 * c1, c2 * c2);
    else
      return HuberizedL1L2(x, c1 * c1, c2 * c2);
  }
  template <typename T>
  auto operator()(const T &x, bool export_jac) const {
    if constexpr (traits::is_matrix_or_array_v<T>)
      return HuberizedL1L2(SquaredL2(x, export_jac), c1 * c1, c2 * c2);
    else
      return HuberizedL1L2(x, c1 * c1, c2 * c2);
  }
  double expected(double n2) const {
    const double n = std::sqrt(n2);
    if (n <= c1) return n2;
    if (n <= c2) return 2.0 * c1 * n - c1 * c1;
    return 2.0 * c1 * c2 - c1 * c1;
  }
  double c1;
  double c2;
};

// Oh, is that all? then let's test them

TEMPLATE_TEST_CASE("tinyopt_loss_robust", "[loss]", TruncatedWrapper, HuberWrapper, TukeyWrapper,
                   ArctanWrapper, CauchyWrapper, GemanMcClureWrapper, BlakeZissermanWrapper,
                   WelschWrapper, PseudoHuberWrapper, FairWrapper, LogCoshWrapper) {
  const double th = 1.3;
  TestType loss(th);
  SECTION("Scalar") {
    const double n2 = 0.5;
    const auto l = loss(n2);
    REQUIRE(l == Approx(loss.expected(n2)).margin(1e-5));
  }
  SECTION("Scalar Inlier") {
    const double n2 = 0.3;
    const auto &[l, J] = loss(n2, true);
    REQUIRE(l == Approx(loss.expected(n2)).margin(1e-5));
    const auto Jad = diff::CalculateJac(n2, [&](const auto &n2) { return loss(n2); });
    TINYOPT_LOG("J:{}, Jad:{}", J, Jad);
    REQUIRE(std::abs(J - Jad[0]) == Approx(0.0).margin(1e-5));
  }
  SECTION("Scalar Outlier") {
    const double n2 = 2.3 * 2.3;
    const auto &[l, J] = loss(n2, true);
    REQUIRE(l == Approx(loss.expected(n2)).margin(1e-5));
    const auto Jad = diff::CalculateJac(n2, [&](const auto &n) { return loss(n); });
    TINYOPT_LOG("J:{}, Jad:{}", J, Jad);
    REQUIRE(std::abs(J - Jad[0]) == Approx(0.0).margin(1e-5));
  }

  Vec4 x(.1, -0.2, -0.3, 0.4);
  SECTION("Vec Inlier") {
    const double n2 = x.squaredNorm();
    const auto &[l, J] = loss(SquaredL2(x, true));
    const auto &[l2, J2] = loss(x, true);
    REQUIRE(l == Approx(loss.expected(n2)).margin(1e-5));
    REQUIRE(l2 == Approx(l).margin(1e-5));
    REQUIRE((J - J2).cwiseAbs().maxCoeff() == Approx(0).margin(1e-5));
    const auto Jad = diff::CalculateJac(x, [&](const auto &x) { return loss(x); });
    TINYOPT_LOG("J:{}, Jad:{}", J, Jad);
    REQUIRE((J - Jad).cwiseAbs().maxCoeff() == Approx(0.0).margin(1e-5));
  }
  SECTION("Vec Outlier") {
    const double th = 0.03;
    TestType loss(th);
    const double n2 = x.squaredNorm();
    const auto &[l, J] = loss(SquaredL2(x, true));
    const auto &[l2, J2] = loss(x, true);
    TINYOPT_LOG("l:{} J:{}", l, J);
    REQUIRE(l == Approx(loss.expected(n2)).margin(1e-5));
    REQUIRE(l2 == Approx(l).margin(1e-5));
    REQUIRE((J - J2).cwiseAbs().maxCoeff() == Approx(0).margin(1e-5));
    const auto Jad = diff::CalculateJac(x, [&](const auto &x) { return loss(x); });
    TINYOPT_LOG("J:{}, Jad:{}", J, Jad);
    REQUIRE((J - Jad).cwiseAbs().maxCoeff() == Approx(0.0).margin(1e-5));
  }
}

TEST_CASE("tinyopt_truncated_huber_loss", "[loss][robust]") {
  HuberizedL1L2Wrapper loss(1.3);
  for (const double n2 : {0.5, 2.0, 10.0, 30.0}) {
    const auto [l, weight] = loss(n2, true);
    REQUIRE(l == Approx(loss.expected(n2)).margin(1e-5));
    const auto derivative = diff::CalculateJac(n2, [&](const auto &value) { return loss(value); });
    REQUIRE(weight == Approx(derivative[0]).margin(1e-5));
    REQUIRE(TruncatedHuber(n2, loss.c1 * loss.c1, loss.c2 * loss.c2) ==
            Approx(l).margin(1e-10));
  }
  REQUIRE(HuberizedL1L2(loss.c1 * loss.c1, loss.c1 * loss.c1, loss.c2 * loss.c2) ==
          Approx(loss.c1 * loss.c1).margin(1e-10));
  REQUIRE(HuberizedL1L2(loss.c2 * loss.c2, loss.c1 * loss.c1, loss.c2 * loss.c2) ==
          Approx(2.0 * loss.c1 * loss.c2 - loss.c1 * loss.c1).margin(1e-10));

  const Vec2 residual(0.7, 2.9);
  const auto [loss_value, jacobian] =
      HuberizedL1L2(SquaredL2(residual, true), loss.c1 * loss.c1, loss.c2 * loss.c2);
  const auto numeric_jacobian = diff::CalculateJac(
      residual, [&](const auto &value) { return loss(value); });
  REQUIRE((jacobian - numeric_jacobian).cwiseAbs().maxCoeff() == Approx(0.0).margin(1e-5));
  REQUIRE(loss_value == Approx(loss.expected(residual.squaredNorm())).margin(1e-5));
}

TEST_CASE("tinyopt_hampel_loss", "[loss][robust]") {
  const double th2 = 1.69;
  const double th = std::sqrt(th2);
  const auto expected = [&](double n2) {
    const double n = std::sqrt(n2);
    const double a = th;
    const double b = 2.0 * th;
    const double c = 3.0 * th;
    if (n <= a) return n2;
    if (n <= b) return a * n;
    if (n <= c)
      return a * b + a * (c * (n - b) - (n * n - b * b) / 2.0) / (c - b);
    return a * b + a * (c - b) / 2.0;
  };

  for (const double n2 : {0.5, 2.0, 5.0, 20.0}) {
    const auto [l, J] = Hampel(n2, th2, true);
    REQUIRE(l == Approx(expected(n2)).margin(1e-5));
    const auto Jad = diff::CalculateJac(n2, [&](const auto &n) { return Hampel(n, th2); });
    REQUIRE(std::abs(J - Jad[0]) == Approx(0.0).margin(1e-5));
  }
}

TEST_CASE("tinyopt_barron_loss", "[loss][robust]") {
  const double th2 = 1.69;
  for (const double alpha : {-2.0, 0.0, 1.0, 2.0}) {
    for (const double n2 : {0.5, 2.0, 5.0, 20.0}) {
      const auto [l, J] = Barron(n2, th2, alpha, true);
      const auto Jad = diff::CalculateJac(n2, [&](const auto &n) {
        return Barron(n, th2, alpha);
      });
      REQUIRE(std::isfinite(l));
      REQUIRE(std::isfinite(J));
      REQUIRE(std::abs(J - Jad[0]) == Approx(0.0).margin(1e-5));
    }
  }
}

TEMPLATE_TEST_CASE("tinyopt_robust_residual_tuple_api", "[robust][api]", HuberWrapper, TukeyWrapper,
                   CauchyWrapper) {
  Vec2 x(0.0, 0.0);
  const Vec2 target(1.0, -2.0);

  Options options;
  options.stop.max_iters = 100;
  options.log.enable = false;

  const auto summary = Optimize(
      x,
      [&](const auto &xj) {
        const auto residual = xj - target;
        const auto prior = xj * 0.1;
        if constexpr (std::is_same_v<TestType, HuberWrapper>) {
          return Residuals(losses::Huber(residual, 10.0), prior);
        } else if constexpr (std::is_same_v<TestType, TukeyWrapper>) {
          return Residuals(losses::Tukey(residual, 10.0), prior);
        } else {
          return Residuals(losses::Cauchy(residual, 10.0), prior);
        }
      },
      options);

  REQUIRE(summary.Succeeded());
  REQUIRE(summary.Converged());
  if constexpr (std::is_same_v<TestType, HuberWrapper>) {
    const Vec2 expected(0.9900990099006601, -1.9801980198013203);
    REQUIRE(x.x() == Approx(expected.x()).margin(1e-5));
    REQUIRE(x.y() == Approx(expected.y()).margin(1e-5));
  } else {
    REQUIRE((x - target).norm() < 0.03);
  }
}

TEMPLATE_TEST_CASE("tinyopt_robust_single_wrapper_residual_api", "[robust][api]", HuberWrapper,
                   TukeyWrapper, CauchyWrapper) {
  Vec2 x(0.0, 0.0);
  const Vec2 target(1.0, -2.0);

  Options options;
  options.stop.max_iters = 100;
  options.log.enable = false;

  const auto sum = Optimize(
      x,
      [&](const auto &xj) {
        const auto plain = xj - target;
        if constexpr (std::is_same_v<TestType, HuberWrapper>) {
          return Residuals(losses::Huber(plain, 10.0));
        } else if constexpr (std::is_same_v<TestType, TukeyWrapper>) {
          return Residuals(losses::Tukey(plain, 10.0));
        } else {
          return Residuals(losses::Cauchy(plain, 10.0));
        }
      },
      options);

  REQUIRE(sum.Succeeded());
  REQUIRE(sum.Converged());
  REQUIRE(x.x() == Approx(target.x()).margin(1e-6));
  REQUIRE(x.y() == Approx(target.y()).margin(1e-6));
}

TEST_CASE("tinyopt_robust_residual_tuple_uses_each_loss") {
  Vector<double, 8> initial = Vector<double, 8>::Zero();
  Vector<double, 8> target;
  target << 2.0, -0.7, 0.4, 1.0, -1.3, 1.1, -0.5, 0.9;
  constexpr double kHuberDelta = 0.3;
  constexpr double kCauchyDelta = 0.4;
  constexpr double kTukeyDelta = 0.6;
  constexpr double kTruncatedDelta = 0.25;
  constexpr double kArctanDelta = 0.35;
  constexpr double kGemanMcClureDelta = 0.5;
  constexpr double kBlakeZissermanDelta = 0.45;

  auto residuals = [&](const auto& value) {
    auto block = [&](Index i) {
      return (value.template segment<1>(i) - target.template segment<1>(i)).eval();
    };
    return Residuals(
        losses::Huber(block(0), kHuberDelta), losses::Cauchy(block(1), kCauchyDelta),
        losses::Tukey(block(2), kTukeyDelta), losses::Truncated(block(3), kTruncatedDelta),
        losses::Arctan(block(4), kArctanDelta),
        losses::GemanMcClure(block(5), kGemanMcClureDelta),
        losses::BlakeZisserman(block(6), kBlakeZissermanDelta), (value - target).eval());
  };
  auto objective = [&](const Vector<double, 8>& value, auto& gradient) {
    std::array<std::pair<double, double>, 7> terms;
    constexpr std::array<double, 7> deltas = {
        kHuberDelta, kCauchyDelta, kTukeyDelta, kTruncatedDelta, kArctanDelta,
        kGemanMcClureDelta, kBlakeZissermanDelta};
    const auto residual = value - target;
    terms[0] = losses::Huber(residual[0] * residual[0], deltas[0] * deltas[0], true);
    terms[1] = losses::Cauchy(residual[1] * residual[1], deltas[1] * deltas[1], true);
    terms[2] = losses::Tukey(residual[2] * residual[2], deltas[2] * deltas[2], true);
    terms[3] = losses::Truncated(residual[3] * residual[3], deltas[3] * deltas[3], true);
    terms[4] = losses::Arctan(residual[4] * residual[4], deltas[4] * deltas[4], true);
    terms[5] =
        losses::GemanMcClure(residual[5] * residual[5], deltas[5] * deltas[5], true);
    terms[6] =
        losses::BlakeZisserman(residual[6] * residual[6], deltas[6] * deltas[6], true);
    if constexpr (!traits::is_nullptr_v<decltype(gradient)>) {
      for (Index i = 0; i < 7; ++i)
        gradient[i] += terms[static_cast<std::size_t>(i)].second * residual[i];
      gradient += residual;
    }
    double total = 0.5 * residual.squaredNorm();
    for (const auto& term : terms) total += 0.5 * term.first;
    return total;
  };
  REQUIRE(diff::CheckGradient(initial, objective, 1e-5, diff::Method::kCentral, false));

  Options options;
  options.stop.max_iters = 100;
  options.log.enable = false;
  const auto summary = Optimize(initial, residuals, options);
  REQUIRE(summary.Succeeded());
  REQUIRE(summary.Converged());

  const auto residual = initial - target;
  constexpr std::array<double, 7> deltas = {
      kHuberDelta, kCauchyDelta, kTukeyDelta, kTruncatedDelta, kArctanDelta,
      kGemanMcClureDelta, kBlakeZissermanDelta};
  const std::array<double, 7> costs = {
      losses::Huber(residual[0] * residual[0], deltas[0] * deltas[0]),
      losses::Cauchy(residual[1] * residual[1], deltas[1] * deltas[1]),
      losses::Tukey(residual[2] * residual[2], deltas[2] * deltas[2]),
      losses::Truncated(residual[3] * residual[3], deltas[3] * deltas[3]),
      losses::Arctan(residual[4] * residual[4], deltas[4] * deltas[4]),
      losses::GemanMcClure(residual[5] * residual[5], deltas[5] * deltas[5]),
      losses::BlakeZisserman(residual[6] * residual[6], deltas[6] * deltas[6])};
  double expected_cost = residual.squaredNorm();
  for (const auto cost : costs) expected_cost += cost;
  REQUIRE(summary.final_cost.cost == Approx(expected_cost).margin(1e-8));
}

TEST_CASE("tinyopt_all_new_robust_residual_wrappers", "[robust][api]") {
  Vec3 initial = Vec3::Zero();
  const Vec3 target(1.0, -2.0, 0.5);
  Options options;
  options.stop.max_iters = 100;
  options.log.enable = false;

  const auto summary = Optimize(
      initial,
      [&](const auto &value) {
        const auto residual = value - target;
        return Residuals(losses::Welsch(residual, 1.0),
                         losses::PseudoHuber(residual, 1.0),
                         losses::Fair(residual, 1.0),
                         losses::HuberizedL1L2(residual, 0.5, 1.5),
                         losses::TruncatedHuber(residual, 0.5, 1.5),
                         losses::Hampel(residual, 1.0),
                         losses::LogCosh(residual, 1.0),
                         losses::Barron(residual, 1.0, 1.0));
      },
      options);

  REQUIRE(summary.Succeeded());
  REQUIRE(summary.Converged());
  REQUIRE((initial - target).norm() == Approx(0.0).margin(1e-4));
}

TEST_CASE("tinyopt_robust_sparse_matrix", "[robust][sparse]") {
  VecXf x = VecXf::Zero(3);
  VecXf target(3);
  target << 1.0f, -2.0f, 0.5f;

  Options options;
  options.stop.max_iters = 100;
  options.log.enable = false;

  lm::Optimizer<SparseMatrix<float>> optimizer(options);
  const auto &sum = optimizer(x, [&](const auto &xj) {
    const auto residual = (xj - target).eval();
    return Residuals(losses::Huber(residual, 1.0f));
  });

  REQUIRE(sum.Succeeded());
  REQUIRE(sum.Converged());
  REQUIRE(x[0] == Approx(target[0]).margin(1e-4));
  REQUIRE(x[1] == Approx(target[1]).margin(1e-4));
  REQUIRE(x[2] == Approx(target[2]).margin(1e-4));
}
