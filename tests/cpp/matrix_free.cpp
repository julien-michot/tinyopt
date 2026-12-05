// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>

#include <catch2/catch_test_macros.hpp>

#include <tinyopt/tinyopt.h>

namespace {

using Vector = tinyopt::Vector<double, tinyopt::Dynamic>;
using Matrix = tinyopt::Matrix<double, tinyopt::Dynamic, tinyopt::Dynamic>;
using SparseMat = tinyopt::SparseMatrix<double>;

struct Quadratic {
  Matrix hessian;
  Vector target;

  tinyopt::Cost operator()(const Vector& x, std::nullptr_t, std::nullptr_t) const {
    const Vector residual = x - target;
    return tinyopt::Cost(0.5 * residual.dot(hessian * residual), static_cast<int>(x.size()));
  }

  tinyopt::Cost operator()(const Vector& x, Vector& gradient, std::nullptr_t) const {
    const Vector residual = x - target;
    gradient.noalias() = hessian * residual;
    return tinyopt::Cost(0.5 * residual.dot(gradient), static_cast<int>(x.size()));
  }

  bool has_hessian_vector() const { return true; }

  bool hessian_vector(const Vector&, const Vector& direction, Vector& output) const {
    output.noalias() = hessian * direction;
    return true;
  }

  bool hessian_diagonal(const Vector&, Vector& output) const {
    output = hessian.diagonal();
    return true;
  }

  bool apply_preconditioner(const Vector&, const Vector& rhs, Vector& output) const {
    output = rhs;
    return true;
  }
};

}  // namespace

TEST_CASE("Matrix-free LM applies Hessian products through PCG", "[pcg][matrix-free]") {
  Matrix hessian(3, 3);
  hessian << 4.0, 0.5, 0.0, 0.5, 3.0, 0.2, 0.0, 0.2, 2.0;
  Vector target(3);
  target << 1.0, -2.0, 0.5;
  Quadratic quadratic{hessian, target};

  Vector initial(3);
  initial << 5.0, -4.0, 3.0;
  const Vector analytical_gradient = hessian * (initial - target);
  for (tinyopt::Index i = 0; i < initial.size(); ++i) {
    Vector plus = initial;
    Vector minus = initial;
    plus[i] += 1e-6;
    minus[i] -= 1e-6;
    const double numerical_gradient =
        (quadratic(plus, nullptr, nullptr).cost - quadratic(minus, nullptr, nullptr).cost) /
        2e-6;
    REQUIRE(std::abs(numerical_gradient - analytical_gradient[i]) < 1e-8);
  }

  for (const auto preconditioner : {tinyopt::PcgPreconditioner::Diagonal,
                                    tinyopt::PcgPreconditioner::UserProvided}) {
    Vector x = initial;
    tinyopt::Options options;
    options.linear.method = tinyopt::LinearSolverMethod::Pcg;
    options.linear.pcg_preconditioner = preconditioner;
    options.linear.pcg_tolerance = 1e-12;
    options.lm.jacobi_scaling = true;
    options.stop.max_iters = 20;
    options.exp.save_history = false;
    options.exp.measure_time = false;
    options.log.enable = false;

    tinyopt::lm::Optimizer<SparseMat> optimizer(options);
    const auto& result = optimizer(x, quadratic);
    REQUIRE(result.Succeeded());
    REQUIRE(result.Converged());
    REQUIRE((x - target).norm() < 1e-6);
  }
}
