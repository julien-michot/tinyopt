// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <tinyopt/math/solvers/block_sparse.h>
#include <tinyopt/math/solvers/sparse.h>

namespace {

using Scalar = double;
using DenseMatrix = tinyopt::Matrix<Scalar, tinyopt::Dynamic, tinyopt::Dynamic>;
using SparseMat = tinyopt::SparseMatrix<Scalar>;
using Vector = tinyopt::Vector<Scalar, tinyopt::Dynamic>;

SparseMat MakeUpperSparse(const DenseMatrix& matrix) {
  std::vector<Eigen::Triplet<Scalar>> triplets;
  for (tinyopt::Index col = 0; col < matrix.cols(); ++col) {
    for (tinyopt::Index row = 0; row <= col; ++row) {
      if (matrix(row, col) != Scalar(0)) triplets.emplace_back(row, col, matrix(row, col));
    }
  }
  SparseMat result(matrix.rows(), matrix.cols());
  result.setFromTriplets(triplets.begin(), triplets.end());
  result.makeCompressed();
  return result;
}

DenseMatrix MakeSpdMatrix() {
  DenseMatrix matrix = DenseMatrix::Identity(8, 8) * 4.0;
  for (tinyopt::Index i = 0; i + 1 < matrix.rows(); ++i) {
    matrix(i, i + 1) = -0.5;
    matrix(i + 1, i) = -0.5;
  }
  for (tinyopt::Index i = 0; i + 2 < matrix.rows(); ++i) {
    matrix(i, i + 2) = 0.2;
    matrix(i + 2, i) = 0.2;
  }
  return matrix;
}

}  // namespace

TEST_CASE("PCG solves sparse systems with configured preconditioners", "[pcg]") {
  const DenseMatrix dense = MakeSpdMatrix();
  const SparseMat upper = MakeUpperSparse(dense);
  const Vector rhs = Vector::LinSpaced(8, 1.0, 3.0);
  const std::vector preconditioners{
      tinyopt::PcgPreconditioner::Diagonal,
      tinyopt::PcgPreconditioner::IncompleteCholesky,
      tinyopt::PcgPreconditioner::ModifiedIncompleteCholesky,
      tinyopt::PcgPreconditioner::ThresholdIncompleteCholesky,
      tinyopt::PcgPreconditioner::BlockJacobi,
      tinyopt::PcgPreconditioner::SchurJacobi,
      tinyopt::PcgPreconditioner::AdditiveSchwarz,
      tinyopt::PcgPreconditioner::TwoLevelAdditiveSchwarz,
  };

  for (const auto preconditioner : preconditioners) {
    tinyopt::LinearSolverOptions options;
    options.method = tinyopt::LinearSolverMethod::Pcg;
    options.pcg_tolerance = 1e-10;
    options.pcg_max_iters = 100;
    options.pcg_preconditioner = preconditioner;

    tinyopt::PcgSolver<Scalar> solver;
    REQUIRE(solver.Solve(upper, rhs, options, 2, {2, 2, 2, 2}));
    REQUIRE(solver.termination() == tinyopt::PcgTermination::Converged);
    REQUIRE((dense * solver.solution() - rhs).norm() < 1e-8);
  }

  tinyopt::LinearSolverOptions filled_options;
  filled_options.method = tinyopt::LinearSolverMethod::Pcg;
  filled_options.pcg_preconditioner = tinyopt::PcgPreconditioner::IncompleteCholesky;
  filled_options.pcg_fill_level = 2;
  tinyopt::PcgSolver<Scalar> filled_solver;
  REQUIRE(filled_solver.Solve(upper, rhs, filled_options));
  REQUIRE((dense * filled_solver.solution() - rhs).norm() < 1e-7);

  tinyopt::LinearSolverOptions threshold_options;
  threshold_options.method = tinyopt::LinearSolverMethod::Pcg;
  threshold_options.pcg_preconditioner = tinyopt::PcgPreconditioner::ThresholdIncompleteCholesky;
  threshold_options.pcg_drop_tolerance = 0.1;
  tinyopt::PcgSolver<Scalar> threshold_solver;
  REQUIRE(threshold_solver.Solve(upper, rhs, threshold_options));
  REQUIRE((dense * threshold_solver.solution() - rhs).norm() < 1e-7);
}

TEST_CASE("Sparse linear solver dispatches PCG", "[pcg][sparse]") {
  const DenseMatrix dense = MakeSpdMatrix();
  const SparseMat upper = MakeUpperSparse(dense);
  const Vector rhs = Vector::LinSpaced(8, 1.0, 3.0);
  tinyopt::LinearSolverOptions options;
  options.method = tinyopt::LinearSolverMethod::Pcg;
  options.pcg_preconditioner = tinyopt::PcgPreconditioner::Diagonal;
  options.pcg_tolerance = 1e-12;

  tinyopt::SparseLinearSolvers<SparseMat> solver(options);
  const auto solution = solver.Solve(upper, rhs);
  REQUIRE(solution.has_value());
  REQUIRE((dense * *solution - rhs).norm() < 1e-8);
}

TEST_CASE("Block-sparse PCG uses the matrix block layout", "[pcg][block-sparse]") {
  const DenseMatrix dense = MakeSpdMatrix();
  const SparseMat upper = MakeUpperSparse(dense);
  const tinyopt::BlockSparseMatrix<Scalar, tinyopt::Dynamic> hessian(upper, {2}, {4});
  const Vector rhs = Vector::LinSpaced(8, 1.0, 3.0);
  tinyopt::LinearSolverOptions options;
  options.method = tinyopt::LinearSolverMethod::Pcg;
  options.pcg_tolerance = 1e-12;
  options.pcg_preconditioner = tinyopt::PcgPreconditioner::BlockJacobi;

  tinyopt::BlockSparseLinearSolvers<tinyopt::BlockSparseMatrix<Scalar, tinyopt::Dynamic>> solver(
      options);
  const auto solution = solver.Solve(hessian, rhs);
  REQUIRE(solution.has_value());
  REQUIRE((dense * *solution - rhs).norm() < 1e-8);
}

TEST_CASE("Schur-Jacobi PCG solves the reduced system", "[pcg][schur]") {
  const DenseMatrix dense = MakeSpdMatrix();
  const SparseMat upper = MakeUpperSparse(dense);
  const Vector rhs = Vector::LinSpaced(8, 1.0, 3.0);
  tinyopt::LinearSolverOptions options;
  options.method = tinyopt::LinearSolverMethod::Pcg;
  options.pcg_preconditioner = tinyopt::PcgPreconditioner::SchurJacobi;
  options.pcg_tolerance = 1e-12;

  tinyopt::PcgSolver<Scalar> solver;
  REQUIRE(solver.SolveSchur(upper, rhs, options, 4, {2, 2}));
  REQUIRE((dense * solver.solution() - rhs).norm() < 1e-8);
}
