// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tinyopt/types.h>
#include <Eigen/SparseCore>

namespace tinyopt {

enum class LinearSolverMethod : uint8_t {
  LDLT,
  LLT,
  LU,
  QR,
  SVD,
  SuiteSparse,  // Cholmod from SuiteSparse
  IncompleteCholesky,
  Pcg,
};

enum class PcgPreconditioner : uint8_t {
  Diagonal,
  IncompleteCholesky,
  ModifiedIncompleteCholesky,
  ThresholdIncompleteCholesky,
  BlockJacobi,
  SchurJacobi,
  AdditiveSchwarz,
  TwoLevelAdditiveSchwarz,
  UserProvided,
};

constexpr bool RequiresFullMatrix(LinearSolverMethod method) {
  return method != LinearSolverMethod::LDLT && method != LinearSolverMethod::LLT &&
         method != LinearSolverMethod::SuiteSparse &&
         method != LinearSolverMethod::IncompleteCholesky && method != LinearSolverMethod::Pcg;
}

template <typename Derived>
void CompleteSymmetricMatrix(MatrixBase<Derived> &matrix) {
  matrix.derived() = matrix.derived().template selfadjointView<Eigen::Upper>();
}

template <typename Scalar, int Options, typename StorageIndex>
void CompleteSymmetricMatrix(SparseMatrix<Scalar, Options, StorageIndex> &matrix) {
  SparseMatrix<Scalar, Options, StorageIndex> full =
      matrix.template selfadjointView<Eigen::Upper>();
  matrix.swap(full);
}

struct LinearSolverOptions {
  LinearSolverMethod method = LinearSolverMethod::LDLT;
  bool allow_schur = true;
  /// Relative singular-value cutoff for SVD; 0 uses Eigen's default threshold.
  double svd_relative_threshold = 0.0;
  /// Useful for iterative solvers that update H in place
  bool reuse_symbolic = true;
  /// Initial shift parameter for IncompleteCholesky factorization
  double initial_shift = 1e-3;
  /// Relative residual tolerance for preconditioned conjugate gradients.
  double pcg_tolerance = 1e-8;
  /// Maximum number of preconditioned conjugate-gradient iterations.
  uint32_t pcg_max_iters = 1000;
  /// Preconditioner used when method is Pcg.
  PcgPreconditioner pcg_preconditioner = PcgPreconditioner::IncompleteCholesky;
  /// Symbolic fill level for incomplete-Cholesky PCG preconditioners.
  uint32_t pcg_fill_level = 0;
  /// Relative dropping threshold for threshold incomplete Cholesky.
  double pcg_drop_tolerance = 1e-3;
};

}  // namespace tinyopt
