// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tinyopt/math/block_sparse_ldlt.h>
#include <tinyopt/math/block_sparse_ldlt_dynamic.h>
#include <tinyopt/math/matrix_conversion.h>
#include <tinyopt/math/solvers/base.h>
#if defined(TINYOPT_ENABLE_LINEAR_SOLVER_PCG)
#include <tinyopt/math/solvers/pcg.h>
#endif
#include <tinyopt/types.h>

namespace tinyopt {

/**
 * @brief High-performance linear step solver for BlockSparseMatrix systems.
 *
 * Backed by BlockSparseLDLT with AMD ordering on the block quotient graph.
 * Supports Schur complement reduction, ultra-fast independent block-diagonal inversions,
 * and coupled elimination (e.g. distance priors between points).
 */
template <typename BlockMatrix>
struct BlockSparseLinearSolvers {
  using Scalar = typename BlockMatrix::ScalarType;
  using LDLTType = BlockSparseLDLT<BlockMatrix, BlockAMDOrdering>;

  Index dims = 0;
  Index num_reduced_ = 0;
  LinearSolverOptions options{};

  explicit BlockSparseLinearSolvers(const LinearSolverOptions& solver_options = {})
      : options(solver_options) {}

  void set_num_threads(std::uint16_t num_threads) {
    num_threads_ = num_threads;
    ldlt_.set_num_threads(num_threads_);
  }

  /// Clears analysis and factorization states.
  void reset() {
    dims = 0;
    num_reduced_ = 0;
    analyzed_ = false;
    computed_ = false;
  }

  /// Resizes the solver dimension and reduced block dimension.
  void resize(Index new_dims, Index num_reduced = 0) {
    if (dims != new_dims || num_reduced_ != num_reduced) {
      dims = new_dims;
      num_reduced_ = num_reduced;
      reset();
    }
  }

  /// Analyzes the sparsity pattern and prepares factorization buffers.
  bool Analyze(const BlockMatrix& H, Index num_reduced = 0) {
    analyzed_ = false;
    computed_ = false;
    const Index dimension = H.rows();
    if (H.cols() != dimension || dimension <= 0 || num_reduced < 0 || num_reduced >= dimension ||
        (num_reduced > 0 && !options.allow_schur) || !IsGroupBoundary(H, num_reduced)) {
      num_reduced_ = -1;
      return false;
    }

    dims = dimension;
    num_reduced_ = num_reduced;

    ldlt_.analyzePattern(H, num_reduced_);
    analyzed_ = ldlt_.isAnalyzed();
    return analyzed_;
  }

  /// Numerical factorization: factors the block-sparse system using BlockSparseLDLT.
  bool Compute(const BlockMatrix& H) {
    computed_ = false;
    if (!analyzed_ || H.rows() != dims || H.cols() != dims || !ldlt_.matchesStructure(H)) {
      return false;
    }
    ldlt_.compute(H);
    computed_ = (ldlt_.info() == Eigen::Success);
    return computed_;
  }

  /// Solves the linear system H * solution = rhs (analyzing and computing if needed).
  std::optional<Vector<Scalar, Dynamic>> Solve(const BlockMatrix& H,
                                               const Vector<Scalar, Dynamic>& rhs) {
    if (num_reduced_ < 0 || num_reduced_ >= H.rows() ||
        (num_reduced_ > 0 && !options.allow_schur)) {
      return std::nullopt;
    }
#if defined(TINYOPT_ENABLE_LINEAR_SOLVER_PCG)
    if (options.method == LinearSolverMethod::Pcg) {
      if (options.pcg_preconditioner == PcgPreconditioner::SchurJacobi) {
        const auto reduced_blocks = ReducedBlockSizes(H, num_reduced_);
        if (reduced_blocks.empty() ||
            !pcg_.SolveSchur(H.toSparse(), rhs, options, num_reduced_, reduced_blocks)) {
          return std::nullopt;
        }
      } else if (!pcg_.Solve(H.toSparse(), rhs, options, num_reduced_, BlockSizes(H))) {
        return std::nullopt;
      }
      return pcg_.solution();
    }
#else
    if (options.method == LinearSolverMethod::Pcg) return std::nullopt;
#endif
    if (!analyzed_ || !ldlt_.matchesStructure(H)) {
      if (!Analyze(H, num_reduced_)) return std::nullopt;
    }
    if (!Compute(H)) return std::nullopt;
    return SolverLinear(H, rhs);
  }

  /// Direct linear solve without re-analyzing or re-computing if already computed.
  std::optional<Vector<Scalar, Dynamic>> SolverLinear(const BlockMatrix&,
                                                      const Vector<Scalar, Dynamic>& rhs) const {
    if (!computed_ || rhs.size() != dims || !rhs.allFinite()) return std::nullopt;
    const Vector<Scalar, Dynamic> solution = ldlt_.solve(rhs);
    if (!solution.allFinite()) return std::nullopt;
    return solution;
  }

  /// Convenience overload taking only the rhs vector.
  std::optional<Vector<Scalar, Dynamic>> SolverLinear(const Vector<Scalar, Dynamic>& rhs) const {
    if (!computed_ || rhs.size() != dims || !rhs.allFinite()) return std::nullopt;
    const Vector<Scalar, Dynamic> solution = ldlt_.solve(rhs);
    if (!solution.allFinite()) return std::nullopt;
    return solution;
  }

  /// Computes the block sparse covariance matrix directly without sparse or dense matrix
  /// conversions.
  std::optional<BlockMatrix> Inverse(const BlockMatrix& H) {
    if (!analyzed_ || !ldlt_.matchesStructure(H)) {
      if (!Analyze(H, num_reduced_)) return std::nullopt;
    }
    if (!Compute(H)) return std::nullopt;

    using DenseMatrixType = Matrix<Scalar, Dynamic, Dynamic>;
    DenseMatrixType identity = DenseMatrixType::Identity(dims, dims);
    DenseMatrixType dense_inv = ldlt_.solve(identity);
    if (!dense_inv.allFinite()) return std::nullopt;

    BlockMatrix cov(H.block_counts());
    internal::FillBlockSparse(cov, dense_inv, H.block_counts());
    return cov;
  }

  [[nodiscard]] const LDLTType& ldlt() const noexcept { return ldlt_; }
  [[nodiscard]] LDLTType& ldlt() noexcept { return ldlt_; }
  [[nodiscard]] Index numReduced() const noexcept { return num_reduced_; }
  [[nodiscard]] bool IsAnalyzed() const noexcept { return analyzed_; }
  [[nodiscard]] bool IsComputed() const noexcept { return computed_; }
  [[nodiscard]] LinearSolverMethod GetMethod() const { return options.method; }
  [[nodiscard]] Index Dims() const { return dims; }

 private:
  static std::vector<int> BlockSizes(const BlockMatrix& H) {
    std::vector<int> sizes;
    for (size_t type = 0; type < BlockMatrix::kNumBlockTypes; ++type) {
      for (Index block = 0; block < H.num_blocks(type); ++block) {
        sizes.push_back(BlockMatrix::kBlockSizes[type]);
      }
    }
    return sizes;
  }

  static std::vector<int> ReducedBlockSizes(const BlockMatrix& H, Index num_reduced) {
    std::vector<int> sizes;
    Index total = 0;
    for (size_t type = 0; type < BlockMatrix::kNumBlockTypes && total < num_reduced; ++type) {
      for (Index block = 0; block < H.num_blocks(type) && total < num_reduced; ++block) {
        const int size = BlockMatrix::kBlockSizes[type];
        if (total + size > num_reduced) return {};
        sizes.push_back(size);
        total += size;
      }
    }
    return total == num_reduced ? sizes : std::vector<int>{};
  }

  static bool IsGroupBoundary(const BlockMatrix& H, Index dimension) {
    if (dimension == 0) return true;
    for (size_t type = 0; type < BlockMatrix::kNumBlockTypes; ++type) {
      if (H.base_offset(type) == dimension) return true;
    }
    return false;
  }

  LDLTType ldlt_;
#if defined(TINYOPT_ENABLE_LINEAR_SOLVER_PCG)
  PcgSolver<Scalar> pcg_;
#endif
  std::uint16_t num_threads_ = 1;
  bool analyzed_ = false;
  bool computed_ = false;
};

/// Runtime-layout block-sparse solver, backed by RuntimeBlockSparseLDLT.
template <typename Scalar>
struct BlockSparseLinearSolvers<BlockSparseMatrix<Scalar, Dynamic>> {
  using BlockMatrix = BlockSparseMatrix<Scalar, Dynamic>;
  using LDLTType = RuntimeBlockSparseLDLT<BlockMatrix>;

  Index dims = 0;
  Index num_reduced_ = 0;
  LinearSolverOptions options{};

  explicit BlockSparseLinearSolvers(const LinearSolverOptions& solver_options = {})
      : options(solver_options) {}

  void set_num_threads(std::uint16_t num_threads) {
    num_threads_ = num_threads;
    if constexpr (requires(LDLTType& solver) { solver.set_num_threads(num_threads); }) {
      ldlt_.set_num_threads(num_threads_);
    }
  }

  void reset() {
    dims = 0;
    num_reduced_ = 0;
    analyzed_ = false;
    computed_ = false;
  }

  void resize(Index new_dims, Index num_reduced = 0) {
    if (dims != new_dims || num_reduced_ != num_reduced) {
      dims = new_dims;
      num_reduced_ = num_reduced;
      reset();
    }
  }

  bool Analyze(const BlockMatrix& H, Index num_reduced = 0) {
    analyzed_ = false;
    computed_ = false;
    if (H.rows() != H.cols() || H.rows() <= 0 || num_reduced != 0) {
      num_reduced_ = -1;
      return false;
    }
    dims = H.rows();
    num_reduced_ = num_reduced;
    ldlt_.analyzePattern(H, num_reduced);
    analyzed_ = ldlt_.isAnalyzed();
    return analyzed_;
  }

  bool Compute(const BlockMatrix& H) {
    computed_ = false;
    if (!analyzed_ || dims <= 0) return false;
    ldlt_.compute(H);
    computed_ = ldlt_.isComputed();
    return computed_;
  }

  std::optional<Vector<Scalar, Dynamic>> Solve(const BlockMatrix& H,
                                               const Vector<Scalar, Dynamic>& rhs) {
#if defined(TINYOPT_ENABLE_LINEAR_SOLVER_PCG)
    if (options.method == LinearSolverMethod::Pcg) {
      if (num_reduced_ != 0 ||
          !pcg_.Solve(H.toSparse(), rhs, options, num_reduced_, BlockSizes(H))) {
        return std::nullopt;
      }
      return pcg_.solution();
    }
#else
    if (options.method == LinearSolverMethod::Pcg) return std::nullopt;
#endif
    if (!analyzed_ || !ldlt_.matchesStructure(H)) {
      if (!Analyze(H, num_reduced_)) return std::nullopt;
    }
    if (!Compute(H)) return std::nullopt;
    const Vector<Scalar, Dynamic> solution = ldlt_.solve(rhs);
    if (!solution.allFinite()) return std::nullopt;
    return solution;
  }

  std::optional<Vector<Scalar, Dynamic>> SolverLinear(const BlockMatrix&,
                                                      const Vector<Scalar, Dynamic>& rhs) const {
    if (!computed_ || rhs.size() != dims || !rhs.allFinite()) return std::nullopt;
    const Vector<Scalar, Dynamic> solution = ldlt_.solve(rhs);
    if (!solution.allFinite()) return std::nullopt;
    return solution;
  }

  std::optional<Vector<Scalar, Dynamic>> SolverLinear(const Vector<Scalar, Dynamic>& rhs) const {
    return SolverLinear(BlockMatrix{}, rhs);
  }

  std::optional<BlockMatrix> Inverse(const BlockMatrix& H) {
    if (!analyzed_ || !ldlt_.matchesStructure(H)) {
      if (!Analyze(H, num_reduced_)) return std::nullopt;
    }
    if (!Compute(H)) return std::nullopt;
    using DenseMatrixType = Matrix<Scalar, Dynamic, Dynamic>;
    const DenseMatrixType identity = DenseMatrixType::Identity(dims, dims);
    const DenseMatrixType inverse = ldlt_.solve(identity);
    if (!inverse.allFinite()) return std::nullopt;
    SparseMatrix<Scalar> sparse = inverse.sparseView();
    sparse.makeCompressed();
    return BlockMatrix(std::move(sparse), H.block_sizes(), H.block_counts());
  }

  [[nodiscard]] const LDLTType& ldlt() const noexcept { return ldlt_; }
  [[nodiscard]] LDLTType& ldlt() noexcept { return ldlt_; }
  [[nodiscard]] Index numReduced() const noexcept { return num_reduced_; }
  [[nodiscard]] bool IsAnalyzed() const noexcept { return analyzed_; }
  [[nodiscard]] bool IsComputed() const noexcept { return computed_; }
  [[nodiscard]] LinearSolverMethod GetMethod() const { return options.method; }
  [[nodiscard]] Index Dims() const { return dims; }

 private:
  static std::vector<int> BlockSizes(const BlockMatrix& H) {
    std::vector<int> sizes;
    for (int type = 0; type < H.num_block_types(); ++type) {
      for (Index block = 0; block < H.num_blocks(type); ++block) {
        sizes.push_back(H.block_size(type));
      }
    }
    return sizes;
  }

  LDLTType ldlt_;
#if defined(TINYOPT_ENABLE_LINEAR_SOLVER_PCG)
  PcgSolver<Scalar> pcg_;
#endif
  std::uint16_t num_threads_ = 1;
  bool analyzed_ = false;
  bool computed_ = false;
};

}  // namespace tinyopt
