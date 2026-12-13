// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>

#include <tinyopt/math/solvers/base.h>

namespace tinyopt {

enum class PcgTermination : uint8_t {
  Converged,
  IterationLimit,
  Breakdown,
};

template <typename Scalar>
class PcgSolver {
 public:
  using VectorType = Vector<Scalar, Dynamic>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;

  [[nodiscard]] PcgTermination termination() const { return termination_; }

  bool Solve(const SparseMatrix<Scalar>& upper, const VectorType& rhs,
             const LinearSolverOptions& options, Index num_reduced = 0,
             std::vector<int> block_sizes = {}) {
    termination_ = PcgTermination::Breakdown;
    if (upper.rows() <= 0 || upper.rows() != upper.cols() || rhs.size() != upper.rows() ||
        !rhs.allFinite() || num_reduced < 0 || num_reduced >= upper.rows() ||
        !std::isfinite(options.pcg_tolerance) || options.pcg_tolerance < 0.0) {
      return false;
    }

    const Index dims = upper.rows();
    if (block_sizes.empty()) block_sizes.assign(static_cast<size_t>(dims), 1);
    if (!ValidBlockLayout(block_sizes, dims, num_reduced, options.pcg_preconditioner)) return false;

    matrix_ = upper.template selfadjointView<Eigen::Upper>();
    matrix_.makeCompressed();
    if (!PreparePreconditioner(options, block_sizes, num_reduced)) return false;

    solution_.setZero(dims);
    residual_ = rhs;
    const Scalar rhs_norm_squared = rhs.squaredNorm();
    if (!std::isfinite(rhs_norm_squared)) return false;
    if (rhs_norm_squared == Scalar(0)) {
      termination_ = PcgTermination::Converged;
      return true;
    }
    const Scalar tolerance = static_cast<Scalar>(options.pcg_tolerance);
    const Scalar target = tolerance * tolerance * rhs_norm_squared;
    if (!std::isfinite(target)) return false;
    if (residual_.squaredNorm() <= target) {
      termination_ = PcgTermination::Converged;
      return true;
    }

    if (!ApplyPreconditioner(residual_, preconditioned_)) return false;
    direction_ = preconditioned_;
    Scalar residual_preconditioned = residual_.dot(preconditioned_);
    if (!std::isfinite(residual_preconditioned) || residual_preconditioned <= Scalar(0)) return false;

    for (uint32_t iteration = 0; iteration < options.pcg_max_iters; ++iteration) {
      product_.noalias() = matrix_ * direction_;
      const Scalar curvature = direction_.dot(product_);
      if (!std::isfinite(curvature) || curvature <= Scalar(0)) return false;

      const Scalar alpha = residual_preconditioned / curvature;
      solution_.noalias() += alpha * direction_;
      residual_.noalias() -= alpha * product_;
      if (!solution_.allFinite() || !residual_.allFinite()) return false;
      if (residual_.squaredNorm() <= target) {
        termination_ = PcgTermination::Converged;
        return true;
      }
      if (!ApplyPreconditioner(residual_, preconditioned_)) return false;
      const Scalar next_residual_preconditioned = residual_.dot(preconditioned_);
      if (!std::isfinite(next_residual_preconditioned) ||
          next_residual_preconditioned <= Scalar(0)) {
        return false;
      }
      const Scalar beta = next_residual_preconditioned / residual_preconditioned;
      direction_ = preconditioned_ + beta * direction_;
      residual_preconditioned = next_residual_preconditioned;
    }

    termination_ = PcgTermination::IterationLimit;
    return false;
  }

  bool SolveSchur(const SparseMatrix<Scalar>& upper, const VectorType& rhs,
                  const LinearSolverOptions& options, Index num_reduced,
                  const std::vector<int>& reduced_block_sizes) {
    termination_ = PcgTermination::Breakdown;
    if (upper.rows() <= 1 || upper.rows() != upper.cols() || rhs.size() != upper.rows() ||
        num_reduced <= 0 || num_reduced >= upper.rows() ||
        options.pcg_preconditioner != PcgPreconditioner::SchurJacobi || !rhs.allFinite()) {
      return false;
    }
    Index reduced_dims = 0;
    for (const int size : reduced_block_sizes) {
      if (size <= 0 || reduced_dims > num_reduced - size) return false;
      reduced_dims += size;
    }
    if (reduced_dims != num_reduced) return false;

    const Index eliminated_dims = upper.rows() - num_reduced;
    SparseMatrix<Scalar> full = upper.template selfadjointView<Eigen::Upper>();
    SparseMatrix<Scalar> eliminated = full.bottomRightCorner(eliminated_dims, eliminated_dims);
    Eigen::SimplicialLDLT<SparseMatrix<Scalar>, Eigen::Upper> eliminated_solver;
    eliminated_solver.compute(eliminated);
    if (eliminated_solver.info() != Eigen::Success) return false;

    DenseMatrix coupling = full.topRightCorner(num_reduced, eliminated_dims);
    DenseMatrix schur = full.topLeftCorner(num_reduced, num_reduced);
    CompleteSymmetricMatrix(schur);
    for (Index col = 0; col < num_reduced; ++col) {
      const VectorType rhs_column = coupling.transpose().col(col);
      const VectorType solved_column = eliminated_solver.solve(rhs_column);
      if (eliminated_solver.info() != Eigen::Success || !solved_column.allFinite()) return false;
      schur.col(col).noalias() -= coupling * solved_column;
    }
    if (!schur.allFinite()) return false;

    const VectorType eliminated_rhs = eliminated_solver.solve(rhs.tail(eliminated_dims));
    if (eliminated_solver.info() != Eigen::Success || !eliminated_rhs.allFinite()) return false;
    const VectorType schur_rhs = rhs.head(num_reduced) - coupling * eliminated_rhs;
    SparseMatrix<Scalar> schur_sparse = schur.sparseView();
    schur_sparse.makeCompressed();
    LinearSolverOptions schur_options = options;
    schur_options.pcg_preconditioner = PcgPreconditioner::SchurJacobi;
    PcgSolver<Scalar> schur_solver;
    if (!schur_solver.Solve(schur_sparse, schur_rhs, schur_options, 1, reduced_block_sizes)) {
      termination_ = schur_solver.termination();
      return false;
    }

    solution_.resize(upper.rows());
    solution_.head(num_reduced) = schur_solver.solution();
    const VectorType back_substitution_rhs =
        rhs.tail(eliminated_dims) - coupling.transpose() * solution_.head(num_reduced);
    solution_.tail(eliminated_dims) = eliminated_solver.solve(back_substitution_rhs);
    if (eliminated_solver.info() != Eigen::Success || !solution_.allFinite()) return false;
    termination_ = PcgTermination::Converged;
    return true;
  }

  template <typename ApplyOperator, typename ApplyPreconditioner>
  bool SolveOperator(const VectorType& rhs, const LinearSolverOptions& options,
                     ApplyOperator&& apply_operator,
                     ApplyPreconditioner&& apply_preconditioner) {
    termination_ = PcgTermination::Breakdown;
    if (rhs.size() <= 0 || !rhs.allFinite() || !std::isfinite(options.pcg_tolerance) ||
        options.pcg_tolerance < 0.0) {
      return false;
    }

    const Scalar rhs_norm_squared = rhs.squaredNorm();
    if (!std::isfinite(rhs_norm_squared)) return false;
    solution_.setZero(rhs.size());
    residual_ = rhs;
    if (rhs_norm_squared == Scalar(0)) {
      termination_ = PcgTermination::Converged;
      return true;
    }
    const Scalar tolerance = static_cast<Scalar>(options.pcg_tolerance);
    const Scalar target = tolerance * tolerance * rhs_norm_squared;
    if (!std::isfinite(target)) return false;
    preconditioned_.setZero(rhs.size());
    if (!apply_preconditioner(residual_, preconditioned_) || !preconditioned_.allFinite())
      return false;
    direction_ = preconditioned_;
    Scalar residual_preconditioned = residual_.dot(preconditioned_);
    if (!std::isfinite(residual_preconditioned) || residual_preconditioned <= Scalar(0)) return false;

    product_.resize(rhs.size());
    workspace_.resize(rhs.size());
    for (uint32_t iteration = 0; iteration < options.pcg_max_iters; ++iteration) {
      if (!apply_operator(direction_, product_, workspace_) || !product_.allFinite()) return false;
      const Scalar curvature = direction_.dot(product_);
      if (!std::isfinite(curvature) || curvature <= Scalar(0)) return false;
      const Scalar alpha = residual_preconditioned / curvature;
      solution_.noalias() += alpha * direction_;
      residual_.noalias() -= alpha * product_;
      if (!solution_.allFinite() || !residual_.allFinite()) return false;
      if (residual_.squaredNorm() <= target) {
        termination_ = PcgTermination::Converged;
        return true;
      }
      if (!apply_preconditioner(residual_, preconditioned_) || !preconditioned_.allFinite())
        return false;
      const Scalar next_residual_preconditioned = residual_.dot(preconditioned_);
      if (!std::isfinite(next_residual_preconditioned) ||
          next_residual_preconditioned <= Scalar(0)) {
        return false;
      }
      const Scalar beta = next_residual_preconditioned / residual_preconditioned;
      direction_ = preconditioned_ + beta * direction_;
      residual_preconditioned = next_residual_preconditioned;
    }

    termination_ = PcgTermination::IterationLimit;
    return false;
  }

  [[nodiscard]] const VectorType& solution() const { return solution_; }

 private:
  struct IncompleteCholesky {
    struct Entry {
      uint32_t level = 0;
      Scalar value = Scalar(0);
    };

    bool Compute(const SparseMatrix<Scalar>& matrix, const LinearSolverOptions& options) {
      computed = false;
      const Index dims = matrix.rows();
      if (dims <= 0 || matrix.cols() != dims || !std::isfinite(options.initial_shift) ||
          options.initial_shift < 0.0 ||
          !std::isfinite(options.pcg_drop_tolerance) || options.pcg_drop_tolerance < 0.0) {
        return false;
      }

      std::vector<std::map<Index, Entry>> rows(static_cast<size_t>(dims));
      std::vector<std::vector<Index>> column_rows(static_cast<size_t>(dims));
      for (Index row = 0; row < dims; ++row) {
        for (Index col = 0; col <= row; ++col) {
          Scalar value = matrix.coeff(row, col);
          if (row == col) value += static_cast<Scalar>(options.initial_shift);
          if (row == col || value != Scalar(0)) {
            rows[static_cast<size_t>(row)].emplace(col, Entry{0, value});
            if (row > col) column_rows[static_cast<size_t>(col)].push_back(row);
          }
        }
      }

      if (options.pcg_fill_level > 0) {
        for (Index pivot = 0; pivot < dims; ++pivot) {
          const auto neighbors = column_rows[static_cast<size_t>(pivot)];
          for (size_t row_index = 0; row_index < neighbors.size(); ++row_index) {
            const Index row = neighbors[row_index];
            const uint32_t row_level = rows[static_cast<size_t>(row)].at(pivot).level;
            for (size_t col_index = 0; col_index < row_index; ++col_index) {
              const Index col = neighbors[col_index];
              const uint32_t col_level = rows[static_cast<size_t>(col)].at(pivot).level;
              if (row_level > options.pcg_fill_level ||
                  col_level >= options.pcg_fill_level ||
                  row_level > options.pcg_fill_level - col_level - 1) {
                continue;
              }
              const uint32_t level = row_level + col_level + 1;
              auto& row_entries = rows[static_cast<size_t>(row)];
              auto [entry, inserted] = row_entries.try_emplace(col, Entry{level, Scalar(0)});
              if (!inserted) {
                entry->second.level = std::min(entry->second.level, level);
              } else {
                auto& column = column_rows[static_cast<size_t>(col)];
                column.insert(std::lower_bound(column.begin(), column.end(), row), row);
              }
            }
          }
        }
      }

      std::vector<Scalar> diagonal_compensation(static_cast<size_t>(dims), Scalar(0));
      for (Index pivot = 0; pivot < dims; ++pivot) {
        auto& pivot_entries = rows[static_cast<size_t>(pivot)];
        auto diagonal = pivot_entries.find(pivot);
        if (diagonal == pivot_entries.end()) return false;
        const Scalar pivot_value = diagonal->second.value +
                                   diagonal_compensation[static_cast<size_t>(pivot)];
        if (!std::isfinite(pivot_value) || pivot_value <= Scalar(0)) return false;
        const Scalar root = std::sqrt(pivot_value);
        if (!std::isfinite(root) || root <= Scalar(0)) return false;
        diagonal->second.value = root;

        std::vector<std::pair<Index, Scalar>> active;
        for (const Index row : column_rows[static_cast<size_t>(pivot)]) {
          auto& entry = rows[static_cast<size_t>(row)].at(pivot);
          Scalar value = entry.value / root;
          if (options.pcg_preconditioner == PcgPreconditioner::ThresholdIncompleteCholesky) {
            const Scalar scale = std::sqrt(std::abs(matrix.coeff(row, row)));
            const Scalar threshold = static_cast<Scalar>(options.pcg_drop_tolerance) * scale;
            if (std::abs(value) < threshold) value = Scalar(0);
          }
          entry.value = value;
          if (value != Scalar(0)) active.emplace_back(row, value);
        }

        for (size_t row_index = 0; row_index < active.size(); ++row_index) {
          const auto [row, row_value] = active[row_index];
          for (size_t col_index = 0; col_index <= row_index; ++col_index) {
            const auto [col, col_value] = active[col_index];
            const Scalar product = row_value * col_value;
            if (row == col) {
              rows[static_cast<size_t>(row)].at(row).value -= product;
              continue;
            }
            auto& row_entries = rows[static_cast<size_t>(row)];
            const auto entry = row_entries.find(col);
            if (entry != row_entries.end()) {
              entry->second.value -= product;
            } else if (options.pcg_preconditioner ==
                       PcgPreconditioner::ModifiedIncompleteCholesky) {
              diagonal_compensation[static_cast<size_t>(row)] -= product;
              diagonal_compensation[static_cast<size_t>(col)] -= product;
            }
          }
        }
      }

      row_factors.assign(static_cast<size_t>(dims), {});
      column_factors.assign(static_cast<size_t>(dims), {});
      for (Index row = 0; row < dims; ++row) {
        for (const auto& [col, entry] : rows[static_cast<size_t>(row)]) {
          if (row != col && entry.value == Scalar(0)) continue;
          row_factors[static_cast<size_t>(row)].emplace_back(col, entry.value);
          if (row > col) column_factors[static_cast<size_t>(col)].emplace_back(row, entry.value);
        }
      }
      this->dims = dims;
      computed = true;
      return true;
    }

    bool Apply(const VectorType& rhs, VectorType& out) const {
      if (!computed || rhs.size() != dims || out.size() != dims) return false;
      out = rhs;
      for (Index row = 0; row < dims; ++row) {
        const auto& entries = row_factors[static_cast<size_t>(row)];
        Scalar value = out[row];
        for (const auto& [col, factor] : entries) {
          if (col >= row) break;
          value -= factor * out[col];
        }
        const Scalar diagonal = entries.back().second;
        if (!std::isfinite(diagonal) || diagonal <= Scalar(0)) return false;
        out[row] = value / diagonal;
      }
      for (Index row = dims; row-- > 0;) {
        Scalar value = out[row];
        for (const auto& [next_row, factor] : column_factors[static_cast<size_t>(row)])
          value -= factor * out[next_row];
        const Scalar diagonal = row_factors[static_cast<size_t>(row)].back().second;
        out[row] = value / diagonal;
      }
      return out.allFinite();
    }

    Index dims = 0;
    bool computed = false;
    std::vector<std::vector<std::pair<Index, Scalar>>> row_factors;
    std::vector<std::vector<std::pair<Index, Scalar>>> column_factors;
  };

  struct LocalFactor {
    std::vector<Index> indices;
    std::vector<Scalar> lower;
  };

  static bool ValidBlockLayout(const std::vector<int>& sizes, Index dims, Index num_reduced,
                               PcgPreconditioner preconditioner) {
    Index total = 0;
    for (const int size : sizes) {
      if (size <= 0 || total > dims - size) return false;
      total += size;
    }
    if (total != dims) return false;
    if (preconditioner == PcgPreconditioner::SchurJacobi)
      return num_reduced > 0 && !sizes.empty();
    if (preconditioner == PcgPreconditioner::BlockJacobi ||
        preconditioner == PcgPreconditioner::AdditiveSchwarz ||
        preconditioner == PcgPreconditioner::TwoLevelAdditiveSchwarz) {
      return !sizes.empty();
    }
    return true;
  }

  bool PreparePreconditioner(const LinearSolverOptions& options, const std::vector<int>& sizes,
                             Index num_reduced) {
    active_preconditioner_ = options.pcg_preconditioner;
    diagonal_inverse_.resize(matrix_.rows());
    for (Index i = 0; i < matrix_.rows(); ++i) {
      const Scalar diagonal = matrix_.coeff(i, i);
      if (!std::isfinite(diagonal) || diagonal <= Scalar(0)) return false;
      diagonal_inverse_[i] = Scalar(1) / diagonal;
    }

    switch (options.pcg_preconditioner) {
      case PcgPreconditioner::Diagonal:
        return true;
      case PcgPreconditioner::IncompleteCholesky:
      case PcgPreconditioner::ModifiedIncompleteCholesky:
      case PcgPreconditioner::ThresholdIncompleteCholesky:
        return incomplete_cholesky_.Compute(matrix_, options);
      case PcgPreconditioner::BlockJacobi:
        return BuildBlockJacobi(sizes);
      case PcgPreconditioner::SchurJacobi:
        return BuildSchurJacobi(sizes, num_reduced);
      case PcgPreconditioner::AdditiveSchwarz:
        return BuildAdditiveSchwarz(sizes);
      case PcgPreconditioner::TwoLevelAdditiveSchwarz:
        return BuildTwoLevelSchwarz(sizes);
      case PcgPreconditioner::UserProvided:
        return false;
    }
    return false;
  }

  static bool FactorDense(std::vector<Scalar>& lower, Index size,
                          const auto& coefficient) {
    if (size <= 0 || size > std::numeric_limits<Index>::max() / size) return false;
    DenseMatrix dense(size, size);
    for (Index row = 0; row < size; ++row) {
      for (Index col = 0; col < size; ++col) dense(row, col) = coefficient(row, col);
    }
    Eigen::LLT<DenseMatrix> factor(dense);
    if (factor.info() != Eigen::Success) return false;
    const DenseMatrix l = factor.matrixL();
    lower.resize(static_cast<size_t>(size * size));
    for (Index row = 0; row < size; ++row) {
      for (Index col = 0; col <= row; ++col) {
        lower[static_cast<size_t>(row * size + col)] = l(row, col);
      }
    }
    return true;
  }

  bool BuildBlockJacobi(const std::vector<int>& sizes) {
    block_factors_.clear();
    Index max_block_size = 0;
    Index offset = 0;
    for (const int block_size : sizes) {
      max_block_size = std::max(max_block_size, static_cast<Index>(block_size));
      LocalFactor factor;
      factor.indices.resize(static_cast<size_t>(block_size));
      std::iota(factor.indices.begin(), factor.indices.end(), offset);
      if (!FactorDense(factor.lower, block_size, [&](Index row, Index col) {
            return matrix_.coeff(offset + row, offset + col);
          })) {
        return false;
      }
      block_factors_.push_back(std::move(factor));
      offset += block_size;
    }
    local_vector_work_.resize(max_block_size);
    return true;
  }

  bool BuildSchurJacobi(const std::vector<int>& sizes, Index num_reduced) {
    if (!BuildBlockJacobi(sizes)) return false;
    schur_reduced_dims_ = num_reduced;
    return true;
  }

  bool BuildAdditiveSchwarz(const std::vector<int>& sizes) {
    return BuildSchwarz(sizes, false);
  }

  bool BuildTwoLevelSchwarz(const std::vector<int>& sizes) {
    return BuildSchwarz(sizes, true);
  }

  bool BuildSchwarz(const std::vector<int>& sizes, bool build_coarse) {
    local_factors_.clear();
    const size_t num_blocks = sizes.size();
    std::vector<Index> offsets(num_blocks + 1, 0);
    for (size_t block = 0; block < num_blocks; ++block) {
      offsets[block + 1] = offsets[block] + sizes[block];
    }

    std::vector<std::vector<size_t>> adjacency(num_blocks);
    for (size_t block = 0; block < num_blocks; ++block) adjacency[block].push_back(block);
    std::vector<size_t> scalar_block(static_cast<size_t>(matrix_.rows()));
    for (size_t block = 0; block < num_blocks; ++block) {
      std::fill(scalar_block.begin() + offsets[block], scalar_block.begin() + offsets[block + 1],
                block);
    }
    for (Index col = 0; col < matrix_.outerSize(); ++col) {
      for (typename SparseMatrix<Scalar>::InnerIterator entry(matrix_, col); entry; ++entry) {
        const size_t row_block = scalar_block[static_cast<size_t>(entry.row())];
        const size_t col_block = scalar_block[static_cast<size_t>(entry.col())];
        if (row_block == col_block) continue;
        adjacency[row_block].push_back(col_block);
        adjacency[col_block].push_back(row_block);
      }
    }
    for (auto& neighbors : adjacency) {
      std::sort(neighbors.begin(), neighbors.end());
      neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    }

    max_local_size_ = 0;
    for (const auto& neighbors : adjacency) {
      LocalFactor factor;
      for (const size_t block : neighbors) {
        for (Index index = offsets[block]; index < offsets[block + 1]; ++index)
          factor.indices.push_back(index);
      }
      const Index local_size = static_cast<Index>(factor.indices.size());
      max_local_size_ = std::max(max_local_size_, local_size);
      if (!FactorDense(factor.lower, local_size, [&](Index row, Index col) {
            return matrix_.coeff(factor.indices[static_cast<size_t>(row)],
                                 factor.indices[static_cast<size_t>(col)]);
          })) {
        return false;
      }
      local_factors_.push_back(std::move(factor));
    }
    local_vector_work_.resize(max_local_size_);
    if (build_coarse) return BuildCoarse(sizes, offsets, adjacency);
    return true;
  }

  bool BuildCoarse(const std::vector<int>& sizes, const std::vector<Index>& offsets,
                   const std::vector<std::vector<size_t>>& adjacency) {
    std::vector<bool> assigned(sizes.size(), false);
    coarse_map_.assign(static_cast<size_t>(matrix_.rows()), 0);
    Index coarse_dims = 0;
    for (size_t block = 0; block < sizes.size(); ++block) {
      if (assigned[block]) continue;
      size_t neighbor = sizes.size();
      for (const size_t candidate : adjacency[block]) {
        if (candidate != block && !assigned[candidate] && sizes[candidate] == sizes[block]) {
          neighbor = candidate;
          break;
        }
      }
      for (Index component = 0; component < sizes[block]; ++component) {
        coarse_map_[static_cast<size_t>(offsets[block] + component)] = coarse_dims + component;
        if (neighbor < sizes.size())
          coarse_map_[static_cast<size_t>(offsets[neighbor] + component)] = coarse_dims + component;
      }
      assigned[block] = true;
      if (neighbor < sizes.size()) assigned[neighbor] = true;
      coarse_dims += sizes[block];
    }
    if (coarse_dims >= matrix_.rows()) return false;

    std::vector<Eigen::Triplet<Scalar>> triplets;
    triplets.reserve(static_cast<size_t>(matrix_.nonZeros() + coarse_dims));
    for (Index i = 0; i < coarse_dims; ++i) triplets.emplace_back(i, i, Scalar(0));
    for (Index col = 0; col < matrix_.outerSize(); ++col) {
      for (typename SparseMatrix<Scalar>::InnerIterator entry(matrix_, col); entry; ++entry) {
        triplets.emplace_back(coarse_map_[static_cast<size_t>(entry.row())],
                              coarse_map_[static_cast<size_t>(entry.col())], entry.value());
      }
    }
    coarse_matrix_.resize(coarse_dims, coarse_dims);
    coarse_matrix_.setFromTriplets(triplets.begin(), triplets.end());
    coarse_matrix_.makeCompressed();
    coarse_factor_.compute(coarse_matrix_);
    return coarse_factor_.info() == Eigen::Success;
  }

  template <typename Derived>
  static bool ApplyFactor(const std::vector<Scalar>& lower, Index size,
                          Eigen::MatrixBase<Derived>& work) {
    if (size <= 0 || work.size() != size || lower.size() != static_cast<size_t>(size * size))
      return false;
    for (Index row = 0; row < size; ++row) {
      Scalar value = work[row];
      for (Index col = 0; col < row; ++col)
        value -= lower[static_cast<size_t>(row * size + col)] * work[col];
      const Scalar diagonal = lower[static_cast<size_t>(row * size + row)];
      if (!std::isfinite(diagonal) || diagonal <= Scalar(0)) return false;
      work[row] = value / diagonal;
    }
    for (Index row = size; row-- > 0;) {
      Scalar value = work[row];
      for (Index next = row + 1; next < size; ++next)
        value -= lower[static_cast<size_t>(next * size + row)] * work[next];
      work[row] = value / lower[static_cast<size_t>(row * size + row)];
    }
    return work.allFinite();
  }

  bool ApplyPreconditioner(const VectorType& rhs, VectorType& out) {
    out.setZero(rhs.size());
    switch (active_preconditioner_) {
      case PcgPreconditioner::Diagonal:
        out.array() = diagonal_inverse_.array() * rhs.array();
        return out.allFinite();
      case PcgPreconditioner::IncompleteCholesky:
      case PcgPreconditioner::ModifiedIncompleteCholesky:
      case PcgPreconditioner::ThresholdIncompleteCholesky:
        return incomplete_cholesky_.Apply(rhs, out);
      case PcgPreconditioner::BlockJacobi:
      case PcgPreconditioner::SchurJacobi:
        return ApplyLocalFactors(block_factors_, rhs, out);
      case PcgPreconditioner::AdditiveSchwarz:
        return ApplyLocalFactors(local_factors_, rhs, out);
      case PcgPreconditioner::TwoLevelAdditiveSchwarz:
        if (!ApplyLocalFactors(local_factors_, rhs, out)) return false;
        return ApplyCoarse(rhs, out);
      case PcgPreconditioner::UserProvided:
        return false;
    }
    return false;
  }

  bool ApplyLocalFactors(const std::vector<LocalFactor>& factors, const VectorType& rhs,
                        VectorType& out) {
    for (const auto& factor : factors) {
      const Index size = static_cast<Index>(factor.indices.size());
      if (size > local_vector_work_.size()) return false;
      auto work = local_vector_work_.head(size);
      for (Index i = 0; i < size; ++i) work[i] = rhs[factor.indices[static_cast<size_t>(i)]];
      if (!ApplyFactor(factor.lower, size, work)) return false;
      for (Index i = 0; i < size; ++i) out[factor.indices[static_cast<size_t>(i)]] += work[i];
    }
    return out.allFinite();
  }

  bool ApplyCoarse(const VectorType& rhs, VectorType& out) {
    if (coarse_map_.size() != static_cast<size_t>(rhs.size()) || coarse_matrix_.rows() == 0)
      return false;
    VectorType coarse_rhs = VectorType::Zero(coarse_matrix_.rows());
    for (Index i = 0; i < rhs.size(); ++i)
      coarse_rhs[coarse_map_[static_cast<size_t>(i)]] += rhs[i];
    const VectorType coarse_solution = coarse_factor_.solve(coarse_rhs);
    if (coarse_factor_.info() != Eigen::Success || !coarse_solution.allFinite()) return false;
    for (Index i = 0; i < rhs.size(); ++i)
      out[i] += coarse_solution[coarse_map_[static_cast<size_t>(i)]];
    return out.allFinite();
  }

  SparseMatrix<Scalar> matrix_;
  IncompleteCholesky incomplete_cholesky_;
  Eigen::SimplicialLDLT<SparseMatrix<Scalar>, Eigen::Upper> coarse_factor_;
  SparseMatrix<Scalar> coarse_matrix_;
  VectorType diagonal_inverse_;
  VectorType solution_;
  VectorType residual_;
  VectorType preconditioned_;
  VectorType direction_;
  VectorType product_;
  VectorType workspace_;
  std::vector<LocalFactor> block_factors_;
  std::vector<LocalFactor> local_factors_;
  std::vector<Index> coarse_map_;
  VectorType local_vector_work_;
  Index max_local_size_ = 0;
  Index schur_reduced_dims_ = 0;
  PcgPreconditioner active_preconditioner_ = PcgPreconditioner::Diagonal;
  PcgTermination termination_ = PcgTermination::Breakdown;
};

}  // namespace tinyopt
