// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <tinyopt/optimize.h>
#include <tinyopt/parallel.h>

namespace tinyopt {

namespace detail {

template <typename Hessian, size_t PairIndex>
void AddBlockSparsePair(Hessian& target, const Hessian& source) {
  constexpr auto pair = internal::KToPair<Hessian::kNumBlockTypes>(PairIndex);
  constexpr int Rows = Hessian::kBlockSizes[pair.first];
  constexpr int Cols = Hessian::kBlockSizes[pair.second];
  const auto& source_blocks = source.template blocks<Rows, Cols>();
  const auto& source_indices = source.template block_indices<Rows, Cols>();
  for (size_t i = 0; i < source_blocks.size(); ++i) {
    const auto& index = source_indices[i];
    const int target_index = target.template block_index<Rows, Cols>(index.row, index.col);
    if (target_index >= 0) {
      target.template blocks<Rows, Cols>()[static_cast<size_t>(target_index)] += source_blocks[i];
    } else {
      target.template block<Rows, Cols>(index.row, index.col) = source_blocks[i];
    }
  }
}

template <typename Hessian, size_t... PairIndices>
void AddStaticBlockSparse(Hessian& target, const Hessian& source,
                          std::index_sequence<PairIndices...>) {
  (AddBlockSparsePair<Hessian, PairIndices>(target, source), ...);
}

template <typename Hessian>
void AddHessian(Hessian& target, const Hessian& source) {
  if constexpr (traits::is_sparse_matrix_v<Hessian>) {
    target += source;
  } else if constexpr (traits::is_block_sparse_matrix_v<Hessian>) {
    if constexpr (requires { Hessian::kNumPairs; }) {
      AddStaticBlockSparse(target, source,
                           std::make_index_sequence<Hessian::kNumPairs>{});
    } else {
      if (source.block_sizes().empty()) return;
      if (target.block_sizes().empty()) {
        target = source;
        return;
      }
      if (target.block_sizes() != source.block_sizes() ||
          target.block_counts() != source.block_counts()) {
        throw std::invalid_argument(
            "Parallel OptimizeParallel block-sparse Hessian layouts must match");
      }
      target.toSparse() += source.toSparse();
    }
  } else {
    target += source;
  }
}

}  // namespace detail

/// Optimize independently accumulated factors using per-thread normal-equation buffers.
template <typename X_t, typename FactorFunction>
inline Summary OptimizeParallel(X_t& x, Index num_factors, const FactorFunction& factor,
                               const Options& options = {}) {
  if (num_factors <= 0) throw std::invalid_argument("num_factors must be positive");

  using Scalar = typename traits::params_trait<X_t>::Scalar;
  constexpr Index Dims = traits::params_trait<X_t>::Dims;
  using ExplicitHessian =
      typename detail::CallableHessianType<FactorFunction, X_t, Vector<Scalar, Dynamic>>::Type;
  constexpr bool sparse_hessian =
      !std::is_void_v<ExplicitHessian> &&
      (traits::is_sparse_matrix_v<ExplicitHessian> ||
       traits::is_block_sparse_matrix_v<ExplicitHessian>);
  using Hessian =
      std::conditional_t<sparse_hessian, ExplicitHessian, Matrix<Scalar, Dims, Dims>>;
  using Gradient = std::conditional_t<sparse_hessian, Vector<Scalar, Dynamic>,
                                      Vector<Scalar, Dims>>;

  class FactorAccumulator {
   public:
    FactorAccumulator(const FactorFunction& factor_function, Index factor_count, Index dims,
                      const Options& options)
        : factor_(factor_function),
          factor_count_(factor_count),
          num_threads_(options.num_threads),
          worker_count_(factor_count >= 16 ? parallel::ThreadCount(options.num_threads) : 1) {
      if (worker_count_ <= 1) return;
      gradients_.resize(static_cast<std::size_t>(worker_count_));
      hessians_.resize(static_cast<std::size_t>(worker_count_));
      costs_.resize(static_cast<std::size_t>(worker_count_));
      errors_.resize(static_cast<std::size_t>(worker_count_));
      for (int i = 0; i < worker_count_; ++i) {
        gradients_[static_cast<std::size_t>(i)].resize(dims);
        if constexpr (traits::is_sparse_matrix_v<Hessian>) {
          hessians_[static_cast<std::size_t>(i)].resize(dims, dims);
        } else if constexpr (!traits::is_block_sparse_matrix_v<Hessian>) {
          hessians_[static_cast<std::size_t>(i)].resize(dims, dims);
        }
      }
    }

    Cost operator()(const X_t& value, Gradient& gradient, Hessian& hessian) const {
      if (worker_count_ <= 1) {
        Cost total;
        for (Index i = 0; i < factor_count_; ++i) total += factor_(i, value, gradient, hessian);
        return total;
      }

      for (int i = 0; i < worker_count_; ++i) {
        gradients_[static_cast<std::size_t>(i)].setZero();
        hessians_[static_cast<std::size_t>(i)].setZero();
        costs_[static_cast<std::size_t>(i)] = Cost{};
        errors_[static_cast<std::size_t>(i)] = nullptr;
      }
      if constexpr (traits::is_block_sparse_matrix_v<Hessian> &&
                    !requires { Hessian::kNumPairs; }) {
        if (!hessian.block_sizes().empty()) {
          for (auto& local_hessian : hessians_) {
            if (local_hessian.block_sizes() != hessian.block_sizes() ||
                local_hessian.block_counts() != hessian.block_counts()) {
              local_hessian = hessian;
              local_hessian.setZero();
            }
          }
        }
      }
      parallel::ParallelFor(static_cast<std::size_t>(factor_count_), 16, num_threads_,
                            [&](std::size_t i, int thread_id) {
                              const auto thread = static_cast<std::size_t>(thread_id);
                              if (errors_[thread] != nullptr) return;
                              try {
                                costs_[thread] += factor_(static_cast<Index>(i), value,
                                                          gradients_[thread], hessians_[thread]);
                              } catch (...) {
                                errors_[thread] = std::current_exception();
                              }
                            });

      for (const auto& error : errors_) {
        if (error != nullptr) std::rethrow_exception(error);
      }

      Cost total;
      for (int i = 0; i < worker_count_; ++i) {
        const auto thread = static_cast<std::size_t>(i);
        gradient += gradients_[thread];
        detail::AddHessian(hessian, hessians_[thread]);
        total += costs_[thread];
      }
      return total;
    }

   private:
    const FactorFunction& factor_;
    Index factor_count_;
    std::uint16_t num_threads_;
    int worker_count_;
    mutable std::vector<Gradient> gradients_;
    mutable std::vector<Hessian> hessians_;
    mutable std::vector<Cost> costs_;
    mutable std::vector<std::exception_ptr> errors_;
  };

  FactorAccumulator accumulator(factor, num_factors, traits::DynDims(x), options);
  return Optimize(x, accumulator, options);
}

}  // namespace tinyopt
