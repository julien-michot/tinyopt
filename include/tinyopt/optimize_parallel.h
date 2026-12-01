// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <tinyopt/diff/auto_diff.h>
#include <tinyopt/diff/optimize_autodiff.h>
#include <tinyopt/optimize.h>
#include <tinyopt/parallel.h>

namespace tinyopt {

namespace detail {

template <typename X_t, typename FactorFunction>
struct IsAutoDiffFactor {
  using Scalar = typename traits::params_trait<X_t>::Scalar;
  static constexpr Index Dims = traits::params_trait<X_t>::Dims;
  using Hessian = typename CallableHessianType<FactorFunction, X_t, Vector<Scalar, Dynamic>>::Type;
  using Jet = diff::Jet<Scalar, Dims>;
  using XJet = typename autodiff_parameter_type<X_t, Jet>::type;
  static constexpr bool value =
      std::is_void_v<Hessian> &&
      !std::is_same_v<XJet, no_autodiff_parameter> &&
      std::is_invocable_v<const FactorFunction&, Index, const XJet&>;
};

template <typename Item>
constexpr bool IsSupportedParallelAutoDiffBlock() {
  using ItemType = std::decay_t<Item>;
  if constexpr (traits::is_robust_residual_v<ItemType>) {
    using RawType = typename ItemType::StorageT;
    if constexpr (traits::is_jet_type_v<RawType>) {
      return true;
    } else if constexpr (traits::is_matrix_or_array_v<RawType>) {
      return RawType::ColsAtCompileTime == 1 &&
             traits::is_jet_type_v<typename RawType::Scalar>;
    } else {
      return false;
    }
  } else if constexpr (traits::is_jet_type_v<ItemType>) {
    return true;
  } else if constexpr (traits::is_matrix_or_array_v<ItemType>) {
    return ItemType::ColsAtCompileTime == 1 &&
           traits::is_jet_type_v<typename ItemType::Scalar>;
  } else {
    return false;
  }
}

template <typename Residual>
constexpr bool IsSupportedParallelAutoDiffResidual() {
  using ResidualType = std::decay_t<Residual>;
  if constexpr (traits::is_tuple_v<ResidualType>) {
    return []<typename... Items>(std::tuple<Items...>*) {
      return (IsSupportedParallelAutoDiffBlock<Items>() && ...);
    }(static_cast<ResidualType*>(nullptr));
  } else {
    return IsSupportedParallelAutoDiffBlock<ResidualType>();
  }
}

template <typename FactorFunction, typename X_t, typename Gradient, typename Hessian>
Cost AccumulateAutoDiffFactor(Index index, const X_t& value, const FactorFunction& factor,
                              Gradient& gradient, Hessian& hessian) {
  using Scalar = typename traits::params_trait<X_t>::Scalar;
  constexpr Index Dims = traits::params_trait<X_t>::Dims;
  using Jet = diff::Jet<Scalar, Dims>;
  using Ptrait = traits::params_trait<X_t>;
  constexpr bool IsUserDefined =
      !std::is_floating_point_v<X_t> && !traits::is_matrix_or_array_v<X_t>;
  const Index dims = traits::DynDims(value);
  using XJet = typename autodiff_parameter_type<X_t, Jet>::type;
  using Residual = std::invoke_result_t<const FactorFunction&, Index, const XJet&>;
  static_assert(IsSupportedParallelAutoDiffResidual<Residual>(),
                "Autodiff parallel factors require scalar or column-vector residual blocks");

  auto x_jet = Ptrait::template cast<Jet>(value);
  if constexpr (IsUserDefined) {
    using PtraitJet = traits::params_trait<std::decay_t<decltype(x_jet)>>;
    auto dx_jet = Vector<Jet, Dims>::Zero(dims);
    for (Index i = 0; i < dims; ++i) {
      if constexpr (Dims == Dynamic) dx_jet[i].v = Vector<Scalar, Dynamic>::Zero(dims);
      dx_jet[i].v[i] = Scalar(1);
    }
    PtraitJet::plus_eq(x_jet, dx_jet);
  } else if constexpr (std::is_floating_point_v<X_t>) {
    x_jet.a = value;
    x_jet.v[0] = Scalar(1);
  } else {
    for (int c = 0; c < value.cols(); ++c) {
      for (int r = 0; r < value.rows(); ++r) {
        const Index i = r + c * value.rows();
        if constexpr (Dims == Dynamic) x_jet(r, c).v = Vector<Scalar, Dims>::Zero(dims);
        x_jet(r, c).v[i] = Scalar(1);
      }
    }
  }

  const auto residuals = factor(index, x_jet);
  if constexpr (traits::is_tuple_v<decltype(residuals)>) {
    Cost total;
    std::apply(
        [&](auto&&... items) {
          ((total += AccumulateAutoDiffResidualItem<true, X_t>(items, dims, gradient, hessian)),
           ...);
        },
        residuals);
    return total;
  } else {
    return AccumulateAutoDiffResidualItem<true, X_t>(residuals, dims, gradient, hessian);
  }
}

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
#if defined(TINYOPT_DISABLE_AUTODIFF)
  static_assert(!detail::IsAutoDiffFactor<X_t, FactorFunction>::value,
                "Autodiff OptimizeParallel factors require autodiff to be enabled");
#endif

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
        for (Index i = 0; i < factor_count_; ++i) {
          if constexpr (detail::IsAutoDiffFactor<X_t, FactorFunction>::value) {
            total += detail::AccumulateAutoDiffFactor(i, value, factor_, gradient, hessian);
          } else {
            total += factor_(i, value, gradient, hessian);
          }
        }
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
                                if constexpr (detail::IsAutoDiffFactor<X_t, FactorFunction>::value) {
                                  costs_[thread] += detail::AccumulateAutoDiffFactor(
                                      static_cast<Index>(i), value, factor_, gradients_[thread],
                                      hessians_[thread]);
                                } else {
                                  costs_[thread] += factor_(static_cast<Index>(i), value,
                                                            gradients_[thread], hessians_[thread]);
                                }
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
