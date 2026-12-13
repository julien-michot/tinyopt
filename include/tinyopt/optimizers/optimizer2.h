// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <concepts>
#include <functional>
#include <type_traits>

#include <tinyopt/covariance.h>
#include <tinyopt/math/block_sparse.h>
#include <tinyopt/math/matrix_conversion.h>
#include <tinyopt/math/solvers/block_sparse.h>
#include <tinyopt/math/solvers/block_tridiag.h>
#include <tinyopt/math/solvers/dense.h>
#include <tinyopt/math/solvers/sparse.h>
#include <tinyopt/optimizers/optimizer.h>

namespace tinyopt {

template <typename Derived, typename Hessian_t>
class Optimizer2Base
    : public OptimizerCore<Derived, typename traits::params_trait<Hessian_t>::Scalar,
                           SQRT(traits::params_trait<Hessian_t>::Dims), false, true> {
  template <typename, typename, Index, bool, bool>
  friend class OptimizerCore;

 public:
  using Scalar = typename traits::params_trait<Hessian_t>::Scalar;
  static constexpr Index Dims = SQRT(traits::params_trait<Hessian_t>::Dims);
  using Grad_t = Vector<Scalar, Dims>;
  using H_t = Hessian_t;
  using Options = tinyopt::Options;
  using Base = OptimizerCore<Derived, Scalar, Dims, false, true>;

  using Solver_t = std::conditional_t<
      traits::is_block_tridiag_matrix_v<H_t>, BlockTridiagLinearSolvers<H_t>,
      std::conditional_t<traits::is_block_sparse_matrix_v<H_t>, BlockSparseLinearSolvers<H_t>,
                         std::conditional_t<traits::is_sparse_matrix_v<H_t>,
                                            SparseLinearSolvers<H_t>, DenseLinearSolvers<H_t>>>>;
  mutable Solver_t solver_;

  explicit Optimizer2Base(const Options &options) : Base(options), solver_(MakeSolver(options)) {
    if constexpr (requires(Solver_t &solver) { solver.set_num_threads(options.num_threads); }) {
      solver_.set_num_threads(options.num_threads);
    }
  }
  virtual ~Optimizer2Base() = default;
  Optimizer2Base(const Optimizer2Base &) = default;
  Optimizer2Base &operator=(const Optimizer2Base &) = default;
  Optimizer2Base(Optimizer2Base &&) = default;
  Optimizer2Base &operator=(Optimizer2Base &&) = default;

  void InitWith(const Grad_t &gradient, const H_t &hessian) {
    this->dims_ = gradient.size();
    grad_ = gradient;
    H_ = hessian;
    if (!solver_.Analyze(H_, num_reduced_)) {
      throw std::invalid_argument("Invalid Hessian pattern or reduced dimension");
    }
  }

  void reset() {
    clear();
    matrix_free_ = false;
    matrix_free_hessian_vector_ = {};
    matrix_free_preconditioner_ = {};
    use_fixed_permutation_ = false;
    this->clearReduced();
    solver_.reset();
    ResetStrategy();
  }

  template <int D = Dims, std::enable_if_t<D == Dynamic, int> = 0>
  bool resize(int dims) {
    if (dims <= 0) throw std::invalid_argument("Dimensions must be positive");
    this->dims_ = dims;
    InitFixedPermutation(dims);
    solver_.resize(dims, num_reduced_);
    if (grad_.rows() == dims && H_.rows() == dims) return false;
    grad_.resize(dims);
    if constexpr (traits::is_block_sparse_matrix_v<H_t>)
      H_.clear();
    else if constexpr (traits::is_block_tridiag_matrix_v<H_t>)
      H_.resizeFromTotalDims(dims);
    else
      H_.resize(dims, dims);
    ResizeStrategy(dims);
    return true;
  }

  template <int D = Dims, std::enable_if_t<D != Dynamic, int> = 0>
  bool resize(int dims = Dims) {
    if (dims != Dims) throw std::invalid_argument("Static and dynamic dimensions must match");
    if constexpr (traits::is_sparse_matrix_v<H_t>) {
      grad_.resize(dims);
      H_.resize(dims, dims);
      ResizeStrategy(dims);
      solver_.resize(dims, num_reduced_);
      return true;
    }
    return false;
  }

  void clear() {
    grad_.setZero();
    H_.setZero();
    grad_squared_norm_ = 0;
    grad_max_norm_ = 0;
  }

  /// Hook called before optimization loop to initialize fixed permutations if needed
  void InitOptimization(Index dims) { InitFixedPermutation(dims); }

  void AnalyzeOptimization() {
    if (matrix_free_) return;
    if (!solver_.Analyze(H_, num_reduced_)) {
      throw std::invalid_argument("Invalid Hessian pattern or reduced dimension");
    }
  }

  template <typename X_t>
  bool ResizeIfNeeded(const X_t &x) {
    if constexpr ((traits::is_sparse_matrix_v<H_t> || traits::is_block_sparse_matrix_v<H_t>) &&
                  traits::has_reduced_v<X_t>) {
      const auto r = traits::reduced(x);
      if (r.first == 0 && r.second >= 0) {
        num_reduced_ = r.second;
      }
    }
    if constexpr (Dims == Dynamic) {
      const Index dims = traits::params_trait<X_t>::dims(x);
      if (grad_.rows() != dims) return resize(dims);
    }
    return false;
  }

  template <typename X_t, typename AccFunc>
  Scalar Evaluate(const X_t &x, const AccFunc &acc, bool save) {
    Cost value;
    if constexpr (std::is_invocable_v<const AccFunc &, const X_t &, std::nullptr_t,
                                      std::nullptr_t>) {
      std::nullptr_t null_gradient;
      std::nullptr_t null_hessian;
      value = acc(x, null_gradient, null_hessian);
    } else if constexpr (std::is_invocable_v<const AccFunc &, const X_t &>) {
      value = acc(x);
    } else if constexpr (std::is_invocable_v<const AccFunc &, const X_t &, std::nullptr_t &,
                                             H_t &>) {
      std::nullptr_t null_gradient;
      H_t null_hessian;
      value = acc(x, null_gradient, null_hessian);
    } else {
      Grad_t temporary_gradient = Grad_t::Zero(grad_.size());
      H_t temporary_hessian;
      value = acc(x, temporary_gradient, temporary_hessian);
    }
    NormalizeCost(value);
    if (save) cost_ = value;
    return value.cost;
  }

  template <typename X_t, typename AccFunc>
  Scalar EvaluateAt(X_t &x, const Vector<Scalar, Dims> &dx, const AccFunc &acc) {
    using ptrait = traits::params_trait<X_t>;
    ptrait::plus_eq(x, dx);
    Cost value = Evaluate(x, acc, false);
    ptrait::plus_eq(x, (-dx).eval());
    return value.cost;
  }

  template <typename X_t, typename AccFunc>
  bool Accumulate(const X_t &x, const AccFunc &acc) {
    if constexpr (requires(const AccFunc &function, const X_t &value, const Grad_t &direction,
                           Grad_t &output) {
                    { function.hessian_vector(value, direction, output) } ->
                        std::convertible_to<bool>;
                    { function.hessian_diagonal(value, output) } -> std::convertible_to<bool>;
                  }) {
      if (this->options_.solver_type == Options::Solver::LevenbergMarquardt &&
          this->options_.linear.method == LinearSolverMethod::Pcg) {
        if (this->hasFixed() || this->hasReduced()) return false;
        const auto preconditioner = this->options_.linear.pcg_preconditioner;
        if (preconditioner != PcgPreconditioner::Diagonal &&
            preconditioner != PcgPreconditioner::UserProvided) {
          return false;
        }
        return AccumulateMatrixFree(x, acc);
      }
    }
    if constexpr (std::is_invocable_v<const AccFunc &, const X_t &, Grad_t &, H_t &>) {
      matrix_free_ = false;
      matrix_free_hessian_vector_ = {};
      matrix_free_preconditioner_ = {};
      cost_ = acc(x, grad_, H_);
      NormalizeCost(cost_);
      return cost_.isValid();
    }
    return false;
  }

  [[nodiscard]] bool UsesMatrixFreeSystem() const { return matrix_free_; }
  [[nodiscard]] const Grad_t &MatrixFreeDiagonal() const { return hessian_diagonal_; }

  template <typename DerivedDirection, typename DerivedOutput>
  bool ApplyMatrixFreeHessianVector(const MatrixBase<DerivedDirection> &direction,
                                    MatrixBase<DerivedOutput> &output) const {
    if constexpr (std::is_same_v<DerivedDirection, Grad_t> &&
                  std::is_same_v<DerivedOutput, Grad_t>) {
      return matrix_free_hessian_vector_ &&
             matrix_free_hessian_vector_(direction.derived(), output.derived());
    } else {
      Grad_t typed_direction = direction;
      Grad_t typed_output = Grad_t::Zero(direction.size());
      if (!matrix_free_hessian_vector_ ||
          !matrix_free_hessian_vector_(typed_direction, typed_output)) {
        return false;
      }
      output.derived() = typed_output;
      return true;
    }
  }

  template <typename DerivedRhs, typename DerivedOutput>
  bool ApplyMatrixFreePreconditioner(const MatrixBase<DerivedRhs> &rhs,
                                     MatrixBase<DerivedOutput> &output) const {
    if constexpr (std::is_same_v<DerivedRhs, Grad_t> && std::is_same_v<DerivedOutput, Grad_t>) {
      return matrix_free_preconditioner_ &&
             matrix_free_preconditioner_(rhs.derived(), output.derived());
    } else {
      Grad_t typed_rhs = rhs;
      Grad_t typed_output = Grad_t::Zero(rhs.size());
      if (!matrix_free_preconditioner_ ||
          !matrix_free_preconditioner_(typed_rhs, typed_output)) {
        return false;
      }
      output.derived() = typed_output;
      return true;
    }
  }

  template <typename ApplyOperator, typename ApplyPreconditioner>
  std::optional<Grad_t> SolveMatrixFreePCG(const Grad_t &rhs, ApplyOperator &&apply_operator,
                                           ApplyPreconditioner &&apply_preconditioner) const {
    if constexpr (requires(Solver_t &solver) {
                    solver.SolveOperator(rhs, apply_operator, apply_preconditioner);
                    solver.pcg_solution();
                  }) {
      if (!solver_.SolveOperator(rhs, apply_operator, apply_preconditioner)) return std::nullopt;
      return Grad_t(solver_.pcg_solution());
    }
    return std::nullopt;
  }

  template <typename X_t, typename AccFunc>
  bool Build(const X_t &x, const AccFunc &acc, bool resize_and_clear = true) {
    return BuildInternal(x, acc, resize_and_clear, false);
  }

 private:
  template <typename X_t, typename AccFunc>
  bool BuildInternal(const X_t &x, const AccFunc &acc, bool resize_and_clear,
                     bool defer_finalization) {
    if (ShouldRebuildLinearSystem()) {
      if (resize_and_clear) {
        ResizeIfNeeded(x);
        clear();
      }
      if (!Accumulate(x, acc)) return false;
      this->Clamp(grad_, this->options_.opt.grad_clipping);
      grad_squared_norm_ = grad_.squaredNorm();
      grad_max_norm_ = grad_.template lpNorm<Eigen::Infinity>();
      if (this->options_.hessian.check_min_H_diag > 0) {
        const Grad_t diagonal = matrix_free_ ? hessian_diagonal_ : Grad_t(H_.diagonal());
        if ((diagonal.cwiseAbs().array() < this->options_.hessian.check_min_H_diag).any())
          return false;
      }
      if constexpr (!traits::is_block_sparse_matrix_v<H_t> &&
                    !traits::is_block_tridiag_matrix_v<H_t>) {
        if (!this->options_.hessian.H_is_full && RequiresFullMatrix(this->options_.linear.method))
          CompleteSymmetricMatrix(H_);
      }
      ApplyJacobiScaling();
      if (!defer_finalization && !matrix_free_) ApplyDamping();
      UpdateTrustRegion(cost_.cost);
      if (!defer_finalization && !matrix_free_) ApplyFixedStates();

      if constexpr ((traits::is_sparse_matrix_v<H_t> || traits::is_block_sparse_matrix_v<H_t> ||
                     traits::is_block_tridiag_matrix_v<H_t>) &&
                    traits::has_reduced_v<X_t>) {
        const auto r = traits::reduced(x);
        if (r.first != 0 || r.second > H_.rows() || r.second < 0) {
          throw std::runtime_error(
              "tinyopt::Optimizer2Base::Build() does not support reduced parameters that are not "
              "at "
              "the beginning of the parameter vector (or inconsistent with Hessian size)");
        }
        setReduced(r.second);
      } else {
        clearReduced();
      }
    } else {
      Evaluate(x, acc, true);
      if (!cost_.isValid()) return false;
      if (!defer_finalization && !matrix_free_) ApplyDamping();
      UpdateTrustRegion(cost_.cost);
      if (!defer_finalization && !matrix_free_) ApplyFixedStates();
      if constexpr ((traits::is_sparse_matrix_v<H_t> || traits::is_block_sparse_matrix_v<H_t>) &&
                    traits::has_reduced_v<X_t>) {
        setReduced(traits::reduced(x).second);
      }
    }
    return true;
  }

  void FinalizeBuild() {
    if (!matrix_free_) {
      static_cast<Derived &>(*this).ApplyDamping();
      ApplyFixedStates();
    }
  }

 public:
  bool shouldUseFixedPermutation(Index dims, Index num_fixed) const {
    if constexpr (Dims != Dynamic) return false;
    if constexpr (traits::is_sparse_matrix_v<H_t> || traits::is_block_sparse_matrix_v<H_t>) {
      return false;
    }
    if (this->options_.opt.active_set_ratio <= 0.0f || dims <= 0) return false;
    return (static_cast<float>(num_fixed) / static_cast<float>(dims)) >=
           this->options_.opt.active_set_ratio;
  }

  void InitFixedPermutation(Index dims) {
    if constexpr (traits::is_block_sparse_matrix_v<H_t> || traits::is_sparse_matrix_v<H_t>) {
      use_fixed_permutation_ = false;
      return;
    } else if constexpr (Dims !=
                         Dynamic) {  // Fixed size case -> we'll zero out the gradient instead
      use_fixed_permutation_ = false;
      return;
    } else if (!this->hasFixed()) {  // No fixed parameters, no need to permute
      use_fixed_permutation_ = false;
      return;
    } else if (this->hasReduced()) {  // Reduced systems will not use the permutation method
      use_fixed_permutation_ = false;
      return;
    } else if (!shouldUseFixedPermutation(dims, this->numFixed())) {
      use_fixed_permutation_ = false;
      return;
    } else {
      // Perform permutation of the free parameters to put them first
      use_fixed_permutation_ = true;

      const Index num_fixed = this->numFixed();
      free_dims_ = dims - num_fixed;

      std::vector<bool> is_fixed(dims, false);
      for (auto idx : this->fixed_indices_) {
        if (idx >= 0 && idx < dims) {
          is_fixed[idx] = true;
        }
      }
      static_assert(Dims == Dynamic, "Permutation is only supported for dynamic-sized systems");
      perm_.resize(dims);
      Index free_idx = 0;
      Index fix_idx = free_dims_;
      for (Index i = 0; i < dims; ++i) {
        if (is_fixed[i]) {
          perm_.indices()[fix_idx++] = static_cast<int>(i);
        } else {
          perm_.indices()[free_idx++] = static_cast<int>(i);
        }
      }
    }
  }

  void ApplyFixedStates() {
    if (!this->hasFixed()) {
      return;
    }

    const Index dims = H_.rows();
    if (use_fixed_permutation_) {
      if constexpr (Dims == Dynamic) {
        for (auto idx : this->fixed_indices_) {
          if (idx >= 0 && idx < dims) {
            grad_(idx) = Scalar(0);
          }
        }
      } else {  // Fixed size
        for (Index idx = 0; idx < Dims; ++idx) {
          if (this->fixed_indices_[idx] && idx < dims) {
            grad_(idx) = Scalar(0);
          }
        }
      }
      return;
    }

    if constexpr (traits::is_block_sparse_matrix_v<H_t>) {
      const auto fixed_indices = this->getFixedIndices();
      H_.applyFixedIndices(fixed_indices);
      for (const auto idx : fixed_indices) {
        if (idx >= 0 && idx < dims) grad_(idx) = Scalar(0);
      }
    } else if constexpr (traits::is_block_tridiag_matrix_v<H_t>) {
      const auto fixed_indices = this->getFixedIndices();
      for (const auto idx : fixed_indices) {
        if (idx >= 0 && idx < dims) {
          const Index b = idx / H_.block_size();
          const Index local = idx % H_.block_size();
          H_.diagonal(b).row(local).setZero();
          H_.diagonal(b).col(local).setZero();
          H_.diagonal(b)(local, local) = Scalar(1);
          if (b > 0) {
            H_.off_diagonal(b - 1).col(local).setZero();
          }
          if (b < H_.num_blocks() - 1) {
            H_.off_diagonal(b).row(local).setZero();
          }
          grad_(idx) = Scalar(0);
        }
      }
    } else if constexpr (traits::is_sparse_matrix_v<H_t>) {
      const auto fixed_indices = this->getFixedIndices();
      std::vector<bool> is_fixed(dims, false);
      for (auto idx : fixed_indices) {
        if (idx >= 0 && idx < dims) {
          is_fixed[idx] = true;
          grad_(idx) = Scalar(0);
        }
      }

      for (Index k = 0; k < H_.outerSize(); ++k) {
        for (typename H_t::InnerIterator it(H_, k); it; ++it) {
          const Index r = it.row();
          const Index c = it.col();
          if (is_fixed[r] || is_fixed[c]) {
            it.valueRef() = (r == c) ? Scalar(1) : Scalar(0);
          }
        }
      }
      for (auto idx : fixed_indices) {
        if (idx >= 0 && idx < dims) {
          H_.coeffRef(idx, idx) = Scalar(1);
        }
      }
    } else {  // Dense
      if constexpr (Dims == Dynamic) {
        for (auto idx : this->fixed_indices_) {
          if (idx >= 0 && idx < dims) {
            H_.row(idx).setZero();
            H_.col(idx).setZero();
            H_(idx, idx) = Scalar(1);
            grad_(idx) = Scalar(0);
          }
        }
      } else {
        for (Index idx = 0; idx < Dims; ++idx) {
          if (this->fixed_indices_[idx] && idx < dims) {
            H_.row(idx).setZero();
            H_.col(idx).setZero();
            H_(idx, idx) = Scalar(1);
            grad_(idx) = Scalar(0);
          }
        }
      }
    }
  }

  std::optional<Grad_t> ConstrainStep(const Grad_t &candidate, const Grad_t &lower,
                                      const Grad_t &upper) {
    if constexpr (Dims != Dynamic) {
      return this->ClampToBounds(candidate);
    } else {
    Index num_violations = 0;
    for (Index i = 0; i < candidate.size(); ++i) {
      if (this->isConfiguredFixed(i)) continue;
      if (candidate[i] < lower[i] || candidate[i] > upper[i]) {
        ++num_violations;
      }
    }
    if (num_violations == 0) return candidate;

    const Scalar ratio = static_cast<Scalar>(num_violations) / candidate.size();
    if (this->options_.opt.active_set_ratio <= 0.0f ||
        ratio < static_cast<Scalar>(this->options_.opt.active_set_ratio)) {
      return this->ClampToBounds(candidate);
    }

    Grad_t active_system_step = Grad_t::Zero(candidate.size());
    for (Index i = 0; i < candidate.size(); ++i) {
      if (!this->isConfiguredFixed(i) &&
          (candidate[i] < lower[i] || candidate[i] > upper[i])) {
        active_system_step[i] = std::clamp(candidate[i], lower[i], upper[i]);
      }
    }

    ToSolverCoordinatesInPlace(active_system_step);
    const Grad_t original_gradient = grad_;
    const Scalar original_gradient_squared_norm = grad_squared_norm_;
    const Scalar original_gradient_max_norm = grad_max_norm_;
    Grad_t active_hessian_product = (H_ * active_system_step).eval();

    this->SetBoundFixedStates(candidate, lower, upper);
    InitFixedPermutation(dims());
    grad_.noalias() += active_hessian_product;
    ApplyFixedStates();

    force_rebuild_next_ = true;
    RebuildStrategy(true);
    auto maybe_free_step = static_cast<Derived &>(*this).Solve();
    grad_ = original_gradient;
    grad_squared_norm_ = original_gradient_squared_norm;
    grad_max_norm_ = original_gradient_max_norm;
    if (!maybe_free_step) return std::nullopt;

    Grad_t &result = *maybe_free_step;
    for (Index i = 0; i < result.size(); ++i) {
      if (this->isBoundActive(i))
        result[i] = std::clamp(candidate[i], lower[i], upper[i]);
      else if (this->isConfiguredFixed(i)) result[i] = Scalar(0);
      else result[i] = std::clamp(result[i], lower[i], upper[i]);
    }

    Grad_t free_system_step = result;
    ToSolverCoordinatesInPlace(free_system_step);
    free_system_step -= active_system_step;
    const Scalar active_prediction =
        -original_gradient.dot(active_system_step) -
        Scalar(0.5) * active_system_step.dot(active_hessian_product);
    const Scalar adjusted_gradient_dot_free =
        original_gradient.dot(free_system_step) + active_hessian_product.dot(free_system_step);
    active_hessian_product.noalias() = H_ * free_system_step;
    const Scalar predicted_reduction = active_prediction - adjusted_gradient_dot_free -
                                       Scalar(0.5) * free_system_step.dot(active_hessian_product);
    static_cast<Derived &>(*this).SetBoundedPrediction(
        std::max(Scalar(0), predicted_reduction));
    return maybe_free_step;
    }
  }

  virtual std::optional<Grad_t> Solve() const = 0;
  virtual void GoodStep(Scalar) = 0;
  virtual void BadStep(Scalar = 0) = 0;

  void FailedStep() { BadStep(); }
  virtual void ApplyDamping() {}
  virtual void Rebuild(bool rebuild) {
    RebuildStrategy(rebuild || force_rebuild_next_);
    force_rebuild_next_ = false;
  }
  virtual std::string stateAsString() const { return {}; }
  Index dims() const { return grad_.size() > 0 ? grad_.size() : this->dims_; }
  const Cost &cost() const { return cost_; }
  const Grad_t &Gradient() const { return grad_; }
  Grad_t &Gradient() { return grad_; }
  Scalar GradientSquaredNorm() const { return grad_squared_norm_; }
  Scalar GradientMaxNorm() const { return grad_max_norm_; }
  virtual Scalar PredictedReduction() const { return 0; }
  virtual void SetBoundedPrediction(Scalar) {}
  const H_t &H() const { return H_; }
  H_t &H() { return H_; }
  [[nodiscard]] bool useFixedPermutation() const { return use_fixed_permutation_; }
  [[nodiscard]] bool hasReduced() const { return num_reduced_ > 0; }
  [[nodiscard]] Index numReduced() const { return num_reduced_; }
  void setReduced(Index n) {
    if (num_reduced_ == n) return;
    num_reduced_ = n;
    solver_.reset();
    if constexpr (traits::is_sparse_matrix_v<H_t> || traits::is_block_sparse_matrix_v<H_t>) {
      if (H_.rows() > 0 && !solver_.Analyze(H_, num_reduced_)) {
        throw std::invalid_argument("Invalid Hessian pattern or reduced dimension");
      }
    }
  }
  void clearReduced() {
    if (num_reduced_ == 0) return;
    num_reduced_ = 0;
    solver_.reset();
  }

  H_t Hessian() const {
    H_t hessian = H_;
    RestoreHessian(hessian);
    return hessian;
  }

  std::optional<H_t> Covariance(const CovarianceOptions &options = {}) const {
    const H_t hessian = Hessian();
    auto cov = solver_.Inverse(hessian);
    if (!cov) return std::nullopt;

    if (options.scale_by_residual_variance && this->cost_.num_resisuals > this->dims_) {
      const Scalar dof = static_cast<Scalar>(this->cost_.num_resisuals - this->dims_);
      const Scalar s2 = static_cast<Scalar>(this->cost_.cost) / dof;
      ScaleMatrix(*cov, s2);
    }

    if (options.zero_fixed_variances && this->hasFixed()) {
      ApplyFixedVariancesZero(*cov);
    }
    return cov;
  }

  auto SchurCovariance(const CovarianceOptions &options = {}) const
    requires(traits::is_block_sparse_matrix_v<H_t>)
  {
    const H_t hessian = Hessian();
    if (!solver_.IsAnalyzed() || !solver_.ldlt().matchesStructure(hessian)) {
      solver_.Analyze(hessian, num_reduced_);
    }
    solver_.Compute(hessian);
    Scalar scale = Scalar(1);
    if (options.scale_by_residual_variance && this->cost_.num_resisuals > this->dims_) {
      const Scalar dof = static_cast<Scalar>(this->cost_.num_resisuals - this->dims_);
      scale = static_cast<Scalar>(this->cost_.cost) / dof;
    }
    return tinyopt::SchurCovariance<Scalar, Solver_t, H_t>(solver_, hessian, num_reduced_, options,
                                                           scale);
  }

  auto BlockCovariance(Index i, Index j) const {
    if constexpr (traits::is_block_tridiag_matrix_v<H_t>) {
      const H_t hessian = Hessian();
      if (!solver_.IsAnalyzed()) solver_.Analyze(hessian, num_reduced_);
      solver_.Compute(hessian);
      return solver_.BlockCovariance(i, j);
    } else {
      const auto cov = Covariance();
      if (!cov) return std::optional<Matrix<Scalar, Dynamic, Dynamic>>{};
      if constexpr (traits::is_block_sparse_matrix_v<H_t>) {
        return std::optional<Matrix<Scalar, Dynamic, Dynamic>>{cov->toDense().block(i, j, 1, 1)};
      } else {
        return std::optional<Matrix<Scalar, Dynamic, Dynamic>>{cov->block(i, j, 1, 1)};
      }
    }
  }

  auto BlockDiagonalCovariance() const {
    if constexpr (traits::is_block_tridiag_matrix_v<H_t>) {
      auto cov = Covariance();
      if (!cov) return std::vector<typename H_t::Block>{};
      return cov->diag_blocks();
    } else {
      auto cov = Covariance();
      std::vector<Matrix<Scalar, Dynamic, Dynamic>> result;
      if (cov) {
        for (Index i = 0; i < dims(); ++i) {
          result.push_back(cov->block(i, i, 1, 1));
        }
      }
      return result;
    }
  }

  auto BlockStandardDeviations() const {
    if constexpr (traits::is_block_tridiag_matrix_v<H_t>) {
      auto cov = Covariance();
      using VectorB = Vector<Scalar, H_t::kBlockSize>;
      std::vector<VectorB> result;
      if (!cov) return result;
      result.reserve(static_cast<size_t>(cov->num_blocks()));
      for (const auto &b : cov->diag_blocks()) {
        result.push_back(b.diagonal().cwiseSqrt());
      }
      return result;
    } else {
      auto cov = Covariance();
      Vector<Scalar, Dims> result = Vector<Scalar, Dims>::Zero(dims());
      if (cov) {
        result = cov->diagonal().cwiseSqrt();
      }
      return result;
    }
  }

  Scalar MaxStdDev() const {
    const auto covariance = Covariance();
    if (!covariance) return 0;
    if constexpr (traits::is_block_tridiag_matrix_v<H_t>) {
      Scalar max_val = 0;
      for (const auto &b : covariance->diag_blocks()) {
        max_val = std::max(max_val, b.diagonal().maxCoeff());
      }
      return std::sqrt(max_val);
    } else if constexpr (traits::is_block_sparse_matrix_v<H_t>) {
      return std::sqrt(covariance->toSparse().coeffs().maxCoeff());
    } else if constexpr (traits::is_sparse_matrix_v<H_t>) {
      return std::sqrt(covariance->coeffs().maxCoeff());
    } else {
      return std::sqrt(covariance->maxCoeff());
    }
  }

 private:
  template <typename MatrixType>
  void ApplyFixedVariancesZero(MatrixType &cov) const {
    if constexpr (traits::is_block_tridiag_matrix_v<MatrixType>) {
      const int B = MatrixType::kBlockSize != Dynamic ? MatrixType::kBlockSize : cov.block_size();
      for (auto idx : this->fixed_indices_) {
        if (idx >= 0 && idx < dims()) {
          const Index blk = idx / B;
          const Index offset = idx % B;
          if (blk < cov.num_blocks()) {
            cov.diagonal(blk).row(offset).setZero();
            cov.diagonal(blk).col(offset).setZero();
            if (blk < cov.num_blocks() - 1) {
              cov.off_diagonal(blk).row(offset).setZero();
            }
            if (blk > 0) {
              cov.off_diagonal(blk - 1).col(offset).setZero();
            }
          }
        }
      }
    } else if constexpr (traits::is_block_sparse_matrix_v<MatrixType>) {
      // Handled via constrained blocks
    } else if constexpr (traits::is_sparse_matrix_v<MatrixType>) {
      for (auto idx : this->fixed_indices_) {
        if (idx >= 0 && idx < dims()) {
          cov.row(idx) *= Scalar(0);
          cov.col(idx) *= Scalar(0);
        }
      }
    } else {  // Dense
      if constexpr (Dims == Dynamic) {
        for (auto idx : this->fixed_indices_) {
          if (idx >= 0 && idx < dims()) {
            cov.row(idx).setZero();
            cov.col(idx).setZero();
          }
        }
      } else {
        for (Index idx = 0; idx < Dims; ++idx) {
          if (this->fixed_indices_[idx] && idx < dims()) {
            cov.row(idx).setZero();
            cov.col(idx).setZero();
          }
        }
      }
    }
  }

  template <typename MatrixType>
  static void ScaleMatrix(MatrixType &cov, Scalar factor) {
    if constexpr (traits::is_block_tridiag_matrix_v<MatrixType>) {
      for (auto &b : cov.diag_blocks()) b *= factor;
      for (auto &b : cov.off_diag_blocks()) b *= factor;
    } else if constexpr (traits::is_block_sparse_matrix_v<MatrixType>) {
      cov.scaleByDiagonal(Vector<Scalar, Dynamic>::Constant(cov.rows(), factor));
    } else {
      cov *= factor;
    }
  }

 protected:
  template <typename X_t, typename AccFunc>
  bool AccumulateMatrixFree(const X_t &x, const AccFunc &acc) {
    std::nullptr_t null_hessian{};
    if constexpr (std::is_invocable_v<const AccFunc &, const X_t &, Grad_t &,
                                      std::nullptr_t>) {
      cost_ = acc(x, grad_, nullptr);
    } else if constexpr (std::is_invocable_v<const AccFunc &, const X_t &, Grad_t &,
                                             std::nullptr_t &>) {
      cost_ = acc(x, grad_, null_hessian);
    } else if constexpr (std::is_invocable_v<const AccFunc &, const X_t &, Grad_t &>) {
      cost_ = acc(x, grad_);
    } else {
      return false;
    }
    NormalizeCost(cost_);
    if (!cost_.isValid()) return false;

    hessian_diagonal_.resize(grad_.size());
    hessian_diagonal_.setZero();
    if (!acc.hessian_diagonal(x, hessian_diagonal_) || !hessian_diagonal_.allFinite())
      return false;
    matrix_free_hessian_vector_ = [&acc, &x](const Grad_t &direction, Grad_t &output) {
      return acc.hessian_vector(x, direction, output);
    };
    if constexpr (requires(const AccFunc &function, const X_t &value, const Grad_t &rhs,
                           Grad_t &output) {
                    { function.apply_preconditioner(value, rhs, output) } ->
                        std::convertible_to<bool>;
                  }) {
      matrix_free_preconditioner_ = [&acc, &x](const Grad_t &rhs, Grad_t &output) {
        return acc.apply_preconditioner(x, rhs, output);
      };
    } else {
      matrix_free_preconditioner_ = {};
    }
    matrix_free_ = true;
    return true;
  }

  static Solver_t MakeSolver(const Options &options) {
    const LinearSolverOptions solver_options{
        .method = options.linear.method,
        .allow_schur = true,
        .svd_relative_threshold = options.linear.svd_relative_threshold,
    };
    if constexpr (traits::is_block_sparse_matrix_v<H_t> || traits::is_block_tridiag_matrix_v<H_t>) {
      return Solver_t(solver_options);
    } else {
      return Solver_t(options.linear.method, (Dims != Dynamic ? Dims : 0), options.linear);
    }
  }

  virtual void ResetStrategy() = 0;
  virtual void ResizeStrategy(Index) {}
  virtual bool ShouldRebuildLinearSystem() const { return true; }
  virtual void ApplyJacobiScaling() {}
  virtual void ToSolverCoordinatesInPlace(Grad_t &) const {}
  virtual void UpdateTrustRegion(Scalar) {}
  virtual void RebuildStrategy(bool) {}
  virtual void RestoreHessian(H_t &) const {}

  Grad_t grad_;
  H_t H_;
  Scalar grad_squared_norm_ = 0;
  Scalar grad_max_norm_ = 0;
  Cost cost_;
  /// Permutation matrix reordering free parameters first and fixed parameters last.
  Eigen::PermutationMatrix<Dims, Dims, int> perm_;
  /// Number of free parameter dimensions when using permutation solving.
  Index free_dims_ = 0;
  /// Flag indicating whether permutation-based partitioned linear solve is active.
  bool use_fixed_permutation_ = false;
  bool force_rebuild_next_ = false;
  /// Number of reduced parameters at the head of the system for Schur complement solve.
  Index num_reduced_ = 0;
  Grad_t hessian_diagonal_;
  std::function<bool(const Grad_t &, Grad_t &)> matrix_free_hessian_vector_;
  std::function<bool(const Grad_t &, Grad_t &)> matrix_free_preconditioner_;
  bool matrix_free_ = false;

 private:
  template <typename VectorType, typename SolveFree>
  std::optional<Grad_t> SolveFixedPermutation(const VectorType &g, SolveFree &&solve_free) const {
    if (free_dims_ <= 0) return Grad_t::Zero(dims());

    const Grad_t g_permuted = perm_.inverse() * g;
    auto maybe_free = solve_free(g_permuted.head(free_dims_));
    if (!maybe_free) return std::nullopt;

    Grad_t step_permuted = Grad_t::Zero(dims());
    step_permuted.head(free_dims_) = *maybe_free;
    return Grad_t(perm_ * step_permuted);
  }

 public:
  /** Solves the linear system H * x = -g for x.
   *
   * @param g The right-hand side vector. NOTE: This is the gradient vector, not the negative
   * gradient, but the solution x will be negated.
   * @return The solution vector x, or std::nullopt if the system could not be solved.
   */
  template <typename VectorType>
  std::optional<Grad_t> SolveLinear(const VectorType &g) const {
    if (num_reduced_ > 0 && use_fixed_permutation_) {
      throw std::runtime_error(
          "Schur complement solver does not support fixed parameter permutation reordering.");
    }
    if constexpr (!traits::is_block_sparse_matrix_v<H_t> &&
                  !traits::is_block_tridiag_matrix_v<H_t> && Dims == Dynamic) {
      if (use_fixed_permutation_) {
        if (!this->options_.hessian.H_is_full && RequiresFullMatrix(this->options_.linear.method)) {
          CompleteSymmetricMatrix(const_cast<H_t &>(H_));
        }
        return SolveFixedPermutation(g, [&](const auto &g_free) -> std::optional<Grad_t> {
          if constexpr (traits::is_sparse_matrix_v<H_t>) {
            SparseMatrix<Scalar> H_perm;
            H_perm = H_.twistedBy(perm_.inverse());
            SparseMatrix<Scalar> H_ff = H_perm.topLeftCorner(free_dims_, free_dims_);
            const auto &maybe_dx = solver_.Solve(H_ff, g_free);
            if (maybe_dx) return static_cast<Grad_t>(-*maybe_dx);
          } else {
            const auto H_perm = perm_.inverse() * H_ * perm_;
            const auto H_ff = H_perm.topLeftCorner(free_dims_, free_dims_);
            const auto &maybe_dx = solver_.Solve(H_ff, g_free);
            if (maybe_dx) return static_cast<Grad_t>(-*maybe_dx);
          }
          return std::nullopt;
        });
      }
    }

    const auto &maybe_dx = solver_.Solve(H_, g);
    if (!maybe_dx) return std::nullopt;
    return static_cast<Grad_t>(-*maybe_dx);
  }

 private:
  void NormalizeCost(Cost &value) const {
    if (!this->options_.cost.use_squared_norm) value.cost = std::sqrt(value.cost);
    if (this->options_.cost.downscale_by_2) value.cost *= 0.5;
    if (this->options_.cost.normalize && value.num_resisuals > 0) value.cost /= value.num_resisuals;
  }
};

}  // namespace tinyopt
