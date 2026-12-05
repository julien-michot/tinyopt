// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tinyopt/optimizers/optimizer2.h>

namespace tinyopt::lm {

template <typename Hessian_t = MatX>
class Optimizer : public tinyopt::Optimizer2Base<Optimizer<Hessian_t>, Hessian_t> {
 public:
  using Base = tinyopt::Optimizer2Base<Optimizer<Hessian_t>, Hessian_t>;
  static constexpr tinyopt::Options::Solver Type = tinyopt::Options::Solver::LevenbergMarquardt;

  struct Options : tinyopt::Options {
    Options() : tinyopt::Options(Type) {}
    Options(const tinyopt::Options &base_options) : tinyopt::Options(base_options) {
      if (base_options.solver_type != Type) {
        TINYOPT_LOG("⚠ Optimizer received a different solver type, using LevenbergMarquardt");
      }
    }
  };

  struct State {
    using Scalar = typename Base::Scalar;
    using Grad_t = typename Base::Grad_t;

    Grad_t scaling;
    Scalar lambda = 1e-4;
    Scalar previous_lambda = 0;
    Scalar bad_factor = 2;
    bool rebuild_linear_system = true;
  };

  explicit Optimizer(const Options &options = Optimizer::Options()) : Base(options) {
    this->reset();
  }

  typename Base::Scalar PredictedReduction() const override { return predicted_reduction_; }

  std::optional<typename Base::Grad_t> Solve() const override { return SolveLM(); }

  std::optional<typename Base::Grad_t> SolveLM() const {
    if (!this->cost_.isValid()) return std::nullopt;
    if (this->UsesMatrixFreeSystem()) return SolveMatrixFreeLM();
    auto step = this->SolveLinear(this->grad_);
    if (!step) {
      predicted_reduction_ = 0;
      return std::nullopt;
    }
    if (this->options_.lm.jacobi_scaling) {
      predicted_reduction_ = typename Base::Scalar(0.5) *
                             (-this->grad_.dot(*step) + state_.lambda * step->squaredNorm());
      step->array() *= state_.scaling.array();
    } else {
      const auto diag = this->H_.diagonal();
      predicted_reduction_ =
          typename Base::Scalar(0.5) *
          (-this->grad_.dot(*step) + state_.lambda * step->dot(diag.cwiseProduct(*step)));
    }
    if (predicted_reduction_ < typename Base::Scalar(0)) predicted_reduction_ = 0;
    return step;
  }

  void GoodStep(typename Base::Scalar quality) override {
    const auto &lm = this->options_.lm;
    typename Base::Scalar factor = lm.good_factor;
    if (quality != typename Base::Scalar(0)) {
      const auto cubic = typename Base::Scalar(2) * quality - typename Base::Scalar(1);
      factor =
          std::max<typename Base::Scalar>(factor, typename Base::Scalar(1) - cubic * cubic * cubic);
    }
    state_.previous_lambda = state_.lambda;
    state_.lambda = std::clamp<typename Base::Scalar>(state_.lambda * factor, lm.damping_range[0],
                                                      lm.damping_range[1]);
    state_.bad_factor = lm.bad_factor;
  }

  void BadStep(typename Base::Scalar = 0) override {
    const auto &lm = this->options_.lm;
    state_.previous_lambda = state_.lambda;
    state_.lambda = std::clamp<typename Base::Scalar>(state_.lambda * state_.bad_factor,
                                                      lm.damping_range[0], lm.damping_range[1]);
    state_.bad_factor *= lm.bad_factor;
  }

  void ApplyDamping() override {
    if (state_.lambda <= 0) return;
    const auto factor = state_.rebuild_linear_system
                            ? typename Base::Scalar(1) + state_.lambda
                            : (typename Base::Scalar(1) + state_.lambda) /
                                  (typename Base::Scalar(1) + state_.previous_lambda);
    if constexpr (traits::is_block_sparse_matrix_v<typename Base::H_t> ||
                  traits::is_block_tridiag_matrix_v<typename Base::H_t>) {
      this->H_.scaleDiagonal(factor);
    } else {
      for (tinyopt::Index index = 0; index < this->H_.rows(); ++index) {
        if constexpr (traits::is_sparse_matrix_v<typename Base::H_t>)
          this->H_.coeffRef(index, index) *= factor;
        else
          this->H_(index, index) *= factor;
      }
    }
  }

  std::string stateAsString() const override {
    std::ostringstream stream;
    stream << TINYOPT_FORMAT_NS::format("○:{:.2e} ", 1.0 / state_.lambda);
    return stream.str();
  }

  void SetBoundedPrediction(typename Base::Scalar prediction) override {
    predicted_reduction_ = prediction;
  }

 protected:
  void ResetStrategy() override {
    state_.lambda = this->options_.lm.damping_init;
    state_.previous_lambda = 0;
    state_.bad_factor = this->options_.lm.bad_factor;
    state_.rebuild_linear_system = true;
    predicted_reduction_ = 0;
  }
  void ResizeStrategy(tinyopt::Index dims) override {
    if (this->options_.lm.jacobi_scaling) state_.scaling.resize(dims);
    matrix_free_raw_direction_.resize(dims);
    matrix_free_raw_product_.resize(dims);
  }
  bool ShouldRebuildLinearSystem() const override { return state_.rebuild_linear_system; }
  void ToSolverCoordinatesInPlace(typename Base::Grad_t &step) const override {
    if (this->options_.lm.jacobi_scaling) step.array() *= state_.scaling.cwiseInverse().array();
  }
  void ApplyJacobiScaling() override {
    if (!this->options_.lm.jacobi_scaling) return;
    constexpr typename Base::Scalar min_diagonal = typename Base::Scalar(1e-6);
    constexpr typename Base::Scalar max_diagonal = typename Base::Scalar(1e32);
    typename Base::Grad_t diagonal = this->UsesMatrixFreeSystem()
                                         ? this->MatrixFreeDiagonal()
                                         : typename Base::Grad_t(this->H_.diagonal());
    state_.scaling = diagonal.cwiseMax(min_diagonal).cwiseMin(max_diagonal).array().sqrt().inverse();
    this->grad_.array() *= state_.scaling.array();
    if (this->UsesMatrixFreeSystem()) return;
    if constexpr (traits::is_block_sparse_matrix_v<typename Base::H_t> ||
                  traits::is_block_tridiag_matrix_v<typename Base::H_t>)
      this->H_.scaleByDiagonal(state_.scaling);
    else
      ApplyJacobiScaling(this->H_, false);
  }
  void RebuildStrategy(bool rebuild) override { state_.rebuild_linear_system = rebuild; }
  void RestoreHessian(typename Base::H_t &hessian) const override {
    if (state_.lambda > 0) {
      const auto factor = typename Base::Scalar(1) + state_.lambda;
      if constexpr (traits::is_block_sparse_matrix_v<typename Base::H_t> ||
                    traits::is_block_tridiag_matrix_v<typename Base::H_t>) {
        hessian.scaleDiagonal(typename Base::Scalar(1) / factor);
      } else {
        for (tinyopt::Index index = 0; index < hessian.rows(); ++index) {
          if constexpr (traits::is_sparse_matrix_v<typename Base::H_t>)
            hessian.coeffRef(index, index) /= factor;
          else
            hessian(index, index) /= factor;
        }
      }
    }
    if (this->options_.lm.jacobi_scaling) ApplyJacobiScaling(hessian, true);
  }

 private:
  std::optional<typename Base::Grad_t> SolveMatrixFreeLM() const {
    using Scalar = typename Base::Scalar;
    using Grad_t = typename Base::Grad_t;
    const bool jacobi_scaling = this->options_.lm.jacobi_scaling;
    const auto& diagonal = this->MatrixFreeDiagonal();
    const auto apply_operator = [this, jacobi_scaling, &diagonal](const auto& direction,
                                                                  auto& output) {
      auto& raw_direction = matrix_free_raw_direction_;
      auto& raw_product = matrix_free_raw_product_;
      raw_direction = direction;
      if (jacobi_scaling) raw_direction.array() *= state_.scaling.array();
      raw_product.setZero();
      if (!this->ApplyMatrixFreeHessianVector(raw_direction, raw_product) ||
          !raw_product.allFinite()) {
        return false;
      }
      if (jacobi_scaling) {
        output.array() = state_.scaling.array() * raw_product.array() +
                         state_.lambda * direction.array();
      } else {
        output = raw_product;
        output.array() += state_.lambda * diagonal.array() * direction.array();
      }
      return output.allFinite();
    };
    const auto apply_preconditioner = [this, jacobi_scaling, &diagonal](const auto& rhs,
                                                                        auto& output) {
      if (this->options_.linear.pcg_preconditioner == PcgPreconditioner::UserProvided) {
        matrix_free_raw_direction_ = rhs;
        matrix_free_raw_product_.setZero();
        if (!this->ApplyMatrixFreePreconditioner(matrix_free_raw_direction_,
                                                 matrix_free_raw_product_)) {
          return false;
        }
        output = matrix_free_raw_product_;
        return output.allFinite();
      }
      if (jacobi_scaling) {
        const Scalar factor = Scalar(1) + state_.lambda;
        if (!std::isfinite(factor) || factor <= Scalar(0)) return false;
        output = rhs / factor;
      } else {
        const auto system_diagonal = (Scalar(1) + state_.lambda) * diagonal.array();
        if (!system_diagonal.isFinite().all() || (system_diagonal <= Scalar(0)).any()) return false;
        output.array() = rhs.array() / system_diagonal;
      }
      return output.allFinite();
    };

    Grad_t rhs = -this->grad_;
    if (!matrix_free_pcg_.SolveOperator(rhs, this->options_.linear, apply_operator,
                                        apply_preconditioner)) {
      predicted_reduction_ = Scalar(0);
      return std::nullopt;
    }

    Grad_t step = matrix_free_pcg_.solution();
    if (jacobi_scaling) {
      predicted_reduction_ = Scalar(0.5) *
                             (-this->grad_.dot(step) + state_.lambda * step.squaredNorm());
      step.array() *= state_.scaling.array();
    } else {
      predicted_reduction_ =
          Scalar(0.5) * (-this->grad_.dot(step) +
                         state_.lambda * step.dot(diagonal.cwiseProduct(step)));
    }
    if (predicted_reduction_ < Scalar(0)) predicted_reduction_ = Scalar(0);
    if (!step.allFinite()) return std::nullopt;
    return step;
  }

  template <typename H>
  void ApplyJacobiScaling(H &hessian, bool inverse) const {
    const auto scale = [&](auto &value, tinyopt::Index row, tinyopt::Index column) {
      const auto factor = state_.scaling[row] * state_.scaling[column];
      if (inverse)
        value /= factor;
      else
        value *= factor;
    };
    if constexpr (traits::is_block_sparse_matrix_v<H> || traits::is_block_tridiag_matrix_v<H>) {
      hessian.scaleByDiagonal(state_.scaling, inverse);
    } else if constexpr (traits::is_sparse_matrix_v<H>) {
      for (tinyopt::Index outer = 0; outer < hessian.outerSize(); ++outer)
        for (typename H::InnerIterator entry(hessian, outer); entry; ++entry)
          scale(entry.valueRef(), entry.row(), entry.col());
    } else {
      for (tinyopt::Index column = 0; column < hessian.cols(); ++column)
        for (tinyopt::Index row = 0; row < hessian.rows(); ++row)
          scale(hessian(row, column), row, column);
    }
  }

  State state_;
  mutable PcgSolver<typename Base::Scalar> matrix_free_pcg_;
  mutable typename Base::Grad_t matrix_free_raw_direction_;
  mutable typename Base::Grad_t matrix_free_raw_product_;
  mutable typename Base::Scalar predicted_reduction_ = 0;
};

}  // namespace tinyopt::lm
