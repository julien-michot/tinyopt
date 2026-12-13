// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <limits>
#include <string>
#include <type_traits>
#include <variant>

#include <tinyopt/c/c_api_common.h>
#include <tinyopt/optimizers/options.h>
#include <tinyopt/summary.h>

namespace tinyopt::c_api_detail {

static_assert(static_cast<int>(LinearSolverMethod::SuiteSparse) ==
              TINYOPT_LINEAR_SOLVER_SUITESPARSE);
static_assert(static_cast<int>(LinearSolverMethod::IncompleteCholesky) ==
              TINYOPT_LINEAR_SOLVER_INCOMPLETE_CHOLESKY);
static_assert(static_cast<int>(LinearSolverMethod::Pcg) == TINYOPT_LINEAR_SOLVER_PCG);
static_assert(static_cast<int>(PcgPreconditioner::Diagonal) ==
              TINYOPT_PCG_PRECONDITIONER_DIAGONAL);
static_assert(static_cast<int>(PcgPreconditioner::IncompleteCholesky) ==
              TINYOPT_PCG_PRECONDITIONER_INCOMPLETE_CHOLESKY);
static_assert(static_cast<int>(PcgPreconditioner::ModifiedIncompleteCholesky) ==
              TINYOPT_PCG_PRECONDITIONER_MODIFIED_INCOMPLETE_CHOLESKY);
static_assert(static_cast<int>(PcgPreconditioner::ThresholdIncompleteCholesky) ==
              TINYOPT_PCG_PRECONDITIONER_THRESHOLD_INCOMPLETE_CHOLESKY);
static_assert(static_cast<int>(PcgPreconditioner::BlockJacobi) ==
              TINYOPT_PCG_PRECONDITIONER_BLOCK_JACOBI);
static_assert(static_cast<int>(PcgPreconditioner::SchurJacobi) ==
              TINYOPT_PCG_PRECONDITIONER_SCHUR_JACOBI);
static_assert(static_cast<int>(PcgPreconditioner::AdditiveSchwarz) ==
              TINYOPT_PCG_PRECONDITIONER_ADDITIVE_SCHWARZ);
static_assert(static_cast<int>(PcgPreconditioner::TwoLevelAdditiveSchwarz) ==
              TINYOPT_PCG_PRECONDITIONER_TWO_LEVEL_ADDITIVE_SCHWARZ);
static_assert(static_cast<int>(PcgPreconditioner::UserProvided) ==
              TINYOPT_PCG_PRECONDITIONER_USER_PROVIDED);
static_assert(static_cast<int>(LinearSolverMethod::SVD) == TINYOPT_LINEAR_SOLVER_SVD);
static_assert(static_cast<int>(Options::LineSearchMethod::None) == TINYOPT_LINE_SEARCH_NONE);
static_assert(static_cast<int>(Options::LineSearchMethod::Backtracking) ==
              TINYOPT_LINE_SEARCH_BACKTRACKING);
static_assert(static_cast<int>(Options::LineSearchMethod::Wolfe) == TINYOPT_LINE_SEARCH_WOLFE);
static_assert(static_cast<int>(Options::LineSearchMethod::GoldenSection) ==
              TINYOPT_LINE_SEARCH_GOLDEN_SECTION);
static_assert(static_cast<int>(CovariancePattern::Auto) == TINYOPT_COVARIANCE_AUTO);
static_assert(static_cast<int>(CovariancePattern::BlockDiagonal) ==
              TINYOPT_COVARIANCE_BLOCK_DIAGONAL);
static_assert(static_cast<int>(CovariancePattern::PreserveSparsity) ==
              TINYOPT_COVARIANCE_PRESERVE_SPARSITY);
static_assert(static_cast<int>(CovariancePattern::SchurPartitioned) ==
              TINYOPT_COVARIANCE_SCHUR_PARTITIONED);
static_assert(static_cast<int>(CovariancePattern::FullDense) == TINYOPT_COVARIANCE_FULL_DENSE);

inline tinyopt_options_t ToCOptions(const Options &source) {
  tinyopt_options_t result{};
  result.solver_type = static_cast<tinyopt_solver_t>(source.solver_type);
  result.linear_solver = static_cast<tinyopt_linear_solver_t>(source.linear.method);
  result.svd_relative_threshold = source.linear.svd_relative_threshold;
  result.pcg_tolerance = source.linear.pcg_tolerance;
  result.pcg_max_iters = source.linear.pcg_max_iters;
  result.pcg_preconditioner =
      static_cast<tinyopt_pcg_preconditioner_t>(source.linear.pcg_preconditioner);
  result.pcg_fill_level = source.linear.pcg_fill_level;
  result.pcg_drop_tolerance = source.linear.pcg_drop_tolerance;
  result.num_threads = source.num_threads;
  result.exp_final_cov = source.exp.final_cov;
  result.exp_final_cov_pattern =
      static_cast<tinyopt_covariance_pattern_t>(source.exp.final_cov_pattern);
  result.exp_save_history = source.exp.save_history;
  result.exp_measure_time = source.exp.measure_time;
  result.use_step_quality = source.opt.use_step_quality;
  result.use_step_quality_approx = source.opt.use_step_quality_approx;
  result.grad_clipping = source.opt.grad_clipping;
  result.hessian_is_full = source.hessian.H_is_full;
  result.check_min_hessian_diagonal = source.hessian.check_min_H_diag;
  result.use_squared_norm = source.cost.use_squared_norm;
  result.downscale_cost_by_two = source.cost.downscale_by_2;
  result.normalize_cost = source.cost.normalize;
  result.max_iters = source.stop.max_iters;
  result.min_error = source.stop.min_error;
  result.min_relative_error_decrease = source.stop.min_rerr_dec;
  result.min_step_norm_squared = source.stop.min_step_norm2;
  result.min_step_rel_norm_squared = source.stop.min_step_rel_norm2;
  result.min_gradient_norm_squared = source.stop.min_grad_norm2;
  result.min_gradient_max = source.stop.min_grad_max;
  result.max_total_failures = source.stop.max_total_failures;
  result.max_consecutive_failures = source.stop.max_consec_failures;
  result.log_enabled = source.log.enable;
  result.log_error_symbol = nullptr;
  result.log_print_emoji = source.log.print_emoji;
  result.log_print_x = source.log.print_x;
  result.log_print_dx = source.log.print_dx;
  result.log_print_inliers = source.log.print_inliers;
  result.log_print_time = source.log.print_t;
  result.log_print_jacobian_jet = source.log.print_J_jet;
  result.log_print_max_standard_deviation = source.log.print_max_stdev;
  result.log_print_failure = source.log.print_failure;
  result.lm_jacobi_scaling = source.lm.jacobi_scaling;
  result.lm_damping_init = source.lm.damping_init;
  result.lm_damping_min = source.lm.damping_range[0];
  result.lm_damping_max = source.lm.damping_range[1];
  result.lm_good_factor = source.lm.good_factor;
  result.lm_bad_factor = source.lm.bad_factor;
  result.gd_learning_rate = source.gd.lr;
  result.cg_step_size = source.cg.step_size;
  result.cg_step_reduction = source.cg.step_reduction;
  result.dogleg_radius_init = source.dl.radius_init;
  result.dogleg_radius_max = source.dl.radius_max;
  result.dogleg_shrink_factor = source.dl.shrink_factor;
  result.dogleg_expand_factor = source.dl.expand_factor;
  result.bfgs_step_size = source.bfgs.step_size;
  result.bfgs_step_reduction = source.bfgs.step_reduction;
  result.bfgs_step_growth = source.bfgs.step_growth;
  result.bfgs_max_step_size = source.bfgs.max_step_size;
  result.bfgs_curvature_threshold = source.bfgs.curvature_threshold;
  result.lbfgs_step_size = source.lbfgs.step_size;
  result.lbfgs_step_reduction = source.lbfgs.step_reduction;
  result.lbfgs_step_growth = source.lbfgs.step_growth;
  result.lbfgs_max_step_size = source.lbfgs.max_step_size;
  result.lbfgs_curvature_threshold = source.lbfgs.curvature_threshold;
  result.lbfgs_history_size = source.lbfgs.history_size;
  result.line_search_method = static_cast<tinyopt_line_search_method_t>(source.line_search.method);
  result.line_search_c1 = source.line_search.c1;
  result.line_search_contraction = source.line_search.contraction;
  result.line_search_initial_step = source.line_search.initial_step;
  result.line_search_min_step = source.line_search.min_step;
  result.line_search_max_iters = source.line_search.max_iters;
  return result;
}

inline Options ToTinyoptOptions(const tinyopt_options_t *source) {
  if (source == nullptr) return Options();
  Options result(static_cast<Options::Solver>(source->solver_type));
  result.linear.method = static_cast<LinearSolverMethod>(source->linear_solver);
  result.linear.svd_relative_threshold = source->svd_relative_threshold;
  result.linear.pcg_tolerance = source->pcg_tolerance;
  result.linear.pcg_max_iters = source->pcg_max_iters;
  result.linear.pcg_preconditioner =
      static_cast<PcgPreconditioner>(source->pcg_preconditioner);
  result.linear.pcg_fill_level = source->pcg_fill_level;
  result.linear.pcg_drop_tolerance = source->pcg_drop_tolerance;
  result.num_threads = source->num_threads;
  result.exp.final_cov = source->exp_final_cov != 0;
  result.exp.final_cov_pattern = static_cast<CovariancePattern>(source->exp_final_cov_pattern);
  result.exp.save_history = source->exp_save_history != 0;
  result.exp.measure_time = source->exp_measure_time != 0;
  result.opt.use_step_quality = source->use_step_quality != 0;
  result.opt.use_step_quality_approx = source->use_step_quality_approx != 0;
  result.opt.grad_clipping = source->grad_clipping;
  result.hessian.H_is_full = source->hessian_is_full != 0;
  result.hessian.check_min_H_diag = source->check_min_hessian_diagonal;
  result.cost.use_squared_norm = source->use_squared_norm != 0;
  result.cost.downscale_by_2 = source->downscale_cost_by_two != 0;
  result.cost.normalize = source->normalize_cost != 0;
  result.stop.max_iters = source->max_iters;
  result.stop.min_error = source->min_error;
  result.stop.min_rerr_dec = source->min_relative_error_decrease;
  result.stop.min_step_norm2 = source->min_step_norm_squared;
  result.stop.min_step_rel_norm2 = source->min_step_rel_norm_squared;
  result.stop.min_grad_norm2 = source->min_gradient_norm_squared;
  result.stop.min_grad_max = source->min_gradient_max;
  result.stop.max_total_failures = source->max_total_failures;
  result.stop.max_consec_failures = source->max_consecutive_failures;
  result.stop.max_duration_ms = source->max_duration_ms;
  if (source->stop_callback != nullptr) {
    result.stop.stop_callback = [callback = source->stop_callback,
                                 user_data = source->stop_callback_user_data](
                                    double current, double previous, double gradient) {
      return callback(current, previous, gradient, user_data) != 0;
    };
  }
  if (source->stop_callback2 != nullptr) {
    result.stop.stop_callback2 = [callback = source->stop_callback2,
                                  user_data = source->stop_callback2_user_data](
                                     float error, const VecXf &x, const VecXf &dx) {
      return callback(error, x.data(), dx.data(), static_cast<int>(x.size()), user_data) != 0;
    };
  }
  if (source->step_callback != nullptr) {
    result.stop.step_callback = [callback = source->step_callback,
                                 user_data = source->step_callback_user_data](const VecXf &dx,
                                                                              bool is_rollback) {
      return callback(dx.data(), static_cast<int>(dx.size()), is_rollback ? 1 : 0, user_data) != 0;
    };
  }
  result.log.enable = source->log_enabled != 0;
  if (source->log_error_symbol != nullptr) result.log.e = source->log_error_symbol;
  result.log.print_emoji = source->log_print_emoji != 0;
  result.log.print_x = source->log_print_x != 0;
  result.log.print_dx = source->log_print_dx != 0;
  result.log.print_inliers = source->log_print_inliers != 0;
  result.log.print_t = source->log_print_time != 0;
  result.log.print_J_jet = source->log_print_jacobian_jet != 0;
  result.log.print_max_stdev = source->log_print_max_standard_deviation != 0;
  result.log.print_failure = source->log_print_failure != 0;
  result.lm.jacobi_scaling = source->lm_jacobi_scaling != 0;
  result.lm.damping_init = source->lm_damping_init;
  result.lm.damping_range = {source->lm_damping_min, source->lm_damping_max};
  result.lm.good_factor = source->lm_good_factor;
  result.lm.bad_factor = source->lm_bad_factor;
  result.gd.lr = source->gd_learning_rate;
  result.cg.step_size = source->cg_step_size;
  result.cg.step_reduction = source->cg_step_reduction;
  result.dl.radius_init = source->dogleg_radius_init;
  result.dl.radius_max = source->dogleg_radius_max;
  result.dl.shrink_factor = source->dogleg_shrink_factor;
  result.dl.expand_factor = source->dogleg_expand_factor;
  result.bfgs.step_size = source->bfgs_step_size;
  result.bfgs.step_reduction = source->bfgs_step_reduction;
  result.bfgs.step_growth = source->bfgs_step_growth;
  result.bfgs.max_step_size = source->bfgs_max_step_size;
  result.bfgs.curvature_threshold = source->bfgs_curvature_threshold;
  result.lbfgs.step_size = source->lbfgs_step_size;
  result.lbfgs.step_reduction = source->lbfgs_step_reduction;
  result.lbfgs.step_growth = source->lbfgs_step_growth;
  result.lbfgs.max_step_size = source->lbfgs_max_step_size;
  result.lbfgs.curvature_threshold = source->lbfgs_curvature_threshold;
  result.lbfgs.history_size = source->lbfgs_history_size;
  result.line_search.method = static_cast<Options::LineSearchMethod>(source->line_search_method);
  result.line_search.c1 = source->line_search_c1;
  result.line_search.contraction = source->line_search_contraction;
  result.line_search.initial_step = source->line_search_initial_step;
  result.line_search.min_step = source->line_search_min_step;
  result.line_search.max_iters = source->line_search_max_iters;
  return result;
}

inline MatX DenseFinalCovariance(const Summary &summary) {
  return std::visit(
      [](const auto &covariance) -> MatX {
        using CovarianceType = std::decay_t<decltype(covariance)>;
        if constexpr (std::is_same_v<CovarianceType, std::monostate>) {
          return {};
        } else if constexpr (traits::is_block_sparse_matrix_v<CovarianceType> ||
                             traits::is_block_tridiag_matrix_v<CovarianceType>) {
          return covariance.toDense().template cast<double>();
        } else if constexpr (traits::is_sparse_matrix_v<CovarianceType>) {
          return MatX(covariance.template cast<double>().toDense());
        } else {
          return MatX(covariance.template cast<double>());
        }
      },
      summary.final_cov);
}

inline bool CopyFinalCovariance(const Summary &result, const tinyopt_options_t *options,
                                tinyopt_summary_t *summary) {
  if (summary != nullptr) summary->final_covariance_dims = 0;
  if (!result.has_final_cov()) return false;

  const MatX covariance = DenseFinalCovariance(result);
  if (covariance.rows() <= 0 || covariance.rows() != covariance.cols()) return false;
  if (summary != nullptr) summary->final_covariance_dims = static_cast<int>(covariance.rows());
  if (options == nullptr || options->final_covariance_buffer == nullptr) return false;

  const auto dims = static_cast<std::size_t>(covariance.rows());
  if (dims > std::numeric_limits<std::size_t>::max() / dims) return true;
  const auto capacity = dims * dims;
  if (options->final_covariance_capacity < capacity) return true;
  std::copy_n(covariance.data(), capacity, options->final_covariance_buffer);
  return false;
}

}  // namespace tinyopt::c_api_detail