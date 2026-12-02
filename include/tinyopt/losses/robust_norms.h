// Copyright 2026 Julien Michot.
// SPDX-License-Identifier: Apache-2.0

/// If you land here, put your shades on because those fat functions are still hurting my eyes as
/// of today.

#pragma once

#include <tinyopt/diff/jet_traits.h>
#include <tinyopt/math.h>
#include <tinyopt/traits.h>

#include <tinyopt/losses/norms.h>

#include <tuple>

namespace tinyopt::losses {

struct HuberTag {};
struct CauchyTag {};
struct TukeyTag {};
struct TruncatedTag {};
struct ArctanTag {};
struct GemanMcClureTag {};
struct BlakeZissermanTag {};
struct WelschTag {};
struct PseudoHuberTag {};
struct FairTag {};
struct HuberizedL1L2Tag {};
struct HampelTag {};
struct LogCoshTag {};
struct BarronTag {};

template <typename ResidualT, typename LossTag>
struct RobustResidual {
  using StorageT = std::decay_t<ResidualT>;
  using LossTagType = LossTag;

  explicit RobustResidual(const ResidualT &residual, double delta)
      : residual(StorageT(residual)), delta(delta), delta2(delta * delta) {}
  explicit RobustResidual(const ResidualT &residual, double alpha, double delta)
      : residual(StorageT(residual)), alpha(alpha), delta(delta), delta2(delta * delta) {}
  explicit RobustResidual(const ResidualT &residual, double c1, double c2, LossTag)
      : residual(StorageT(residual)),
        delta(c1),
        delta2(c1 * c1),
        upper_delta2(c2 * c2) {}

  StorageT residual;
  double alpha = 0.0;
  double delta = 0.0;
  double delta2 = 0.0;
  double upper_delta2 = 0.0;
};

template <typename T>
const T &UnwrapResidual(const T &residual) {
  return residual;
}

template <typename ResidualT, typename LossTag>
const ResidualT &UnwrapResidual(const RobustResidual<ResidualT, LossTag> &residual) {
  return residual.residual;
}

inline double HuberWeight(double n2, double delta) {
  const double delta2 = delta * delta;
  if (n2 <= delta2) return 1.0;
  return delta / std::sqrt(std::max(n2, std::numeric_limits<double>::min()));
}

inline double HuberLossValue(double n2, double delta) {
  const double delta2 = delta * delta;
  if (n2 <= delta2) return n2;
  return 2.0 * delta * std::sqrt(std::max(n2, std::numeric_limits<double>::min())) - delta2;
}

template <typename T, typename = void>
struct has_rows : std::false_type {};

template <typename T>
struct has_rows<T, std::void_t<decltype(std::declval<const T &>().rows())>> : std::true_type {};

template <typename T>
auto Huber(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, HuberTag>> {
  return RobustResidual<std::decay_t<T>, HuberTag>(residual, delta);
}

template <typename T>
auto Cauchy(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, CauchyTag>> {
  return RobustResidual<std::decay_t<T>, CauchyTag>(residual, delta);
}

template <typename T>
auto Tukey(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, TukeyTag>> {
  return RobustResidual<std::decay_t<T>, TukeyTag>(residual, delta);
}

template <typename T>
auto Truncated(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, TruncatedTag>> {
  return RobustResidual<std::decay_t<T>, TruncatedTag>(residual, delta);
}

template <typename T>
auto Arctan(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, ArctanTag>> {
  return RobustResidual<std::decay_t<T>, ArctanTag>(residual, delta);
}

template <typename T>
auto GemanMcClure(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, GemanMcClureTag>> {
  return RobustResidual<std::decay_t<T>, GemanMcClureTag>(residual, delta);
}

template <typename T>
auto BlakeZisserman(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, BlakeZissermanTag>> {
  return RobustResidual<std::decay_t<T>, BlakeZissermanTag>(residual, delta);
}

template <typename T>
auto Welsch(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, WelschTag>> {
  return RobustResidual<std::decay_t<T>, WelschTag>(residual, delta);
}

template <typename T>
auto PseudoHuber(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, PseudoHuberTag>> {
  return RobustResidual<std::decay_t<T>, PseudoHuberTag>(residual, delta);
}

template <typename T>
auto Fair(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, FairTag>> {
  return RobustResidual<std::decay_t<T>, FairTag>(residual, delta);
}

template <typename T>
auto HuberizedL1L2(const T &residual, double c1, double c2)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, HuberizedL1L2Tag>> {
  return RobustResidual<std::decay_t<T>, HuberizedL1L2Tag>(
      residual, c1, c2, HuberizedL1L2Tag{});
}

template <typename T>
auto TruncatedHuber(const T &residual, double c1, double c2)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, HuberizedL1L2Tag>> {
  return HuberizedL1L2(residual, c1, c2);
}

template <typename T>
auto Hampel(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, HampelTag>> {
  return RobustResidual<std::decay_t<T>, HampelTag>(residual, delta);
}

template <typename T>
auto LogCosh(const T &residual, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, LogCoshTag>> {
  return RobustResidual<std::decay_t<T>, LogCoshTag>(residual, delta);
}

template <typename T>
auto Barron(const T &residual, double alpha, double delta)
    -> std::enable_if_t<!std::is_arithmetic_v<std::decay_t<T>> && !traits::is_pair_v<T> &&
                            !traits::is_jet_type_v<std::decay_t<T>> &&
                            (traits::is_matrix_or_array_v<std::decay_t<T>> ||
                             traits::is_robust_residual_v<std::decay_t<T>>),
                        RobustResidual<std::decay_t<T>, BarronTag>> {
  return RobustResidual<std::decay_t<T>, BarronTag>(residual, alpha, delta);
}

/**
 * @name M-Estimators / Robust Losses
 *
 * @brief These functions return a loss and a scale to apply on the jacobian or the scaled jacobian
 *
 * The loss's gradient is then s*res.t(), with 's' the scale returned by the robust function
 * (e.g. Truncated, huber, Artcan, etc.), typically 1 if the ||res|| < threshold.
 * The scale can then be used to solve the lossal equations: JtJ * dx = Jt*res*s
 * Ex: Huber : s = {1, th/||x||} so that we thereby clip the gradient to a max of theshold 'th'
 * while keeping the direction. grdaient = {inlier:Jt * res; outlier:Jt * res * th / ||res||}
 *
 * @{
 */

///////////////////// TruncatedL2 ////////////////////////

/// @brief Hard Truncation: Clip the given loss `n` to a max of `th`,
/// also return the scale {0 1} or scaled jacobian if given as input `Jx_or_bool`
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Truncated(const T &n2, typename traits::params_trait<T>::Scalar th2,
               const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {  // pair (loss, jacobian)
    return Truncated(n2.first, th2, n2.second);
  } else {
    static_assert(!traits::is_matrix_or_array_v<T>, "`n` must be a scalar");
    const auto l = n2 <= th2 ? n2 : T(th2);
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else if constexpr (traits::is_bool_v<ExportJ>) {
      return std::make_pair(l, n2 <= th2 ? T(1) : T(0));
    } else {  // Jx_or_bool is Jx
      assert(Jx_or_bool.rows() == 1);
      if (n2 <= th2) {
        return std::make_pair(l, Jx_or_bool);
      } else {
        return std::make_pair(l, ExportJ::Zero(1, Jx_or_bool.cols()).eval());
      }
    }
  }
}

/// @brief Hard Truncated L2 Loss: Clip the L2 loss of `x` to a max of `th`,
/// also return the scale {0, 1} or scaled jacobian if given as input `Jx_or_bool`
template <typename T, typename ExportJ = std::nullptr_t>
auto TruncatedLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                   const ExportJ &Jx_or_bool = nullptr) {
  return Truncated(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Huber ////////////////////////

/// @brief Huber: Return a scaled loss @f$ n'= n if n < th, else n'= \sqrt(2.0 * th * n - th²) @f$,
/// also return the scale {1, th/n} or scaled jacobian if given as input `Jx_or_bool`
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Huber(const T &n2, typename traits::params_trait<T>::Scalar th2,
           const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {  // pair (loss, jacobian)
    return Huber(n2.first, th2, n2.second);
  } else {
    using std::max;
    using std::sqrt;
    static_assert(!traits::is_matrix_or_array_v<T>, "`n` must be a scalar");

    if (n2 <= th2) {  // Inlier
      const auto l = n2;
      if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
        return l;
      } else {
        if constexpr (traits::is_bool_v<ExportJ>)
          return std::make_pair(l, T(1));
        else
          return std::make_pair(l, Jx_or_bool);
      }
    } else {  // Outlier
      const auto th = T(sqrt(th2)), n = sqrt(n2);
      const auto l = T(2.0) * th * n - T(th2);
      if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
        return l;
      } else {
        const T J_scale = max<T>(std::numeric_limits<T>::min(), th / n);
        if constexpr (traits::is_bool_v<ExportJ>)
          return std::make_pair(l, J_scale);
        else
          return std::make_pair(l, (J_scale * Jx_or_bool).eval());
      }
    }
  }
}

/// @brief Huber: Return a scaled loss of 'x' such that
/// @f$ n'² = ||x||² if ||x||² < th2, else n'² = 2.0 * th * n - th² @f$,
/// also return the scale {1, th/n} or scaled jacobian if given as input
/// `Jx_or_bool`
/// @note The gradient is then {inlier:x.t(), outlier:x.t() * s}, with @f$s = th / ||x||@f$.
template <typename T, typename ExportJ = std::nullptr_t>
auto HuberLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
               const ExportJ &Jx_or_bool = nullptr) {
  return Huber(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Tuckey ////////////////////////

/// @brief Tukey: return a scaled loss (without the /6)
/// @f$ n'² = n² if n < th, else n'² = 2.0 * h * n - th² @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Tukey(const T &n2, typename traits::params_trait<T>::Scalar th2,
           const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {  // pair (loss, jacobian)
    return Tukey(n2.first, th2, n2.second);
  } else {
    static_assert(!traits::is_matrix_or_array_v<T>, "`n` must be a scalar");
    if (n2 <= th2) {  // Inlier
      const auto s = T(1.0) - n2 / T(th2), s2 = s * s;
      const auto l = T(th2) * (T(1.0) - s2 * s);
      if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
        return l;
      } else {
        const auto J_scale = T(3.0) * (th2 - n2) * (th2 - n2) / (th2 * th2);
        if constexpr (traits::is_bool_v<ExportJ>)
          return std::make_pair(l, J_scale);
        else
          return std::make_pair(l, (J_scale * Jx_or_bool).eval());
      }
    } else {  // Outlier
      const T l = T(th2);
      if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
        return l;
      } else {
        if constexpr (traits::is_bool_v<ExportJ>)
          return std::make_pair(l, T(0));
        else
          return std::make_pair(l, ExportJ::Zero(1, Jx_or_bool.cols()).eval());
      }
    }
  }
}

/// @brief Tukey: Return a scaled loss of 'x' such that
/// @f$ n'² = ||x||² if ||x|| < th, else n'² = 2.0 * h * n - th² @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <typename T, typename ExportJ = std::nullptr_t>
auto TukeyLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
               const ExportJ &Jx_or_bool = nullptr) {
  return Tukey(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Arctan ////////////////////////

/// @brief Arctan: Return a scaled loss
/// @f$ n'² = th * \atan(n² / th) @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Arctan(const T &n2, typename traits::params_trait<T>::Scalar th2,
            const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {  // pair (loss, jacobian)
    return Arctan(n2.first, th2, n2.second);
  } else {
    using std::atan2;
    using std::max;
    using std::sqrt;
    static_assert(!traits::is_matrix_or_array_v<T>, "`n` must be a scalar");
    const T th = T(sqrt(th2));
    const auto l = th * atan2(n2, th);
    if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
      return l;
    } else {
      const auto tmp = n2 * n2 / th2;
      const T J_scale = max<T>(std::numeric_limits<T>::min(), T(1.0) / (tmp + T(1.0)));
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

/// @brief Arctan: Return a scaled loss of 'x' such that
/// @f$ n'² = th * \atan(||x||² / th) @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <typename T, typename ExportJ = std::nullptr_t>
auto ArctanLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                const ExportJ &Jx_or_bool = nullptr) {
  return Arctan(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Cauchy ////////////////////////

/// @brief Cauchy: Return a scaled loss
/// @f$ n'² = th² * \log(1 + n² / th²) @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Cauchy(const T &n2, typename traits::params_trait<T>::Scalar th2,
            const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {  // pair (loss, jacobian)
    return Cauchy(n2.first, th2, n2.second);
  } else {
    using std::log;
    using std::sqrt;
    static_assert(!traits::is_matrix_or_array_v<T>, "`n` must be a scalar");
    const auto s = T(1.0) + n2 / T(th2);
    const auto l = T(th2) * log(s);
    if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
      return l;
    } else {
      const T J_scale = std::max<T>(std::numeric_limits<T>::min(), T(1.0) / s);
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

/// @brief Cauchy: Return a scaled loss of 'x' such that
/// @f$ n'² = th² * \log(1 + ||x||² / th²) @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <typename T, typename ExportJ = std::nullptr_t>
auto CauchyLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                const ExportJ &Jx_or_bool = nullptr) {
  return Cauchy(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// GemanMcClure ////////////////////////

/// @brief GemanMcClure: Return a scaled loss
/// @f$ n'² = n² / (||x||² + th²) @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto GemanMcClure(const T &n2, typename traits::params_trait<T>::Scalar th2,
                  const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {  // pair (loss, jacobian)
    return GemanMcClure(n2.first, th2, n2.second);
  } else {
    using std::log;
    using std::sqrt;
    static_assert(!traits::is_matrix_or_array_v<T>, "`n` must be a scalar");
    const T e2_th2 = n2 + T(th2);
    const auto l = n2 / (e2_th2);
    if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
      return l;
    } else {
      const auto J_scale = th2 / (e2_th2 * e2_th2);
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

/// @brief GemanMcClure: Return a scaled loss of 'x' such that
/// @f$ n' = ||x|| / \sqrt(||x||² + th²) @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <typename T, typename ExportJ = std::nullptr_t>
auto GemanMcClureLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                      const ExportJ &Jx_or_bool = nullptr) {
  return GemanMcClure(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// BlakeZisserman ////////////////////////

/// @brief BlakeZisserman: Return a scaled loss `n'` such that
/// @f$ n'² = -\log(\exp(-n²) + \exp(-th²))  @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto BlakeZisserman(const T &n2, typename traits::params_trait<T>::Scalar th2,
                    const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {  // pair (loss, jacobian)
    return BlakeZisserman(n2.first, th2, n2.second);
  } else {
    using std::exp;
    using std::log;
    using std::sqrt;
    static_assert(!traits::is_matrix_or_array_v<T>, "`n` must be a scalar");
    const auto epsilon = T(exp(-th2));
    const auto l = -log(exp(-n2) + epsilon);
    if constexpr (std::is_null_pointer_v<ExportJ>) {  // no jacobians
      return l;
    } else {
      const auto J_scale = T(1.0) / (epsilon * exp(n2) + T(1.0));
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

/// @brief BlakeZisserman: Return a scaled loss of 'x' such that
/// @f$ n'² = -\log(\exp(-||x||²) + \exp(-th²))  @f$,
/// also return the scale or scaled jacobian if given as input `Jx_or_bool`
template <typename T, typename ExportJ = std::nullptr_t>
auto BlakeZissermanLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                        const ExportJ &Jx_or_bool = nullptr) {
  return BlakeZisserman(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Welsch ////////////////////////

/// @brief Welsch: @f$ \rho(n^2)=\delta^2(1-\exp(-n^2/\delta^2)) @f$,
/// with Jacobian scale @f$ s(n^2)=\exp(-n^2/\delta^2) @f$.
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Welsch(const T &n2, typename traits::params_trait<T>::Scalar th2,
            const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {
    return Welsch(n2.first, th2, n2.second);
  } else {
    const auto l = T(th2) * (T(1) - exp(-n2 / T(th2)));
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else {
      const auto J_scale = exp(-n2 / T(th2));
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

template <typename T, typename ExportJ = std::nullptr_t>
auto WelschLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                const ExportJ &Jx_or_bool = nullptr) {
  return Welsch(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Pseudo-Huber ////////////////////////

/// @brief Pseudo-Huber: @f$ \rho(n^2)=\delta^2(\sqrt{1+n^2/\delta^2}-1) @f$,
/// with Jacobian scale @f$ s(n^2)=1/(2\sqrt{1+n^2/\delta^2}) @f$.
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto PseudoHuber(const T &n2, typename traits::params_trait<T>::Scalar th2,
                 const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {
    return PseudoHuber(n2.first, th2, n2.second);
  } else {
    const auto ratio = T(1) + n2 / T(th2);
    const auto l = T(th2) * (sqrt(ratio) - T(1));
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else {
      const auto J_scale = T(1) / (T(2) * sqrt(ratio));
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

template <typename T, typename ExportJ = std::nullptr_t>
auto PseudoHuberLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                     const ExportJ &Jx_or_bool = nullptr) {
  return PseudoHuber(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Fair ////////////////////////

/// @brief Fair: @f$ \rho(n^2)=2\delta n-2\delta^2\log(1+n/\delta) @f$, where
/// @f$ n=\sqrt(n^2) @f$, with Jacobian scale @f$ s(n^2)=\delta/(\delta+n) @f$.
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Fair(const T &n2, typename traits::params_trait<T>::Scalar th2,
          const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {
    return Fair(n2.first, th2, n2.second);
  } else {
    const T th = T(sqrt(th2));
    const T n = T(sqrt(std::max(n2, T(0))));
    const auto l = T(2) * th * n - T(2) * th2 * log(T(1) + n / th);
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else {
      const auto J_scale = th / (th + n);
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

template <typename T, typename ExportJ = std::nullptr_t>
auto FairLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
              const ExportJ &Jx_or_bool = nullptr) {
  return Fair(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Huberized L1-L2 ////////////////////////

/// @brief Truncated Huber (Huberized L1-L2): quadratic below `c1`, linear between `c1` and
/// `c2`, and constant above `c2`. The scalar overload takes squared thresholds:
/// @f$ \rho(n^2)=n^2 @f$ for @f$ n\le c_1 @f$,
/// @f$ \rho(n^2)=2c_1n-c_1^2 @f$ for @f$ c_1<n\le c_2 @f$, and
/// @f$ \rho(n^2)=2c_1c_2-c_1^2 @f$ for @f$ n>c_2 @f$, where @f$ n=\sqrt{n^2} @f$.
/// Its Jacobian scale is respectively @f$1@f$, @f$c_1/n@f$, and @f$0@f$.
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto HuberizedL1L2(const T &n2, typename traits::params_trait<T>::Scalar c1_squared,
                   typename traits::params_trait<T>::Scalar c2_squared,
                   const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {
    return HuberizedL1L2(n2.first, c1_squared, c2_squared, n2.second);
  } else {
    const T c1 = T(sqrt(c1_squared));
    const T c2 = T(sqrt(c2_squared));
    const T n = T(sqrt(std::max(n2, T(0))));
    T l;
    T J_scale;
    if (n <= c1) {
      l = n2;
      J_scale = T(1);
    } else if (n <= c2) {
      l = T(2) * c1 * n - T(c1_squared);
      J_scale = c1 / n;
    } else {
      l = T(2) * c1 * c2 - T(c1_squared);
      J_scale = T(0);
    }
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else if constexpr (traits::is_bool_v<ExportJ>) {
      return std::make_pair(l, J_scale);
    } else {
      return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

template <typename T, typename ExportJ = std::nullptr_t>
auto HuberizedL1L2Loss(const T &x, typename traits::params_trait<T>::Scalar c1_squared,
                       typename traits::params_trait<T>::Scalar c2_squared,
                       const ExportJ &Jx_or_bool = nullptr) {
  return HuberizedL1L2(SquaredL2(x, Jx_or_bool), c1_squared, c2_squared);
}

template <typename T, typename ExportJ = std::nullptr_t>
auto TruncatedHuber(const T &n2, typename traits::params_trait<T>::Scalar c1_squared,
                    typename traits::params_trait<T>::Scalar c2_squared,
                    const ExportJ &Jx_or_bool = nullptr) {
  return HuberizedL1L2(n2, c1_squared, c2_squared, Jx_or_bool);
}

template <typename T, typename ExportJ = std::nullptr_t>
auto TruncatedHuberLoss(const T &x, typename traits::params_trait<T>::Scalar c1_squared,
                        typename traits::params_trait<T>::Scalar c2_squared,
                        const ExportJ &Jx_or_bool = nullptr) {
  return HuberizedL1L2Loss(x, c1_squared, c2_squared, Jx_or_bool);
}

///////////////////// Hampel ////////////////////////

/// @brief Hampel: a piecewise loss with scale-relative thresholds `delta`, `2*delta`, and
/// `3*delta`. The loss is quadratic inside `delta`, linear between `delta` and `2*delta`,
/// redescending between `2*delta` and `3*delta`, and constant beyond `3*delta`.
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Hampel(const T &n2, typename traits::params_trait<T>::Scalar th2,
            const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {
    return Hampel(n2.first, th2, n2.second);
  } else {
    const T th = T(sqrt(th2));
    const T n = T(sqrt(std::max(n2, T(0))));
    const T a = th;
    const T b = T(2) * th;
    const T c = T(3) * th;
    T l;
    T J_scale;
    if (n <= a) {
      l = n2;
      J_scale = T(1);
    } else if (n <= b) {
      l = a * n;
      J_scale = a / (T(2) * n);
    } else if (n <= c) {
      l = a * b + a * (c * (n - b) - (n * n - b * b) / T(2)) / (c - b);
      J_scale = a * (c - n) / ((c - b) * T(2) * n);
    } else {
      l = a * b + a * (c - b) / T(2);
      J_scale = T(0);
    }
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else if constexpr (traits::is_bool_v<ExportJ>) {
      return std::make_pair(l, J_scale);
    } else {
      return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

template <typename T, typename ExportJ = std::nullptr_t>
auto HampelLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                const ExportJ &Jx_or_bool = nullptr) {
  return Hampel(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Log-cosh ////////////////////////

/// @brief Log-cosh: @f$ \rho(n^2)=\delta^2\log(\cosh(n/\delta)) @f$, where
/// @f$ n=\sqrt(n^2) @f$, with Jacobian scale
/// @f$ s(n^2)=\delta\tanh(n/\delta)/(2n) @f$.
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto LogCosh(const T &n2, typename traits::params_trait<T>::Scalar th2,
             const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {
    return LogCosh(n2.first, th2, n2.second);
  } else {
    const T th = T(sqrt(th2));
    const T n = T(sqrt(std::max(n2, T(0))));
    const auto l = th2 * log(cosh(n / th));
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else {
      const T J_scale = n > T(0) ? th * tanh(n / th) / (T(2) * n) : T(0.5);
      if constexpr (traits::is_bool_v<ExportJ>)
        return std::make_pair(l, J_scale);
      else
        return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

template <typename T, typename ExportJ = std::nullptr_t>
auto LogCoshLoss(const T &x, typename traits::params_trait<T>::Scalar th2,
                 const ExportJ &Jx_or_bool = nullptr) {
  return LogCosh(SquaredL2(x, Jx_or_bool), th2);
}

///////////////////// Barron (CVPR 2019) ////////////////////////

/// @brief Barron CVPR19 robust loss. In addition to the scale `delta`, this loss accepts
/// a shape parameter `alpha`. At `alpha == 2` it becomes the squared loss; at `alpha == 0`
/// it becomes a Cauchy-like log loss. For other finite alpha:
/// @f$ \rho(n^2)=\frac{\delta^2|\alpha-2|}{\alpha}
/// \left(\left(1+\frac{n^2}{\delta^2|\alpha-2|}\right)^{\alpha/2}-1\right) @f$.
template <
    typename T, typename ExportJ = std::nullptr_t,
    std::enable_if_t<!traits::is_matrix_or_array_v<T> && !traits::is_robust_residual_v<T>, int> = 0>
auto Barron(const T &n2, typename traits::params_trait<T>::Scalar th2, double alpha,
            const ExportJ &Jx_or_bool = nullptr) {
  if constexpr (traits::is_pair_v<T>) {
    return Barron(n2.first, th2, alpha, n2.second);
  } else {
    T l;
    T J_scale;
    const T a(alpha);
    if (alpha == T(2)) {
      l = n2 / T(2);
      J_scale = T(1) / T(2);
    } else if (alpha == T(0)) {
      const auto denominator = T(1) + n2 / (T(2) * T(th2));
      l = T(th2) * log(denominator);
      J_scale = T(1) / (T(2) * denominator);
    } else {
      const T abs_a_minus_2 = abs(a - T(2));
      const auto base = T(1) + n2 / (T(th2) * abs_a_minus_2);
      l = T(th2) * abs_a_minus_2 / a * (pow(base, a / T(2)) - T(1));
      J_scale = T(1) / T(2) * pow(base, a / T(2) - T(1));
    }
    if constexpr (std::is_null_pointer_v<ExportJ>) {
      return l;
    } else if constexpr (traits::is_bool_v<ExportJ>) {
      return std::make_pair(l, J_scale);
    } else {
      return std::make_pair(l, (J_scale * Jx_or_bool).eval());
    }
  }
}

template <typename T, typename ExportJ = std::nullptr_t>
auto BarronLoss(const T &x, typename traits::params_trait<T>::Scalar th2, double alpha,
                const ExportJ &Jx_or_bool = nullptr) {
  return Barron(SquaredL2(x, Jx_or_bool), th2, alpha);
}

namespace detail {

template <typename LossTag, typename Scalar>
auto RobustLossAndWeight(Scalar squared_norm, Scalar delta2, double alpha = 0.0,
                         Scalar upper_delta2 = Scalar(0)) {
  if constexpr (std::is_same_v<LossTag, HuberTag>) {
    return Huber(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, CauchyTag>) {
    return Cauchy(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, TukeyTag>) {
    return Tukey(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, TruncatedTag>) {
    return Truncated(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, ArctanTag>) {
    return Arctan(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, GemanMcClureTag>) {
    return GemanMcClure(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, BlakeZissermanTag>) {
    return BlakeZisserman(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, WelschTag>) {
    return Welsch(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, PseudoHuberTag>) {
    return PseudoHuber(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, FairTag>) {
    return Fair(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, HuberizedL1L2Tag>) {
    return HuberizedL1L2(squared_norm, delta2, upper_delta2, true);
  } else if constexpr (std::is_same_v<LossTag, HampelTag>) {
    return Hampel(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, LogCoshTag>) {
    return LogCosh(squared_norm, delta2, true);
  } else if constexpr (std::is_same_v<LossTag, BarronTag>) {
    return Barron(squared_norm, delta2, alpha, true);
  } else {
    static_assert(std::is_same_v<LossTag, void>, "Unsupported robust residual loss");
  }
}

}  // namespace detail

/** @} */

}  // namespace tinyopt::losses

namespace tinyopt {

template <typename... Args>
auto Residuals(Args &&...args) {
  return std::tuple<std::decay_t<Args>...>(std::forward<Args>(args)...);
}

}  // namespace tinyopt
