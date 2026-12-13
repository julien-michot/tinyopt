
# API Documentation

For C callers, including dynamic and generated fixed-size float/double entrypoints, see the
[C API guide](c.md).
For installing Tinyopt and linking either the C++ headers or C library from CMake, see
[Installation and Usage](../guides/installation.md).

## Basic Concepts

In Tinyopt, you define two things
* The parameters `x`
* The Cost, Residuals or Accumulation functions

### Parameters

As of today, you can only pass on *one* parameter `x` to the Optimizer. There is a trick that allows
you to pack all parameters together. See [here](how-to-avoid-data-copies).
They can be float, double or a struct/class of your preference as long as a trait is defined or
the struct/class has expected members, see the [Supported Types](supported-types).

### Cost, Residuals and Accumulation functions

Depending on what you're trying to minimize, you have to provide different types of functions.

**Cost functions** (for general, unconstrained optimizations)

This is the most general function type, it takes *one* argument, the parameters and
return a Scalar value: the cost that will be minimized.
Automatic differentiation will be called in order to compute the jacobians/gradients.

Example: `double(const T &x);` with `T` being one of the [supported types](supported-types).

**Residuals functions**  (for NLLS optimizations)

A Residuals function only takes a single input argument (the parameters) and must returns a
Vector/Matrix or single scalar: the residuals. They are used for NLLS problems only.
Automatic differentiation will be called in order to compute the jacobians/gradients.

Example: `VecX(const T &x);`.

**Accumulation Function**

The above two cost and residuals functions are converted internally to an Accumulation function with
the automatic differentiation. But this step takes time and memory so `tinyopt` gives you
a way to directly accumulate the residuals and update the gradient (and Hessian), this is what
the Accumulation functions are.

An Accumulation function takes 2 to 3 input arguments:
* the parameters `x`,
* the gradient `g`,
* the Hessian `H`, optionally if you want to use (pseudo-)second order solvers.
It must returns a single scalar, the total cost, or a `Cost` struct in which you can store extra
info such as number of residuals, inliers ration, etc.

You are expected to accumulate all your residuals and update the gradient (and Hessian) in that
Accumulation function, manually, by yourself, like a grown up!

This is the **FASTEST** way to optimize something so if execution time matters, use this one!

Example: `Cost(const T &x, Vec3 &gradient, Mat3 &hessian);`.
The `Gradient` type must be a Eigen::Vector, The Hessian Type must be either a dense or sparse Eigen Matrix.


## Full Documentation

Browse the full [Tinyopt documentation](https://julien-michot.github.io/tinyopt/).
It's packed with all the juicy details, and maybe a few hidden jokes if you look hard enough.

For configuration flags and their defaults, see [CMake Options](../guides/cmake-options.md).

## Simple API

`tinyopt` is inspired by the simple syntax of python so it is very developer friendly*, just call `Optimize` and give it something to optimize, say `x` and something to minimize.

`Optimize` performs automatic differentiation so you just have to specify the residual(s),
no jacodians/derivatives to calculate because you know the pain, right? No pain, vanished, thank you Julien.


\* but not compiler friendly, sorry gcc/clang but you'll have to work double because it's all templated.

### Example: What's the square root of 2?
Beause using `std::sqrt` is over hyped, let's try to recover it using `tinyopt`, here is how to do:

```cpp
// Define 'x', the parameter to optimize, initialized to '1' (yeah, who doesn't like 1?)
double x = 1;
Optimize(x, [](const auto &x) { return x * x - 2.0; }); // Let's minimize ε = x*x - 2
// 'x' is now √2, amazing.
```
That's it. Is it too verbose? Well remove the comments then. Come on, it's just two lines, I can't do better.

### Selecting an optimizer

`Optimize()` defaults to Levenberg-Marquardt. Select Powell's DogLeg or nonlinear conjugate
gradient with `Options::Solver::DogLeg` or `Options::Solver::ConjugateGradient`. All algorithms
are available without optimizer-specific CMake switches. For repeated optimizations, use the
order-specific optimizer directly:

```cpp
Options options;
options.dl.radius_init = 1.0f;
const auto sum = dl::Optimizer<Mat2>(options)(x, residuals);
```

See [CMake Options](../guides/cmake-options.md) for the default values and configuration details.

### Parallel factor accumulation

Include `<tinyopt/optimize_parallel.h>` to use `OptimizeParallel()` directly, or include
`<tinyopt/tinyopt.h>` for the umbrella API.

OpenMP support is enabled by default when available. Set `Options::num_threads` to control
parallel operations (`1` keeps the serial path, `0` uses the available maximum). Ordinary
single-callback `Optimize()` functions remain serial because Tinyopt cannot assume that a user
callback is thread-safe. For independent factors, use `OptimizeParallel()` and accumulate each
factor's cost, gradient, and Hessian into the supplied thread-local accumulators. The callback may
use a dense Hessian, an Eigen sparse matrix, or a Tinyopt block-sparse matrix:

```cpp
Options options;
options.num_threads = 8;
const auto summary = OptimizeParallel(x, factors.size(), factor, options);
```

The callback has the form
`Cost(Index factor_index, const X& x, Gradient& gradient, Hessian& hessian)`. For sparse and
block-sparse Hessians, each worker accumulates into a private matrix with the full problem
dimensions; only entries or blocks touched by that worker's factors are stored. Partial Hessians
are merged before the linear solve. Factors must add their contributions to the supplied matrices;
for example, sparse factors should use `coeffRef(row, col) += value`, not replace the matrix with
`setFromTriplets()`. Overlapping entries or blocks can be present in more than one worker's partial
Hessian, so peak memory depends on factor overlap and thread count. Parallel reductions may change
floating-point summation order; using one thread retains the serial accumulation order. Fixed-size
optimizations configured with `TINYOPT_ENFORCE_NO_DYNAMIC_ALLOCATIONS` stay serial. Without OpenMP,
all calls use the serial implementation.

For automatic differentiation, a factor may instead return one scalar or column-vector residual
block, or a tuple of residual blocks, from a Jet-compatible callback. The return type selects the
shape: keep returning one block for a single residual, and return a tuple only when the factor has
multiple distinct blocks. Tuple blocks can use different robust losses and thresholds:

```cpp
auto factor = [&](Index i, const auto& value) {
  const auto geometric = (value - target).eval();
  const auto prior = (value - prior_target).eval();
  return Residuals(losses::Huber(geometric, 1.0), losses::Cauchy(prior, 0.2));
};
const auto summary = OptimizeParallel(x, factors.size(), factor, options);
```

Tinyopt differentiates each factor and accumulates each block's Gauss–Newton contribution. This
overload supports scalar or vector blocks and requires optimizer autodiff to be enabled. Use the
explicit-accumulator form for custom Hessians. The residual-wrapper API provides Huber, Cauchy,
Tukey, Truncated, Arctan, GemanMcClure, BlakeZisserman, Welsch, Pseudo-Huber, Fair,
Huberized L1-L2 / Truncated Huber, Hampel, log-cosh, and Barron (CVPR19) wrappers.

### Experimental SYCL factor accumulation

The optional `<tinyopt/optimize_parallel_sycl.h>` header defines a distinct overload that accepts a
`sycl::queue` and a device-callable factor returning `SyclFactorContribution<Scalar, Dims>`. It
currently supports fixed-size dense floating-point Eigen column vectors only. Factor code and its
captures must be valid in a device kernel; arbitrary host callbacks, dynamic or sparse parameter
types, and device-side linear solves are not supported. The optimizer and solve remain on the host.

AdaptiveCpp can target multiple SYCL backends, but the required compiler, runtime, and device support
are backend-specific. The CPU/OpenMP path passes a focused test on an Intel Core i7-10750H. CUDA
GPU testing passes in the CUDA container on an RTX 2070. AMD and Intel GPU paths have not been
validated; do not infer support for every SYCL-capable device from the API's use of SYCL.

Run the CPU test with `pixi run test-sycl-cpu`. The experimental CUDA tasks are
`pixi run build-bench-sycl-cuda`, `pixi run test-sycl-cuda`, and
`pixi run run-bench-sycl-cuda`. The benchmark executable contains both a small dense example and a
large block-sparse BA accumulation workload (100 cameras, 50,000 points). The sparse benchmark
evaluates observations and forms the normal-equation blocks on the GPU, then copies those blocks to
the host. It measures accumulation only and does not include a solver call; the existing
block-sparse solver remains unchanged on the host. This specialized benchmark does not extend the
public API to sparse SYCL parameters. On the tested RTX 2070, the original buffer-based
implementation measured 57.8 ms on CUDA versus 36.2 ms for serial CPU accumulation on the
100-camera/50,000-point workload. A follow-up with persistent device-USM storage, fused observation
evaluation/camera-block accumulation, cooperative camera-tile reductions, and one output transfer
measured 20.62 ms on CUDA versus 37.32 ms for serial CPU (median of two 30-sample runs, about 1.81x
faster). This result is specific to the tested RTX 2070 and workload, not a general GPU performance
guarantee. The separate 9-parameter dense microbenchmark's initial single-run result is preliminary
and does not predict large-BA speedup.

### Exporting and Extracting Covariance

Tinyopt provides high-performance, zero-allocation covariance extraction directly through the optimizer's linear solver.

#### Preferred: Direct Optimizer Covariance
Calling `optimizer.Covariance(options)` directly inverts the linear system without intermediate sparse or dense conversions:
- **Dense systems**: Inverted via LLT/LDLT factorization.
- **Block-Tridiagonal systems**: Inverted in strictly $\mathcal{O}(N)$ operations with zero dynamic memory allocation using Takahashi's backward recurrence, returning a `BlockTridiagMatrix` containing all diagonal and superdiagonal blocks.
- **Block-Sparse systems**: Inverted directly via `BlockSparseLDLT`, preserving block sparsity.

```cpp
Vec2 x = Vec2::Zero();
auto residuals = [](const auto &value) {
  return (value - Vec2(1.0, 2.0)).eval();
};

Options options;
lm::Optimizer<Mat2> optimizer(options);
const auto summary = optimizer(x, residuals);

// Direct native covariance:
if (const auto covariance = optimizer.Covariance()) {
  std::cout << "Covariance:\n" << *covariance << "\n";
}

// 1-sigma standard deviations:
const auto std_devs = optimizer.BlockStandardDeviations();

// Single block covariance:
const auto block_00 = optimizer.BlockCovariance(0, 0);
```

#### Covariance Options
Configure behavior using `CovarianceOptions`:
- `options.zero_fixed_variances`: (Default: `true`) Zeroes the variances and cross-covariances of fixed gauge parameters, returning the true conditional covariance matrix.
- `options.scale_by_residual_variance`: Scales covariance by the unbiased measurement variance estimate $s^2 = \frac{\|r\|^2}{m - n}$.
- `options.damping_lambda`: Optional regularization factor $\lambda$ added to the diagonal ($H + \lambda I$).

```cpp
CovarianceOptions cov_opts;
cov_opts.zero_fixed_variances = true;
cov_opts.scale_by_residual_variance = true;
const auto cov = optimizer.Covariance(cov_opts);
```

#### Fast Schur Complement Marginals (Bundle Adjustment / SLAM)
For systems structured with reduced variables (e.g. camera poses) and eliminated variables (e.g. 3D landmarks), calling `optimizer.SchurCovariance()` extracts marginals without inverting the full joint system:
- `schur_cov.reduced()`: Dense covariance matrix of the reduced parameter block ($\Sigma_{rr} = S^{-1}$).
- `schur_cov.eliminated_block<Dim>(point_index)`: Exact marginal covariance block of 3D point $k$ computed in $\mathcal{O}(k^2)$ operations where $k$ is the number of cameras observing point $k$.
- `schur_cov.eliminated_blocks<Dim>()`: All point marginal covariance blocks.

```cpp
auto schur_cov = optimizer.SchurCovariance();
// Camera pose covariance (size N_cameras * 6):
const auto cov_cameras = schur_cov.reduced();

// Exact 3x3 marginal covariance of landmark 42:
const Matrix<double, 3, 3> cov_pt42 = schur_cov.eliminated_block<3>(42);
```

#### Dynamic Fallback via Summary
Final covariance export is opt-in: set `options.exp.final_cov = true` before calling the optimizer.
`Summary::final_cov` stores the result in the representation selected by
`options.exp.final_cov_pattern`. Covariances are always stored in single precision (`float`) after
the inverse has been computed in the solver's native scalar type. Access the variant directly with
`std::get` (or `std::get_if` when the active representation is not known):

```cpp
Options options;
options.exp.final_cov = true;
options.exp.final_cov_pattern = CovariancePattern::Auto;
const auto summary = Optimize(x, residuals, options);
if (summary.has_final_cov()) {
  std::visit([](const auto& cov) { std::cout << cov << "\n"; }, summary.final_cov);
}
```

| `CovariancePattern` | `Summary::final_cov` storage |
| --- | --- |
| `Auto` | Native structure (`MatXf`, `SparseMatf`, `BlockSparseMatX<float>`, or `BlockTridiagMatX<float>`) |
| `FullDense` | `MatXf` |
| `PreserveSparsity` | `SparseMatf` restricted to the Hessian sparsity pattern |
| `BlockDiagonal` | Diagonal blocks only (`MatXf`, `SparseMatf`, `BlockSparseMatX<float>`, or `BlockTridiagMatX<float>`) |
| `SchurPartitioned` | Falls back to `Auto`; structured Schur storage is not part of `Summary` |

For BFGS, `Optimizer::Covariance()` returns its learned inverse-Hessian estimate. This is also
copied into `Summary::final_cov` when final covariance export is enabled.

### Optimizer namespaces

The direct optimizer APIs are grouped by algorithm. Include the corresponding optimizer header to
use each namespace:

| Namespace | API | Purpose |
| --- | --- | --- |
| <a href="doxygen/namespacetinyopt_1_1dl.html">`tinyopt::dl`</a> | `dl::Optimizer<Hessian>` | Powell's DogLeg for nonlinear least squares. |
| <a href="doxygen/namespacetinyopt_1_1bfgs.html">`tinyopt::bfgs`</a> | `bfgs::Optimizer<Gradient>` | Full-memory BFGS for smooth scalar objectives. |
| <a href="doxygen/namespacetinyopt_1_1cg.html">`tinyopt::cg`</a> | `cg::Optimizer<Gradient>` | Nonlinear conjugate gradient for smooth scalar objectives. |
| <a href="doxygen/namespacetinyopt_1_1nlls.html">`tinyopt::nlls`</a> | `nlls::Optimizer<Hessian>` | Nonlinear least squares, defaulting to Levenberg-Marquardt. |

For example, the direct DogLeg API is available independently of the global solver dispatch:

```cpp
#include <tinyopt/optimizers/dl.h>

tinyopt::Options options;
tinyopt::dl::Optimizer<tinyopt::Mat2> optimizer(options);
const auto summary = optimizer(x, residuals);
```

### BFGS and L-BFGS

BFGS and L-BFGS are first-order algorithms. BFGS stores a dense inverse Hessian and requires
quadratic memory in the parameter count. L-BFGS stores a bounded history of step/gradient pairs and
uses the two-loop recursion, so its memory is linear in the parameter count and history length.

Both option groups expose initial `step_size`, multiplicative `step_reduction` after rejected
steps, bounded `step_growth` after accepted steps, and a `curvature_threshold` for skipping
unstable updates. L-BFGS additionally accepts `history_size` (default 8; its compile-time capacity
can be selected on `lbfgs::Optimizer` when needed).

```cpp
Options options;
options.lbfgs.history_size = 8;
const auto sum = lbfgs::Optimizer<VecX>(options)(x, objective);
```

### Line Search

Tinyopt provides built-in 1D line search algorithms in `OptimizerCore`, making them available across all optimizers:

- `Options::LineSearchMethod::None` (default): Applies the computed solver step directly without inner iterations.
- `Options::LineSearchMethod::Backtracking`: Contraction line search enforcing the Armijo sufficient decrease condition:
  $$f(x + \alpha \Delta x) \le f(x) + c_1 \alpha \nabla f(x)^T \Delta x$$
- `Options::LineSearchMethod::Wolfe`: Armijo condition combined with safeguarded quadratic polynomial interpolation to determine trial step lengths.
- `Options::LineSearchMethod::GoldenSection`: Derivative-free 1D Golden Section search along the descent ray.

Line search is configured via `options.line_search`:

```cpp
Options options(Options::Solver::BFGS);
options.line_search.method = Options::LineSearchMethod::Backtracking;
options.line_search.c1 = 1e-4f;           // Armijo parameter (default 1e-4)
options.line_search.contraction = 0.5f;   // Step contraction factor in (0, 1)
options.line_search.initial_step = 1.0f;  // Initial step multiplier
options.line_search.min_step = 1e-12f;    // Minimum step length
options.line_search.max_iters = 20;       // Max line search iterations
```

### Example: Fitting a circle to a set of points
In this use case, you're given `n` 2D points your job is to fit a circle to them.
Today is your lucky day, `tinyopt` is here to help! Let's see how.

```cpp
Mat2Xf obs(2, n); // fill the observations (n 2D points)

// loss is the sum of || ||p - center||² - radius² ||
auto loss = [&obs]<typename Derived>(const MatrixBase<Derived> &x) {
  using T = typename Derived::Scalar;
  const auto &center = x.template head<2>(); // the first two elements are the cicle position
  const auto radius2 = x.z() * x.z(); // the last one is its radius, taking the square to avoid a sqrt later on
  // Here we compute the squared distances of each point to the center
  auto residuals = (obs.cast<T>().colwise() - center).colwise().squaredNorm();
  // Here we compute the difference of of squared distances are the circle's squared radius
  return (residuals.array() - radius2).eval();
  // Make sure the returned type is a scalar or Eigen::Matrix (thus the .eval())
};


// Define 'x', the parameter to optimize, using the following parametrization: x = {center (x, y), radius}
Vec3 x(0, 0, 1);
Optimize(x, loss); // Optimize!
// 'x' should have converged to a reasonable cicle
std::cout << "Residuals: " << loss(x) << "\n"; // Let's print the final residuals
```

Ok so this is quite more verbose than in the first example but I'm trying to help you understand the syntax, it's easy no?

## Supported Types

With `tinyopt`, you can directly optimize several types of parameters `x`, namely

* `float` or `double` scalar types
* `std:array` of scalars or another type
* `std::vector` of a scalars or another type
* `Eigen::Vector` of fixed or dynamic size
* `Eigen::Matrix` of fixed or dynamic size
* Your custom class or struct, see [User defined parameters](#user-defined-parameters)

You can also use any levels of nesting for known types, e.g. `std::array<Vec2f, 2>` or  `std::pair<std::vector<Vec3>, VecX>`.

`tinyopt` will detect whether the size is known at compile time and use this information to make the optimization faster.

Residuals of the following types can also be returned

* `float` or `double` (or the typename `T`, typically a `Jet<S,N>`)
* `Eigen::Vector` or `Eigen::Matrix`

## Advanced API

### Direct Accumulation, a faster - but manual - way.

When working with more than one residual, `tinyopt` lets you avoid storing a full residual vector. This is the best option when you already know the Jacobian and want the most efficient accumulation path. The manual accumulation style is usually much faster than using a residual-vector callback because it avoids temporary buffers and directly updates the gradient and Hessian in place.

For example, when the objective is a nonlinear least-squares problem with residuals $r(x)$ and Jacobian $J$, then the gradient is $J^T r$ and the Hessian approximation is $J^T J$. You can accumulate those directly:

```cpp

// Define 'x', the parameter to optimize, initialized to '1'
double x = 1;

// Define the residuals / loss function, here ε² = ||x*x - 2||²
auto loss = [](const auto &x, auto &grad, auto &H) {
  float res = x * x - 2; // since we want x to be sqrt(2), x*x should be 2
  float J   = 2 * x; // residual's jacobian/derivative w.r.t x
  // Manually update the Hessian H ~= Jt * J and Gradient = Jt * residuals
  if constexpr (!traits::is_nullptr_v<decltype(grad)>) { // Gradient requested?
    H(0, 0) = J * J;   // normal matrix (initialized to 0s before so only update what is needed)
    grad(0) = J * res; // gradient (half of it actually)
  }
  // Return both the norm and the number of residuals (here, we have only one)
  return Cost(std::sqrt(res*res), 1);
};

// Setup optimizer options (optional)
Options options;
options.linear.method = LinearSolverMethod::QR;
options.opt.grad_clipping = 10.0f;
options.stop.max_iters = 100;
// Optimize!
const auto &sum = Optimize(x, loss, options);
// 'x' is now std::sqrt(2.0), you can check the convergence with sum.Converged()
```

### Stopping Criteria

Configure convergence criteria in `options.stop`:

| Field | Description | Default |
| --- | --- | --- |
| `max_iters` | Maximum successful iterations | `50` |
| `min_error` | Minimum objective cost ($f(x) < \text{tol}$) | `1e-12` |
| `min_rerr_dec` | Minimum relative cost decrease ($(f_{k-1} - f_k) / f_{k-1} < \text{tol}$) | `1e-10` |
| `min_step_norm2` | Minimum squared parameter step norm ($\|\Delta x\|_2^2 < \text{tol}$) | `1e-14` |
| `min_step_rel_norm2` | Minimum relative squared step norm ($\|\Delta x\|_2^2 / (\|x\|_2^2 + \text{tol}) < \text{tol}$, $0.0$ to disable) | `0.0` |
| `min_grad_norm2` | Minimum squared gradient norm ($\|\nabla f\|_2^2 < \text{tol}$) | `1e-18` |
| `min_grad_max` | Minimum gradient infinity norm ($\|\nabla f\|_\infty = \max_i |\nabla f_i| < \text{tol}$, `0.0` to disable) | `0.0` |
| `max_consec_failures` | Maximum consecutive rejected trial steps | `5` |
| `max_total_failures` | Maximum total rejected trial steps ($0$ disables) | `0` |
| `max_duration_ms` | Maximum optimization duration in milliseconds ($0$ disables) | `0` |

`min_grad_max` checks the $\ell_\infty$ norm of the gradient vector, providing a dimension-independent gradient tolerance directly comparable to Ceres Solver's `gradient_tolerance`.

`min_step_rel_norm2` checks the relative squared parameter displacement $\|\Delta x\|_2^2 / (\|x\|_2^2 + \text{tol}) < \text{tol}$, matching Ceres Solver's relative parameter tolerance (`parameter_tolerance`) on any parameter type that satisfies the `norm2` trait.

### Following the iterates

`options.stop.step_callback` is called after every update of the parameters with the step `dx`
that was added to them and `is_rollback`, which is true when a rejected step is undone (`dx` is
then the negated step). Summing the `dx` of all calls therefore tracks the current parameters, so
the optimizer path can be recorded or plotted. Return `true` to stop the optimization
(`StopReason::kUserStopped`).

```cpp
Vec2 x(-1.2, 1.0), path = x;
std::vector<Vec2> trajectory{x};
Options options;
options.stop.step_callback = [&](const VecXf &dx, bool is_rollback) {
  path += dx.cast<double>();
  if (is_rollback) trajectory.pop_back();  // the rejected point is dropped
  else trajectory.push_back(path);
  return false;  // keep going
};
Optimize(x, residuals, options);
```

For second order solvers, `H` and `grad` are the only things you need to update for LM to solve the normal equations and optimize `x`. It looks a bit rustic I know but we can't all live in a fancy city with sleek buidlings,
sometimes it's good to go back to your (square) roots, so take your boots and start coding.

*NOTE* that you only need to fill the upper triangle part only since `H` is assumed to be symmetric.
The default linear solver is `LinearSolverMethod::LDLT`. Solver implementations are controlled at
configure time: `TINYOPT_ENABLE_LINEAR_SOLVER_LDLT` is ON by default; `TINYOPT_ENABLE_LINEAR_SOLVER_LLT`, `TINYOPT_ENABLE_LINEAR_SOLVER_LU`,
`TINYOPT_ENABLE_LINEAR_SOLVER_QR`, and `TINYOPT_ENABLE_LINEAR_SOLVER_SVD` (all OFF by default).
LU and QR select Eigen's dense or sparse decomposition based on Hessian storage. `SVD` is dense-only
and requires `TINYOPT_ENABLE_LINEAR_SOLVER_SVD=ON`. With the default threshold of `0`, it uses
Eigen's default cutoff; set a positive `svd_relative_threshold` to compute a pseudoinverse step,
treating singular values at or below `svd_relative_threshold * largest_singular_value` as zero:

```cpp
Options options;
options.linear.method = LinearSolverMethod::SVD;
options.linear.svd_relative_threshold = 1e-8;
```

Since Tinyopt solves the accumulated normal equations, the cutoff is applied to the Hessian
approximation `J.transpose() * J`, not directly to the Jacobian.

The optional SuiteSparse CHOLMOD backend solves sparse positive-definite systems. Enable it with
`-DTINYOPT_ENABLE_SUITESPARSE=ON` and install SuiteSparse. Compressed Eigen sparse Hessian arrays are
passed directly to CHOLMOD; Tinyopt compresses the optimizer's Hessian in place before solving.
Uncompressed matrices passed directly to `SolveLinearSystem` are exposed as CHOLMOD unpacked CSC
views, so the sparse matrix is not copied or modified.
Select it with `options.linear.method = LinearSolverMethod::SuiteSparse`:

```cpp
Options options;
options.linear.method = LinearSolverMethod::SuiteSparse;
```

The `IncompleteCholesky` solver provides modified incomplete Cholesky factorization with dual thresholding for sparse systems (`Eigen::IncompleteCholesky`). It is enabled by default (`TINYOPT_ENABLE_LINEAR_SOLVER_INCOMPLETE_CHOLESKY=ON`). You can configure the initial diagonal shift parameter via `LinearSolverOptions::initial_shift` (default `1e-3`):

```cpp
Options options;
options.linear.method = LinearSolverMethod::IncompleteCholesky;
```

For iterative sparse systems, select preconditioned conjugate gradients and configure its
preconditioner through the same `Options::linear` group:

```cpp
Options options;
options.linear.method = LinearSolverMethod::Pcg;
options.linear.pcg_preconditioner = PcgPreconditioner::BlockJacobi;
options.linear.pcg_tolerance = 1e-8;
options.linear.pcg_max_iters = 1000;
```

PCG supports diagonal, incomplete-Cholesky, modified incomplete-Cholesky, threshold
incomplete-Cholesky, block-Jacobi, Schur-Jacobi, additive-Schwarz, and two-level additive-Schwarz
preconditioning. Block-based preconditioners use the block layout from `BlockSparseMatrix`; sparse
matrices without block metadata use scalar blocks. `pcg_fill_level` configures symbolic fill for
incomplete-Cholesky variants, and `pcg_drop_tolerance` configures threshold dropping.

Levenberg-Marquardt can avoid assembling the Hessian when its accumulator provides
`hessian_vector(x, direction, output)` and `hessian_diagonal(x, output)`, plus a gradient-only
overload. These capabilities are detected at compile time. Matrix-free PCG supports the diagonal
preconditioner and an optional `apply_preconditioner(x, rhs, output)` selected by
`PcgPreconditioner::UserProvided`. Use sparse Hessian storage to avoid allocating a dense placeholder;
matrix-free mode currently does not support fixed or Schur-reduced parameters, covariance output, or
the assembled-only PCG preconditioners.

Pixi provides `pixi run test-suitesparse` for the dedicated solver test and
`pixi run bench-suitesparse` for the sparse benchmark.

SuiteSparse components have separate licenses. CHOLMOD's Cholesky module is
LGPL-2.1-or-later, while its optional Supernodal module is GPL-2.0-or-later.
Review the upstream [SuiteSparse license notices](https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/dev/LICENSE.txt)
and the modules enabled in your build when assessing distribution requirements.

### Checking Gradients

Manually filling the gradient and eventually the Hessian (approximation as Jt*J) can be a shaky process because you know, your math might not be as sharp as you would like! So tinyopt provides a function that checks them for you, how nice!
It does not check your second derivatives, sorry, only if H is `Jt*J`.

The relevant functions are `CheckGradient` for general optimizations and `CheckResidualsGradient` for non-linear least squares.
You can do this type of checks for NLLS:
```cpp
// First, define your residuals (for NLLS)
auto residuals = [&](const auto &x, auto &grad, auto &H) {
  float res = x * x - 2;  // since we want x to be sqrt(2), x*x should be 2
  float J = 2 * x;        // residual's jacobian/derivative w.r.t x
  // Manually update the hessian and gradient
  if constexpr (!traits::is_nullptr_v<decltype(grad)>) {
    grad(0) = J * res;
    H(0, 0) = J * J;
  }
  return res; // Returns the residual
};
// Let's check the gradient and Hessian approx.
float x = 1;
REQUIRE(diff::CheckResidualsGradient(x, residuals)); // well, let's check my math!

// Ok, let's optimize then!
auto loss = [&](const auto &x, auto &grad, auto &H) {
  const auto r = residuals(x, grad, H);
  return std::abs(r); // or r²
};
Optimize(x, loss);
```
Note that
* we use numerical differentiation so that you don't need all the castings, but then you may need to adjust the epsilon, e.g. `CheckResidualsGradient(x, res, 1e-3)`.
* you cannot check the loss function directly for NLLS, you can only check the residuals' gradients.

For general optimization it's simpler:

```cpp
auto loss = [&](const auto &x, auto &grad) {
  double y = x - 42.0;
  double cost = 3 * y * y + std::pow(y, 4.0) - 2.0;
  if constexpr (!traits::is_nullptr_v<decltype(grad)>)
    grad(0) = 2 * 3 * y + 4 * std::pow(y, 3.0);
  return cost;
};

double x = 40.1;
REQUIRE(diff::CheckGradient(x, loss, 1e-3)); // well, let's check my math!
Optimize(x, loss); // ok, let's optimize
```

### Sparse Systems

Ok so you have quite large and sparse systems? Just tell `Tinyopt` about it by simply
defining you loss to have a `SparseMat &H` type instead of a Dense Matrix or `auto`.

*NOTE* that automatic differentation is not supported for sparse Hessian matrices but is for first order solvers.
In that case, simply use this loss signature `auto loss = []<typename T>(const auto &x, SparseMatrix<T> &gradient)`.

```cpp
auto loss = [](const auto &x, auto &grad, SparseMat &H) {
  // Define your residuals
  const VecX res = 10 * x.array() - 2; // the residuals
  // Update the full gradient matrix, using the Jacobian J of the residuals w.r.t 'x'
  MatX J = Matx::Zero(res.rows(), x.size());
  for (int i = 0; i < x.size(); ++i) J(i, i) = 10;
  grad = J.transpose() * res;
  // Update the (approx. or real) Hessian
  std::vector<Eigen::Triplet<double>> triplets;
  triplets.reserve(x.size());
  for (int i = 0; i < x.size(); ++i) triplets.emplace_back(i, i, 10 * 10);
  H.setFromTriplets(triplets.begin(), triplets.end());
  // Returns the norm + number of residuals
  return Cost(res.squaredNorm(), res.size()); // you can also return Cost(res), we'll take it's squared L2 norm!
};

```

As an alternative, you can use the `gn::Optimizer<SparseMatX>` class instead of the `Optimize` function.

There are many ways to fill `H` in Eigen, have a look at `tests/cpp/sparse.cpp` for some examples.

### User defined parameters

Let's say you have a fancy class/struct, say a `Rectangle` and you want to optimize its dimensions.
For instance,

```cpp
template <typename T> // Template is only needed if you need automatic differentiation
struct Rectangle {
  T area() const { return (p2 - p1).norm(); }
  T width() const { return p2.x() - p1.x(); }
  T height() const { return p2.y() - p1.y(); }
  Eigen::Vector<T, 2> center() const { return T(0.5) * (p1 + p2); }
  Eigen::Vector<T, 2> p1, p2; // top left and bottom right positions
};
```

Now if you wan to simply call `Optimize(rectangle, loss)` on your rectangle struct, you need to either add specific members and methods or use
a trait specialization of `params_trait` for you object type:

`Dims` is the compile-time dimension of the local update vector (the tangent or manifold
dimension), and `dims(value)` is its runtime counterpart when that size is dynamic. For ordinary
Euclidean parameters this equals the number of stored scalar coordinates. For manifold-valued
parameters it is the number of degrees of freedom in a local update, not the ambient storage
dimension; Tinyopt does not require a separate ambient-dimension declaration because the parameter
type already carries its storage shape. `plus_eq` receives a delta with this local dimension.

```cpp
namespace tinyopt::traits { // must be defined in tinyopt::traits

template <typename T>
struct params_trait<Rectangle<T>> {
  using Scalar = T;              // The scalar type
  static constexpr Index Dims = 4; // Tangent dimension (use Eigen::Dynamic if unknown)
  // Runtime tangent dimension [OPTIONAL, if Dims is known)
  static int dims(const Rectangle<T> &) { return Dims; }

  // Convert a Rectangle to another type 'T2', e.g. T2 = Jet<T> [OPTIONAL, if no Jet]
  // Not needed if you use manual Jacobians instead of automatic differentiation
  template <typename T2> static Rectangle<T2> cast(const Rectangle<T> &rect) {
    return Rectangle<T2>(rect.p1.template cast<T2>(),
                         rect.p2.template cast<T2>());
  }

  // Define how to update the object members (parametrization and manifold)
  static void plus_eq(Rectangle<T> &rect,
                     const Eigen::Vector<Scalar, Dims> &delta) {
    // In this case delta is defined as 2 deltas for p1 and p2: [dx1, dy1, dx2, dy2]
    rect.p1 += delta.template head<2>();
    rect.p2 += delta.template tail<2>();
  }
};

} // namespace tinyopt::traits
```

You can also skip the trait all together if you add these members and methods directly to the class.
Now you can start optimizing your custom object, e.g.

```cpp
// Let's say I want the rectangle area to be 10*20, the width = 2 * height and
// the center at (1, 2).
auto loss = [&]<typename T>(const Rectangle<T> &rect) {
  using std::max;
  Eigen::Vector<T, 4> residuals;
  residuals[0] = rect.area() - 10.0f * 20.0f;
  residuals[1] = 100.0f * (rect.width() / max(rect.height(), T(1e-8f)) -
                            2.0f); // the 1e-8 is to prevent division by 0
  residuals.template tail<2>() = rect.center() - Eigen::Vector<T, 2>(1, 2);
  return residuals;
};

Rectangle rectangle;
Optimize(rectangle, loss);
// That's it, rectangle is now fitted to your loss
```

### How to avoid data copies?

`ParamsWrapper` adapts existing parameter storage so Tinyopt can update it in place. Store a
reference to avoid copying the original parameters. The wrapped type must provide a `Scalar`, a
`params_trait` implementation, and an `operator+=` that applies the tangent update (including any
manifold logic). Its existing `params_trait` is also used to report the dimensions and cast the
parameters for automatic differentiation.

```cpp
#include <tinyopt/params_wrapper.h>

MyParameters parameters;
ParamsWrapper<MyParameters&> x(parameters);
Optimize(x, loss);
```

`ParamsWrapper<MyParameters>` owns its parameter value, while `ParamsWrapper<MyParameters&>` keeps
the original object by reference. Automatic differentiation still makes a casted copy of the
parameters when evaluating derivatives.

### Fixed Parameter Dimensions

If specific dimensions of your parameter block should remain constant during optimization (e.g. gauge fixing, anchored sensor poses, or known calibration coefficients), declare a `fixed()` method in your parameter struct or specialize `tinyopt::traits::params_trait<T>::fixed()`:

```cpp
struct MyState {
  using Scalar = double;
  static constexpr Index Dims = 4;
  Vector<double, 4> values;

  // Fix indices 0 and 2 so they receive zero update delta
  std::vector<Index> fixed() const {
    return {0, 2};
  }

  template <typename DeltaType>
  MyState &operator+=(const DeltaType &delta) {
    values += delta;
    return *this;
  }
};
```

> [!NOTE]
> When fixing multiple parameters, indices returned by `fixed()` (or passed to `optimizer.fix(...)`) must be sorted in strictly increasing order. This enables high-performance block-sparse and sparse linear solvers to locate and zero matrix blocks in a single sequential sweep without hash lookups or re-sorting.

Tinyopt automatically detects the `fixed()` trait, zeroes out the corresponding gradient and displacement components ($\delta x_i = 0$), and ensures the fixed values are preserved across all solver iterations.

`fixed()` must be a `std::array<bool, Dims>` for all fixed size problems and a `std::vector` otherwise.

Alternatively, you do **not** need to define any traits on your struct. You can simply call `optimizer.fix({indices})` before optimization. For example, when optimizing a simple 1D `float` scalar:

```cpp
float x = 3.0f;

auto loss = [&](const auto &val, auto &grad, auto &H) {
  const float diff = val - 10.0f;
  if constexpr (!traits::is_nullptr_v<decltype(grad)>) {
    grad(0) = diff;
    H(0, 0) = 1.0f;
  }
  return 0.5f * diff * diff;
};

gn::Optimizer<Matrix<float, 1, 1>> opt(options);
// Fix parameter index 0 directly on the optimizer:
opt.fix({0});

auto summary = opt.Optimize(x, loss);
// x remains strictly at its initial value (3.0f)
```

### Parameter Bounds

Box bounds restrict feasible increments in the parameter type's tangent coordinates. Tinyopt
applies accepted increments through `params_trait<T>::plus_eq`; parameter types do not need a
separate projection hook. State-dependent bounds may be provided by either
`params_trait<T>::bounds(x)` or a `bounds() const` member on the parameter type:

```cpp
template <typename T>
struct params_trait<Pose<T>> {
  // Other required parameter-trait members omitted.
  static auto bounds(const Pose<T>& pose) {
    constexpr T angle_limit = T(1);
    Vector<T, 6> lower = Vector<T, 6>::Constant(-T(0.1));
    Vector<T, 6> upper = Vector<T, 6>::Constant(T(0.1));
    lower[5] = T(-angle_limit) - pose.angle;
    upper[5] = T(angle_limit) - pose.angle;
    return std::pair{lower, upper};
  }
};
```

The same bounds can be exposed directly by the parameter class:

```cpp
struct BoundedScalar {
  float value = 0.0f;
  auto bounds() const { return std::pair{-0.25f, 0.25f}; }
  BoundedScalar& operator+=(const tinyopt::Vector<float, 1>& step) {
    value += step[0];
    return *this;
  }
};
```

For a one-dimensional parameter type, `bounds()` may return a scalar pair such as
`std::pair<float, float>`; for higher dimensions it returns lower and upper vectors.
Directly constructed one-dimensional optimizers also accept scalar bounds, for example
`optimizer.setBounds(-0.2, 0.2)`.

`bounds(x)` is recomputed at every optimizer iteration, so a manifold-aware provider can translate
global pose limits into feasible local tangent increments at the current pose. For parameters
without a bounds trait, or to override trait-provided bounds on a directly constructed optimizer,
call `setBounds(lower, upper)`:

```cpp
Vec2 x = Vec2::Zero();
const Vec2 lower(-1.0, -0.5);
const Vec2 upper(1.0, 0.5);

lm::Optimizer<Mat2> optimizer;
optimizer.setBounds(lower, upper);
const auto summary = optimizer(x, [](const auto& value) {
  return (value - Vec2(3.0, 2.0)).eval();
});
```

The direct-optimizer bounds override a trait provider until `clearBounds()` is called. First-order
optimizers project candidate steps into the tangent box. Second-order optimizers use
`options.opt.active_set_ratio` to choose between step projection and active-set re-solving when
candidate coordinates violate bounds; the same option controls fixed-permutation solving for dense
dynamic systems. It defaults to `0.15` and `0` disables both behaviors.

After bounds have been configured or evaluated, `optimizer.lastBounds()` returns references to the
most recently available lower and upper vectors.

`options.opt.min_fixed_ratio` was renamed to `options.opt.active_set_ratio`; this is a breaking
source-level change with no compatibility alias.

### Parameter Squared Norm (`norm2` trait)

Tinyopt provides an optional parameter trait, `norm2(const T& x)`, that evaluates the squared $\ell_2$ norm ($\|x\|_2^2$) of the parameter state without square-root overhead. It is used by the relative step stopping criterion `options.stop.min_step_rel_norm2`.

Tinyopt provides built-in implementations of `norm2()` for:
- Arithmetic scalars (`float`, `double`, integers): returns $x^2$.
- Eigen matrices, vectors, and arrays: returns `x.squaredNorm()`.
- `std::vector<T>`: returns $\sum_i \text{norm2}(x_i)$ (if element type `T` satisfies `has_norm2_v<T>`).
- `std::array<T, N>`: returns $\sum_i \text{norm2}(x_i)$ (if element type `T` satisfies `has_norm2_v<T>`).
- `std::pair<T1, T2>`: returns $\text{norm2}(x.\text{first}) + \text{norm2}(x.\text{second})$.
- `tinyopt::ParamsPack<Ts...>`: returns the sum of squared norms across all elements in the pack.
- `tinyopt::BlockSparseMatrix`: returns `matrix.squaredNorm()`.

For custom types, define a member method `norm2() const` or specialize `tinyopt::traits::params_trait<YourType>::norm2(const YourType&)`:

```cpp
struct MyState {
  Vector<double, 3> pos;
  double scale;

  double norm2() const {
    return pos.squaredNorm() + scale * scale;
  }
};
```

You can check whether a parameter type supports `norm2()` at compile time using `tinyopt::has_norm2_v<T>`.

### Sparse Schur Complement (Reduced Parameters)

For sparse bipartite systems (such as Bundle Adjustment, SLAM, and Structure-from-Motion), the system naturally partitions into reduced head parameters (e.g. camera poses) and eliminated tail parameters (e.g. 3D landmarks):

$$
H = \begin{bmatrix} B & E \\ E^T & C \end{bmatrix}
$$

> **Current Constraint**: Tinyopt currently supports the configuration where **all reduced (non-marginalized) parameters (e.g. camera poses) are placed at the head**, and only one pair is accepted: `(0, Nc)`, where `Nc` is the total number of reduced parameters. You must place all your reduced dimensions on the top (the first index must be 0 for now).

When optimizing with `SparseMat`, declaring the `reduced()` trait instructs Tinyopt's second-order solvers (`gn::Optimizer<SparseMat>`, `lm::Optimizer<SparseMat>`) to solve the linear system via the Schur complement:

```cpp
struct SfMProblem {
  using Scalar = double;
  static constexpr Index Dims = 20;

  Vector<double, 20> values;

  // Specify that the first 6 parameters (head) are reduced: (0, Nc)
  std::pair<Index, Index> reduced() const {
    return {0, 6};
  }

  template <typename DeltaType>
  SfMProblem &operator+=(const DeltaType &delta) {
    values += delta;
    return *this;
  }
};
```

> **Fixed Parameters with Schur Complement**:
> Parameter permutation reordering (`use_fixed_permutation_`) cannot be used with the Schur complement solver because reordering variables disrupts the bipartite `(0, Nc)` block layout (an error is thrown if permutation reordering is detected). However, the standard zeroing method (zeroing rows/columns and setting diagonal elements to 1 via `opt.fix(...)`) works seamlessly with the Schur complement solver.

You can also call the standalone solver directly:

```cpp
#include <tinyopt/math/solvers/sparse.h>

// Solves H * dx = rhs; set N to the reduced block size, or 0 for a full solve.
tinyopt::SparseLinearSolvers<SparseMatX> solver;
solver.Analyze(H, N);
auto maybe_dx = solver.Solve(H, rhs);
```

Each backend solver uses its normal factorization for both full-system and reduced solves. Set
`LinearSolverOptions::allow_schur` to `false` to reject reduced solves on a directly constructed
solver; Schur solving is enabled by default. Dense and block-sparse variants are provided by
`tinyopt/math/solvers/dense.h` and `tinyopt/math/block_sparse.h`.
Use `DenseLinearSolvers<MatX>` with the same `Analyze(H, N)` and `Solve(H, rhs)` calls for dense
Hessians.

For heterogeneous block-sparse systems, `BlockSparseLinearSolvers` in `tinyopt/math/block_sparse.h`
uses a leading reduced corner:

```cpp
#include <tinyopt/math/block_sparse.h>

BlockSparseMatrix<float, 2, 3, 6> H(2, 1, 2);
tinyopt::BlockSparseLinearSolvers<decltype(H)> solver;
solver.Analyze(H, N);
auto maybe_dx = solver.Solve(H, rhs);
```

### Block-Sparse LDLT Decomposition (`BlockSparseLDLT`)

For advanced block-sparse Cholesky / LDLT factorization, `tinyopt/math/block_sparse_ldlt.h` provides
an Eigen-compatible decomposition class `BlockSparseLDLT`:

```cpp
#include <tinyopt/math/block_sparse_ldlt.h>

// Option A ordering: BlockGuidedOrdering<1> eliminates points (type 1) first
using Hessian = BlockSparseMatrix<double, 6, 3>;
BlockSparseLDLT<Hessian, BlockGuidedOrdering<1>> ldlt;

// 1. Symbolic analysis (inspects pattern, detects block-diagonality, preallocates buffers)
ldlt.analyzePattern(H);

// 2. Numerical factorization (zero allocations in compute)
ldlt.compute(H);

// 3. Solve linear system Ax = b
VecX dx = ldlt.solve(b);

// 4. Recover full or partial inverse using matrix solve (AX = B)
MatrixXd I = MatrixXd::Identity(H.rows(), H.rows());
MatrixXd H_inv = ldlt.solve(I); // Full inverse
MatrixXd H_inv_cams = ldlt.solve(I.leftCols(12)); // Partial inverse for cameras
```

Key features of `BlockSparseLDLT`:
- **Compile-time Ordering**:
  - `BlockAMDOrdering`: Automatic Minimum Degree ordering on the block quotient graph.
  - `BlockNaturalOrdering`: Natural block order.
  - `BlockGuidedOrdering<Types...>`: Guides elimination order of specific block types (e.g. points before cameras in Bundle Adjustment).
- **Partition Eliminated Blocks**: Automatically partitions eliminated variables into independent blocks ($\mathcal{I}$) and coupled blocks ($\mathcal{C}$):
  - Independent blocks ($\mathcal{I}$, degree 0 in eliminated graph) use ultra-fast, closed-form fixed-size inversion and direct Schur accumulation with zero temporary matrices.
  - Coupled blocks ($\mathcal{C}$, degree > 0, e.g. points connected by distance priors) are isolated into a small, preallocated sparse LDLT system with AMD ordering.
  - Inspect partition status via `ldlt.isPartitioned()`, `ldlt.numIndependentBlocks()`, and `ldlt.numCoupledDimensions()`.
- **Zero Dynamic Allocations in `compute()`**: All buffers, value slots, and coupling workspaces are preallocated in `analyzePattern()`.
- **Vector & Matrix Solves**: Accepts `Vector` ($Ax = b$) and `Matrix` ($AX = B$) right-hand sides to recover full or partial inverse matrices for covariance recovery.

### Numerical Differentiation
Not all cost functions are the same. By default, `tinyopt` will try to use automatic differentiation
when the function has only one parameter `x` but if your function does not allow it,
you can use a numerical differentiation one. Here is an example
```cpp

auto original_loss = [&](const auto &x) -> Vec3 { return 2 * (x - y_prior); };
auto new_loss = CreateNumDiffFunc1(x, original_loss);
// you can now pass this 'new_loss' to an optimizer, e.g. Optimize(x, new_loss);

```
*NOTE* `CreateNumDiffFunc1` is when using first order optimizers which use the gradient only and `CreateNumDiffFunc2` for
second or pseudo-second order methods, which use both gradient and Hessian.

### Losses, Norms and Robust Norms
You can play with different losses, activation functions, robust norms and M-estimators, have a look at the `losses` folder.

All losses and other norms follow the signature: `Name(x, export_or_jacobian)` or `Name(x, threshold, export_or_jacobian)` for robust norms.

`export_or_jacobian` is either
* `nullptr` or skipped and the loss/norm will be the only output of the function.
* `true`, the Jacobian of the loss will be returned as well as the loss.
* a matrix/vector representing a forward Jacobian, then the second returned value will be the transformed Jacobian using the chain rule.

Here is an example of how to get a Huber norm.

```cpp
double robust_norm2 = Huber(y.squaredNorm(), 0.8);
```

Here is another example of how to call a Huber norm and recover the scale/Jacobian of it or the transformed jacobian.

```cpp
const auto &[robust_norm2, J] = Huber(y.squaredNorm(), 0.8, true);
```

or

```cpp
const auto &[robust_norm2, J] = Huber(y.squaredNorm(), 0.8, Jy);

```

Robust losses can also be embedded directly in residual tuples. This is useful when a problem mixes a regular residual term with a robustified term, for example:

```cpp
[&](const auto &xj) {
  const auto plain = xj - target;
  return Residuals(plain, losses::Huber(plain, 10.0));
}
```

The robust wrapper is unwrapped during automatic differentiation and contributes a weighted $J^T r$ and $J^T J$ update using the robust scale, so the same accumulation pattern works for both plain and robust residual blocks.

There is also various other norms, activation functions and losses.
Here is an example of a loss that uses a Mahalanobis distance with a covariance `C`.
```cpp
auto loss = [&]<typename T>(const Eigen::Vector<T, 2> &x) {
  const Matrix<T, 2, 2> C_ = C.template cast<T>();
  return MahaSquaredNorm(x - y, C_);  // return res.T * C.inv() * res
};
```

We support many different robust norms: Tukey, Huber, TruncatedL2, Cauchy, Arctan,
GemanMcClure, BlakeZisserman, Welsch, Pseudo-Huber, Fair, Huberized L1-L2, Hampel,
log-cosh, and Barron (CVPR19). Have a look at `<tinyopt/losses/robust_norms.h>`.

## Tips & Tricks

### Fixed-size and embedded systems

If you want to disable all dynamic memory allocation, enable strict allocation mode when configuring Tinyopt:

```shell
cmake -S . -B build -DTINYOPT_ENFORCE_NO_DYNAMIC_ALLOCATIONS=ON
```

In this mode Tinyopt only uses fixed-capacity five-sample output histories, does not save the final
Covariance, and enables Eigen's runtime no-malloc guard during optimization.
This is intended for fixed-size workloads with strict memory requirements.
Some of the log need dynamic memory so you may want to disable it and create your own logging.

### Speeding up multi-file builds

If several translation units use `Optimize` with the same parameter and residual-function types,
explicit template instantiation can avoid compiling that specialization repeatedly. Declare the
function and its pointer type, declare the specialization with `extern template` in a shared header,
and define both in one `.cpp` file:

```cpp
// quadratic.h
#include <tinyopt/tinyopt.h>

using ResidualFunction = tinyopt::Vector<double, 1> (*)(const double &);
tinyopt::Vector<double, 1> Residuals(const double &parameter);

extern template tinyopt::Summary tinyopt::Optimize<double, ResidualFunction>(
        double &parameter, const ResidualFunction &residuals, const tinyopt::Options &);
```

```cpp
// quadratic.cpp
#include "quadratic.h"

tinyopt::Vector<double, 1> Residuals(const double &parameter) {
    return tinyopt::Vector<double, 1>(parameter - 2.0);
}

template tinyopt::Summary tinyopt::Optimize<double, ResidualFunction>(
        double &parameter, const ResidualFunction &residuals, const tinyopt::Options &);
```

Other translation units include `quadratic.h`, bind `&Residuals` to a `ResidualFunction`, and call
`tinyopt::Optimize(parameter, residuals, options)`; link them with `quadratic.cpp`. This concrete
function-pointer signature uses numerical differentiation because it cannot accept Tinyopt Jet
types. Explicit instantiation only avoids repeated instantiation of that exact specialization;
each translation unit still parses Tinyopt's headers, and different function-pointer types need
different instantiations. A multi-translation-unit test exercises this pattern in the project test
suite.
