function(configure_tinyopt_features TARGET_NAME)

  # 1. Definitions
  target_compile_definitions(${TARGET_NAME} INTERFACE
      HAS_EIGEN # mandatory
      $<$<NOT:$<BOOL:${TINYOPT_ENABLE_FORMATTERS}>>:TINYOPT_NO_FORMATTERS=1>
      $<$<BOOL:${TINYOPT_DISABLE_AUTODIFF}>:TINYOPT_DISABLE_AUTODIFF=1>
      $<$<BOOL:${TINYOPT_DISABLE_NUMDIFF}>:TINYOPT_DISABLE_NUMDIFF=1>
      $<$<BOOL:${TINYOPT_ENABLE_LINEAR_SOLVER_LDLT}>:TINYOPT_ENABLE_LINEAR_SOLVER_LDLT=1>
      $<$<BOOL:${TINYOPT_ENABLE_LINEAR_SOLVER_LLT}>:TINYOPT_ENABLE_LINEAR_SOLVER_LLT=1>
      $<$<BOOL:${TINYOPT_ENABLE_LINEAR_SOLVER_LU}>:TINYOPT_ENABLE_LINEAR_SOLVER_LU=1>
      $<$<BOOL:${TINYOPT_ENABLE_LINEAR_SOLVER_QR}>:TINYOPT_ENABLE_LINEAR_SOLVER_QR=1>
      $<$<BOOL:${TINYOPT_ENABLE_LINEAR_SOLVER_SVD}>:TINYOPT_ENABLE_LINEAR_SOLVER_SVD=1>
      $<$<BOOL:${TINYOPT_ENABLE_LINEAR_SOLVER_INCOMPLETE_CHOLESKY}>:TINYOPT_ENABLE_LINEAR_SOLVER_INCOMPLETE_CHOLESKY=1>
      $<$<BOOL:${TINYOPT_ENABLE_LINEAR_SOLVER_PCG}>:TINYOPT_ENABLE_LINEAR_SOLVER_PCG=1>
      $<$<BOOL:${TINYOPT_ENABLE_SUITESPARSE}>:TINYOPT_ENABLE_SUITESPARSE=1>
      $<$<BOOL:${TINYOPT_ENFORCE_NO_DYNAMIC_ALLOCATIONS}>:TINYOPT_ENFORCE_NO_DYNAMIC_ALLOCATIONS=1>
      $<$<BOOL:${TINYOPT_ENFORCE_NO_DYNAMIC_ALLOCATIONS}>:EIGEN_RUNTIME_NO_MALLOC>
      $<$<BOOL:${TINYOPT_OPENMP_ENABLED}>:TINYOPT_USE_OPENMP=1>
      $<$<TARGET_EXISTS:fmt::fmt>:HAS_FMT>
      $<$<TARGET_EXISTS:Ceres::ceres>:HAS_CERES>
      $<$<TARGET_EXISTS:Sophus::Sophus>:HAS_SOPHUS>
      $<$<BOOL:${Sophus_FOUND}>:HAS_SOPHUS>
      $<$<BOOL:${LiePlusPlus_INCLUDE_DIR}>:HAS_LIEPLUSPLUS>
      $<$<TARGET_EXISTS:Catch2::Catch2WithMain>:CATCH2_MAJOR_VERSION=${CATCH2_MAJOR_VERSION}>
  )

  # 2. Include Directories
  target_include_directories(${TARGET_NAME} INTERFACE
      $<$<BOOL:${Sophus_FOUND}>:${Sophus_INCLUDE_DIR}>
      $<$<BOOL:${LiePlusPlus_INCLUDE_DIR}>:${LiePlusPlus_INCLUDE_DIR}>
  )

  # 2. Linking
  # Only the dependencies that the library headers actually require are exported here.
  # Ceres, Catch2, Sophus and Lie++ are test and benchmark dependencies: the targets that use
  # them declare them explicitly, so they never leak into tinyopt or tinyopt_c.
  target_link_libraries(${TARGET_NAME} INTERFACE
      Eigen3::Eigen # mandatory
  )
  if (TINYOPT_OPENMP_ENABLED)
    target_link_libraries(${TARGET_NAME} INTERFACE OpenMP::OpenMP_CXX)
  endif()
  if (TINYOPT_USE_FMT)
    target_link_libraries(${TARGET_NAME} INTERFACE fmt::fmt)
  endif ()
  if (TINYOPT_ENABLE_SUITESPARSE)
    target_link_libraries(${TARGET_NAME} INTERFACE SuiteSparse::CHOLMOD)
  endif ()
endfunction()
