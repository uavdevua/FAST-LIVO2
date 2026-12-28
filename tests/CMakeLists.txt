# Catkin builds gtest in the workspace configuration. FAST-LIVO2 forces Release
# in its own scope; use the workspace configuration here so Debug's libgtestd
# is linked correctly without changing the mapping build or the global cache.
get_property(_workspace_build_type CACHE CMAKE_BUILD_TYPE PROPERTY VALUE)
set(CMAKE_BUILD_TYPE "${_workspace_build_type}")
catkin_add_gtest(test_voxel_cache test_voxel_cache.cpp)
if(TARGET test_voxel_cache)
  # Eigen's fixed-size matrices change alignment with AVX. Match the native
  # architecture flags used by the Release mapping libraries even in Debug tests.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm|aarch64|ARM|AARCH64)")
    target_compile_options(test_voxel_cache PRIVATE -mcpu=native)
  else()
    target_compile_options(test_voxel_cache PRIVATE -march=native)
  endif()
  target_link_libraries(test_voxel_cache lio ${catkin_LIBRARIES} ${PCL_LIBRARIES} ${OpenCV_LIBRARIES} ${Sophus_LIBRARIES})
endif()
