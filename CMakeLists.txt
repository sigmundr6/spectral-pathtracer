cmake_minimum_required(VERSION 3.11)
project(SpectralPathtracer CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Binocular geometry, ray tracing and collimation
add_executable(optics_assemble
  src/optics/assembly.cpp
  src/optics/rays.cpp
  src/optics/pair.cpp
  src/optics/pair_housing.cpp
  src/optics/assemble.cpp
)
target_include_directories(optics_assemble PRIVATE src)

# Swirling flow in a soap film
add_executable(film_swirl tools/film_swirl.cpp)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(film_swirl PRIVATE OpenMP::OpenMP_CXX)
endif()
