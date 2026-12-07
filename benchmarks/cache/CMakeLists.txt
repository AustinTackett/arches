add_executable(cache-cuda cuda.cu image.cpp reference.hpp render.hpp)
target_include_directories(cache-cuda PRIVATE ${PROJECT_SOURCE_DIR}/src/arches-v2)
set_target_properties(cache-cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_CURRENT_BINARY_DIR}
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_BINARY_DIR}
    FOLDER "benchmarks"
)
