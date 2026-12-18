cmake_minimum_required(VERSION 3.8 FATAL_ERROR)
project(CUDATutorial LANGUAGES CXX CUDA)

find_package(CUDA 10.0 REQUIRED)
# 需下载安装cuda toolkit，直接搜即可
set(CUDA_PATH ${CUDA_TOOLKIT_ROOT_DIR})

# set compiler flags
set(CMAKE_C_FLAGS    "${CMAKE_C_FLAGS}")
set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS}")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -Wall")
set(CMAKE_CUDA_ARCHITECTURES 89)
#输出的可执行文件保存地址
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

set(COMMON_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}
    ${CUDA_PATH}/include
)

set(COMMON_LIB_DIRS
    ${CUDA_PATH}/lib64
)
#指定头文件路径
include_directories(
    ${COMMON_HEADER_DIRS}
)
#指定待链接的lib路径
link_directories(
    ${COMMON_LIB_DIRS}
)

add_executable(hello_cuda
    hello_cuda.cu
)
target_link_libraries(
    hello_cuda PUBLIC
    -lcudart
    -lcudadevrt)

add_executable(pinned_memory
    pinned_memory.cu
)
target_link_libraries(
    pinned_memory PUBLIC
    -lcudart
    -lcudadevrt)

add_executable(2_warp_level_reduce
    2_warp_level_reduce.cu
)
target_link_libraries(
    2_warp_level_reduce PUBLIC
    -lcudart
    -lcudadevrt)

add_executable(3_vector_copy
    3_vector_copy.cu
)
target_link_libraries(
    3_vector_copy PUBLIC
    -lcudart
    -lcudadevrt)

add_executable(4_transpose
    4_transpose.cu
)
target_link_libraries(
    4_transpose PUBLIC
    -lcudart
    -lcudadevrt)


add_executable(5_reduce
    5_reduce.cu
)
target_link_libraries(
    5_reduce PUBLIC
    -lcudart
    -lcudadevrt)

add_executable(6_softmax
    6_softmax.cu
)
target_link_libraries(
    6_softmax PUBLIC
    -lcudart
    -lcudadevrt)

add_executable(1_vector_add
    1_vector_add.cu
)
target_link_libraries(
    1_vector_add PUBLIC
    -lcudart
    -lcudadevrt)

