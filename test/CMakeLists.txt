cmake_minimum_required(VERSION 3.28) #设置cmake的最低版本
project(vdb LANGUAGES CXX) #设置项目名称 vdb
 
# 设置C++标准  基本不用改
set(CMAKE_CXX_STANDARD 20)  
# set(CMAKE_CXX_STANDARD_REQUIRED True)  

set (CMAKE_CXX_LINK_EXECUTABLE "${CMAKE_CXX_LINK_EXECUTABLE} -ldl") 

include(GoogleTest)
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../lib
)

FIND_PACKAGE(OpenMP REQUIRED)
    if(OPENMP_FOUND)
    message("OPENMP FOUND")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
endif()

include_directories(src/cuda)
link_directories(/home/xjs/milvus-sdk-cpp/cmake_build/_deps/grpc-build)
link_directories(../lib)
link_directories(/usr/local/lib)
link_directories(/usr/lib/x86_64-linux-gnu)
link_directories(/usr/local/cuda/lib64)

# file自定义搜索源文件，塞给集合SOURCES 
file(GLOB HNSW_TEST_SOURCES 
    ../src/logger.cpp 
    ../src/config.cpp
    ../src/index/hnsw_index.cpp
    ../src/util.cpp
)

file(GLOB DISKANN_TEST_SOURCES 
    ../src/logger.cpp 
    ../src/config.cpp
    ../src/index/diskann_index.cpp
    ../src/util.cpp
)

file(GLOB FLAT_TEST_SOURCES 
    ../src/logger.cpp 
    ../src/config.cpp
    ../src/index/flat_index.cpp
    ../src/util.cpp
)

file(GLOB MEMORY_MONITOR_TEST_SOURCES
    ../src/logger.cpp
    ../src/config.cpp
    ../src/component/memory_monitor.cpp
)

file(GLOB MILVUS_TEST_SOURCES
    ../src/logger.cpp
    ../src/config.cpp
    ../src/index/milvus_index.cpp
    ../src/util.cpp
)

add_executable(hnsw_test hnsw_test.cpp ${HNSW_TEST_SOURCES})

add_executable(diskann_test diskann_test.cpp ${DISKANN_TEST_SOURCES})

add_executable(flat_test flat_test.cpp ${FLAT_TEST_SOURCES})

add_executable(memory_monitor_test memory_monitor_test.cpp ${MEMORY_MONITOR_TEST_SOURCES})

target_link_libraries(hnsw_test PRIVATE
    spdlog
    gtest
    gtest_main
    pthread
)

target_link_libraries(diskann_test PRIVATE
    diskann openblas lapacke
    spdlog
    gtest
    gtest_main
    pthread
)

target_link_libraries(flat_test PRIVATE
    faiss
    openblas
    lapacke
    spdlog
    gtest
    gtest_main
    pthread
)

target_link_libraries(memory_monitor_test PRIVATE
    spdlog
    gtest
    gtest_main
    pthread
)