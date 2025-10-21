cmake_minimum_required(VERSION 3.28) #设置cmake的最低版本
project(motivation LANGUAGES CXX) #设置项目名称 motivation
 
# 设置C++标准  基本不用改
set(CMAKE_CXX_STANDARD 20)  
# set(CMAKE_CXX_STANDARD_REQUIRED True)  

set (CMAKE_CXX_LINK_EXECUTABLE "${CMAKE_CXX_LINK_EXECUTABLE} -ldl") 

FIND_PACKAGE(OpenMP REQUIRED)
    if(OPENMP_FOUND)
    message("OPENMP FOUND")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
endif()


include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include
    ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

link_directories(./lib)
link_directories(/usr/local/lib)
link_directories(/usr/lib/x86_64-linux-gnu)
link_directories(/usr/local/cuda/lib64)

file(GLOB VECTOR_TEST_SOURCES 
    src/*.cpp
    src/index/*.cpp
    src/component/*.cpp
)

add_executable(vtest src/main.cpp ${VECTOR_TEST_SOURCES})

target_link_libraries(vtest PRIVATE 
    /home/xjs/dvstor-motivation/lib/libdiskann.a
    spdlog
    pthread
    faiss
    openblas
    lapacke
)