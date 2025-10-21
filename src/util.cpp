#include "util.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <cstring>

std::pair<float*, std::pair<size_t, size_t>> read_fvecs(const std::string& file_path) {
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("无法打开文件: " + file_path);
    }

    std::vector<float> data_buffer;
    size_t dim = 0;
    size_t num_vectors = 0;

    while (true) {
        // 读取维度 (4字节)
        uint32_t current_dim;
        file.read(reinterpret_cast<char*>(&current_dim), sizeof(uint32_t));
        
        if (file.eof()) break; // 文件结束
        
        if (dim == 0) {
            dim = current_dim; // 记录第一个向量的维度
        } else if (current_dim != dim) {
            throw std::runtime_error("不一致的向量维度");
        }

        // 读取向量数据
        std::vector<float> vec(dim);
        file.read(reinterpret_cast<char*>(vec.data()), dim * sizeof(float));
        
        if (file.gcount() != dim * sizeof(float)) {
            throw std::runtime_error("文件读取不完整");
        }

        // 添加到缓冲区
        data_buffer.insert(data_buffer.end(), vec.begin(), vec.end());
        num_vectors++;
    }

    if (num_vectors == 0) {
        return {nullptr, {0, 0}};
    }

    // 将数据复制到堆内存
    float* data = new float[data_buffer.size()];
    std::copy(data_buffer.begin(), data_buffer.end(), data);

    return {data, {num_vectors, dim}};
}

// 内存映射方式读取 fvecs 文件
std::pair<const float*, std::pair<size_t, size_t>> mmap_fvecs(const std::string& file_path) {
    int fd = open(file_path.c_str(), O_RDONLY);
    if (fd == -1) {
        throw std::runtime_error("无法打开文件: " + file_path + " - " + strerror(errno));
    }

    // 获取文件大小
    size_t file_size = lseek(fd, 0, SEEK_END);
    lseek(fd, 0, SEEK_SET);

    // 内存映射
    void* mapped_data = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped_data == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap 失败: " + std::string(strerror(errno)));
    }

    // 解析第一个向量获取维度
    const char* data_ptr = static_cast<const char*>(mapped_data);
    uint32_t dim;
    memcpy(&dim, data_ptr, sizeof(uint32_t));
    
    // 计算每个向量块的大小
    size_t vector_size = sizeof(uint32_t) + dim * sizeof(float);
    
    // 验证文件大小是否合理
    if (file_size == 0) {
        munmap(mapped_data, file_size);
        close(fd);
        return {nullptr, {0, 0}};
    }
    
    if (file_size < vector_size) {
        munmap(mapped_data, file_size);
        close(fd);
        throw std::runtime_error("文件太小，无法包含一个完整向量");
    }
    
    if (file_size % vector_size != 0) {
        munmap(mapped_data, file_size);
        close(fd);
        throw std::runtime_error("文件大小不匹配，可能损坏");
    }
    
    // 正确计算向量数量
    size_t num_vectors = file_size / vector_size;
    
    return {static_cast<const float*>(mapped_data), {num_vectors, dim}};
}


std::vector<float> randVec(int dim, int count) {
    std::vector<float> vec(dim * count);
    for (int i = 0; i < dim * count; i++) {
        vec[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    return vec;
}