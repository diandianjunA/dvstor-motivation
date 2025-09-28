#include "util.h"
#include <fstream>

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

std::vector<float> randVec(int dim, int count) {
    std::vector<float> vec(dim * count);
    for (int i = 0; i < dim * count; i++) {
        vec[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    return vec;
}