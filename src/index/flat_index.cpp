#include "index/flat_index.h"
#include "config.h"
#include "logger.h"
#include "faiss/IndexFlat.h"
#include <fstream>
#include "faiss/index_io.h"
#include "util.h"
#include <sys/mman.h>

FlatIndex::FlatIndex(const std::string& index_conf) : VectorIndex(IndexType::FLAT, index_conf) {
    GlobalLogger->info("FlatIndex created with config: {}", index_conf);

    // 读取配置文件
    this->config = readConfig(index_conf);
    for (const auto& [key, value] : this->config) {
        GlobalLogger->info("FlatIndex Config: {} = {}", key, value);
    }

    this->dim = std::stoi(this->config["dim"]);
    faiss::MetricType faiss_metric = faiss::METRIC_L2;
    this->index = new faiss::IndexFlat(this->dim, faiss_metric);
    this->id_map = new faiss::IndexIDMap(this->index);
}

FlatIndex::~FlatIndex() {
    delete this->id_map;
    delete this->index;
}

void FlatIndex::build(const std::vector<float>& vecs, const std::vector<uint32_t>& ids) {
    GlobalLogger->info("FlatIndex build with {} vectors", ids.size());
    std::vector<faiss::idx_t> faiss_ids(ids.begin(), ids.end());
    this->id_map->add_with_ids(ids.size(), vecs.data(), faiss_ids.data());
}

void FlatIndex::build(const std::string& dataset_path) {
    // 使用内存映射打开文件
    auto [mapped_data, sizes] = mmap_fvecs(dataset_path);
    size_t num = sizes.first;
    size_t dim = sizes.second;

    const size_t num_threads = std::thread::hardware_concurrency();
    std::vector<std::thread> threads;

    const size_t batch_size = 100000; // 每个批次处理10万个向量
    
    for (size_t start = 0; start < num; start += batch_size) {
        size_t end = std::min(start + batch_size, num);
        size_t batch_count = end - start;
        
        std::vector<faiss::idx_t> ids(batch_count);
        for (size_t i = 0; i < batch_count; i++) {
            ids[i] = (faiss::idx_t)(start + i);
        }

        this->id_map->add_with_ids(batch_count, mapped_data + start * (dim + 1) + 1, ids.data());
        
        // 打印进度
        GlobalLogger->info("Processed {}/{} vectors ({:.1f}%)", 
                          end, num, 100.0 * end / num);
    }
    // 解除内存映射
    munmap(const_cast<float*>(mapped_data), num * (dim + 1) * sizeof(float) + sizeof(uint32_t));
}

void FlatIndex::insert(const std::vector<float>& vec, const std::vector<uint32_t>& ids) {
    GlobalLogger->info("FlatIndex insert with {} vectors", vec.size());
    // 将uint32_t转换为faiss::idx_t
    std::vector<faiss::idx_t> faiss_ids(ids.begin(), ids.end());
    this->id_map->add_with_ids(ids.size(), vec.data(), faiss_ids.data());
}

void FlatIndex::search(const std::vector<float>& query, size_t top_k, std::vector<uint32_t>& ids, std::vector<float>& distances) const {
    int num_queries = query.size() / this->dim;
    ids.resize(num_queries * top_k);
    distances.resize(num_queries * top_k);
    std::vector<faiss::idx_t> indices(num_queries * top_k);
    this->id_map->search(num_queries, query.data(), top_k, distances.data(), indices.data());
    for (int i = 0; i < num_queries * top_k; i++) {
        ids[i] = (uint32_t)indices[i];
    }
}

void FlatIndex::load(const std::string& index_path) {
    std::ifstream file(index_path);
    if (file.good()) {
        file.close();
        if (this->id_map != nullptr) {
            delete this->id_map;
        }
        this->id_map = (faiss::IndexIDMap*)faiss::read_index(index_path.c_str());
    } else {
        GlobalLogger->warn("File not found: {}. Skipping loading index.", index_path);
    }
}

void FlatIndex::save(const std::string& index_path) {
    faiss::write_index(this->id_map, index_path.c_str());
}
