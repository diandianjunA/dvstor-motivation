#include "index/hnsw_index.h"
#include <string>
#include "config.h"
#include "logger.h"
#include "vector_index.h"
#include "hnswlib/hnswlib.h"
#include "util.h"

HNSWIndex::HNSWIndex(const std::string& index_conf) : VectorIndex(IndexType::HNSW, index_conf) {
    GlobalLogger->info("HNSWIndex created with config: {}", index_conf);

    // 读取配置文件
    this->config = readConfig(index_conf);
    for (const auto& [key, value] : this->config) {
        GlobalLogger->info("HNSWIndex Config: {} = {}", key, value);
    }

    this->dim = std::stoi(this->config["dim"]);
    this->max_elements = std::stoi(this->config["max_elements"]);
    this->m = std::stoi(this->config["m"]);
    this->ef_construction = std::stoi(this->config["ef_construction"]);
    GlobalLogger->info("HNSWIndex Config: dim = {}, max_elements = {}, m = {}, ef_construction = {}", dim, max_elements, m, ef_construction);

    // 初始化HNSW索引
    this->space = new hnswlib::L2Space(dim);
    this->alg_hnsw = new hnswlib::HierarchicalNSW<float>(this->space, max_elements, m, ef_construction);
}

HNSWIndex::~HNSWIndex() {   
    delete this->alg_hnsw;
    delete this->space;
}

void HNSWIndex::build(const std::vector<float>& vecs, const std::vector<uint32_t>& ids) {
    int count = ids.size();
    ParallelFor(0, count, 0, [&](size_t i, size_t thread_id) {
        this->alg_hnsw->addPoint((void*)(vecs.data() + i * this->dim), ids[i]);
    });
}

void HNSWIndex::insert(const std::vector<float>& vec, const std::vector<uint32_t>& ids) {
    int count = ids.size();
    ParallelFor(0, count, 0, [&](size_t i, size_t thread_id) {
        this->alg_hnsw->addPoint((void*)(vec.data() + i * this->dim), ids[i]);
    });
}

void HNSWIndex::search(const std::vector<float>& query, size_t top_k, std::vector<uint32_t>& ids, std::vector<float>& distances) const {
    if (query.size() != this->dim) {
        throw std::runtime_error("Query vector dimension mismatch");
    }

    auto result_queue = this->alg_hnsw->searchKnn((void*)query.data(), top_k);
    while (!result_queue.empty()) {
        auto item = result_queue.top();
        result_queue.pop();
        ids.push_back(item.second);
        distances.push_back(item.first);
    }
}

void HNSWIndex::load(const std::string& index_path) {
    this->alg_hnsw->loadIndex(index_path, this->space);
}

void HNSWIndex::save(const std::string& index_path) {
    this->alg_hnsw->saveIndex(index_path.c_str());
}