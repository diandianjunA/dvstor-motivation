#include "index/flat_index.h"
#include "config.h"
#include "logger.h"
#include "faiss/IndexFlat.h"
#include <fstream>
#include "faiss/index_io.h"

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
