#include "index/hnsw_index.h"
#include <string>
#include "config.h"
#include "logger.h"
#include "vector_index.h"
#include "hnswlib/hnswlib.h"
#include "util.h"
#include <sys/mman.h>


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

void HNSWIndex::build(const std::string& dataset_path) {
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
        
        // 多线程添加批次
        for (size_t t = 0; t < num_threads; t++) {
            threads.emplace_back([&, t, start, batch_count]() {
                size_t chunk_size = (batch_count + num_threads - 1) / num_threads;
                size_t chunk_start = start + t * chunk_size;
                size_t chunk_end = std::min(chunk_start + chunk_size, start + batch_count);
                
                for (size_t i = chunk_start; i < chunk_end; i++) {
                    // 计算向量位置（跳过每个向量前的维度标记）
                    const float* vec = mapped_data + i * (dim + 1); // +1 因为每个向量前有 uint32_t 维度
                    this->alg_hnsw->addPoint(vec + 1, (hnswlib::labeltype)i); // vec+1 跳过维度标记
                }
            });
        }
        
        // 等待当前批次完成
        for (auto& t : threads) t.join();
        threads.clear();
        
        // 打印进度
        GlobalLogger->info("Processed {}/{} vectors ({:.1f}%)", 
                          end, num, 100.0 * end / num);
    }
    // 解除内存映射
    munmap(const_cast<float*>(mapped_data), num * (dim + 1) * sizeof(float) + sizeof(uint32_t));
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