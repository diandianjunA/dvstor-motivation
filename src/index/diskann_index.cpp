#include "index/diskann_index.h"
#include "logger.h"
#include "config.h"
#include "util.h"
#include <sys/mman.h>

DiskANNIndex::DiskANNIndex(const std::string& index_conf) : VectorIndex(IndexType::DiskANN, index_conf), index_factory(nullptr) {
    GlobalLogger->info("DiskANNIndex created with config: {}", index_conf);

    // 读取配置文件
    this->config = readConfig(index_conf);
    for (const auto& [key, value] : this->config) {
        GlobalLogger->info("DiskANNIndex Config: {} = {}", key, value);
    }

    this->dim = std::stoi(this->config["dim"]); // 维度
    this->max_points_to_insert = std::stoi(this->config["max_points_to_insert"]); // 最大插入点数量
    diskann::Metric metric = diskann::L2; // 距离度量
    this->L = std::stoi(this->config["L"]); // 搜索列表大小
    this->R = std::stoi(this->config["R"]); // 最大度数
    this->alpha = std::stof(this->config["alpha"]); // alpha参数
    this->num_threads = std::stoi(this->config["num_threads"]); // 线程数
    uint32_t Lf = 0; // 过滤列表大小
    const std::string index_path_prefix = "diskann_index";
    const std::string data_type = "float";
    const std::string label_type = "uint32";

    // 创建DiskANN索引
    diskann::IndexWriteParameters params = diskann::IndexWriteParametersBuilder(L, R)
                                                   .with_max_occlusion_size(500)
                                                   .with_alpha(alpha)
                                                   .with_num_threads(num_threads)
                                                   .with_filter_list_size(Lf)
                                                   .build();

    auto index_search_params = diskann::IndexSearchParams(params.search_list_size, params.num_threads);
    bool enable_tags = true; // 是否启用标签

    auto index_build_params = diskann::IndexWriteParametersBuilder(L, R)
                                    .with_filter_list_size(Lf)
                                    .with_alpha(alpha)
                                    .with_saturate_graph(false)
                                    .with_num_threads(num_threads)
                                    .build();

    auto config = diskann::IndexConfigBuilder()
                        .with_metric(metric)
                        .with_dimension(dim)
                        .with_max_points(max_points_to_insert)
                        .with_data_load_store_strategy(diskann::DataStoreStrategy::MEMORY)
                        .with_graph_load_store_strategy(diskann::GraphStoreStrategy::MEMORY)
                        .with_data_type(data_type)
                        .with_label_type(label_type)
                        .is_dynamic_index(true)
                        .with_index_write_params(index_build_params)
                        .is_enable_tags(enable_tags)
                        .build();

    index_factory = std::make_unique<diskann::IndexFactory>(config);
    diskann_index = std::move(index_factory->create_instance());
}

DiskANNIndex::~DiskANNIndex() {
    if (diskann_index) {
        diskann_index.reset();
    }
    if (index_factory) {
        index_factory.reset();
    }
}

void DiskANNIndex::build(const std::vector<float>& vecs, const std::vector<uint32_t>& ids) {
    diskann_index->build(vecs.data(), ids.size(), ids);
}

void DiskANNIndex::build(const std::string& dataset_path) {
        // 使用内存映射打开文件
    auto [mapped_data, sizes] = mmap_fvecs(dataset_path);
    size_t num = sizes.first;
    size_t dim = sizes.second;

    // diskann需要先build再insert
    // 因此先分出一部分向量来build
    int build_num = std::min(num, (size_t)1000000);
    std::vector<float> build_vecs(build_num * dim);
    for (int i = 0; i < build_num; ++i) {
        std::copy(mapped_data + i * (dim + 1) + 1, mapped_data + (i + 1) * (dim + 1), build_vecs.begin() + i * dim);
    }
    std::vector<uint32_t> build_ids(build_num);
    for (int i = 0; i < build_num; ++i) {
        build_ids[i] = i + 1;
    }
    diskann_index->build(build_vecs.data(), build_num, build_ids);
    // 提前释放build_vecs
    build_vecs.clear();
    build_vecs.shrink_to_fit();

    const size_t batch_size = 100000; // 每个批次处理10万个向量
    std::vector<float> insert_vecs(batch_size * dim);
    
    for (size_t start = build_num; start < num; start += batch_size) {
        size_t end = std::min(start + batch_size, num);
        size_t batch_count = end - start;
        
        for (int i = 0; i < batch_count; ++i) {
            std::copy(mapped_data + (start + i) * (dim + 1) + 1, mapped_data + (start + i + 1) * (dim + 1), insert_vecs.begin() + i * dim);
        }

        // 输出第一个向量作为调试
        GlobalLogger->info("Inserting vector[0]: ({}, {}, ..., {})", insert_vecs[0], insert_vecs[1], insert_vecs[dim-1]);

        for (int i = 0; i < batch_count; ++i) {
            diskann_index->insert_point(insert_vecs.data() + i * dim, start + i + 1);
        }
        
        // 打印进度
        GlobalLogger->info("Processed {}/{} vectors ({:.1f}%)", 
                          end, num, 100.0 * end / num);
    }

    // 解除内存映射
    munmap(const_cast<float*>(mapped_data), num * (dim + 1) * sizeof(float) + sizeof(uint32_t));
}

void DiskANNIndex::insert(const std::vector<float>& vec, const std::vector<uint32_t>& ids) {
    int count = ids.size();
    for (int i = 0; i < count; ++i) {
        diskann_index->insert_point(&vec[i * this->dim], ids[i]);
    }
}

void DiskANNIndex::search(const std::vector<float>& query, size_t top_k, std::vector<uint32_t>& ids, std::vector<float>& distances) const {
    ids.resize(top_k);
    distances.resize(top_k);
    diskann_index->search(query.data(), top_k, this->L, ids.data(), distances.data());
    for (int i = 0; i < top_k; ++i) {
        ids[i] += 1;
    }
}

void DiskANNIndex::load(const std::string& index_path) {
    diskann_index->load(index_path.c_str(), 1, this->L);
}

void DiskANNIndex::save(const std::string& index_path) {
    diskann_index->save(index_path.c_str());
}
