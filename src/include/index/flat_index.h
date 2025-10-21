#pragma once
#include "faiss/Index.h"
#include "faiss/impl/IDSelector.h"
#include <vector>
#include "faiss/IndexIDMap.h"
#include "vector_index.h"

class FlatIndex : public VectorIndex {
public:
    FlatIndex(const std::string& index_conf);

    ~FlatIndex();

    void build(const std::vector<float>& vecs, const std::vector<uint32_t>& ids) override;

    void build(const std::string& dataset_path) override;

    void insert(const std::vector<float>& vec, const std::vector<uint32_t>& ids) override;

    void search(const std::vector<float>& query, size_t top_k, std::vector<uint32_t>& ids, std::vector<float>& distances) const override;

    void load(const std::string& index_path) override;

    void save(const std::string& index_path) override;
    
private:
    int dim;
    faiss::Index* index;
    faiss::IndexIDMap* id_map;
};