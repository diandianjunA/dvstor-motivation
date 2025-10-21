#pragma once
#include <vector>
#include <string>
#include <map>
#include <stdint.h>

enum class IndexType {
    FLAT,
    HNSW,
    DiskANN,
    PipeANN,
    CAGRA,
    Milvus
};

IndexType indexTypeFromString(const std::string& type_str);

const std::string indexTypeToString(IndexType index_type);

class VectorIndex {
public:
    VectorIndex(IndexType type, const std::string& index_conf) : index_type(type) {}
    virtual~VectorIndex() = default;

    virtual void build(const std::vector<float>& vecs, const std::vector<uint32_t>& ids) = 0;

    virtual void build(const std::string& dataset_path) = 0;

    virtual void insert(const std::vector<float>& vec, const std::vector<uint32_t>& ids) = 0;

    virtual void search(const std::vector<float>& query, size_t top_k, std::vector<uint32_t>& ids, std::vector<float>& distances) const = 0;

    virtual void load(const std::string& index_path) = 0;

    virtual void save(const std::string& index_path) = 0;

    IndexType getIndexType() const { return index_type; }

protected:
    IndexType index_type;
    std::map<std::string, std::string> config;
};