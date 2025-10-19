#include "vector_index.h"
#include "config.h"
#include <string>
#include <stdexcept>

IndexType indexTypeFromString(const std::string& type_str) {
    if (type_str == "FLAT") {
        return IndexType::FLAT;
    } else if (type_str == "HNSW") {
        return IndexType::HNSW;
    } else if (type_str == "DiskANN") {
        return IndexType::DiskANN;
    } else if (type_str == "PipeANN") {
        return IndexType::PipeANN;
    } else if (type_str == "CAGRA") {
        return IndexType::CAGRA;
    } else {
        throw std::runtime_error("Unknown index type: " + type_str);
    }
}

const std::string indexTypeToString(IndexType index_type) {
    switch (index_type) {
        case IndexType::FLAT: return "FLAT";
        case IndexType::HNSW: return "HNSW";
        case IndexType::DiskANN: return "DiskANN";
        case IndexType::PipeANN: return "PipeANN";
        case IndexType::CAGRA: return "CAGRA";
        default: throw std::runtime_error("Unknown index type");
    }
}
