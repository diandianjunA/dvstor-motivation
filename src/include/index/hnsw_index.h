#include "vector_index.h"
#include "hnswlib/hnswlib.h"

class HNSWIndex : public VectorIndex {
public:
    HNSWIndex(const std::string& index_conf);
    ~HNSWIndex();

    void build(const std::vector<float>& vecs, const std::vector<uint32_t>& ids) override;

    void build(const std::string& dataset_path) override;

    void insert(const std::vector<float>& vec, const std::vector<uint32_t>& ids) override;

    void search(const std::vector<float>& query, size_t top_k, std::vector<uint32_t>& ids, std::vector<float>& distances) const override;

    void load(const std::string& index_path) override;

    void save(const std::string& index_path) override;

private:
    hnswlib::HierarchicalNSW<float>* alg_hnsw;
    hnswlib::L2Space* space;
    int dim;
    int max_elements;
    int m;
    int ef_construction;
};