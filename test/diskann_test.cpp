#include <gtest/gtest.h>
#include "index/diskann_index.h"
#include "logger.h"
#include <vector>
#include "util.h"

// TEST(DISABLED_HNSWTest, save) {
TEST(DiskANNTest, save) {
    DiskANNIndex diskann_index("../../config/index_conf/diskann128dim10K.ini");
    // 读取数据
    const std::string data_path = "/data1/xjs/random_dataset/vec128dim10K.fvecs";
    auto [data, p] = read_fvecs(data_path);
    int num = p.first;
    int dim = p.second;
    std::vector<float> vec(data, data + num * dim);
    std::vector<uint32_t> ids(num, 0);
    for (int i = 0; i < num; i++) {
        ids[i] = i + 1;
    }
    EXPECT_NO_THROW(diskann_index.build(vec, ids));
    EXPECT_NO_THROW(diskann_index.save("/data1/xjs/index/diskann_index/128dim10K"));
}

TEST(DiskANNTest, build) {
    DiskANNIndex diskann_index("../../config/index_conf/diskann128dim10K.ini");
    // 读取数据
    const std::string data_path = "/data1/xjs/random_dataset/vec128dim10K.fvecs";
    EXPECT_NO_THROW(diskann_index.build(data_path));
    EXPECT_NO_THROW(diskann_index.save("/data1/xjs/index/diskann_index/128dim10K"));
}

TEST(DiskANNTest, load) {
    DiskANNIndex diskann_index("../../config/index_conf/diskann128dim10K.ini");
    EXPECT_NO_THROW(diskann_index.load("/data1/xjs/index/diskann_index/128dim10K"));
    std::vector<float> query(128, 0.5); // 1024维向量，所有值为0.5
    std::vector<uint32_t> ids_res;
    std::vector<float> distances_res;
    EXPECT_NO_THROW(diskann_index.search(query, 10, ids_res, distances_res));
    EXPECT_EQ(ids_res.size(), 10);
    for (int i = 0; i < ids_res.size(); i++) {
        GlobalLogger->info("search result: {}, {}", distances_res[i], ids_res[i]);
    }
}

// TEST(DISABLED_HNSWTest, insert) {
TEST(DiskANNTest, insert) {
    DiskANNIndex diskann_index("../../config/index_conf/diskann128dim10K.ini");
    EXPECT_NO_THROW(diskann_index.load("/data1/xjs/index/diskann_index/128dim10K"));
    int count = 1000;
    std::vector<float> vec = randVec(128, count); // 128维向量，所有值为0.5
    std::vector<uint32_t> ids(count, 0); // 向量ID为1
    for (int i = 0; i < count; i++) {
        ids[i] = i + 1;
    }
    EXPECT_NO_THROW(diskann_index.insert(vec, ids));
}

// TEST(DISABLED_HNSWTest, search) {
TEST(DiskANNTest, search) {
    DiskANNIndex diskann_index("../../config/index_conf/diskann128dim10K.ini");
    EXPECT_NO_THROW(diskann_index.load("/data1/xjs/index/diskann_index/128dim10K"));
    int count = 1000;
    std::vector<float> vec = randVec(128, count); // 128维向量，所有值为0.5
    std::vector<uint32_t> ids(count, 0); // 向量ID为1
    for (int i = 0; i < count; i++) {
        ids[i] = i + 1;
    }
    EXPECT_NO_THROW(diskann_index.insert(vec, ids));
    std::vector<float> query(128, 0.5); // 128维向量，所有值为0.5
    std::vector<uint32_t> ids_res;
    std::vector<float> distances_res;
    EXPECT_NO_THROW(diskann_index.search(query, 10, ids_res, distances_res));
    EXPECT_EQ(ids_res.size(), 10);
    for (int i = 0; i < ids_res.size(); i++) {
        GlobalLogger->info("search result: {}, {}", distances_res[i], ids_res[i]);
    }
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);

    // 初始化全局日志记录器
    init_global_logger();
    set_log_level(spdlog::level::debug);
    GlobalLogger->info("Global logger initialized");

    return RUN_ALL_TESTS();
}