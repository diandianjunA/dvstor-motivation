#include "vector_test.h"
#include "vector_index.h"
#include "config.h"
#include "logger.h"
#include "index/hnsw_index.h"
#include "index/diskann_index.h"
#include "util.h"
#include "component/timer.h"
#include "component/memory_monitor.h"
#include "component/stat.h"

std::string genetateLogFileName() {
    auto now = std::chrono::system_clock::now();
    std::time_t now_time = std::chrono::system_clock::to_time_t(now);
    std::tm local_time = *std::localtime(&now_time);

    std::ostringstream oss;
    oss << std::put_time(&local_time, "%Y%m%d-%H-%M.log");
    return oss.str();
}


VectorTest::VectorTest(const std::string& conf) {
    // 读取配置文件
    this->config = readConfig(conf);

    const std::string log_path = config["log_path"];
    if (log_path.empty()) {
        throw std::runtime_error("Config file missing log_path");
    }
    // 日志名用xxxx年x月x日x时x分x秒的格式化字符串
    std::string log_name = log_path + "/" + genetateLogFileName();
    add_file_sink(log_name);

    for (const auto& [key, value] : config) {
        GlobalLogger->info("Config: {} = {}", key, value);
    }
    if (config.find("index_type") == config.end() || config.find("index_conf") == config.end()) {
        throw std::runtime_error("Config file missing index_type or index_conf");
    }
    IndexType index_type = indexTypeFromString(config["index_type"]);
    switch (index_type) {
        case IndexType::HNSW:
            index = new HNSWIndex(config["index_conf"]);
            break;
        case IndexType::DiskANN:
            index = new DiskANNIndex(config["index_conf"]);
            break;
        case IndexType::PipeANN:
            break;
        case IndexType::CAGRA:
            break;
        default:
            throw std::runtime_error("Unknown index type");
    }

    // 读取option
    if (config.find("option") == config.end()) {
        throw std::runtime_error("Config file missing option");
    }
    std::string option = config["option"];
    if (option == "build") {
        build();
    } else if (option == "storage") {
        // 测试图构建后的存储容量
        storage_test();
    } else if (option == "dynamic") {
        // 测试动态读写过程中的读写性能
        dynamic_test();
    } else if (option == "recall") {
        // 测试召回率
        recall_test();
    } else {
        throw std::runtime_error("Unknown option");
    }
}

void VectorTest::build() {
    GlobalLogger->info("Build index {}", indexTypeToString(index->getIndexType()));
    const std::string data_path = config["data_path"];
    if (data_path.empty()) {
        throw std::runtime_error("Config file missing data_path");
    }
    auto [data, p] = read_fvecs(data_path);
    int num = p.first;
    int dim = p.second;
    std::vector<float> vec(data, data + num * dim);
    std::vector<uint32_t> ids(num, 0);
    for (int i = 0; i < num; i++) {
        ids[i] = i + 1;
    }
    Timer timer;
    timer.start();
    index->build(vec, ids);
    timer.stop();
    GlobalLogger->info("Build time: {} s", timer.elapsed());

    index->save(config["index_path"]);
    delete index;

    flat_index = new FlatIndex(config["flat_index_conf"]);
    flat_index->build(vec, ids);
    flat_index->save(config["flat_index_path"]);
}

void VectorTest::storage_test() {
    GlobalLogger->info("Storage test {}", indexTypeToString(index->getIndexType()));
    MemoryMonitor mem_monitor;
    mem_monitor.start();
    try {
        index->load(config["index_path"]);
    } catch (const std::exception& e) {
        GlobalLogger->error("Load index error: {}", e.what());
    }

    int query_count = 100000;
    int dim = 128; // 默认128维
    if (config.find("dim") != config.end()) {
        dim = std::stoi(config["dim"]);
    }
    int topk = 10;
    if (config.find("topk") != config.end()) {
        topk = std::stoi(config["topk"]);
    }
    std::vector<float> query = randVec(dim, query_count);
    std::vector<uint32_t> ids_res(topk, 0);
    std::vector<float> distances_res(topk, 0.0);
    for (int i = 0; i < query_count; i++) {
        index->search(std::vector<float>(query.begin() + i * dim, query.begin() + (i + 1) * dim), topk, ids_res, distances_res);
    }
    std::this_thread::sleep_for(std::chrono::seconds(10));

    mem_monitor.stop();
    GlobalLogger->info("Storage test memory usage: {} %", mem_monitor.getAverageMemoryUsage());
}

void VectorTest::dynamic_test() {
    GlobalLogger->info("Dynamic test {}", indexTypeToString(index->getIndexType()));

    try {
        index->load(config["index_path"]);
    } catch (const std::exception& e) {
        GlobalLogger->error("Load index error: {}", e.what());
    }

    Stat stat(2);
    stat.setOperationName(OperationType::WRITE, "Write");
    stat.setOperationName(OperationType::READ, "Read");

    // 动态读写性能测试的数据随机生成
    int test_scale = std::stoi(config["test_scale"]);
    float read_ratio = std::stof(config["read_ratio"]);
    int dim = 128; // 默认128维
    if (config.find("dim") != config.end()) {
        dim = std::stoi(config["dim"]);
    }
    int topk = 10;
    if (config.find("topk") != config.end()) {
        topk = std::stoi(config["topk"]);
    }
    std::vector<float> vec = randVec(dim, test_scale);

    Timer timer;
    int write_count = 0;
    int read_count = 0;
    for (int i = 0; i < test_scale; i++) {
        if (rand() / (float)RAND_MAX < read_ratio) {
            read_count++;
            timer.start();
            std::vector<uint32_t> ids_res;
            std::vector<float> distances_res;
            index->search(std::vector<float>(vec.begin() + i * dim, vec.begin() + (i + 1) * dim), topk, ids_res, distances_res);
            timer.stop();
            stat.addOperation(OperationType::READ, timer.elapsed());
        } else {
            write_count++;
            timer.start();
            index->insert(std::vector<float>(vec.begin() + i * dim, vec.begin() + (i + 1) * dim), {(uint32_t)(i + 1)});
            timer.stop();
            stat.addOperation(OperationType::WRITE, timer.elapsed());
        }
    }
    GlobalLogger->info("Dynamic test write count: {}, read count: {}", write_count, read_count);
    stat.printAll();
}

void VectorTest::recall_test() {
    GlobalLogger->info("Recall test {}", indexTypeToString(index->getIndexType()));

    try {
        index->load(config["index_path"]);
    } catch (const std::exception& e) {
        GlobalLogger->error("Load index error: {}", e.what());
    }

    try {
        flat_index = new FlatIndex(config["flat_index_conf"]);
        flat_index->load(config["flat_index_path"]);
    } catch (const std::exception& e) {
        GlobalLogger->error("Load flat index error: {}", e.what());
    }

    const std::string query_path = config["query_path"];
    if (query_path.empty()) {
        throw std::runtime_error("Config file missing query_path");
    }
    auto [query_data, p] = read_fvecs(query_path);
    int query_num = p.first;
    int query_dim = p.second;
    std::vector<float> query_vec(query_data, query_data + query_num * query_dim);
    
    int topk = 10;
    if (config.find("topk") != config.end()) {
        topk = std::stoi(config["topk"]);
    }

    GlobalLogger->info("Recall test query num: {}, topk: {}", query_num, topk);
    int total_correct = 0;
    for (int i = 0; i < query_num; i++) {
        std::vector<uint32_t> ids_res;
        std::vector<float> distances_res;
        std::vector<uint32_t> ids_real;
        std::vector<float> distances_real;
        index->search(std::vector<float>(query_vec.begin() + i * query_dim, query_vec.begin() + (i + 1) * query_dim), topk, ids_res, distances_res);
        flat_index->search(std::vector<float>(query_vec.begin() + i * query_dim, query_vec.begin() + (i + 1) * query_dim), topk, ids_real, distances_real);

        int correct = 0;
        for (int j = 0; j < topk; j++) {
            if (std::find(ids_real.begin(), ids_real.end(), ids_res[j]) != ids_real.end()) {
                correct++;
            }
        }

        // GlobalLogger->info("Flat result: ");
        // for (int j = 0; j < topk; j++) {
        //     GlobalLogger->info("Flat result: {}, {}", ids_real[j], distances_real[j]);
        // }
        // GlobalLogger->info("Index result: ");
        // for (int j = 0; j < topk; j++) {
        //     GlobalLogger->info("Index result: {}, {}", ids_res[j], distances_res[j]);
        // }

        total_correct += correct;
        // 每查询10次，输出一次召回率
        if (i % 10 == 0) {
            GlobalLogger->info("Recall test query {} recall rate: {:.4f}, correct: {}, total correct: {}", i, (float)correct / topk, correct, total_correct);
        }
    }
    GlobalLogger->info("Recall test total recall rate: {}", (float)total_correct / (query_num * topk));
    delete flat_index;
}