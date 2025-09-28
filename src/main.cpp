#include "logger.h"
#include "vector_test.h"

int main(int argc, char* argv[]) {
    // 初始化全局日志记录器
    init_global_logger();
    set_log_level(spdlog::level::debug);
    GlobalLogger->info("Global logger initialized");

    if (argc < 2) {
        GlobalLogger->error("Usage: {} <config_file>", argv[0]);
        return EXIT_FAILURE;
    }

    std::string config_file = argv[1];

    try {
        VectorTest vector_test(config_file);
    } catch (const std::exception& e) {
        GlobalLogger->error("Error: {}", e.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}