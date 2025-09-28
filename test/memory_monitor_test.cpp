#include <gtest/gtest.h>
#include "logger.h"
#include "component/memory_monitor.h"

TEST(MemoryMonitorTest, TestMemoryMonitorStartStop) {
    MemoryMonitor monitor;
    monitor.start();
    
    // 模拟一些内存分配
    const size_t size = 100 * 1024 * 1024; // 100MB
    char* buffer = new char[size];
    // 填充一些数据以确保内存被占用
    memset(buffer, 0, size);

    // 监控运行10秒
    std::this_thread::sleep_for(std::chrono::seconds(10));

    // 释放内存
    delete[] buffer;

    monitor.stop();
    double memory_usage = monitor.getAverageMemoryUsage();
    GlobalLogger->info("Average memory usage: {} %", memory_usage);
}

TEST(MemoryMonitorTest, TestMemoryMonitorGetCurrentMemoryUsage) {
    MemoryMonitor monitor;
    monitor.start();

    // 模拟一些内存分配
    const size_t size = 100 * 1024 * 1024; // 100MB
    char* buffer = new char[size];
    // 填充一些数据以确保内存被占用
    memset(buffer, 0, size);

    // 监控运行10秒
    std::this_thread::sleep_for(std::chrono::seconds(10));

    MemoryMonitor::MemoryInfo memory_info = monitor.getCurrentMemoryUsage();
    GlobalLogger->info("Current memory usage: PID: {}, RSS: {} MB, VSZ: {} MB, Shared: {} MB, Text: {} MB, Data: {} MB, RSS Percentage: {}%",
                       memory_info.pid, memory_info.rss / 1024, memory_info.vsz / 1024, memory_info.shared / 1024,
                       memory_info.text / 1024, memory_info.data / 1024, memory_info.rssPercentage);

    // 释放内存
    delete[] buffer;

    double average_memory_usage = monitor.getAverageMemoryUsage();
    GlobalLogger->info("Average memory usage: {} %", average_memory_usage);
    
    monitor.stop();
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);

    // 初始化全局日志记录器
    init_global_logger();
    set_log_level(spdlog::level::debug);
    GlobalLogger->info("Global logger initialized");

    return RUN_ALL_TESTS();
}