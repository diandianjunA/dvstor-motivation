#include "component/timer.h"

Timer::Timer() {}

Timer::~Timer() {}

void Timer::start() {
    start_time = std::chrono::high_resolution_clock::now();
}

void Timer::stop() {
    end_time = std::chrono::high_resolution_clock::now();
}

double Timer::elapsed() const {
    return std::chrono::duration<double>(end_time - start_time).count();
}