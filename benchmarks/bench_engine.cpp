// Micro-benchmark for the standalone C++ inference engine.
// Build with: cmake -S . -B build -DPRISM_BUILD_BENCHMARKS=ON && cmake --build build

#include <chrono>
#include <iostream>
#include <vector>

#include "prism/engine.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: bench_engine <weights.prism>\n";
        return 2;
    }
    prism::Engine engine;
    if (!engine.load(argv[1])) {
        std::cerr << "load failed: " << engine.last_error() << '\n';
        return 1;
    }

    const std::vector<float> input(3 * 32 * 32, 0.5f);
    constexpr int kIterations = 500;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kIterations; ++i) {
        const auto logits = engine.predict(input);
        if (logits.empty()) return 1;
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start);

    std::cout << "iterations   : " << kIterations << '\n'
              << "total        : " << elapsed.count() << " ms\n"
              << "per inference: " << elapsed.count() / kIterations << " ms\n";
    return 0;
}
