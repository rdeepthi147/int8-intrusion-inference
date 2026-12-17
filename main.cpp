// infer predict <model> <input.bin> <output.bin> <mode>
// infer bench   <model> <input.bin>
#include <chrono>
#include <iostream>
#include <map>

#include "engine.hpp"

static const std::map<std::string, Mode> MODES = {
    {"fp32_scalar", Mode::Fp32Scalar}, {"fp32_avx2", Mode::Fp32Avx2},
    {"int8_scalar", Mode::Int8Scalar}, {"int8_avx2", Mode::Int8Avx2}};

static std::vector<float> load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<float> v(size_t(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
    return v;
}

int main(int argc, char** argv) try {
    const std::string command = argc > 1 ? argv[1] : "";
    if (!((command == "predict" && argc == 6) || (command == "bench" && argc == 4))) {
        std::cerr << "usage: infer predict <model> <input> <output> <mode>\n"
                     "       infer bench <model> <input>\n";
        return 2;
    }
    Engine engine(argv[2]);
    const auto x = load(argv[3]);
    const int rows = int(x.size() / engine.features());
    std::vector<float> out(rows);

    if (command == "predict") {
        engine.predict(x.data(), rows, out.data(), MODES.at(argv[5]));
        std::ofstream(argv[4], std::ios::binary)
            .write(reinterpret_cast<char*>(out.data()), std::streamsize(rows * sizeof(float)));
        return 0;
    }
    const int cores = std::max(1u, std::thread::hardware_concurrency());
    std::cout << "mode,threads,us_per_row,rows_per_second\n";
    for (const auto& [name, mode] : MODES)
        for (int threads : {1, cores}) {
            std::vector<double> times;
            for (int rep = 0; rep < 12; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                engine.predict(x.data(), rows, out.data(), mode, threads);
                std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
                if (rep >= 1) times.push_back(dt.count());  // first pass is warm-up
            }
            std::nth_element(times.begin(), times.begin() + 5, times.end());
            const double median = times[5];
            std::cout << name << ',' << threads << ',' << median / rows * 1e6 << ','
                      << rows / median << '\n';
        }
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
