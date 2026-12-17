// Small MLP inference engine: FP32 and INT8, each in scalar and AVX2 form.
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

enum class Mode { Fp32Scalar, Fp32Avx2, Int8Scalar, Int8Avx2 };

// Auto-vectorization is switched off so "scalar" really means one value at a time.
#define SCALAR __attribute__((noinline, optimize("no-tree-vectorize")))

SCALAR inline float dot_f32_scalar(const float* a, const float* b, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

SCALAR inline int32_t dot_i8_scalar(const uint8_t* x, const int8_t* w, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; ++i) s += int32_t(x[i]) * w[i];
    return s;
}

// n must be a multiple of 16 (rows are zero-padded). Two accumulators keep the
// CPU busy while earlier multiply-adds are still finishing.
inline float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, _mm256_add_ps(s0, s1));
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

// Widen 8-bit to 16-bit, then multiply and add pairs into 32-bit. The shorter
// _mm256_maddubs_epi16 route can overflow 16 bits and silently give wrong sums.
inline int32_t dot_i8_avx2(const uint8_t* x, const int8_t* w, int n) {
    __m256i s = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 16) {
        __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(x + i)));
        __m256i b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(w + i)));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(a, b));
    }
    alignas(32) int32_t t[8];
    _mm256_store_si256((__m256i*)t, s);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

struct Layer {
    int in, out, stride;  // stride = in, rounded up to a multiple of 16
    std::vector<float> w, b, mult;
    std::vector<int8_t> qw;
    std::vector<int32_t> qb;
};

class Engine {
public:
    explicit Engine(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        int32_t count = 0;
        read(f, &count, 1);
        for (int k = 0; k < count; ++k) {
            int32_t shape[2];
            read(f, shape, 2);
            Layer l{shape[0], shape[1], (shape[0] + 15) / 16 * 16, {}, {}, {}, {}, {}};
            l.w.assign(size_t(l.stride) * l.out, 0);
            l.qw.assign(size_t(l.stride) * l.out, 0);
            l.b.resize(l.out); l.qb.resize(l.out); l.mult.resize(l.out);
            for (int r = 0; r < l.out; ++r) read(f, &l.w[size_t(r) * l.stride], l.in);
            read(f, l.b.data(), l.out);
            for (int r = 0; r < l.out; ++r) read(f, &l.qw[size_t(r) * l.stride], l.in);
            read(f, l.qb.data(), l.out);
            read(f, l.mult.data(), l.out);
            width_ = std::max({width_, l.stride, (l.out + 15) / 16 * 16});
            layers_.push_back(std::move(l));
        }
    }

    int features() const { return layers_.front().in; }

    // Score `rows` samples, splitting them evenly across `threads`.
    void predict(const float* x, int rows, float* out, Mode mode, int threads = 1) const {
        if (threads <= 1) return run(x, 0, rows, out, mode);
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            int from = int(int64_t(rows) * t / threads), to = int(int64_t(rows) * (t + 1) / threads);
            pool.emplace_back([=, this] { run(x, from, to, out, mode); });
        }
        for (auto& t : pool) t.join();
    }

private:
    std::vector<Layer> layers_;
    int width_ = 0;

    template <class T>
    static void read(std::ifstream& f, T* p, size_t n) {
        if (!f.read(reinterpret_cast<char*>(p), std::streamsize(n * sizeof(T))))
            throw std::runtime_error("model file is too short");
    }

    void run(const float* x, int from, int to, float* out, Mode mode) const {
        if (mode == Mode::Int8Scalar || mode == Mode::Int8Avx2)
            run_int8(x, from, to, out, mode == Mode::Int8Avx2);
        else
            run_fp32(x, from, to, out, mode == Mode::Fp32Avx2);
    }

    void run_fp32(const float* x, int from, int to, float* out, bool simd) const {
        std::vector<float> a(width_), b(width_);
        for (int r = from; r < to; ++r) {
            std::fill(a.begin(), a.end(), 0.f);
            std::copy_n(x + size_t(r) * features(), features(), a.begin());
            for (size_t k = 0; k < layers_.size(); ++k) {
                const Layer& l = layers_[k];
                const bool last = k + 1 == layers_.size();
                std::fill(b.begin(), b.end(), 0.f);
                for (int j = 0; j < l.out; ++j) {
                    const float* w = &l.w[size_t(j) * l.stride];
                    float y = l.b[j] + (simd ? dot_f32_avx2(a.data(), w, l.stride)
                                             : dot_f32_scalar(a.data(), w, l.in));
                    b[j] = last ? y : std::max(y, 0.f);  // ReLU
                }
                std::swap(a, b);
            }
            out[r] = a[0];
        }
    }

    void run_int8(const float* x, int from, int to, float* out, bool simd) const {
        std::vector<uint8_t> a(width_), b(width_);
        for (int r = from; r < to; ++r) {
            std::fill(a.begin(), a.end(), 0);
            const float* row = x + size_t(r) * features();
            for (int i = 0; i < features(); ++i)
                a[i] = uint8_t(std::nearbyint(std::clamp(row[i], 0.f, 1.f) * 255.f));
            for (size_t k = 0; k < layers_.size(); ++k) {
                const Layer& l = layers_[k];
                const bool last = k + 1 == layers_.size();
                std::fill(b.begin(), b.end(), 0);
                for (int j = 0; j < l.out; ++j) {
                    const int8_t* w = &l.qw[size_t(j) * l.stride];
                    int32_t acc = l.qb[j] + (simd ? dot_i8_avx2(a.data(), w, l.stride)
                                                  : dot_i8_scalar(a.data(), w, l.in));
                    float y = float(acc) * l.mult[j];
                    if (last) out[r] = y;
                    else b[j] = uint8_t(std::clamp(std::nearbyint(y), 0.f, 255.f));  // ReLU + clip
                }
                std::swap(a, b);
            }
        }
    }
};
