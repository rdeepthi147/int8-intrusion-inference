# INT8 Intrusion Detection Inference Engine

A small neural network that flags network attacks, with a C++ engine written from scratch to run it fast on a normal CPU. The model is trained in Python, shrunk from 32-bit floats to 8-bit integers, and run with AVX2 SIMD instructions and threads.

**Result: 8.7x faster than plain FP32 code on one thread, 3.8x smaller, with the same F1 score (0.785).**

![Benchmark](benchmark.png)

## Results

Measured on 22,544 NSL-KDD test records, on a 2-vCPU Intel Xeon 2.1 GHz Linux virtual machine. Each number is the median of 5 benchmark runs.

| Version | Time per record, 1 thread | Speedup | Time per record, 2 threads |
|---|---|---|---|
| FP32 scalar | 65.3 µs | 1.0x | 37.5 µs |
| INT8 scalar | 33.6 µs | 1.9x | 17.1 µs |
| FP32 AVX2 | 16.7 µs | 3.9x | 9.1 µs |
| **INT8 AVX2** | **7.5 µs** | **8.7x** | **4.5 µs** |

"Scalar" means one value at a time, with compiler auto-vectorization switched off. Compared with the FP32 AVX2 version, INT8 AVX2 is 2.2x faster.

| | FP32 | INT8 |
|---|---|---|
| Model size | 258 KB | 67 KB |
| Test accuracy | 79.1% | 79.1% |
| Test precision | 0.949 | 0.946 |
| Test recall | 0.670 | 0.671 |
| Test F1 | 0.785 | 0.785 |

Both versions make the same decision on 99.8% of test records.

**Why is test accuracy 79% when validation is 99.8%?** The NSL-KDD test file contains attack types that never appear in the training file. The model misses many of these, which is why recall is low. Validation data comes from the training file, so it looks much easier.

## How it works

```
NSL-KDD -> features in [0,1] -> MLP 122-256-128-1 -> quantize -> model.bin -> C++ engine
            data.py             train.py            quantize.py             engine.hpp
```

1. **Quantization.** Each neuron's weights are divided by a scale so they fit in -127..127. Layer outputs are stored as 0..255, with the scale chosen from 5,000 training records.
2. **INT8 kernel.** AVX2 registers hold 256 bits. The kernel reads 16 inputs and 16 weights, widens them to 16 bits, then multiplies and adds them in one instruction (`_mm256_madd_epi16`).
3. **Threads.** Records are split evenly across CPU cores. Threads share the read-only model and have their own buffers.

Two choices worth noting:

- The shorter `_mm256_maddubs_epi16` instruction can overflow 16 bits and silently give wrong sums, so the kernel widens first.
- A near-dead neuron has tiny weights but a normal bias, so its quantized bias can overflow INT32. The scale is raised to prevent this, and a test covers it.

## Run it

**In Google Colab:** open `INT8_Intrusion_Inference.ipynb` and choose Runtime > Run all. It contains the whole project and adds the dataset for you.

**On Linux:** needs CMake 3.16+, a C++20 compiler, Python 3.11+ and an x86-64 CPU with AVX2 and FMA.

```bash
pip install -r requirements.txt
python train.py               # downloads the data, trains, quantizes
cmake -B build && cmake --build build
pytest                        # 7 tests
python benchmark.py           # writes results/benchmark.csv and the chart
```

Your timings will differ with your CPU.

## Files

| File | What it does |
|---|---|
| `INT8_Intrusion_Inference.ipynb` | The full project in one Colab notebook |
| `data.py` | Downloads and prepares the data |
| `train.py` | Trains the model and reports accuracy |
| `quantize.py` | Converts FP32 to INT8 |
| `engine.hpp`, `main.cpp` | C++ inference engine and command line |
| `test_engine.py` | Checks C++ against Python |
| `benchmark.py` | Measures speed and draws the chart |

## Tests

- C++ INT8 output matches the Python reference bit for bit, in scalar and AVX2 form
- C++ FP32 output matches Python within 0.001
- Scalar and AVX2 agree on extreme inputs
- Bias overflow and damaged model files are handled

## Limits

- Binary output only: attack or normal.
- NSL-KDD is an old benchmark, so this is a performance study, not a production detector.
- Tested on an Intel CPU. It has not been run on AMD hardware or a GPU.

## Dataset

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html), Canadian Institute for Cybersecurity. The code downloads these two files into `data/`:

- [KDDTrain+.txt](https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt): 125,973 records
- [KDDTest+.txt](https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt): 22,544 records
