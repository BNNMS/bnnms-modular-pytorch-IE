#include <immintrin.h>

#include <chrono>
#include <cstddef>
#include <cstdint>

#include "bitnet_thread_pool.hpp"

#if defined(_WIN32)
#define BNNMS_EXPORT extern "C" __declspec(dllexport)
#else
#define BNNMS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static bool valid_packed(const uint8_t* weights, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    const uint8_t value = weights[i];
    if ((value & (value >> 1) & 0x55u) != 0) return false;
  }
  return true;
}

static int64_t scalar_dot(const int32_t* input, const uint8_t* packed,
                          size_t width, size_t group) {
  int64_t sum = 0;
  for (size_t col = 0; col < width; ++col) {
    const int sign = ((packed[col] >> (group * 2)) & 3) - 1;
    sum += static_cast<int64_t>(input[col]) * sign;
  }
  return sum;
}

static void compute_row(const int32_t* input, const uint8_t* packed,
                        int64_t* output, size_t width, size_t output_width,
                        size_t packed_rows, size_t token, size_t packed_row,
                        bool fits_i16) {
  // VNNI consumes signed 16-bit activations; keep wider inputs exact in scalar.
  if (!fits_i16) {
    for (size_t group = 0; group < 4; ++group) {
      const size_t row = group * packed_rows + packed_row;
      if (row < output_width)
        output[token * output_width + row] =
            scalar_dot(input, packed, width, group);
    }
    return;
  }

  int64_t sums[4] = {};
  for (size_t base = 0; base < width; base += 32) {
    alignas(64) int16_t q[32] = {};
    const size_t count = width - base < 32 ? width - base : 32;
    for (size_t lane = 0; lane < count; ++lane)
      q[lane] = static_cast<int16_t>(input[base + lane]);
    const __m512i activation = _mm512_load_si512(q);
    alignas(64) int16_t w[32] = {};
    alignas(64) int32_t partial[16];
    for (size_t group = 0; group < 4; ++group) {
      for (size_t lane = 0; lane < count; ++lane) {
        const int code = (packed[base + lane] >> (group * 2)) & 3;
        w[lane] = static_cast<int16_t>(code - 1);
      }
      // At most 32 signed 16-bit products fit safely before int64 reduction.
      const __m512i products = _mm512_dpwssd_epi32(
          _mm512_setzero_si512(), activation, _mm512_load_si512(w));
      _mm512_store_si512(partial, products);
      for (int32_t value : partial) sums[group] += value;
    }
  }
  for (size_t group = 0; group < 4; ++group) {
    const size_t row = group * packed_rows + packed_row;
    if (row < output_width) output[token * output_width + row] = sums[group];
  }
}

BNNMS_EXPORT size_t bnnms_bitnet_worker_thread_ids(uint64_t* ids,
                                                    size_t capacity) {
  return bitnet_thread_pool().worker_ids(ids, capacity);
}

BNNMS_EXPORT int bnnms_bitnet_packed_linear_avx512_vnni(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* validation_ns, int64_t* scheduling_ns,
    size_t* effective_workers) {
  const size_t packed_rows = (output_width + 3) / 4;
  const size_t packed_size = packed_rows * input_width;
  if (!activations || !weights || !output || !token_count || !input_width ||
      !output_width || !thread_count)
    return 1;

  const auto validation_start = std::chrono::steady_clock::now();
  if (!valid_packed(weights, packed_size)) return 1;
  if (validation_ns) {
    *validation_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - validation_start)
                         .count();
  }

  bool fits_i16 = true;
  for (size_t token = 0; token < token_count && fits_i16; ++token) {
    const int32_t* input = activations + token * input_width;
    for (size_t col = 0; col < input_width; ++col) {
      if (input[col] < -32768 || input[col] > 32767) {
        fits_i16 = false;
        break;
      }
    }
  }

  const size_t work_count = token_count * packed_rows;
  const size_t worker_count =
      thread_count < work_count ? thread_count : work_count;
  if (effective_workers) *effective_workers = worker_count;
  const auto work = [&](size_t index) {
    const size_t token = index / packed_rows;
    const size_t packed_row = index % packed_rows;
    compute_row(activations + token * input_width,
                weights + packed_row * input_width, output, input_width,
                output_width, packed_rows, token, packed_row, fits_i16);
  };
  if (worker_count == 1) {
    if (scheduling_ns) *scheduling_ns = 0;
    for (size_t i = 0; i < work_count; ++i) work(i);
  } else {
    bitnet_thread_pool().parallel_for(work_count, thread_count, work,
                                      scheduling_ns);
  }
  return 0;
}
