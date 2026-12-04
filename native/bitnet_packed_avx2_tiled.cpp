#include <immintrin.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>

#include "bitnet_thread_pool.hpp"

#if defined(_WIN32)
#define BNNMS_EXPORT extern "C" __declspec(dllexport)
#else
#define BNNMS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

BNNMS_EXPORT size_t bnnms_bitnet_worker_thread_ids(uint64_t* ids,
                                                   size_t capacity) {
  return bitnet_thread_pool().worker_ids(ids, capacity);
}

static bool valid_packed(const uint8_t* weights, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    const uint8_t value = weights[i];
    if ((value & (value >> 1) & 0x55u) != 0) return false;
  }
  return true;
}

static inline __m256i ternary_signs(__m256i words, int shift) {
  const __m256i codes = _mm256_and_si256(
      _mm256_srli_epi32(words, shift), _mm256_set1_epi32(3));
  const __m256i positive = _mm256_cmpeq_epi32(codes, _mm256_set1_epi32(2));
  const __m256i negative = _mm256_cmpeq_epi32(codes, _mm256_setzero_si256());
  return _mm256_sub_epi32(
      _mm256_and_si256(positive, _mm256_set1_epi32(1)),
      _mm256_and_si256(negative, _mm256_set1_epi32(1)));
}

static void compute_tile(const int32_t* activations, const uint8_t* weights,
                         int64_t* output, size_t input_width,
                         size_t output_width, size_t packed_rows,
                         size_t token, size_t first_row, size_t end_row) {
  const int32_t* input = activations + token * input_width;
  alignas(32) int64_t partial[4];
  for (size_t packed_row = first_row; packed_row < end_row; ++packed_row) {
    const uint8_t* packed = weights + packed_row * input_width;
    __m256i even[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                       _mm256_setzero_si256(), _mm256_setzero_si256()};
    __m256i odd[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                      _mm256_setzero_si256(), _mm256_setzero_si256()};
    size_t col = 0;
    for (; col + 8 <= input_width; col += 8) {
      const __m128i packed_bytes = _mm_loadl_epi64(
          reinterpret_cast<const __m128i*>(packed + col));
      const __m256i packed_words = _mm256_cvtepu8_epi32(packed_bytes);
      const __m256i q = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(input + col));
      const __m256i q_odd = _mm256_srli_epi64(q, 32);
      for (int group = 0; group < 4; ++group) {
        const __m256i signs = ternary_signs(packed_words, group * 2);
        even[group] = _mm256_add_epi64(even[group], _mm256_mul_epi32(q, signs));
        odd[group] = _mm256_add_epi64(
            odd[group], _mm256_mul_epi32(q_odd, _mm256_srli_epi64(signs, 32)));
      }
    }
    int64_t sums[4] = {};
    for (int group = 0; group < 4; ++group) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(partial), even[group]);
      for (int lane = 0; lane < 4; ++lane) sums[group] += partial[lane];
      _mm256_store_si256(reinterpret_cast<__m256i*>(partial), odd[group]);
      for (int lane = 0; lane < 4; ++lane) sums[group] += partial[lane];
    }
    for (; col < input_width; ++col) {
      const uint8_t value = packed[col];
      for (int group = 0; group < 4; ++group) {
        const int code = (value >> (group * 2)) & 3;
        sums[group] += static_cast<int64_t>(input[col]) * (code - 1);
      }
    }
    for (size_t group = 0; group < 4; ++group) {
      const size_t output_row = group * packed_rows + packed_row;
      if (output_row < output_width)
        output[token * output_width + output_row] = sums[group];
    }
  }
}

template <bool ValidateWeights>
static int packed_linear_avx2_tiled_impl(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* validation_ns, int64_t* scheduling_ns,
    size_t* effective_workers) {
  const size_t packed_rows = (output_width + 3) / 4;
  const size_t packed_size = packed_rows * input_width;
  if (!activations || !weights || !output || !token_count || !input_width ||
      !output_width || !thread_count)
    return 1;
  if constexpr (ValidateWeights) {
    const auto validation_start = std::chrono::steady_clock::now();
    if (!valid_packed(weights, packed_size)) return 1;
    if (validation_ns) {
      *validation_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - validation_start)
                           .count();
    }
  } else if (validation_ns) {
    *validation_ns = 0;
  }

  constexpr size_t kRowsPerTile = 4;
  const size_t row_tiles = (packed_rows + kRowsPerTile - 1) / kRowsPerTile;
  const size_t work_count = token_count * row_tiles;
  const size_t worker_count =
      thread_count < work_count ? thread_count : work_count;
  if (effective_workers) *effective_workers = worker_count;
  const auto work = [&](size_t index) {
    const size_t token = index / row_tiles;
    const size_t tile = index % row_tiles;
    const size_t first_row = tile * kRowsPerTile;
    const size_t end_row = first_row + kRowsPerTile < packed_rows
                               ? first_row + kRowsPerTile
                               : packed_rows;
    compute_tile(activations, weights, output, input_width, output_width,
                 packed_rows, token, first_row, end_row);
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

BNNMS_EXPORT int bnnms_bitnet_packed_linear_avx2_tiled(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* validation_ns, int64_t* scheduling_ns,
    size_t* effective_workers) {
  return packed_linear_avx2_tiled_impl<true>(
      activations, weights, output, token_count, input_width, output_width,
      thread_count, validation_ns, scheduling_ns, effective_workers);
}

#if defined(BNNMS_ENABLE_PREVALIDATED_DIAGNOSTICS)
// This symbol is present only in diagnostic builds stored outside the normal
// backend cache. Production callers always enter through the validating ABI.
BNNMS_EXPORT int bnnms_bitnet_packed_linear_avx2_tiled_prevalidated_diagnostic(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* scheduling_ns,
    size_t* effective_workers) {
  return packed_linear_avx2_tiled_impl<false>(
      activations, weights, output, token_count, input_width, output_width,
      thread_count, nullptr, scheduling_ns, effective_workers);
}
#endif
