#include <immintrin.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "bitnet_thread_pool.hpp"

#if defined(_WIN32)
#define BNNMS_EXPORT extern "C" __declspec(dllexport)
#else
#define BNNMS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

BNNMS_EXPORT size_t bnnms_bitnet_int32_worker_thread_ids(uint64_t* ids,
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

static bool int32_eligible(const int32_t* activations, size_t token_count,
                           size_t input_width) {
  if (!input_width ||
      token_count > std::numeric_limits<size_t>::max() / input_width)
    return false;

  uint64_t maximum = 0;
  const size_t count = token_count * input_width;
  for (size_t i = 0; i < count; ++i) {
    const int64_t value = activations[i];
    const uint64_t magnitude = value < 0 ? static_cast<uint64_t>(-value)
                                         : static_cast<uint64_t>(value);
    if (magnitude > maximum) maximum = magnitude;
  }
  if (maximum == 0) return true;
  // This ABI is qualified for quantize_activations_fixed's current guarantee.
  // The dynamic arithmetic checks below also guard the actual reduction
  // domain, but a changed quantizer must not silently inherit this ABI.
  constexpr uint64_t kQuantizerBound = 16384;
  if (maximum > kQuantizerBound) return false;

  constexpr uint64_t kInt32Max =
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  const uint64_t width = static_cast<uint64_t>(input_width);
  const uint64_t lane_terms = static_cast<uint64_t>(input_width / 8) +
                              static_cast<uint64_t>(input_width % 8 != 0);
  // Check the full dot and each AVX2 lane independently without multiplying
  // potentially untrusted dimensions or activation values.
  return maximum <= kInt32Max / width &&
         maximum <= kInt32Max / lane_terms;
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
                         size_t output_width, size_t packed_rows, size_t token,
                         size_t first_row, size_t end_row) {
  const int32_t* input = activations + token * input_width;
  alignas(32) int32_t partial[8];
  for (size_t packed_row = first_row; packed_row < end_row; ++packed_row) {
    const uint8_t* packed = weights + packed_row * input_width;
    __m256i accumulators[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                               _mm256_setzero_si256(), _mm256_setzero_si256()};
    size_t col = 0;
    for (; col + 8 <= input_width; col += 8) {
      const __m128i packed_bytes = _mm_loadl_epi64(
          reinterpret_cast<const __m128i*>(packed + col));
      const __m256i packed_words = _mm256_cvtepu8_epi32(packed_bytes);
      const __m256i q = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(input + col));
      for (int group = 0; group < 4; ++group) {
        const __m256i signs = ternary_signs(packed_words, group * 2);
        // Lane i accumulates K coordinates i, i+8, i+16, ... . The runtime
        // eligibility check proves no signed overflow before this operation.
        accumulators[group] = _mm256_add_epi32(
            accumulators[group], _mm256_mullo_epi32(q, signs));
      }
    }

    int64_t sums[4] = {};
    for (int group = 0; group < 4; ++group) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(partial),
                         accumulators[group]);
      for (int lane = 0; lane < 8; ++lane) sums[group] += partial[lane];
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

// Experimental two-packed-row tile. The packed representation stores four
// output rows per byte. Pairing adjacent packed rows lets one activation vector
// feed eight output accumulators, instead of reloading it once per packed row.
// Keep this as a separate explicit entry point until end-to-end measurements
// justify any broader adoption.
static void compute_reuse_tile(const int32_t* activations,
                               const uint8_t* weights, int64_t* output,
                               size_t input_width, size_t output_width,
                               size_t packed_rows, size_t token,
                               size_t first_row, size_t end_row) {
  const int32_t* input = activations + token * input_width;
  const uint8_t* packed0 = weights + first_row * input_width;
  if (first_row + 1 >= end_row) {
    compute_tile(activations, weights, output, input_width, output_width,
                 packed_rows, token, first_row, end_row);
    return;
  }
  const uint8_t* packed1 = packed0 + input_width;
  __m256i accumulators[2][4] = {
      {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(),
       _mm256_setzero_si256()},
      {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(),
       _mm256_setzero_si256()}};
  size_t col = 0;
  for (; col + 8 <= input_width; col += 8) {
    const __m256i q = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(input + col));
    const __m128i bytes0 = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(packed0 + col));
    const __m256i words0 = _mm256_cvtepu8_epi32(bytes0);
    const __m128i bytes1 = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(packed1 + col));
    const __m256i words1 = _mm256_cvtepu8_epi32(bytes1);
    for (int group = 0; group < 4; ++group) {
      const __m256i signs0 = ternary_signs(words0, group * 2);
      accumulators[0][group] = _mm256_add_epi32(
          accumulators[0][group], _mm256_mullo_epi32(q, signs0));
      const __m256i signs1 = ternary_signs(words1, group * 2);
      accumulators[1][group] = _mm256_add_epi32(
          accumulators[1][group], _mm256_mullo_epi32(q, signs1));
    }
  }

  int64_t sums[2][4] = {};
  alignas(32) int32_t partial[8];
  for (size_t row = 0; row < 2; ++row) {
    for (int group = 0; group < 4; ++group) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(partial),
                         accumulators[row][group]);
      for (int lane = 0; lane < 8; ++lane) sums[row][group] += partial[lane];
    }
  }
  for (; col < input_width; ++col) {
    const uint8_t value0 = packed0[col];
    const uint8_t value1 = packed1[col];
    for (int group = 0; group < 4; ++group) {
      const int code0 = (value0 >> (group * 2)) & 3;
      sums[0][group] += static_cast<int64_t>(input[col]) * (code0 - 1);
      const int code1 = (value1 >> (group * 2)) & 3;
      sums[1][group] += static_cast<int64_t>(input[col]) * (code1 - 1);
    }
  }
  for (size_t row = 0; row < 2; ++row) {
    for (size_t group = 0; group < 4; ++group) {
      const size_t output_row = group * packed_rows + first_row + row;
      if (output_row < output_width)
        output[token * output_width + output_row] = sums[row][group];
    }
  }
}

static int packed_linear_avx2_int32_impl(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* validation_ns, int64_t* eligibility_ns,
    int64_t* scheduling_ns, size_t* effective_workers,
    bool activation_reuse) {
  if (output_width > std::numeric_limits<size_t>::max() - 3 || !input_width ||
      !output_width || !token_count ||
      token_count > std::numeric_limits<size_t>::max() / input_width ||
      token_count > std::numeric_limits<size_t>::max() / output_width)
    return 1;
  const size_t packed_rows = (output_width + 3) / 4;
  if (!activations || !weights || !output || !thread_count ||
      packed_rows > std::numeric_limits<size_t>::max() / input_width)
    return 1;

  const auto validation_start = std::chrono::steady_clock::now();
  if (!valid_packed(weights, packed_rows * input_width)) return 1;
  if (validation_ns) {
    *validation_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - validation_start)
                         .count();
  }

  const auto eligibility_start = std::chrono::steady_clock::now();
  const bool eligible = int32_eligible(activations, token_count, input_width);
  if (eligibility_ns) {
    *eligibility_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - eligibility_start)
                          .count();
  }
  if (!eligible) return 2;

  const size_t kRowsPerTile = activation_reuse ? 2 : 4;
  const size_t row_tiles = (packed_rows + kRowsPerTile - 1) / kRowsPerTile;
  if (token_count > std::numeric_limits<size_t>::max() / row_tiles) return 1;
  const size_t work_count = token_count * row_tiles;
  const size_t worker_count = thread_count < work_count ? thread_count : work_count;
  if (effective_workers) *effective_workers = worker_count;
  const auto work = [&](size_t index) {
    const size_t token = index / row_tiles;
    const size_t tile = index % row_tiles;
    const size_t first_row = tile * kRowsPerTile;
    const size_t end_row = first_row + kRowsPerTile < packed_rows
                               ? first_row + kRowsPerTile
                               : packed_rows;
    if (activation_reuse) {
      compute_reuse_tile(activations, weights, output, input_width,
                         output_width, packed_rows, token, first_row, end_row);
    } else {
      compute_tile(activations, weights, output, input_width, output_width,
                   packed_rows, token, first_row, end_row);
    }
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

BNNMS_EXPORT int bnnms_bitnet_packed_linear_avx2_int32(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* validation_ns, int64_t* eligibility_ns,
    int64_t* scheduling_ns, size_t* effective_workers) {
  return packed_linear_avx2_int32_impl(
      activations, weights, output, token_count, input_width, output_width,
      thread_count, validation_ns, eligibility_ns, scheduling_ns,
      effective_workers, false);
}

BNNMS_EXPORT int bnnms_bitnet_packed_linear_avx2_int32_reuse(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* validation_ns, int64_t* eligibility_ns,
    int64_t* scheduling_ns, size_t* effective_workers) {
  return packed_linear_avx2_int32_impl(
      activations, weights, output, token_count, input_width, output_width,
      thread_count, validation_ns, eligibility_ns, scheduling_ns,
      effective_workers, true);
}
