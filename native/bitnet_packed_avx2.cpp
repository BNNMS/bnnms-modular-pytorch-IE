#include <cstddef>
#include <cstdint>
#include <immintrin.h>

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

BNNMS_EXPORT int bnnms_bitnet_packed_linear_avx2(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width) {
  const size_t packed_rows = (output_width + 3) / 4;
  if (!activations || !weights || !output || !token_count || !input_width ||
      !output_width || !valid_packed(weights, packed_rows * input_width))
    return 1;

  const __m256i code_zero = _mm256_setzero_si256();
  alignas(32) int64_t partial[4];
  for (size_t token = 0; token < token_count; ++token) {
    const int32_t* input = activations + token * input_width;
    for (size_t row = 0; row < output_width; ++row) {
      const size_t group = row / packed_rows;
      const size_t packed_row = row % packed_rows;
      const uint8_t* packed = weights + packed_row * input_width;
      int64_t sum = 0;
      size_t col = 0;
      for (; col + 8 <= input_width; col += 8) {
        const __m128i packed_bytes = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(packed + col));
        const __m256i packed_words = _mm256_cvtepu8_epi32(packed_bytes);
        const __m256i codes = _mm256_and_si256(
            _mm256_srli_epi32(packed_words, static_cast<int>(group * 2)),
            _mm256_set1_epi32(3));
        const __m256i positive = _mm256_cmpeq_epi32(codes, _mm256_set1_epi32(2));
        const __m256i negative = _mm256_cmpeq_epi32(codes, code_zero);
        const __m256i ternary = _mm256_sub_epi32(
            _mm256_and_si256(positive, _mm256_set1_epi32(1)),
            _mm256_and_si256(negative, _mm256_set1_epi32(1)));
        const __m256i q = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(input + col));
        const __m256i even = _mm256_mul_epi32(q, ternary);
        const __m256i odd = _mm256_mul_epi32(
            _mm256_srli_epi64(q, 32), _mm256_srli_epi64(ternary, 32));
        _mm256_store_si256(reinterpret_cast<__m256i*>(partial), even);
        for (int lane = 0; lane < 4; ++lane) sum += partial[lane];
        _mm256_store_si256(reinterpret_cast<__m256i*>(partial), odd);
        for (int lane = 0; lane < 4; ++lane) sum += partial[lane];
      }
      for (; col < input_width; ++col) {
        const int code = (packed[col] >> (2 * group)) & 3;
        sum += static_cast<int64_t>(input[col]) * (code - 1);
      }
      output[token * output_width + row] = sum;
    }
  }
  return 0;
}
