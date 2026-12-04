#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#include <intrin.h>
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

BNNMS_EXPORT int bnnms_bitnet_has_avx2() {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#if defined(_MSC_VER)
  int registers[4] = {};
  __cpuid(registers, 1);
  if ((registers[2] & (1 << 27)) == 0 || (registers[2] & (1 << 28)) == 0)
    return 0;
  if ((_xgetbv(0) & 0x6) != 0x6) return 0;
  __cpuidex(registers, 7, 0);
  return (registers[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") != 0;
#else
  return 0;
#endif
#else
  return 0;
#endif
}

BNNMS_EXPORT int bnnms_bitnet_has_avx512_vnni() {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#if defined(_MSC_VER)
  int registers[4] = {};
  __cpuid(registers, 1);
  const int osxsave = (registers[2] & (1 << 27)) != 0;
  const int avx = (registers[2] & (1 << 28)) != 0;
  if (!osxsave || !avx || (_xgetbv(0) & 0xE6) != 0xE6) return 0;
  __cpuidex(registers, 7, 0);
  const bool avx512f = (registers[1] & (1 << 16)) != 0;
  const bool avx512vnni = (registers[2] & (1 << 11)) != 0;
  return avx512f && avx512vnni;
#elif defined(__GNUC__) || defined(__clang__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512vnni");
#else
  return 0;
#endif
#else
  return 0;
#endif
}

BNNMS_EXPORT int bnnms_bitnet_packed_linear_scalar(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width) {
  const size_t packed_rows = (output_width + 3) / 4;
  if (!activations || !weights || !output || !token_count || !input_width ||
      !output_width || !valid_packed(weights, packed_rows * input_width))
    return 1;

  for (size_t token = 0; token < token_count; ++token) {
    for (size_t row = 0; row < output_width; ++row) {
      const size_t group = row / packed_rows;
      const size_t packed_row = row % packed_rows;
      const uint8_t* packed = weights + packed_row * input_width;
      int64_t sum = 0;
      for (size_t col = 0; col < input_width; ++col) {
        const int code = (packed[col] >> (2 * group)) & 3;
        sum += static_cast<int64_t>(activations[token * input_width + col]) *
               (code - 1);
      }
      output[token * output_width + row] = sum;
    }
  }
  return 0;
}
