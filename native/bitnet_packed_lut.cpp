#include <chrono>
#include <cstddef>
#include <cstdint>
#include <atomic>

#include "bitnet_thread_pool.hpp"

#if defined(_WIN32)
#define BNNMS_EXPORT extern "C" __declspec(dllexport)
#else
#define BNNMS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr size_t kGroup = 3;
constexpr size_t kTableEntries = 27;
constexpr size_t kPackedRowsPerTile = 4;

bool valid_packed(const uint8_t* weights, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    const uint8_t value = weights[i];
    if ((value & (value >> 1) & 0x55u) != 0) return false;
  }
  return true;
}

void build_table(const int32_t* input, size_t base, size_t width,
                 int64_t* table) {
  table[0] = 0;
  size_t count = 1;
  for (size_t lane = 0; lane < kGroup; ++lane) {
    const int64_t activation = base + lane < width ? input[base + lane] : 0;
    for (size_t index = 0; index < count; ++index) {
      const int64_t previous = table[index];
      table[index] = previous - activation;
      table[index + count] = previous;
      table[index + 2 * count] = previous + activation;
    }
    count *= 3;
  }
}

void compute_tile(const int32_t* input, const uint8_t* weights,
                  int64_t* output, size_t width, size_t output_width,
                  size_t packed_rows, size_t token, size_t first_packed_row,
                  size_t end_packed_row, int64_t* build_ns, int64_t* index_ns,
                  int64_t* lookup_ns) {
  int64_t sums[kPackedRowsPerTile][4] = {};
  int64_t table[kTableEntries];
  for (size_t base = 0; base < width; base += kGroup) {
    std::chrono::steady_clock::time_point started;
    if (build_ns) started = std::chrono::steady_clock::now();
    build_table(input, base, width, table);
    if (build_ns) {
      build_ns[0] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - started)
                         .count();
    }

    uint8_t indices[kPackedRowsPerTile][4] = {};
    if (index_ns) started = std::chrono::steady_clock::now();
    for (size_t packed_row = first_packed_row;
         packed_row < end_packed_row; ++packed_row) {
      const uint8_t* row = weights + packed_row * width;
      for (size_t output_group = 0; output_group < 4; ++output_group) {
        const size_t output_row = output_group * packed_rows + packed_row;
        if (output_row >= output_width) continue;
        size_t table_index = 0;
        size_t power = 1;
        for (size_t lane = 0; lane < kGroup; ++lane) {
          const size_t col = base + lane;
          const size_t digit = col < width ? (row[col] >> (2 * output_group)) & 3 : 1;
          table_index += digit * power;
          power *= 3;
        }
        indices[packed_row - first_packed_row][output_group] =
            static_cast<uint8_t>(table_index);
      }
    }
    if (index_ns) {
      index_ns[0] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - started)
                         .count();
    }

    if (lookup_ns) started = std::chrono::steady_clock::now();
    for (size_t packed_row = first_packed_row;
         packed_row < end_packed_row; ++packed_row) {
      for (size_t output_group = 0; output_group < 4; ++output_group) {
        const size_t output_row = output_group * packed_rows + packed_row;
        if (output_row < output_width)
          sums[packed_row - first_packed_row][output_group] +=
              table[indices[packed_row - first_packed_row][output_group]];
      }
    }
    if (lookup_ns) {
      lookup_ns[0] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - started)
                          .count();
    }
  }

  for (size_t packed_row = first_packed_row;
       packed_row < end_packed_row; ++packed_row) {
    for (size_t output_group = 0; output_group < 4; ++output_group) {
      const size_t output_row = output_group * packed_rows + packed_row;
      if (output_row < output_width)
        output[token * output_width + output_row] =
            sums[packed_row - first_packed_row][output_group];
    }
  }
}
}  // namespace

BNNMS_EXPORT size_t bnnms_bitnet_worker_thread_ids(uint64_t* ids,
                                                    size_t capacity) {
  return bitnet_thread_pool().worker_ids(ids, capacity);
}

BNNMS_EXPORT int bnnms_bitnet_packed_linear_lut(
    const int32_t* activations, const uint8_t* weights, int64_t* output,
    size_t token_count, size_t input_width, size_t output_width,
    size_t thread_count, int64_t* validation_ns, int64_t* lut_build_ns,
    int64_t* index_decode_ns, int64_t* lookup_accumulation_ns,
    int64_t* scheduling_ns, size_t* workspace_bytes,
    size_t* effective_workers) {
  const size_t packed_rows = (output_width + 3) / 4;
  const size_t packed_size = packed_rows * input_width;
  if (!activations || !weights || !output || !token_count || !input_width ||
      !output_width || !thread_count)
    return 1;

  std::chrono::steady_clock::time_point started;
  if (validation_ns) started = std::chrono::steady_clock::now();
  if (!valid_packed(weights, packed_size)) return 1;
  if (validation_ns) {
    *validation_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - started)
                         .count();
  }

  const size_t row_tiles =
      (packed_rows + kPackedRowsPerTile - 1) / kPackedRowsPerTile;
  const size_t work_count = token_count * row_tiles;
  const size_t worker_count = thread_count < work_count ? thread_count : work_count;
  if (effective_workers) *effective_workers = worker_count;
  if (workspace_bytes)
    *workspace_bytes = worker_count * kTableEntries * sizeof(int64_t);
  std::atomic<int64_t> build_total{0};
  std::atomic<int64_t> index_total{0};
  std::atomic<int64_t> lookup_total{0};
  const auto work = [&](size_t index) {
    const size_t token = index / row_tiles;
    const size_t tile = index % row_tiles;
    const size_t first = tile * kPackedRowsPerTile;
    const size_t end = first + kPackedRowsPerTile < packed_rows
                           ? first + kPackedRowsPerTile
                           : packed_rows;
    int64_t build_ns = 0;
    int64_t index_ns = 0;
    int64_t lookup_ns = 0;
    compute_tile(activations + token * input_width, weights, output,
                 input_width, output_width, packed_rows, token, first, end,
                 lut_build_ns ? &build_ns : nullptr,
                 index_decode_ns ? &index_ns : nullptr,
                 lookup_accumulation_ns ? &lookup_ns : nullptr);
    if (lut_build_ns)
      build_total.fetch_add(build_ns, std::memory_order_relaxed);
    if (index_decode_ns)
      index_total.fetch_add(index_ns, std::memory_order_relaxed);
    if (lookup_accumulation_ns)
      lookup_total.fetch_add(lookup_ns, std::memory_order_relaxed);
  };

  if (worker_count == 1) {
    if (scheduling_ns) *scheduling_ns = 0;
    for (size_t i = 0; i < work_count; ++i) work(i);
  } else {
    bitnet_thread_pool().parallel_for(work_count, thread_count, work,
                                      scheduling_ns);
  }
  if (lut_build_ns) *lut_build_ns = build_total.load();
  if (index_decode_ns) *index_decode_ns = index_total.load();
  if (lookup_accumulation_ns)
    *lookup_accumulation_ns = lookup_total.load();
  return 0;
}
