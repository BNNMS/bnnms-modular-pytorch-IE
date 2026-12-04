#include <chrono>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>

#include "bitnet_thread_pool.hpp"

#if defined(_WIN32)
#define BNNMS_EXPORT extern "C" __declspec(dllexport)
#else
#define BNNMS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr size_t kGroup = 3;
constexpr size_t kEntries = 27;
constexpr size_t kPackedRowsPerTile = 4;
constexpr size_t kActivationBlock = 4;

struct AlignedWorkspace {
  ~AlignedWorkspace() {
    if (data) ::operator delete(data, std::align_val_t(64));
  }

  void reserve(size_t required) {
    if (required <= capacity) return;
    int64_t* replacement = static_cast<int64_t*>(
        ::operator new(required * sizeof(int64_t), std::align_val_t(64)));
    if (data) ::operator delete(data, std::align_val_t(64));
    data = replacement;
    capacity = required;
  }

  int64_t* data = nullptr;
  size_t capacity = 0;
};

bool valid_packed(const uint8_t* weights, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    if ((weights[i] & (weights[i] >> 1) & 0x55u) != 0) return false;
  }
  return true;
}

uint8_t make_index(uint8_t a, uint8_t b, uint8_t c, size_t output_group) {
  const uint8_t x = (a >> (2 * output_group)) & 3;
  const uint8_t y = (b >> (2 * output_group)) & 3;
  const uint8_t z = (c >> (2 * output_group)) & 3;
  if (x == 3 || y == 3 || z == 3) return 255;
  return static_cast<uint8_t>(x + 3 * y + 9 * z);
}

void build_table(const int32_t* activation, size_t width, size_t group,
                 int64_t* table) {
  const size_t base = group * kGroup;
  const int64_t a = base < width ? activation[base] : 0;
  const int64_t b = base + 1 < width ? activation[base + 1] : 0;
  const int64_t c = base + 2 < width ? activation[base + 2] : 0;
  size_t index = 0;
  for (int8_t z = -1; z <= 1; ++z) {
    for (int8_t y = -1; y <= 1; ++y) {
      for (int8_t x = -1; x <= 1; ++x) {
        table[index++] = x * a + y * b + z * c;
      }
    }
  }
}

int execute(const int32_t* activations, const uint8_t* packed,
            const uint8_t* indices, int64_t* output, size_t token_count,
            size_t width, size_t output_width, size_t thread_count,
            int64_t* validation_ns, int64_t* table_ns, int64_t* index_ns,
            int64_t* accumulation_ns, int64_t* scheduling_ns,
            size_t* workspace_bytes, size_t* effective_workers) {
  if (!activations || !packed || !output || !token_count || !width ||
      !output_width || !thread_count)
    return 1;
  const size_t packed_rows = (output_width + 3) / 4;
  const size_t packed_size = packed_rows * width;
  std::chrono::steady_clock::time_point validation_start;
  if (validation_ns) validation_start = std::chrono::steady_clock::now();
  if (!valid_packed(packed, packed_size)) return 1;
  const size_t groups = (width + 2) / 3;
  if (indices) {
    for (size_t row = 0; row < output_width; ++row) {
      const size_t packed_row = row % packed_rows;
      const size_t output_group = row / packed_rows;
      const uint8_t* source = packed + packed_row * width;
      for (size_t group = 0; group < groups; ++group) {
        const size_t base = group * 3;
        const uint8_t index = make_index(
            source[base], base + 1 < width ? source[base + 1] : 0x55,
            base + 2 < width ? source[base + 2] : 0x55, output_group);
        if (index != indices[row * groups + group]) return 2;
      }
    }
  }
  if (validation_ns)
    *validation_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - validation_start)
                        .count();

  thread_local AlignedWorkspace shared_tables;
  const size_t table_rows = std::min(token_count, kActivationBlock);
  const size_t required = table_rows * groups * kEntries;
  shared_tables.reserve(required);
  if (workspace_bytes)
    *workspace_bytes = shared_tables.capacity * sizeof(int64_t);
  const size_t row_tiles = (packed_rows + kPackedRowsPerTile - 1) /
                           kPackedRowsPerTile;
  const size_t worker_count = thread_count < row_tiles * table_rows
                                  ? thread_count
                                  : row_tiles * table_rows;
  if (effective_workers) *effective_workers = worker_count;
  int64_t table_total = 0;
  std::atomic<int64_t> index_total{0};
  std::atomic<int64_t> accumulation_total{0};

  for (size_t first_token = 0; first_token < token_count;
       first_token += kActivationBlock) {
    const size_t block_rows = std::min(kActivationBlock, token_count - first_token);
    std::chrono::steady_clock::time_point started;
    if (table_ns) started = std::chrono::steady_clock::now();
    for (size_t local = 0; local < block_rows; ++local) {
      const int32_t* row = activations + (first_token + local) * width;
      int64_t* row_tables = shared_tables.data + local * groups * kEntries;
      for (size_t group = 0; group < groups; ++group)
        build_table(row, width, group, row_tables + group * kEntries);
    }
    if (table_ns)
      table_total += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - started)
                         .count();

    const int64_t* table_block = shared_tables.data;
    const size_t work_count = block_rows * row_tiles;
    const auto work = [&](size_t work_index) {
      const size_t local_token = work_index / row_tiles;
      const size_t tile = work_index % row_tiles;
      const size_t first_row = tile * kPackedRowsPerTile;
      const size_t end_row = std::min(first_row + kPackedRowsPerTile, packed_rows);
      const size_t token = first_token + local_token;
      const int64_t* tables = table_block + local_token * groups * kEntries;
      int64_t sums[kPackedRowsPerTile][4] = {};
      std::chrono::steady_clock::time_point index_started;
      if (index_ns) index_started = std::chrono::steady_clock::now();
      for (size_t group = 0; group < groups; ++group) {
        const size_t base = group * 3;
        for (size_t packed_row = first_row; packed_row < end_row; ++packed_row) {
          const uint8_t* source = packed + packed_row * width;
          for (size_t output_group = 0; output_group < 4; ++output_group) {
            const size_t out_row = output_group * packed_rows + packed_row;
            if (out_row >= output_width) continue;
            uint8_t index;
            if (indices) {
              index = indices[out_row * groups + group];
            } else {
              index = make_index(source[base],
                                 base + 1 < width ? source[base + 1] : 0x55,
                                 base + 2 < width ? source[base + 2] : 0x55,
                                 output_group);
            }
            if (index == 255) continue;
            sums[packed_row - first_row][output_group] +=
                tables[group * kEntries + index];
          }
        }
      }
      if (index_ns)
        index_total.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - index_started)
                .count(),
            std::memory_order_relaxed);
      std::chrono::steady_clock::time_point write_started;
      if (accumulation_ns) write_started = std::chrono::steady_clock::now();
      for (size_t packed_row = first_row; packed_row < end_row; ++packed_row) {
        for (size_t output_group = 0; output_group < 4; ++output_group) {
          const size_t out_row = output_group * packed_rows + packed_row;
          if (out_row < output_width)
            output[token * output_width + out_row] =
                sums[packed_row - first_row][output_group];
        }
      }
      if (accumulation_ns)
        accumulation_total.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - write_started)
                .count(),
            std::memory_order_relaxed);
    };
    if (worker_count == 1) {
      if (scheduling_ns) *scheduling_ns = 0;
      for (size_t work_index = 0; work_index < work_count; ++work_index)
        work(work_index);
    } else {
      bitnet_thread_pool().parallel_for(work_count, thread_count, work,
                                        scheduling_ns);
    }
  }
  if (table_ns) *table_ns = table_total;
  if (index_ns) *index_ns = index_total.load(std::memory_order_relaxed);
  if (accumulation_ns)
    *accumulation_ns = accumulation_total.load(std::memory_order_relaxed);
  return 0;
}
}  // namespace

BNNMS_EXPORT size_t bnnms_bitnet_worker_thread_ids(uint64_t* ids,
                                                    size_t capacity) {
  return bitnet_thread_pool().worker_ids(ids, capacity);
}

BNNMS_EXPORT int bnnms_bitnet_preindex_weights(const uint8_t* packed,
                                                uint8_t* indices,
                                                size_t input_width,
                                                size_t output_width) {
  if (!packed || !indices || !input_width || !output_width) return 1;
  const size_t packed_rows = (output_width + 3) / 4;
  if (!valid_packed(packed, packed_rows * input_width)) return 1;
  const size_t groups = (input_width + 2) / 3;
  for (size_t row = 0; row < output_width; ++row) {
    const size_t packed_row = row % packed_rows;
    const size_t output_group = row / packed_rows;
    const uint8_t* source = packed + packed_row * input_width;
    for (size_t group = 0; group < groups; ++group) {
      const size_t base = group * 3;
      indices[row * groups + group] = make_index(
          source[base], base + 1 < input_width ? source[base + 1] : 0x55,
          base + 2 < input_width ? source[base + 2] : 0x55, output_group);
    }
  }
  return 0;
}

BNNMS_EXPORT int bnnms_bitnet_packed_linear_lut_shared(
    const int32_t* activations, const uint8_t* packed, const uint8_t* indices,
    int64_t* output, size_t token_count, size_t input_width,
    size_t output_width, size_t thread_count, int64_t* validation_ns,
    int64_t* table_ns, int64_t* index_ns, int64_t* accumulation_ns,
    int64_t* scheduling_ns, size_t* workspace_bytes,
    size_t* effective_workers) {
  return execute(activations, packed, indices, output, token_count, input_width,
                 output_width, thread_count, validation_ns, table_ns, index_ns,
                 accumulation_ns, scheduling_ns, workspace_bytes,
                 effective_workers);
}
