#pragma once

#include <condition_variable>
#include <cstddef>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <cstdint>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

class BitNetThreadPool {
 public:
  BitNetThreadPool() = default;
  BitNetThreadPool(const BitNetThreadPool&) = delete;
  BitNetThreadPool& operator=(const BitNetThreadPool&) = delete;

  ~BitNetThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

  void parallel_for(size_t count, size_t requested_workers,
                    const std::function<void(size_t)>& function,
                    int64_t* scheduling_ns) {
    const size_t worker_count = count < requested_workers ? count : requested_workers;
    const auto start = scheduling_ns ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    auto start_recorded = scheduling_ns
                              ? std::make_shared<std::atomic<bool>>(false)
                              : nullptr;
    auto first_start = scheduling_ns ? std::make_shared<int64_t>(0) : nullptr;
    ensure_workers(worker_count);
    struct Group {
      explicit Group(size_t size) : remaining(size) {}
      std::mutex mutex;
      std::condition_variable done;
      size_t remaining;
    };
    auto group = std::make_shared<Group>(worker_count);
    auto next = std::make_shared<std::atomic<size_t>>(0);
    for (size_t i = 0; i < worker_count; ++i) {
      enqueue([group, next, count, function, start, start_recorded, first_start,
               scheduling_ns] {
        if (scheduling_ns &&
            !start_recorded->exchange(true, std::memory_order_relaxed)) {
          *first_start = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
        }
        for (;;) {
          const size_t index = next->fetch_add(1, std::memory_order_relaxed);
          if (index >= count) break;
          function(index);
        }
        {
          std::lock_guard<std::mutex> lock(group->mutex);
          --group->remaining;
        }
        group->done.notify_one();
      });
    }
    std::unique_lock<std::mutex> lock(group->mutex);
    group->done.wait(lock, [&] { return group->remaining == 0; });
    if (scheduling_ns) *scheduling_ns = *first_start;
  }

  size_t worker_ids(uint64_t* ids, size_t capacity) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t count = worker_ids_.size();
    for (size_t i = 0; ids && i < count && i < capacity; ++i) ids[i] = worker_ids_[i];
    return count;
  }

 private:
  void ensure_workers(size_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    while (workers_.size() < count) {
      const size_t index = workers_.size();
      worker_ids_.push_back(0);
      workers_.emplace_back([this, index] {
#if defined(_WIN32)
        const uint64_t thread_id = GetCurrentThreadId();
#elif defined(__linux__)
        const uint64_t thread_id = static_cast<uint64_t>(syscall(SYS_gettid));
#else
        const uint64_t thread_id = 0;
#endif
        {
          std::lock_guard<std::mutex> lock(mutex_);
          worker_ids_[index] = thread_id;
        }
        for (;;) {
          std::function<void()> task;
          {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [&] { return stopping_ || !tasks_.empty(); });
            if (stopping_ && tasks_.empty()) return;
            task = std::move(tasks_.front());
            tasks_.pop();
          }
          task();
        }
      });
    }
  }

  void enqueue(std::function<void()> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tasks_.push(std::move(task));
    }
    ready_.notify_one();
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::queue<std::function<void()>> tasks_;
  std::vector<std::thread> workers_;
  std::vector<uint64_t> worker_ids_;
  bool stopping_ = false;
};

inline BitNetThreadPool& bitnet_thread_pool() {
  static BitNetThreadPool pool;
  return pool;
}
