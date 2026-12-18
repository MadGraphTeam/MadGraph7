#pragma once

#include <atomic>
#include <cstdint>
#include <new>
#include <random>

#include "madspace/driver/random.hpp"
#include "madspace/driver/tensor.hpp"
#include "madspace/driver/thread_pool.hpp"
#include "simd.hpp"

namespace madspace {
namespace cpu {

class CpuRuntime;

class CpuDevice : public Device {
    static constexpr std::size_t cache_line = 64;
    static constexpr std::size_t stagger_lines = 64;
    static constexpr std::size_t stagger_min_size = 16384;
    static inline std::atomic<std::size_t> stagger_count = 0;

public:
    static constexpr bool is_concurrent = false;

    std::pair<void*, Tensor> allocate(std::size_t size, AllocHint hint) const override {
        // Large blocks come page-aligned, which puts entry b of every tensor into
        // the same L1 cache set: kernels reading many tensors then thrash it (up
        // to 2x slower). A rotating offset of a few cache lines spreads them out.
        std::size_t offset = cache_line;
        if (size >= stagger_min_size) {
            offset += cache_line * (stagger_count++ % stagger_lines);
        }
        auto base = static_cast<std::byte*>(
            ::operator new(size + offset, std::align_val_t(cache_line))
        );
        auto data = base + offset;
        // the start of the block, for free
        reinterpret_cast<std::byte**>(data)[-1] = base;
        if (needs_zero_init(hint)) {
            std::memset(data, 0, size);
        }
        return {data, Tensor()};
    }

    void free(void* ptr) const override {
        auto base = reinterpret_cast<std::byte**>(ptr)[-1];
        ::operator delete(base, std::align_val_t(cache_line));
    }

    void memcpy(void* to, void* from, std::size_t size) const override {
        auto to_u8 = static_cast<std::byte*>(to);
        auto from_u8 = static_cast<std::byte*>(from);
        std::copy(from_u8, from_u8 + size, to_u8);
    }

    void tensor_copy(const Tensor& source, Tensor& target) const override;
    void tensor_zero(Tensor& tensor) const override;
    void tensor_add(const Tensor& source, Tensor& target) const override;
    void tensor_cpu(const Tensor& source, Tensor& target) const override {}
    DevicePtr device_ptr() const override { return &instance(); }
    DeviceType device_type() const override { return DeviceType::cpu; }
    void activate() const override {}
    void adam_step(
        const Tensor& gradient,
        Tensor& parameter,
        Tensor& exp_avg,
        Tensor& exp_avg_sq,
        double step_size,
        double beta1,
        double beta2,
        double eps,
        double bias_corr2_sqrt,
        double weight_decay
    ) const override;

    template <typename F>
    void foreach (std::size_t batch_size, F func, bool single_job = false) const {
        func(batch_size, 0);
    }

    template <typename F>
    void submit(F func) const {
        func();
    }

    CpuDevice(const CpuDevice&) = delete;
    CpuDevice& operator=(CpuDevice&) = delete;
    static const CpuDevice& instance() {
        static CpuDevice device;
        return device;
    }

protected:
    CpuDevice() = default;
};

class AsyncCpuDevice : public CpuDevice {
public:
    static constexpr bool is_concurrent = true;

    AsyncCpuDevice(
        std::size_t instr_index,
        std::size_t& instr_job_count,
        bool& barrier_state,
        std::vector<std::function<std::size_t()>>& funcs_after_barrier,
        ThreadPool& thread_pool
    ) :
        _instr_index(instr_index),
        _instr_job_count(instr_job_count),
        _barrier_state(barrier_state),
        _funcs_after_barrier(funcs_after_barrier),
        _thread_pool(thread_pool) {}

    void tensor_copy(const Tensor& source, Tensor& target) const override;
    void tensor_zero(Tensor& tensor) const override;
    void tensor_add(const Tensor& source, Tensor& target) const override;

    std::tuple<std::size_t, std::size_t>
    job_count_and_size(std::size_t batch_size, bool single_job = false) const {
        if (batch_size == 0) {
            return {0, 0};
        }
        if (single_job) {
            return {1, batch_size};
        }

        // jobs are aligned to the largest vector size, so that only the end of the
        // batch is left to the scalar kernels for every precision
        std::size_t batch_size_vec =
            (batch_size + simd_vec_size_max - 1) / simd_vec_size_max;
        std::size_t min_batch_size = std::max(64 / simd_vec_size_max, 1);
        std::size_t thread_count = _thread_pool.thread_count();
        std::size_t job_count = batch_size_vec < thread_count * min_batch_size
            ? (batch_size_vec + min_batch_size - 1) / min_batch_size
            : thread_count;
        std::size_t job_size =
            (batch_size_vec + job_count - 1) / job_count * simd_vec_size_max;
        // correct rounding errors to vector size
        job_count = (batch_size + job_size - 1) / job_size;
        return {job_count, job_size};
    }

    template <typename F>
    void foreach (std::size_t batch_size, F func, bool single_job = false) const {
        auto [job_count, job_size] = job_count_and_size(batch_size, single_job);
        std::size_t result = _instr_index;
        std::vector<ThreadPool::JobFunc> jobs;
        jobs.reserve(job_count);
        if (!_barrier_state) {
            _instr_job_count += job_count;
        }
        for (std::size_t i = 0; i < job_count; ++i) {
            std::size_t offset = i * job_size;
            std::size_t count = std::min(job_size, batch_size - offset);
            auto job_func = [count, offset, func, result]() mutable {
                func(count, offset);
                return result;
            };
            if (_barrier_state) {
                _funcs_after_barrier.push_back(job_func);
            } else {
                jobs.push_back(job_func);
            }
        }
        if (!_barrier_state) {
            _thread_pool.submit(jobs);
        }
    }

    template <typename F>
    void submit(F func) const {
        std::size_t result = _instr_index;
        auto job_func = [func, result]() mutable {
            func();
            return result;
        };
        if (_barrier_state) {
            _funcs_after_barrier.push_back(job_func);
        } else {
            ++_instr_job_count;
            _thread_pool.submit(job_func);
        }
    }

    void sync_barrier() const override {
        if (_instr_job_count > 0) {
            _barrier_state = true;
        }
    }

private:
    int _instr_index;
    std::size_t& _instr_job_count;
    bool& _barrier_state;
    std::vector<std::function<std::size_t()>>& _funcs_after_barrier;
    ThreadPool& _thread_pool;
};

extern "C" int device_count();
extern "C" DevicePtr get_device(int index);

} // namespace cpu
} // namespace madspace
