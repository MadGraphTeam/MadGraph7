#pragma once

#include "device.hpp"
#include "madspace/compgraphs/type.hpp"
#include "madspace/driver/tensor.hpp"

#include <algorithm>
#include <type_traits>

namespace madspace {
namespace gpu {

constexpr std::size_t THREADS_MULTIPLE = 32;
constexpr std::size_t MAX_THREADS_PER_BLOCK = 256;

template <ScalarType T, int _dim, bool packed = false>
class GpuTensorView {
public:
    using DType = T;
    using SizeType = std::conditional_t<packed, std::size_t[_dim], std::size_t*>;
    static const int dim = _dim;

    GpuTensorView(const TensorView<T, _dim>& view, bool atomic = false)
        requires(packed)
        : _data(view.data()), _atomic(atomic) {
        if constexpr (_dim > 0) {
            std::copy(view.shape(), view.shape() + _dim, std::begin(this->_shape));
            std::copy(view.stride(), view.stride() + _dim, std::begin(this->_stride));
        }
    }

    GpuTensorView(const GpuTensorView<T, _dim, packed>& view) = default;

    __host__ __device__ GpuTensorView(const GpuTensorView<T, _dim, true>& view)
        requires(!packed)
        :
        _data(view._data),
        _stride(&view._stride),
        _shape(&view._shape),
        _atomic(view._atomic) {}

    GpuTensorView<T, _dim, packed>& operator=(GpuTensorView<T, _dim, packed>& value)
        requires(packed)
    = default;

    __device__
    GpuTensorView(T* data, std::size_t* stride, std::size_t* shape, bool atomic = false)
        requires(!packed)
        : _data(data), _stride(stride), _shape(shape), _atomic(atomic) {}

    __device__ GpuTensorView(T& value)
        requires(!packed)
        : _data(&value), _stride(nullptr), _shape(nullptr) {}

    __device__ GpuTensorView<T, _dim, packed>&
    operator=(GpuTensorView<T, _dim, packed>& value) = delete;

    __device__ const GpuTensorView<T, _dim - 1> operator[](std::size_t index) const
        requires(_dim != 0)
    {
        return {&_data[index * _stride[0]], &_stride[1], &_shape[1], _atomic};
    }

    __device__ GpuTensorView<T, _dim - 1> operator[](std::size_t index)
        requires(_dim != 0)
    {
        return {&_data[index * _stride[0]], &_stride[1], &_shape[1], _atomic};
    }

    template <typename... I>
    __device__ const GpuTensorView<T, _dim - sizeof...(I)> get(I... index) const
        requires(_dim >= sizeof...(I))
    {
        T* ptr = _data;
        int i = 0;
        ((ptr = &ptr[index * _stride[i++]]), ...);
        return {ptr, &_stride[sizeof...(I)], &_shape[sizeof...(I)], _atomic};
    }

    template <typename... I>
    __device__ GpuTensorView<T, _dim - sizeof...(I)> get(I... index)
        requires(_dim >= sizeof...(I))
    {
        T* ptr = _data;
        int i = 0;
        ((ptr = &ptr[index * _stride[i++]]), ...);
        return {ptr, &_stride[sizeof...(I)], &_shape[sizeof...(I)], _atomic};
    }

    __device__ operator T() const
        requires(_dim == 0)
    {
        return *_data;
    }

    __device__ T operator=(T value)
        requires(_dim == 0)
    {
        *_data = value;
        return value;
    }

    // atomic only if the launch found a zero stride (broadcast gradient), where many
    // threads accumulate into the same element
    __device__ T operator+=(T value)
        requires(_dim == 0)
    {
        if constexpr (std::is_floating_point_v<T>) {
            if (_atomic) {
                atomicAdd(_data, value);
                return value;
            }
        }
        *_data += value;
        return value;
    }

    __device__ T gather(me_int_t index) const
        requires(_dim == 1)
    {
        return (*this)[index];
    }
    __device__ void scatter_add(me_int_t index, T value)
        requires(_dim == 1)
    {
        (*this)[index] += value;
    }

    __host__ __device__ std::size_t size(std::size_t index = 0) const {
        return _shape[index];
    }
    __host__ __device__ T* data() const { return _data; }
    __host__ __device__ std::size_t* stride() const { return _stride; }
    __host__ __device__ std::size_t* shape() const { return _shape; }

private:
    T* _data;
    SizeType _stride;
    SizeType _shape;
    bool _atomic = false;
};

template <auto func, int dims, typename... V>
__device__ void recursive_for(V... views) {
    if constexpr (dims == 0) {
        func(views...);
    } else {
        auto& first_view = [](auto& first, auto&... rest) -> auto& {
            return first;
        }(views...);
        for (std::size_t i = 0; i < first_view.size(); ++i) {
            recursive_for<func, dims - 1>(views[i]...);
        }
    }
}

template <typename F, typename... Args>
void launch_kernel(
    F kernel, std::size_t total_count, gpuStream_t stream, Args... args
) {
    if (total_count == 0) {
        return;
    }
    std::size_t n_threads = std::min(
        MAX_THREADS_PER_BLOCK,
        ((total_count + THREADS_MULTIPLE - 1) / THREADS_MULTIPLE) * THREADS_MULTIPLE
    );
    std::size_t n_blocks = (total_count + n_threads - 1) / n_threads;
    kernel<<<n_blocks, n_threads, 0, stream>>>(args...);
    check_error();
}

} // namespace gpu
} // namespace madspace
