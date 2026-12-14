#include "device.hpp"
#include "elementwise.hpp"

#include <cmath>

using namespace madspace;
using namespace madspace::cpu;

namespace {

// calls func with the element type of a float dtype
template <typename Func>
void dispatch_float(DataType dtype, const char* op, Func&& func) {
    switch (dtype) {
    case DataType::dt_float64:
        func.template operator()<double>();
        break;
    case DataType::dt_float32:
        func.template operator()<float>();
        break;
    default:
        throw std::runtime_error(std::string("invalid dtype in ") + op);
    }
}

// calls func with the element type of an int or float dtype
template <typename Func>
void dispatch_value(DataType dtype, const char* op, Func&& func) {
    if (dtype == DataType::dt_int32) {
        func.template operator()<me_int_t>();
    } else {
        dispatch_float(dtype, op, func);
    }
}

template <typename D>
void tensor_copy_impl(const Tensor& source, Tensor& target, const D& device) {
    if (source.dtype() != target.dtype()) {
        throw std::runtime_error("invalid dtype in copy");
    }
    dispatch_value(source.dtype(), "copy", [&]<typename T>() {
        elementwise_foreach<T, T>(
            {&source, &target},
            target.size(0),
            device,
            true,
            [](const T& in, T& out) { out = in; }
        );
    });
}

template <typename D>
void tensor_zero_impl(Tensor& tensor, const D& device) {
    dispatch_value(tensor.dtype(), "zero", [&]<typename T>() {
        elementwise_foreach<T>({&tensor}, tensor.size(0), device, true, [](T& out) {
            out = T(0);
        });
    });
}

template <typename D>
void tensor_add_impl(const Tensor& source, Tensor& target, const D& device) {
    if (source.dtype() != target.dtype()) {
        throw std::runtime_error("invalid dtype in add");
    }
    // a broadcast target (e.g. the gradient of a literal or global) accumulates
    // the whole source batch
    std::size_t batch_size = std::max(source.size(0), target.size(0));
    dispatch_float(source.dtype(), "add", [&]<typename T>() {
        elementwise_foreach<T, T>(
            {&source, &target},
            batch_size,
            device,
            true,
            [](const T& in, T& out) { out += in; }
        );
    });
}

} // namespace

void CpuDevice::tensor_copy(const Tensor& source, Tensor& target) const {
    tensor_copy_impl(source, target, *this);
}

void CpuDevice::tensor_zero(Tensor& tensor) const { tensor_zero_impl(tensor, *this); }

void CpuDevice::tensor_add(const Tensor& source, Tensor& target) const {
    tensor_add_impl(source, target, *this);
}

void CpuDevice::adam_step(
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
) const {
    dispatch_float(parameter.dtype(), "adam_step", [&]<typename F>() {
        F f_step_size = step_size, f_beta1 = beta1, f_beta2 = beta2, f_eps = eps;
        F f_bias_corr2_sqrt = bias_corr2_sqrt, f_weight_decay = weight_decay;
        elementwise_foreach<F, F, F, F>(
            {&gradient, &parameter, &exp_avg, &exp_avg_sq},
            gradient.size(0),
            *this,
            false,
            [=](const F& gradient, F& parameter, F& exp_avg, F& exp_avg_sq) {
                using std::fma;
                using std::sqrt;
                F gradient2 = gradient * gradient;
                exp_avg = fma(f_beta1, exp_avg, fma(-f_beta1, gradient, gradient));
                exp_avg_sq =
                    fma(f_beta2, exp_avg_sq, fma(-f_beta2, gradient2, gradient2));
                F denom = sqrt(exp_avg_sq) / f_bias_corr2_sqrt + f_eps;
                parameter = parameter - f_step_size * exp_avg / denom -
                    f_weight_decay * parameter;
            }
        );
    });
}

void AsyncCpuDevice::tensor_copy(const Tensor& source, Tensor& target) const {
    tensor_copy_impl(source, target, *this);
}

void AsyncCpuDevice::tensor_zero(Tensor& tensor) const {
    tensor_zero_impl(tensor, *this);
}

void AsyncCpuDevice::tensor_add(const Tensor& source, Tensor& target) const {
    tensor_add_impl(source, target, *this);
}

extern "C" int device_count() { return 1; }
extern "C" DevicePtr get_device(int index) { return &CpuDevice::instance(); }
