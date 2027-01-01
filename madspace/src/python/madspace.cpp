#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sstream>

#include "docstrings.hpp"
#include "function_runtime.hpp"
#include "instruction_set.hpp"
#include "madspace/compgraphs.hpp"
#include "madspace/compgraphs/optimizer.hpp"
#include "madspace/driver.hpp"
#include "madspace/nlo.hpp"
#include "madspace/phasespace.hpp"
#include "madspace/util.hpp"
#include "python_function.hpp"

namespace py = pybind11;
using namespace madspace;
using namespace madspace_py;

namespace {

template <typename T>
auto to_string(const T& object) {
    std::ostringstream str;
    str << object;
    return str.str();
}

struct InstrCopy {
    std::string name;
    int opcode;
    InstrCopy(InstructionPtr instr) : name(instr->name()), opcode(instr->opcode()) {}
};

class PyMapping : public Mapping, py::trampoline_self_life_support {
public:
    using Mapping::Mapping;

    Result build_forward_impl(
        FunctionBuilder& fb,
        const NamedVector<Value>& inputs,
        const NamedVector<Value>& conditions
    ) const override {
        PYBIND11_OVERRIDE_PURE(
            Result, Mapping, build_forward_impl, &fb, inputs, conditions
        );
    }

    Result build_inverse_impl(
        FunctionBuilder& fb,
        const NamedVector<Value>& inputs,
        const NamedVector<Value>& conditions
    ) const override {
        PYBIND11_OVERRIDE_PURE(
            Result, Mapping, build_inverse_impl, &fb, inputs, conditions
        );
    }
};

class PyFunctionGenerator : public FunctionGenerator, py::trampoline_self_life_support {
public:
    using FunctionGenerator::FunctionGenerator;

    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override {
        PYBIND11_OVERRIDE_PURE(
            NamedVector<Value>, FunctionGenerator, build_function_impl, &fb, &args
        );
    }
};

template <typename EnumType, typename ParentType>
void add_enum(
    ParentType& parent,
    const char* enum_name,
    std::initializer_list<std::pair<const std::string, EnumType>> values,
    const std::string& prefix = "",
    const char* doc = ""
) {
    std::unordered_map<std::string, EnumType> str_to_enum_map(values);
    py::enum_<EnumType> enumeration(parent, enum_name, doc);
    for (auto& [key, value] : values) {
        enumeration.value((prefix + key).c_str(), value);
    }
    enumeration.def(
        "__init__",
        [str_to_enum_map, enum_name](EnumType& self, const std::string& name) {
            if (auto search = str_to_enum_map.find(name);
                search != str_to_enum_map.end()) {
                self = search->second;
            } else {
                throw std::invalid_argument(
                    std::format("Value {} does not exist in enum {}", name, enum_name)
                );
            }
        },
        py::arg("name")
    );
    enumeration.export_values();
    py::implicitly_convertible<std::string, EnumType>();
}

template <typename T>
void named_vector_instance(py::module_& m, const char* name) {
    py::classh<NamedVector<T>>(m, name, pydoc::doc("NamedVector"))
        .def(py::init<>(), pydoc::doc("NamedVector::NamedVector"))
        .def(
            py::init<const std::vector<std::string>&, const std::vector<T>&>(),
            py::arg("keys"),
            py::arg("values"),
            pydoc::doc("NamedVector::NamedVector#2")
        )
        .def(
            py::init<const std::vector<std::pair<std::string, T>>&>(),
            py::arg("items"),
            pydoc::doc("NamedVector::NamedVector#4")
        )
        .def("__len__", &NamedVector<T>::size)
        .def(
            "__getitem__",
            py::overload_cast<std::size_t>(&NamedVector<T>::at, py::const_),
            py::arg("key")
        )
        .def(
            "__getitem__",
            py::overload_cast<const std::string&>(&NamedVector<T>::at, py::const_),
            py::arg("key")
        )
        .def("values", &NamedVector<T>::values, pydoc::doc("NamedVector::values"))
        .def(
            "index_map",
            &NamedVector<T>::index_map,
            pydoc::doc("NamedVector::index_map")
        )
        .def("keys", &NamedVector<T>::keys, pydoc::doc("NamedVector::keys"))
        .def(
            "push_back",
            &NamedVector<T>::push_back,
            py::arg("name"),
            py::arg("item"),
            pydoc::doc("NamedVector::push_back")
        );
}

// One numpy array per LHE event field (shape (n,)) and per LHE particle field
// (shape (n, max_particle_count), zero padded), plus the particle counts.
py::dict lhe_events_to_numpy(
    const std::vector<LHEEvent>& events, std::size_t max_particle_count
) {
    py::ssize_t n = events.size();
    py::ssize_t m = max_particle_count;
    auto event_field = [&](auto member) {
        using T = std::remove_cvref_t<decltype(events[0].*member)>;
        py::array_t<T> array(n);
        auto view = array.template mutable_unchecked<1>();
        for (py::ssize_t i = 0; i < n; ++i) {
            view(i) = events[i].*member;
        }
        return array;
    };
    auto particle_field = [&](auto member) {
        using T = std::remove_cvref_t<decltype(events[0].particles[0].*member)>;
        py::array_t<T> array({n, m});
        auto view = array.template mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) {
            auto& particles = events[i].particles;
            for (py::ssize_t j = 0; j < m; ++j) {
                view(i, j) = j < static_cast<py::ssize_t>(particles.size())
                    ? particles[j].*member
                    : T{};
            }
        }
        return array;
    };
    py::array_t<int> particle_count(n);
    auto count_view = particle_count.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < n; ++i) {
        count_view(i) = events[i].particles.size();
    }

    py::dict ret;
    ret["process_id"] = event_field(&LHEEvent::process_id);
    ret["weight"] = event_field(&LHEEvent::weight);
    ret["scale"] = event_field(&LHEEvent::scale);
    ret["alpha_qed"] = event_field(&LHEEvent::alpha_qed);
    ret["alpha_qcd"] = event_field(&LHEEvent::alpha_qcd);
    ret["particle_count"] = particle_count;
    ret["pdg_id"] = particle_field(&LHEParticle::pdg_id);
    ret["status_code"] = particle_field(&LHEParticle::status_code);
    ret["mother1"] = particle_field(&LHEParticle::mother1);
    ret["mother2"] = particle_field(&LHEParticle::mother2);
    ret["color"] = particle_field(&LHEParticle::color);
    ret["anti_color"] = particle_field(&LHEParticle::anti_color);
    ret["px"] = particle_field(&LHEParticle::px);
    ret["py"] = particle_field(&LHEParticle::py);
    ret["pz"] = particle_field(&LHEParticle::pz);
    ret["energy"] = particle_field(&LHEParticle::energy);
    ret["mass"] = particle_field(&LHEParticle::mass);
    ret["lifetime"] = particle_field(&LHEParticle::lifetime);
    ret["spin"] = particle_field(&LHEParticle::spin);
    return ret;
}

} // namespace

PYBIND11_MODULE(_madspace_py, m) {
    add_enum<DataType>(
        m,
        "DataType",
        {
            {"int32", DataType::dt_int32},
            {"float32", DataType::dt_float32},
            {"float64", DataType::dt_float64},
            {"batch_sizes", DataType::batch_sizes},
        },
        "",
        pydoc::doc("DataType")
    );

    py::classh<BatchSize>(m, "BatchSize", pydoc::doc("BatchSize"))
        .def(py::init<>())
        .def(
            py::init<std::string>(), py::arg("name"), pydoc::doc("BatchSize::BatchSize")
        )
        .def_readonly_static("one", &BatchSize::one, pydoc::doc("BatchSize::one"))
        .def("__str__", &to_string<BatchSize>)
        .def("__repr__", &to_string<BatchSize>);
    m.attr("batch_size") = py::cast(batch_size);

    py::classh<Type>(m, "Type", pydoc::doc("Type"))
        .def(
            py::init<DataType, BatchSize, std::vector<int>>(),
            py::arg("dtype"),
            py::arg("batch_size"),
            py::arg("shape"),
            pydoc::doc("Type::Type")
        )
        .def(
            py::init<std::vector<BatchSize>>(),
            py::arg("batch_size_list"),
            pydoc::doc("Type::Type#2")
        )
        .def_readonly("dtype", &Type::dtype, pydoc::doc("Type::dtype"))
        .def_readonly("batch_size", &Type::batch_size, pydoc::doc("Type::batch_size"))
        .def_readonly("shape", &Type::shape, pydoc::doc("Type::shape"))
        .def("__str__", &to_string<Type>)
        .def("__repr__", &to_string<Type>);
    m.attr("single_float") = py::cast(single_float);
    m.attr("single_int") = py::cast(single_int);
    m.def(
        "multichannel_batch_size",
        &multichannel_batch_size,
        py::arg("count"),
        pydoc::doc("multichannel_batch_size")
    );
    m.attr("batch_float") = py::cast(batch_float);
    m.attr("batch_int") = py::cast(batch_int);
    m.attr("batch_four_vec") = py::cast(batch_four_vec);
    m.def(
        "batch_float_array",
        &batch_float_array,
        py::arg("count"),
        pydoc::doc("batch_float_array")
    );
    m.def(
        "batch_four_vec_array",
        &batch_four_vec_array,
        py::arg("count"),
        pydoc::doc("batch_four_vec_array")
    );

    py::classh<InstrCopy>(m, "Instruction", pydoc::doc("Instruction"))
        .def("__str__", [](const InstrCopy& instr) { return instr.name; })
        .def_readonly("name", &InstrCopy::name, pydoc::doc("Instruction::name"))
        .def_readonly("opcode", &InstrCopy::opcode, pydoc::doc("Instruction::opcode"));

    py::classh<Value>(m, "Value", pydoc::doc("Value"))
        .def(py::init<me_int_t>(), py::arg("value"), pydoc::doc("Value::Value#2"))
        .def(py::init<double>(), py::arg("value"), pydoc::doc("Value::Value#3"))
        // constant (non-batched) tensors, e.g. the frame_mask of
        // boost_to_frame or the permutations of permute_momenta
        .def(
            py::init<const std::vector<me_int_t>&, const std::vector<int>&>(),
            py::arg("values"),
            py::arg("shape") = std::vector<int>{}
        )
        .def(
            py::init<const std::vector<double>&, const std::vector<int>&>(),
            py::arg("values"),
            py::arg("shape") = std::vector<int>{}
        )
        .def("__str__", &to_string<Value>)
        .def("__repr__", &to_string<Value>)
        .def_readonly("type", &Value::type, pydoc::doc("Value::type"))
        .def_readonly(
            "literal_value", &Value::literal_value, pydoc::doc("Value::literal_value")
        )
        .def_readonly(
            "local_index", &Value::local_index, pydoc::doc("Value::local_index")
        );
    py::implicitly_convertible<me_int_t, Value>();
    py::implicitly_convertible<double, Value>();

    named_vector_instance<Value>(m, "NamedValues");
    named_vector_instance<Type>(m, "NamedTypes");

    py::classh<InstructionCall>(m, "InstructionCall", pydoc::doc("InstructionCall"))
        .def("__str__", &to_string<InstructionCall>)
        .def("__repr__", &to_string<InstructionCall>)
        .def_property_readonly(
            "instruction",
            [](const InstructionCall& call) -> InstrCopy { return call.instruction; },
            pydoc::doc("InstructionCall::instruction")
        )
        .def_readonly(
            "inputs", &InstructionCall::inputs, pydoc::doc("InstructionCall::inputs")
        )
        .def_readonly(
            "outputs", &InstructionCall::outputs, pydoc::doc("InstructionCall::outputs")
        );

    py::classh<Function>(m, "Function", pydoc::doc("Function"), py::dynamic_attr())
        .def("__str__", &to_string<Function>)
        .def("__repr__", &to_string<Function>)
        .def("save", &Function::save, py::arg("file"), pydoc::doc("Function::save"))
        .def_static(
            "load", &Function::load, py::arg("file"), pydoc::doc("Function::load")
        )
        .def_property_readonly(
            "inputs", &Function::inputs, pydoc::doc("Function::inputs")
        )
        .def_property_readonly(
            "outputs", &Function::outputs, pydoc::doc("Function::outputs")
        )
        .def_property_readonly(
            "locals", &Function::locals, pydoc::doc("Function::locals")
        )
        .def_property_readonly(
            "globals", &Function::globals, pydoc::doc("Function::globals")
        )
        .def_property_readonly(
            "instructions",
            &Function::instructions,
            pydoc::doc("Function::instructions")
        );

    m.def(
        "fuse_instructions",
        &fuse_instructions,
        py::arg("function"),
        "Fuses single-precision conversions and network activations into the "
        "instructions producing their inputs (the lowering the GPU backend applies "
        "when it builds a runtime)."
    );

    py::classh<Device> device(m, "Device", pydoc::doc("Device"));
    device.def(
        "supports_gzip", &Device::supports_gzip, pydoc::doc("Device::supports_gzip")
    );
    m.def(
        "cpu_device",
        &cpu_device,
        py::return_value_policy::reference,
        pydoc::doc("cpu_device")
    );
    m.def(
        "cuda_device",
        &cuda_device,
        py::arg("index") = 0,
        py::return_value_policy::reference,
        pydoc::doc("cuda_device")
    );
    m.def(
        "hip_device",
        &hip_device,
        py::arg("index") = 0,
        py::return_value_policy::reference,
        pydoc::doc("hip_device")
    );
    m.def("available_backends", &available_backends, pydoc::doc("available_backends"));

    py::classh<MatrixElementApi>(m, "MatrixElementApi", pydoc::doc("MatrixElementApi"))
        .def(
            "device_type",
            [](const MatrixElementApi& api) {
                switch (api.device_type()) {
                case DeviceType::cuda:
                    return "cuda";
                case DeviceType::hip:
                    return "hip";
                default:
                    return "cpu";
                }
            },
            "Device the library was built for: ``cpu``, ``cuda`` or ``hip``."
        )
        .def(
            "particle_count",
            &MatrixElementApi::particle_count,
            pydoc::doc("MatrixElementApi::particle_count")
        )
        .def(
            "squared_order_count",
            &MatrixElementApi::squared_order_count,
            pydoc::doc("MatrixElementApi::squared_order_count")
        )
        .def(
            "diagram_count",
            &MatrixElementApi::diagram_count,
            pydoc::doc("MatrixElementApi::diagram_count")
        )
        .def(
            "color_representations",
            &MatrixElementApi::color_representations,
            pydoc::doc("MatrixElementApi::color_representations")
        )
        .def(
            "color_pair_count",
            &MatrixElementApi::color_pair_count,
            pydoc::doc("MatrixElementApi::color_pair_count")
        )
        .def(
            "ew_sudakov_interference_count",
            &MatrixElementApi::ew_sudakov_interference_count,
            pydoc::doc("MatrixElementApi::ew_sudakov_interference_count")
        )
        .def(
            "color_count",
            &MatrixElementApi::color_count,
            pydoc::doc("MatrixElementApi::color_count")
        )
        .def(
            "helicity_count",
            &MatrixElementApi::helicity_count,
            pydoc::doc("MatrixElementApi::helicity_count")
        )
        .def(
            "helicity_flip_legs",
            &MatrixElementApi::helicity_flip_legs,
            pydoc::doc("MatrixElementApi::helicity_flip_legs")
        )
        .def(
            "helicity_flip_references",
            &MatrixElementApi::helicity_flip_references,
            pydoc::doc("MatrixElementApi::helicity_flip_references")
        )
        .def(
            "call_statistics",
            &MatrixElementApi::call_statistics,
            pydoc::doc("MatrixElementApi::call_statistics")
        )
        .def("index", &MatrixElementApi::index, pydoc::doc("MatrixElementApi::index"))
        .def("file_name", &MatrixElementApi::file_name)
        .def("supported_inputs", &MatrixElementApi::supported_inputs)
        .def("required_inputs", &MatrixElementApi::required_inputs)
        .def("supported_outputs", &MatrixElementApi::supported_outputs)
        .def("supports_set_parameter", &MatrixElementApi::supports_set_parameter)
        .def("supports_get_parameter", &MatrixElementApi::supports_get_parameter)
        .def(
            "set_parameter",
            &MatrixElementApi::set_parameter,
            py::arg("name"),
            py::arg("real"),
            py::arg("imag") = 0.0
        )
        .def("get_parameter", &MatrixElementApi::get_parameter, py::arg("name"));

    py::classh<Tensor>(m, "Tensor", py::dynamic_attr(), pydoc::doc("Tensor"))
        .def(
            "__dlpack__",
            &tensor_to_dlpack,
            py::arg("stream") = std::nullopt,
            py::arg("max_version") = std::nullopt,
            py::arg("dl_device") = std::nullopt,
            py::arg("copy") = std::nullopt
        )
        .def("__dlpack_device__", &dlpack_device);

    py::classh<Context>(m, "Context", pydoc::doc("Context"))
        .def(
            py::init<int>(),
            py::arg("thread_count") = -1,
            pydoc::doc("Context::Context")
        )
        .def(
            py::init<DevicePtr, int>(),
            py::arg("device"),
            py::arg("thread_count") = -1,
            pydoc::doc("Context::Context#2")
        )
        .def(
            "load_matrix_element",
            &Context::load_matrix_element,
            py::arg("file"),
            py::arg("param_card"),
            py::arg("parameters") = std::unordered_map<std::string, double>{},
            py::arg("helicity_choice") = std::vector<int>{},
            py::arg("index") = -1,
            py::return_value_policy::reference_internal,
            pydoc::doc("Context::load_matrix_element")
        )
        .def(
            "_add_python_function",
            &add_python_function,
            py::arg("function"),
            py::arg("input_keys"),
            py::arg("required_input_keys"),
            py::arg("output_keys"),
            py::arg("framework"),
            py::arg("name"),
            py::arg("parameter_defaults") =
                std::vector<std::pair<std::string, double>>{},
            py::arg("parameters") = std::unordered_map<std::string, double>{},
            py::arg("integer_meta") = std::unordered_map<int, int>{},
            py::arg("integer_array_meta") = std::unordered_map<int, std::vector<int>>{},
            py::return_value_policy::reference_internal
        )
        .def(
            "define_global",
            &Context::define_global,
            py::arg("name"),
            py::arg("dtype"),
            py::arg("shape"),
            py::arg("requires_grad") = false,
            pydoc::doc("Context::define_global")
        )
        .def(
            "get_global",
            &Context::global,
            py::arg("name"),
            pydoc::doc("Context::global")
        )
        .def(
            "global_requires_grad",
            &Context::global_requires_grad,
            py::arg("name"),
            pydoc::doc("Context::global_requires_grad")
        )
        .def(
            "global_exists",
            &Context::global_exists,
            py::arg("name"),
            pydoc::doc("Context::global_exists")
        )
        .def(
            "global_names", &Context::global_names, pydoc::doc("Context::global_names")
        )
        .def(
            "delete_global",
            &Context::delete_global,
            py::arg("name"),
            pydoc::doc("Context::delete_global")
        )
        .def(
            "copy_globals_from",
            &Context::copy_globals_from,
            py::arg("context"),
            pydoc::doc("Context::copy_globals_from")
        )
        .def(
            "matrix_element",
            &Context::matrix_element,
            py::arg("index"),
            py::return_value_policy::reference_internal,
            pydoc::doc("Context::matrix_element")
        )
        .def(
            "save_globals",
            &Context::save_globals,
            py::arg("dir"),
            pydoc::doc("Context::save_globals")
        )
        .def(
            "load_globals",
            &Context::load_globals,
            py::arg("dir"),
            pydoc::doc("Context::load_globals")
        )
        .def(
            "device",
            &Context::device,
            py::return_value_policy::reference,
            pydoc::doc("Context::device")
        );
    m.def("default_context", &default_context, pydoc::doc("default_context"));
    m.def(
        "default_cuda_context",
        &default_cuda_context,
        py::arg("index") = 0,
        pydoc::doc("default_cuda_context")
    );
    m.def(
        "default_hip_context",
        &default_hip_context,
        py::arg("index") = 0,
        pydoc::doc("default_hip_context")
    );
    m.def("get_stream", &caller_stream, pydoc::doc("caller_stream"));
    m.def(
        "set_stream",
        &set_caller_stream,
        py::arg("stream"),
        pydoc::doc("set_caller_stream")
    );

    m.def(
        "_tensor_view",
        &tensor_view,
        py::arg("address"),
        py::arg("dtype"),
        py::arg("shape"),
        py::arg("stride"),
        py::arg("offset"),
        py::arg("device"),
        py::arg("device_index") = 0
    );
    py::dict umami_input_keys, umami_output_keys;
    for (auto [name, key] : std::initializer_list<std::pair<const char*, int>>{
             {"momenta", UMAMI_IN_MOMENTA},
             {"g_strong", UMAMI_IN_G_STRONG},
             {"g_ew", UMAMI_IN_G_EW},
             {"alpha_s", UMAMI_IN_ALPHA_S},
             {"flavor_index", UMAMI_IN_FLAVOR_INDEX},
             {"random_color", UMAMI_IN_RANDOM_COLOR},
             {"random_helicity", UMAMI_IN_RANDOM_HELICITY},
             {"random_diagram", UMAMI_IN_RANDOM_DIAGRAM},
             {"helicity_index", UMAMI_IN_HELICITY_INDEX},
             {"diagram_index", UMAMI_IN_DIAGRAM_INDEX},
             {"channel_index", UMAMI_IN_CHANNEL_INDEX},
             {"particle_count", UMAMI_IN_PARTICLE_COUNT},
             {"pdg_ids", UMAMI_IN_PDG_IDS},
             {"momentum_fraction", UMAMI_IN_MOMENTUM_FRACTION},
             {"scale", UMAMI_IN_SCALE},
             {"pdg_id", UMAMI_IN_PDG_ID},
             {"beam_index", UMAMI_IN_BEAM_INDEX},
             {"random_flavor", UMAMI_IN_RANDOM_FLAVOR},
             {"parton_densities", UMAMI_IN_PARTON_DENSITIES},
             {"spin_legs", UMAMI_IN_SPIN_LEGS},
             {"spin_vectors", UMAMI_IN_SPIN_VECTORS},
         }) {
        umami_input_keys[name] = key;
    }
    for (auto [name, key] : std::initializer_list<std::pair<const char*, int>>{
             {"matrix_element", UMAMI_OUT_MATRIX_ELEMENT},
             {"diagram_amp2", UMAMI_OUT_DIAGRAM_AMP2},
             {"color_index", UMAMI_OUT_COLOR_INDEX},
             {"helicity_index", UMAMI_OUT_HELICITY_INDEX},
             {"diagram_index", UMAMI_OUT_DIAGRAM_INDEX},
             {"cut", UMAMI_OUT_CUT},
             {"ren_scale", UMAMI_OUT_REN_SCALE},
             {"fact_scale1", UMAMI_OUT_FACT_SCALE_1},
             {"fact_scale2", UMAMI_OUT_FACT_SCALE_2},
             {"pdf", UMAMI_OUT_PDF},
             {"bias", UMAMI_OUT_BIAS},
             {"matrix_element_ratio", UMAMI_OUT_MATRIX_ELEMENT_RATIO},
             {"flavor_index", UMAMI_OUT_FLAVOR_INDEX},
             {"squared_orders", UMAMI_OUT_SQUARED_ORDERS},
             {"color_correlated", UMAMI_OUT_COLOR_CORRELATED},
             {"spin_correlated", UMAMI_OUT_SPIN_CORRELATED},
             {"loop", UMAMI_OUT_LOOP},
             {"ew_sudakov_diagonal", UMAMI_OUT_EW_SUDAKOV_DIAGONAL},
             {"ew_sudakov_lo2", UMAMI_OUT_EW_SUDAKOV_LO2},
             {"ew_sudakov_derivatives", UMAMI_OUT_EW_SUDAKOV_DERIVATIVES},
             {"ew_sudakov_interference", UMAMI_OUT_EW_SUDAKOV_INTERFERENCE},
             {"color_flow_weights", UMAMI_OUT_COLOR_FLOW_WEIGHTS},
             {"loop_return_code", UMAMI_OUT_LOOP_RETURN_CODE},
             {"loop_accuracy", UMAMI_OUT_LOOP_ACCURACY},
             {"helicity_flip", UMAMI_OUT_HELICITY_FLIP},
         }) {
        umami_output_keys[name] = key;
    }
    m.attr("_UMAMI_INPUT_KEYS") = umami_input_keys;
    m.attr("_UMAMI_OUTPUT_KEYS") = umami_output_keys;
    py::dict umami_meta_keys;
    for (auto [name, key] : std::initializer_list<std::pair<const char*, int>>{
             {"particle_count", UMAMI_META_PARTICLE_COUNT},
             {"diagram_count", UMAMI_META_DIAGRAM_COUNT},
             {"squared_order_count", UMAMI_META_SQUARED_ORDER_COUNT},
             {"color_representations", UMAMI_META_COLOR_REPRESENTATIONS},
             {"helicity_count", UMAMI_META_HELICITY_COUNT},
             {"color_count", UMAMI_META_COLOR_COUNT},
             {"ew_sudakov_interference_count",
              UMAMI_META_EW_SUDAKOV_INTERFERENCE_COUNT},
             {"spin_leg_count", UMAMI_META_SPIN_LEG_COUNT},
             {"spin_legs", UMAMI_META_SPIN_LEGS},
             {"helicities", UMAMI_META_HELICITIES},
         }) {
        umami_meta_keys[name] = key;
    }
    m.attr("_UMAMI_META_KEYS") = umami_meta_keys;

    py::classh<FunctionRuntime>(m, "FunctionRuntime", py::dynamic_attr())
        .def(py::init<Function>(), py::arg("function"))
        .def(py::init<Function, ContextPtr>(), py::arg("function"), py::arg("context"))
        .def("call", &FunctionRuntime::call)
        .def("call_with_grad", &FunctionRuntime::call_with_grad)
        .def("call_backward", &FunctionRuntime::call_backward)
        .def("release_inputs", &FunctionRuntime::release_inputs);

    auto& fb =
        py::classh<FunctionBuilder>(m, "FunctionBuilder", pydoc::doc("FunctionBuilder"))
            .def(
                py::init<const NamedVector<Type>&, const NamedVector<Type>&>(),
                py::arg("input_types"),
                py::arg("output_types"),
                pydoc::doc("FunctionBuilder::FunctionBuilder")
            )
            .def(
                "input",
                &FunctionBuilder::input,
                py::arg("index"),
                pydoc::doc("FunctionBuilder::input")
            )
            .def(
                "input_range",
                &FunctionBuilder::input_range,
                py::arg("start_index"),
                py::arg("end_index"),
                pydoc::doc("FunctionBuilder::input_range")
            )
            .def(
                "output",
                &FunctionBuilder::output,
                py::arg("index"),
                py::arg("value"),
                pydoc::doc("FunctionBuilder::output")
            )
            .def(
                "output_range",
                &FunctionBuilder::output_range,
                py::arg("start_index"),
                py::arg("values"),
                pydoc::doc("FunctionBuilder::output_range")
            )
            .def(
                "get_global",
                &FunctionBuilder::global,
                py::arg("name"),
                py::arg("dtype"),
                py::arg("shape"),
                pydoc::doc("FunctionBuilder::global")
            )
            .def(
                "product",
                &FunctionBuilder::product,
                py::arg("values"),
                pydoc::doc("FunctionBuilder::product")
            )
            .def(
                "current_stream",
                &FunctionBuilder::current_stream,
                pydoc::doc("FunctionBuilder::current_stream")
            )
            .def(
                "set_current_stream",
                &FunctionBuilder::set_current_stream,
                pydoc::doc("FunctionBuilder::set_current_stream")
            )
            .def(
                "function",
                &FunctionBuilder::function,
                pydoc::doc("FunctionBuilder::function")
            );
    add_instructions(fb);

    py::classh<Mapping, PyMapping>(
        m, "Mapping", pydoc::doc("Mapping"), py::dynamic_attr()
    )
        .def(
            py::init<
                const std::string&,
                const NamedVector<Type>&,
                const NamedVector<Type>&,
                const NamedVector<Type>&>(),
            py::arg("name"),
            py::arg("input_types"),
            py::arg("output_types"),
            py::arg("condition_types"),
            pydoc::doc("Mapping::Mapping")
        )
        .def(
            "forward_function",
            &Mapping::forward_function,
            pydoc::doc("Mapping::forward_function")
        )
        .def(
            "inverse_function",
            &Mapping::inverse_function,
            pydoc::doc("Mapping::inverse_function")
        )
        .def(
            "build_forward",
            py::overload_cast<FunctionBuilder&, const ValueVec&, const ValueVec&>(
                &Mapping::build_forward, py::const_
            ),
            py::arg("builder"),
            py::arg("inputs"),
            py::arg("conditions"),
            pydoc::doc("Mapping::build_forward")
        )
        .def(
            "build_forward",
            py::overload_cast<
                FunctionBuilder&,
                const NamedVector<Value>&,
                const NamedVector<Value>&>(&Mapping::build_forward, py::const_),
            py::arg("builder"),
            py::arg("inputs"),
            py::arg("conditions"),
            pydoc::doc("Mapping::build_forward")
        )
        .def(
            "build_inverse",
            py::overload_cast<FunctionBuilder&, const ValueVec&, const ValueVec&>(
                &Mapping::build_inverse, py::const_
            ),
            py::arg("builder"),
            py::arg("inputs"),
            py::arg("conditions"),
            pydoc::doc("Mapping::build_inverse")
        )
        .def(
            "build_inverse",
            py::overload_cast<
                FunctionBuilder&,
                const NamedVector<Value>&,
                const NamedVector<Value>&>(&Mapping::build_inverse, py::const_),
            py::arg("builder"),
            py::arg("inputs"),
            py::arg("conditions"),
            pydoc::doc("Mapping::build_inverse")
        );

    py::classh<FunctionGenerator, PyFunctionGenerator>(
        m, "FunctionGenerator", pydoc::doc("FunctionGenerator"), py::dynamic_attr()
    )
        .def(
            py::init<
                const std::string&,
                const NamedVector<Type>&,
                const NamedVector<Type>&>(),
            py::arg("name"),
            py::arg("arg_types"),
            py::arg("return_types"),
            pydoc::doc("FunctionGenerator::FunctionGenerator")
        )
        .def(
            "function",
            &FunctionGenerator::function,
            pydoc::doc("FunctionGenerator::function")
        )
        .def(
            "arg_types",
            &FunctionGenerator::arg_types,
            pydoc::doc("FunctionGenerator::arg_types")
        )
        .def(
            "return_types",
            &FunctionGenerator::return_types,
            pydoc::doc("FunctionGenerator::return_types")
        )
        .def(
            "build_function",
            py::overload_cast<FunctionBuilder&, const ValueVec&>(
                &FunctionGenerator::build_function, py::const_
            ),
            py::arg("builder"),
            py::arg("args"),
            pydoc::doc("FunctionGenerator::build_function")
        )
        .def(
            "build_function",
            py::overload_cast<FunctionBuilder&, const NamedVector<Value>&>(
                &FunctionGenerator::build_function, py::const_
            ),
            py::arg("builder"),
            py::arg("args"),
            pydoc::doc("FunctionGenerator::build_function")
        );

    py::classh<Invariant, Mapping>(m, "Invariant", pydoc::doc("Invariant"))
        .def(
            py::init<double, double, double, double, double>(),
            py::arg("power") = 0.,
            py::arg("mass") = 0.,
            py::arg("width") = 0.,
            py::arg("flat_window") = 0.,
            py::arg("shift") = 1e-2,
            pydoc::doc("Invariant::Invariant")
        );

    py::classh<Luminosity, Mapping>(m, "Luminosity", pydoc::doc("Luminosity"))
        .def(
            py::init<double, double, double, double, double, double>(),
            py::arg("s_lab"),
            py::arg("s_hat_min"),
            py::arg("s_hat_max") = 0.,
            py::arg("invariant_power") = 1.,
            py::arg("mass") = 0.,
            py::arg("width") = 0.,
            pydoc::doc("Luminosity::Luminosity")
        );

    py::classh<LeptonLuminosity, Mapping>(
        m, "LeptonLuminosity", pydoc::doc("LeptonLuminosity")
    )
        .def(
            py::init<double, double, double, bool, bool>(),
            py::arg("s_lab"),
            py::arg("s_hat_min"),
            py::arg("sampling_power") = 0.96,
            py::arg("reduced_density") = true,
            py::arg("s_hat_min_condition") = false,
            pydoc::doc("LeptonLuminosity::LeptonLuminosity")
        )
        .def("s_lab", &LeptonLuminosity::s_lab, pydoc::doc("LeptonLuminosity::s_lab"))
        .def(
            "s_hat_min",
            &LeptonLuminosity::s_hat_min,
            pydoc::doc("LeptonLuminosity::s_hat_min")
        )
        .def(
            "sampling_power",
            &LeptonLuminosity::sampling_power,
            pydoc::doc("LeptonLuminosity::sampling_power")
        )
        .def(
            "reduced_density",
            &LeptonLuminosity::reduced_density,
            pydoc::doc("LeptonLuminosity::reduced_density")
        )
        .def(
            "s_hat_min_condition",
            &LeptonLuminosity::s_hat_min_condition,
            pydoc::doc("LeptonLuminosity::s_hat_min_condition")
        );

    py::enum_<BeamstrahlungQTerm>(m, "BeamstrahlungQTerm")
        .value("sqrt_u", BeamstrahlungQTerm::sqrt_u)
        .value("u_three_halves", BeamstrahlungQTerm::u_three_halves)
        .value("y_minus_three_halves", BeamstrahlungQTerm::y_minus_three_halves);

    py::classh<BeamstrahlungParameters>(
        m, "BeamstrahlungParameters", pydoc::doc("BeamstrahlungParameters")
    )
        .def(
            py::init([](double a, double p, double q, bool has) {
                return BeamstrahlungParameters{a, p, q, has};
            }),
            py::arg("a") = 0.,
            py::arg("p") = 0.,
            py::arg("q") = 0.,
            py::arg("has") = false
        )
        .def_readwrite("a", &BeamstrahlungParameters::a)
        .def_readwrite("p", &BeamstrahlungParameters::p)
        .def_readwrite("q", &BeamstrahlungParameters::q)
        .def_readwrite("has", &BeamstrahlungParameters::has);

    py::classh<BeamstrahlungSampler>(
        m, "BeamstrahlungSampler", pydoc::doc("BeamstrahlungSampler")
    )
        .def(
            py::init<
                const std::vector<BeamstrahlungParameters>&,
                const std::vector<BeamstrahlungParameters>&,
                BeamstrahlungQTerm,
                double,
                double,
                std::size_t>(),
            py::arg("beam1"),
            py::arg("beam2"),
            py::arg("q_term"),
            py::arg("alpha_em") = 0.007562397,
            py::arg("lepton_mass") = 0.511e-3,
            py::arg("grid_points") = 128,
            pydoc::doc("BeamstrahlungSampler::BeamstrahlungSampler")
        )
        .def(
            "has_beamstrahlung",
            &BeamstrahlungSampler::has_beamstrahlung,
            pydoc::doc("BeamstrahlungSampler::has_beamstrahlung")
        )
        .def(
            "sample",
            &BeamstrahlungSampler::sample,
            py::arg("x1"),
            py::arg("x2"),
            py::arg("q2"),
            py::arg("component"),
            py::arg("u1"),
            py::arg("u2"),
            py::arg("u3"),
            py::arg("u4"),
            pydoc::doc("BeamstrahlungSampler::sample")
        );

    py::classh<LeptonLuminosityInvariant, Mapping>(
        m, "LeptonLuminosityInvariant", pydoc::doc("LeptonLuminosityInvariant")
    )
        .def(
            py::init<
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                bool,
                bool>(),
            py::arg("s_lab"),
            py::arg("s_hat_min"),
            py::arg("s_hat_max") = 0.,
            py::arg("sampling_power") = 0.96,
            py::arg("mass") = 0.,
            py::arg("width") = 0.,
            py::arg("invariant_power") = 1.,
            py::arg("reduced_density") = true,
            py::arg("s_hat_min_condition") = false,
            pydoc::doc("LeptonLuminosityInvariant::LeptonLuminosityInvariant")
        )
        .def(
            "reduced_density",
            &LeptonLuminosityInvariant::reduced_density,
            pydoc::doc("LeptonLuminosityInvariant::reduced_density")
        )
        .def(
            "s_hat_min_condition",
            &LeptonLuminosityInvariant::s_hat_min_condition,
            pydoc::doc("LeptonLuminosityInvariant::s_hat_min_condition")
        );

    py::classh<TwoBodyDecay, Mapping>(m, "TwoBodyDecay", pydoc::doc("TwoBodyDecay"))
        .def(
            py::init<bool, double, double, double>(),
            py::arg("com"),
            py::arg("pt_min") = 0.,
            py::arg("y_max1") = -1.,
            py::arg("y_max2") = -1.,
            pydoc::doc("TwoBodyDecay::TwoBodyDecay")
        )
        .def(
            "random_dim",
            &TwoBodyDecay::random_dim,
            pydoc::doc("TwoBodyDecay::random_dim")
        );

    py::classh<TwoToTwoParticleScattering, Mapping>(
        m, "TwoToTwoParticleScattering", pydoc::doc("TwoToTwoParticleScattering")
    )
        .def(
            py::init<bool, double, double, double, bool, double, double, double>(),
            py::arg("com"),
            py::arg("invariant_power") = 0.,
            py::arg("mass") = 0.,
            py::arg("width") = 0.,
            py::arg("has_cut") = false,
            py::arg("y_max1") = -1.,
            py::arg("y_max2") = -1.,
            py::arg("beam_sign") = 1.,
            pydoc::doc("TwoToTwoParticleScattering::TwoToTwoParticleScattering")
        );

    py::classh<DoubleT, Mapping>(m, "DoubleT", pydoc::doc("DoubleT"))
        .def(
            py::init<
                double,
                double,
                double,
                double,
                double,
                double,
                bool,
                double,
                double,
                double>(),
            py::arg("t1_invariant_power") = 0.,
            py::arg("t1_mass") = 0.,
            py::arg("t1_width") = 0.,
            py::arg("t2_invariant_power") = 0.,
            py::arg("t2_mass") = 0.,
            py::arg("t2_width") = 0.,
            py::arg("has_cut") = false,
            py::arg("y_max1") = -1.,
            py::arg("y_max2") = -1.,
            py::arg("beam_sign") = 1.,
            pydoc::doc("DoubleT::DoubleT")
        );

    py::classh<ThreeBodyDecay, Mapping>(
        m, "ThreeBodyDecay", pydoc::doc("ThreeBodyDecay")
    )
        .def(
            py::init<bool>(),
            py::arg("com"),
            pydoc::doc("ThreeBodyDecay::ThreeBodyDecay")
        )
        .def(
            "random_dim",
            &ThreeBodyDecay::random_dim,
            pydoc::doc("ThreeBodyDecay::random_dim")
        );

    py::classh<TwoToThreeParticleScattering, Mapping>(
        m, "TwoToThreeParticleScattering", pydoc::doc("TwoToThreeParticleScattering")
    )
        .def(
            py::init<
                double,
                double,
                double,
                double,
                double,
                double,
                bool,
                bool,
                bool,
                bool,
                bool>(),
            py::arg("t_invariant_power") = 0.,
            py::arg("t_mass") = 0.,
            py::arg("t_width") = 0.,
            py::arg("s_invariant_power") = 0.,
            py::arg("s_mass") = 0.,
            py::arg("s_width") = 0.,
            py::arg("has_cut") = false,
            py::arg("arcsine_s23") = true,
            py::arg("p12_condition") = false,
            py::arg("incoming_recoil") = false,
            py::arg("cut_aware_branch") = false,
            pydoc::doc("TwoToThreeParticleScattering::TwoToThreeParticleScattering")
        )
        .def(
            "discrete_dim",
            &TwoToThreeParticleScattering::discrete_dim,
            pydoc::doc("TwoToThreeParticleScattering::discrete_dim")
        );

    py::classh<Propagator>(m, "Propagator", pydoc::doc("Propagator"))
        .def(
            py::init<double, double, int, double, double, int, double>(),
            py::arg("mass") = 0.,
            py::arg("width") = 0.,
            py::arg("integration_order") = 0,
            py::arg("e_min") = 0.,
            py::arg("e_max") = 0.,
            py::arg("pdg_id") = 0,
            py::arg("flat_window") = 0.
        )
        .def_readonly("mass", &Propagator::mass, pydoc::doc("Propagator::mass"))
        .def_readonly("width", &Propagator::width, pydoc::doc("Propagator::width"))
        .def_readonly(
            "integration_order",
            &Propagator::integration_order,
            pydoc::doc("Propagator::integration_order")
        )
        .def_readonly("e_min", &Propagator::e_min, pydoc::doc("Propagator::e_min"))
        .def_readonly("e_max", &Propagator::e_max, pydoc::doc("Propagator::e_max"))
        .def_readonly("pdg_id", &Propagator::pdg_id, pydoc::doc("Propagator::pdg_id"))
        .def_readonly(
            "flat_window",
            &Propagator::flat_window,
            pydoc::doc("Propagator::flat_window")
        );

    py::classh<TPropagatorMapping, Mapping>(
        m, "TPropagatorMapping", pydoc::doc("TPropagatorMapping")
    )
        .def(
            py::init<
                std::vector<std::size_t>,
                double,
                std::vector<double>,
                std::vector<double>>(),
            py::arg("integration_order"),
            py::arg("invariant_power") = 0.8,
            py::arg("pt_min") = std::vector<double>{},
            py::arg("y_max") = std::vector<double>{},
            pydoc::doc("TPropagatorMapping::TPropagatorMapping")
        )
        .def(
            "random_dim",
            &TPropagatorMapping::random_dim,
            pydoc::doc("TPropagatorMapping::random_dim")
        );

    auto color_ordered_mapping = py::classh<ColorOrderedMapping, Mapping>(
        m, "ColorOrderedMapping", pydoc::doc("ColorOrderedMapping")
    );
    py::class_<ColorOrderedMapping::Options>(
        color_ordered_mapping, "Options", pydoc::doc("ColorOrderedMapping::Options")
    )
        .def(
            py::init([](const std::vector<std::size_t>& color_order,
                        std::optional<double> chain_invariant_power,
                        bool cut_aware_branch,
                        std::optional<double> mass_invariant_power) {
                return ColorOrderedMapping::Options{
                    color_order,
                    chain_invariant_power,
                    cut_aware_branch,
                    mass_invariant_power
                };
            }),
            py::arg("color_order"),
            py::arg("chain_invariant_power") = std::nullopt,
            py::arg("cut_aware_branch") = true,
            py::arg("mass_invariant_power") = std::nullopt
        )
        .def_readwrite(
            "color_order",
            &ColorOrderedMapping::Options::color_order,
            pydoc::doc("ColorOrderedMapping::Options::color_order")
        )
        .def_readwrite(
            "chain_invariant_power",
            &ColorOrderedMapping::Options::chain_invariant_power,
            pydoc::doc("ColorOrderedMapping::Options::chain_invariant_power")
        )
        .def_readwrite(
            "cut_aware_branch",
            &ColorOrderedMapping::Options::cut_aware_branch,
            pydoc::doc("ColorOrderedMapping::Options::cut_aware_branch")
        )
        .def_readwrite(
            "mass_invariant_power",
            &ColorOrderedMapping::Options::mass_invariant_power,
            pydoc::doc("ColorOrderedMapping::Options::mass_invariant_power")
        );
    color_ordered_mapping
        .def(
            py::init<
                const ColorOrderedMapping::Options&,
                std::vector<double>,
                std::vector<std::vector<double>>,
                std::vector<std::vector<double>>,
                std::vector<double>>(),
            py::arg("options"),
            py::arg("pt_min") = std::vector<double>{},
            py::arg("m_inv_min") = std::vector<std::vector<double>>{},
            py::arg("dr_min") = std::vector<std::vector<double>>{},
            py::arg("y_max") = std::vector<double>{},
            pydoc::doc("ColorOrderedMapping::ColorOrderedMapping")
        )
        .def(
            "random_dim",
            &ColorOrderedMapping::random_dim,
            pydoc::doc("ColorOrderedMapping::random_dim")
        )
        .def(
            "discrete_dim",
            &ColorOrderedMapping::discrete_dim,
            pydoc::doc("ColorOrderedMapping::discrete_dim")
        );

    py::classh<ChiliMapping, Mapping>(m, "ChiliMapping", pydoc::doc("ChiliMapping"))
        .def(
            py::init<
                std::size_t,
                const std::vector<double>&,
                const std::vector<double>&>(),
            py::arg("n_particles"),
            py::arg("y_max"),
            py::arg("pt_min"),
            pydoc::doc("ChiliMapping::ChiliMapping")
        )
        .def(
            "random_dim",
            &ChiliMapping::random_dim,
            pydoc::doc("ChiliMapping::random_dim")
        );

    py::classh<VegasHistogram, FunctionGenerator>(
        m, "VegasHistogram", pydoc::doc("VegasHistogram")
    )
        .def(
            py::init<std::size_t, std::size_t, bool>(),
            py::arg("dimension"),
            py::arg("bin_count"),
            py::arg("absolute") = false,
            pydoc::doc("VegasHistogram::VegasHistogram")
        )
        .def(
            "absolute",
            &VegasHistogram::absolute,
            pydoc::doc("VegasHistogram::absolute")
        );

    py::classh<VegasMapping, Mapping>(m, "VegasMapping", pydoc::doc("VegasMapping"))
        .def(
            py::init<std::size_t, std::size_t, const std::string&>(),
            py::arg("dimension"),
            py::arg("bin_count"),
            py::arg("prefix") = "",
            pydoc::doc("VegasMapping::VegasMapping")
        )
        .def(
            "grid_name", &VegasMapping::grid_name, pydoc::doc("VegasMapping::grid_name")
        )
        .def(
            "initialize_globals",
            &VegasMapping::initialize_globals,
            py::arg("context"),
            pydoc::doc("VegasMapping::initialize_globals")
        )
        .def(
            "dimension", &VegasMapping::dimension, pydoc::doc("VegasMapping::dimension")
        )
        .def(
            "bin_count", &VegasMapping::bin_count, pydoc::doc("VegasMapping::bin_count")
        );

    // Registered before the classes that take it, for their signatures.
    py::classh<FKSConfiguration>(m, "FKSConfiguration", pydoc::doc("FKSConfiguration"))
        .def(
            py::init(
                [](std::size_t i_fks,
                   std::size_t j_fks,
                   const std::vector<int>& pdgs,
                   const std::vector<int>& colors,
                   const std::vector<double>& charges,
                   const std::vector<double>& masses,
                   const nested_vector2<std::size_t>& fks_j_from_i,
                   const std::vector<std::string>& splitting_types,
                   const std::vector<bool>& tags,
                   int extra_counterterm,
                   std::size_t incoming) {
                    return FKSConfiguration{
                        i_fks,
                        j_fks,
                        pdgs,
                        colors,
                        charges,
                        masses,
                        fks_j_from_i,
                        splitting_types,
                        extra_counterterm,
                        tags,
                        incoming
                    };
                }
            ),
            py::arg("i_fks"),
            py::arg("j_fks"),
            py::arg("pdgs"),
            py::arg("colors"),
            py::arg("charges"),
            py::arg("masses"),
            py::arg("fks_j_from_i"),
            py::arg("splitting_types") = std::vector<std::string>{"QCD"},
            py::arg("tags") = std::vector<bool>{},
            py::arg("extra_counterterm") = -1,
            py::arg("incoming") = 2
        )
        .def_readwrite(
            "i_fks", &FKSConfiguration::i_fks, pydoc::doc("FKSConfiguration::i_fks")
        )
        .def_readwrite(
            "j_fks", &FKSConfiguration::j_fks, pydoc::doc("FKSConfiguration::j_fks")
        )
        .def_readwrite(
            "pdgs", &FKSConfiguration::pdgs, pydoc::doc("FKSConfiguration::pdgs")
        )
        .def_readwrite(
            "colors", &FKSConfiguration::colors, pydoc::doc("FKSConfiguration::colors")
        )
        .def_readwrite(
            "charges",
            &FKSConfiguration::charges,
            pydoc::doc("FKSConfiguration::charges")
        )
        .def_readwrite(
            "masses", &FKSConfiguration::masses, pydoc::doc("FKSConfiguration::masses")
        )
        .def_readwrite(
            "fks_j_from_i",
            &FKSConfiguration::fks_j_from_i,
            pydoc::doc("FKSConfiguration::fks_j_from_i")
        )
        .def_readwrite(
            "splitting_types",
            &FKSConfiguration::splitting_types,
            pydoc::doc("FKSConfiguration::splitting_types")
        )
        .def_readwrite(
            "tags", &FKSConfiguration::tags, pydoc::doc("FKSConfiguration::tags")
        )
        .def_readwrite(
            "incoming",
            &FKSConfiguration::incoming,
            pydoc::doc("FKSConfiguration::incoming")
        )
        .def(
            "tagged",
            &FKSConfiguration::tagged,
            py::arg("index"),
            pydoc::doc("FKSConfiguration::tagged")
        )
        .def(
            "particle_count",
            &FKSConfiguration::particle_count,
            pydoc::doc("FKSConfiguration::particle_count")
        )
        .def(
            "initial_state",
            &FKSConfiguration::initial_state,
            pydoc::doc("FKSConfiguration::initial_state")
        )
        .def(
            "born_j_fks",
            &FKSConfiguration::born_j_fks,
            pydoc::doc("FKSConfiguration::born_j_fks")
        )
        .def(
            "qed_splitting",
            &FKSConfiguration::qed_splitting,
            pydoc::doc("FKSConfiguration::qed_splitting")
        )
        .def_readwrite(
            "extra_counterterm",
            &FKSConfiguration::extra_counterterm,
            pydoc::doc("FKSConfiguration::extra_counterterm")
        )
        .def(
            "born_pdgs",
            &FKSConfiguration::born_pdgs,
            py::arg("splitting") = 0,
            pydoc::doc("FKSConfiguration::born_pdgs")
        )
        .def(
            "symmetry_factor",
            &FKSConfiguration::symmetry_factor,
            pydoc::doc("FKSConfiguration::symmetry_factor")
        )
        .def(
            "identical_particle_ratio",
            &FKSConfiguration::identical_particle_ratio,
            py::arg("splitting") = 0,
            pydoc::doc("FKSConfiguration::identical_particle_ratio")
        );

    py::classh<FKSCouplingOrders>(
        m, "FKSCouplingOrders", pydoc::doc("FKSCouplingOrders")
    )
        .def(
            py::init([](const std::vector<std::string>& split_orders,
                        const nested_vector2<int>& born,
                        const nested_vector2<int>& nlo,
                        const std::vector<int>& max_nlo,
                        const nested_vector3<int>& extra_born) {
                FKSCouplingOrders orders{split_orders, born, nlo, max_nlo, extra_born};
                check_fks_coupling_orders(orders, "FKSCouplingOrders");
                return orders;
            }),
            py::arg("split_orders"),
            py::arg("born"),
            py::arg("nlo"),
            py::arg("max_nlo"),
            py::arg("extra_born") = nested_vector3<int>{}
        )
        .def_readwrite(
            "split_orders",
            &FKSCouplingOrders::split_orders,
            pydoc::doc("FKSCouplingOrders::split_orders")
        )
        .def_readwrite(
            "born", &FKSCouplingOrders::born, pydoc::doc("FKSCouplingOrders::born")
        )
        .def_readwrite(
            "nlo", &FKSCouplingOrders::nlo, pydoc::doc("FKSCouplingOrders::nlo")
        )
        .def_readwrite(
            "max_nlo",
            &FKSCouplingOrders::max_nlo,
            pydoc::doc("FKSCouplingOrders::max_nlo")
        )
        .def_readwrite(
            "extra_born",
            &FKSCouplingOrders::extra_born,
            pydoc::doc("FKSCouplingOrders::extra_born")
        )
        .def(
            "born_input_count",
            &FKSCouplingOrders::born_input_count,
            pydoc::doc("FKSCouplingOrders::born_input_count")
        )
        .def(
            "extra_born_offset",
            &FKSCouplingOrders::extra_born_offset,
            py::arg("extra"),
            pydoc::doc("FKSCouplingOrders::extra_born_offset")
        )
        .def(
            "born_count",
            &FKSCouplingOrders::born_count,
            pydoc::doc("FKSCouplingOrders::born_count")
        )
        .def(
            "nlo_count",
            &FKSCouplingOrders::nlo_count,
            pydoc::doc("FKSCouplingOrders::nlo_count")
        )
        .def(
            "counterterm_order",
            &FKSCouplingOrders::counterterm_order,
            py::arg("born_index"),
            py::arg("type"),
            pydoc::doc("FKSCouplingOrders::counterterm_order")
        )
        .def(
            "extra_counterterm_order",
            &FKSCouplingOrders::extra_counterterm_order,
            py::arg("extra"),
            py::arg("index"),
            py::arg("type"),
            pydoc::doc("FKSCouplingOrders::extra_counterterm_order")
        )
        .def_static(
            "qcd",
            &FKSCouplingOrders::qcd,
            py::arg("alpha_s_power"),
            pydoc::doc("FKSCouplingOrders::qcd")
        );

    py::classh<FKSRadiation, Mapping> fks_radiation(
        m, "FKSRadiation", pydoc::doc("FKSRadiation")
    );
    add_enum<FKSRadiation::InitialMap>(
        fks_radiation,
        "InitialMap",
        {
            {"symmetric", FKSRadiation::symmetric},
            {"asymmetric", FKSRadiation::asymmetric},
        }
    );
    add_enum<FKSRadiation::XiSampling>(
        fks_radiation,
        "XiSampling",
        {
            {"quadratic", FKSRadiation::quadratic},
            {"logarithmic", FKSRadiation::logarithmic},
        }
    );
    fks_radiation
        .def(
            py::init<
                std::size_t,
                std::size_t,
                std::size_t,
                bool,
                double,
                double,
                FKSRadiation::InitialMap,
                const std::vector<double>&,
                const std::vector<std::size_t>&,
                std::size_t,
                FKSRadiation::XiSampling>(),
            py::arg("born_particle_count"),
            py::arg("i_fks"),
            py::arg("j_fks"),
            py::arg("leptonic") = false,
            py::arg("s_hat_min") = 0.,
            py::arg("emitter_mass") = 0.,
            py::arg("initial_map") = FKSRadiation::asymmetric,
            py::arg("born_masses") = std::vector<double>{},
            py::arg("resonance") = std::vector<std::size_t>{},
            py::arg("incoming") = 2,
            py::arg("xi_sampling") = FKSRadiation::quadratic,
            pydoc::doc("FKSRadiation::FKSRadiation")
        )
        .def(
            "random_dim",
            &FKSRadiation::random_dim,
            pydoc::doc("FKSRadiation::random_dim")
        )
        .def(
            "born_particle_count",
            &FKSRadiation::born_particle_count,
            pydoc::doc("FKSRadiation::born_particle_count")
        )
        .def("i_fks", &FKSRadiation::i_fks, pydoc::doc("FKSRadiation::i_fks"))
        .def("j_fks", &FKSRadiation::j_fks, pydoc::doc("FKSRadiation::j_fks"))
        .def("incoming", &FKSRadiation::incoming, pydoc::doc("FKSRadiation::incoming"))
        .def("leptonic", &FKSRadiation::leptonic, pydoc::doc("FKSRadiation::leptonic"))
        .def(
            "s_hat_min", &FKSRadiation::s_hat_min, pydoc::doc("FKSRadiation::s_hat_min")
        )
        .def(
            "emitter_mass",
            &FKSRadiation::emitter_mass,
            pydoc::doc("FKSRadiation::emitter_mass")
        )
        .def(
            "initial_map",
            &FKSRadiation::initial_map,
            pydoc::doc("FKSRadiation::initial_map")
        )
        .def(
            "xi_sampling",
            &FKSRadiation::xi_sampling,
            pydoc::doc("FKSRadiation::xi_sampling")
        )
        .def(
            "logarithmic_xi",
            &FKSRadiation::logarithmic_xi,
            pydoc::doc("FKSRadiation::logarithmic_xi")
        )
        .def(
            "initial_state",
            &FKSRadiation::initial_state,
            pydoc::doc("FKSRadiation::initial_state")
        )
        .def(
            "resonance", &FKSRadiation::resonance, pydoc::doc("FKSRadiation::resonance")
        )
        .def(
            "counter_events",
            &FKSRadiation::counter_events,
            pydoc::doc("FKSRadiation::counter_events")
        );

    py::classh<FastRamboMapping, Mapping>(
        m, "FastRamboMapping", pydoc::doc("FastRamboMapping")
    )
        .def(
            py::init<std::size_t, bool, bool>(),
            py::arg("n_particles"),
            py::arg("massless"),
            py::arg("com") = true,
            pydoc::doc("FastRamboMapping::FastRamboMapping")
        )
        .def(
            "random_dim",
            &FastRamboMapping::random_dim,
            pydoc::doc("FastRamboMapping::random_dim")
        );

    py::classh<MultiChannelMapping, Mapping>(
        m, "MultiChannelMapping", pydoc::doc("MultiChannelMapping")
    )
        .def(
            py::init<std::vector<std::shared_ptr<Mapping>>&>(),
            py::arg("mappings"),
            pydoc::doc("MultiChannelMapping::MultiChannelMapping")
        );

    auto obs = py::classh<Observable, FunctionGenerator>(
        m, "Observable", pydoc::doc("Observable")
    );
    add_enum<Observable::ObservableOption>(
        obs,
        "ObservableOption",
        {
            {"e", Observable::obs_e},
            {"px", Observable::obs_px},
            {"py", Observable::obs_py},
            {"pz", Observable::obs_pz},
            {"mass", Observable::obs_mass},
            {"pt", Observable::obs_pt},
            {"p_mag", Observable::obs_p_mag},
            {"phi", Observable::obs_phi},
            {"theta", Observable::obs_theta},
            {"y", Observable::obs_y},
            {"y_abs", Observable::obs_y_abs},
            {"eta", Observable::obs_eta},
            {"eta_abs", Observable::obs_eta_abs},
            {"delta_eta", Observable::obs_delta_eta},
            {"delta_phi", Observable::obs_delta_phi},
            {"delta_r", Observable::obs_delta_r},
            {"pair_mass", Observable::obs_pair_mass},
            {"sqrt_s", Observable::obs_sqrt_s},
            {"sfos_pair_mass", Observable::obs_sfos_pair_mass},
        },
        "obs_"
    );
    obs.def(
           py::init<
               const std::vector<int>&,
               Observable::ObservableOption,
               const nested_vector2<int>&,
               bool,
               bool,
               const std::optional<Observable::ObservableOption>&,
               const std::vector<int>&,
               bool,
               const std::string&>(),
           py::arg("pids"),
           py::arg("observable"),
           py::arg("select_pids"),
           py::arg("sum_momenta") = false,
           py::arg("sum_observable") = false,
           py::arg("order_observable") = std::nullopt,
           py::arg("order_indices") = std::vector<int>{},
           py::arg("ignore_incoming") = true,
           py::arg("name") = "",
           pydoc::doc("Observable::Observable")
    )
        .def_readonly_static("jet_pids", &Observable::jet_pids)
        .def_readonly_static("bottom_pids", &Observable::bottom_pids)
        .def_readonly_static("lepton_pids", &Observable::lepton_pids)
        .def_readonly_static("missing_pids", &Observable::missing_pids)
        .def_readonly_static("photon_pids", &Observable::photon_pids);

    py::classh<CustomFunction, FunctionGenerator> custom_function(
        m, "CustomFunction", pydoc::doc("CustomFunction")
    );
    add_enum<CustomFunction::CustomFunctionType>(
        custom_function,
        "CustomFunctionType",
        {
            {"cut", CustomFunction::cut},
            {"scale", CustomFunction::scale},
            {"bias", CustomFunction::bias},
        }
    );
    custom_function
        .def(
            py::init<
                std::size_t,
                CustomFunction::CustomFunctionType,
                std::size_t,
                const nested_vector2<me_int_t>&>(),
            py::arg("function_index"),
            py::arg("type"),
            py::arg("particle_count"),
            py::arg("pdg_id_options") = nested_vector2<me_int_t>{},
            pydoc::doc("CustomFunction::CustomFunction")
        )
        .def(
            py::init<
                const MatrixElementApi&,
                CustomFunction::CustomFunctionType,
                std::size_t,
                const nested_vector2<me_int_t>&>(),
            py::arg("function_api"),
            py::arg("type"),
            py::arg("particle_count"),
            py::arg("pdg_id_options") = nested_vector2<me_int_t>{},
            pydoc::doc("CustomFunction::CustomFunction#2")
        )
        .def(
            "function_index",
            &CustomFunction::function_index,
            pydoc::doc("CustomFunction::function_index")
        )
        .def("type", &CustomFunction::type, pydoc::doc("CustomFunction::type"))
        .def(
            "dynamic_pdg_ids",
            &CustomFunction::dynamic_pdg_ids,
            pydoc::doc("CustomFunction::dynamic_pdg_ids")
        );
    py::classh<CustomPdf>(m, "CustomPdf", pydoc::doc("CustomPdf"))
        .def(
            py::init<std::size_t>(),
            py::arg("function_index"),
            pydoc::doc("CustomPdf::CustomPdf")
        )
        .def(
            py::init<const MatrixElementApi&>(),
            py::arg("function_api"),
            pydoc::doc("CustomPdf::CustomPdf#2")
        )
        .def_readonly(
            "function_index",
            &CustomPdf::function_index,
            pydoc::doc("CustomPdf::function_index")
        );

    auto merging_scale = py::classh<MergingScale, FunctionGenerator>(
        m, "MergingScale", pydoc::doc("MergingScale")
    );
    add_enum<MergingScale::Measure>(
        merging_scale,
        "Measure",
        {
            {"kt_durham", MergingScale::kt_durham},
            {"pt_lund", MergingScale::pt_lund},
        }
    );
    merging_scale
        .def(
            py::init<
                MergingScale::Measure,
                const std::vector<int>&,
                const std::vector<bool>&,
                double,
                bool,
                bool,
                int>(),
            py::arg("measure"),
            py::arg("pdg_ids"),
            py::arg("merging_legs"),
            py::arg("d_parameter") = 0.4,
            py::arg("hadronic1") = true,
            py::arg("hadronic2") = true,
            py::arg("max_jet_flavor") = 4,
            pydoc::doc("MergingScale::MergingScale")
        )
        .def("measure", &MergingScale::measure, pydoc::doc("MergingScale::measure"))
        .def("active", &MergingScale::active, pydoc::doc("MergingScale::active"))
        .def(
            "merging_leg_indices",
            &MergingScale::merging_leg_indices,
            pydoc::doc("MergingScale::merging_leg_indices")
        )
        .def(
            "bounds_pt", &MergingScale::bounds_pt, pydoc::doc("MergingScale::bounds_pt")
        );

    auto cuts = py::classh<Cuts, FunctionGenerator>(m, "Cuts", pydoc::doc("Cuts"));
    add_enum<Cuts::CutMode>(
        cuts,
        "CutMode",
        {
            {"any", Cuts::any},
            {"all", Cuts::all},
        }
    );
    py::classh<Cuts::CutItem>(m, "CutItem", pydoc::doc("Cuts::CutItem"))
        .def(
            py::init<Observable, double, double, Cuts::CutMode>(),
            py::arg("observable"),
            py::arg("min") = -std::numeric_limits<double>::infinity(),
            py::arg("max") = std::numeric_limits<double>::infinity(),
            py::arg("mode") = Cuts::CutMode::all
        )
        .def_readonly(
            "observable",
            &Cuts::CutItem::observable,
            pydoc::doc("Cuts::CutItem::observable")
        )
        .def_readonly("min", &Cuts::CutItem::min, pydoc::doc("Cuts::CutItem::min"))
        .def_readonly("max", &Cuts::CutItem::max, pydoc::doc("Cuts::CutItem::max"))
        .def_readonly("mode", &Cuts::CutItem::mode, pydoc::doc("Cuts::CutItem::mode"));
    // Registered before the methods that return it, so that their signatures show
    // the Python type name.
    py::classh<Cuts::MergingCut>(m, "MergingCut", pydoc::doc("Cuts::MergingCut"))
        .def(py::init<MergingScale, double>(), py::arg("scale"), py::arg("min"))
        .def_readonly(
            "scale", &Cuts::MergingCut::scale, pydoc::doc("Cuts::MergingCut::scale")
        )
        .def_readonly(
            "min", &Cuts::MergingCut::min, pydoc::doc("Cuts::MergingCut::min")
        );
    py::classh<Cuts::PairMassAny>(cuts, "PairMassAny", pydoc::doc("Cuts::PairMassAny"))
        .def_readonly(
            "pairs", &Cuts::PairMassAny::pairs, pydoc::doc("Cuts::PairMassAny::pairs")
        )
        .def_readonly(
            "min", &Cuts::PairMassAny::min, pydoc::doc("Cuts::PairMassAny::min")
        );
    cuts.def(
            py::init<
                const std::vector<Cuts::CutItem>&,
                const std::optional<CustomFunction>&,
                const std::optional<Cuts::MergingCut>&>(),
            py::arg("cut_data"),
            py::arg("custom_cut") = std::nullopt,
            py::arg("merging_cut") = std::nullopt,
            pydoc::doc("Cuts::Cuts")
    )
        .def(
            py::init<
                std::size_t,
                const std::optional<CustomFunction>&,
                const std::optional<Cuts::MergingCut>&>(),
            py::arg("particle_count"),
            py::arg("custom_cut") = std::nullopt,
            py::arg("merging_cut") = std::nullopt,
            pydoc::doc("Cuts::Cuts#2")
        )
        .def("empty", &Cuts::empty, pydoc::doc("Cuts::empty"))
        .def("merging_cut", &Cuts::merging_cut, pydoc::doc("Cuts::merging_cut"))
        .def("sqrt_s_min", &Cuts::sqrt_s_min, pydoc::doc("Cuts::sqrt_s_min"))
        .def(
            "only_sqrt_s_min",
            &Cuts::only_sqrt_s_min,
            pydoc::doc("Cuts::only_sqrt_s_min")
        )
        .def("eta_max", &Cuts::eta_max, pydoc::doc("Cuts::eta_max"))
        .def("pt_min", &Cuts::pt_min, pydoc::doc("Cuts::pt_min"))
        .def("m_inv_min", &Cuts::m_inv_min, pydoc::doc("Cuts::m_inv_min"))
        .def("dr_min", &Cuts::dr_min, pydoc::doc("Cuts::dr_min"))
        .def(
            "pair_mass_any_min",
            &Cuts::pair_mass_any_min,
            pydoc::doc("Cuts::pair_mass_any_min")
        );

    py::classh<ObservableHistograms::HistItem>(
        m, "HistItem", pydoc::doc("ObservableHistograms::HistItem")
    )
        .def(
            py::init<Observable, double, double, std::size_t>(),
            py::arg("observable"),
            py::arg("min"),
            py::arg("max"),
            py::arg("bin_count")
        )
        .def_readonly(
            "observable",
            &ObservableHistograms::HistItem::observable,
            pydoc::doc("ObservableHistograms::HistItem::observable")
        )
        .def_readonly(
            "min",
            &ObservableHistograms::HistItem::min,
            pydoc::doc("ObservableHistograms::HistItem::min")
        )
        .def_readonly(
            "max",
            &ObservableHistograms::HistItem::max,
            pydoc::doc("ObservableHistograms::HistItem::max")
        )
        .def_readonly(
            "bin_count",
            &ObservableHistograms::HistItem::bin_count,
            pydoc::doc("ObservableHistograms::HistItem::bin_count")
        );
    py::classh<ObservableValues, FunctionGenerator>(
        m, "ObservableValues", pydoc::doc("ObservableValues")
    )
        .def(
            py::init<const std::vector<Observable>&>(),
            py::arg("observables"),
            pydoc::doc("ObservableValues::ObservableValues")
        )
        .def_property_readonly(
            "observables",
            &ObservableValues::observables,
            pydoc::doc("ObservableValues::observables")
        );
    py::classh<ObservableHistograms, FunctionGenerator>(
        m, "ObservableHistograms", pydoc::doc("ObservableHistograms")
    )
        .def(
            py::init<const std::vector<ObservableHistograms::HistItem>&>(),
            py::arg("observables"),
            pydoc::doc("ObservableHistograms::ObservableHistograms")
        )
        .def(
            "observables",
            &ObservableHistograms::observables,
            pydoc::doc("ObservableHistograms::observables")
        );

    auto line_ref =
        py::classh<Diagram::LineRef>(m, "LineRef", pydoc::doc("Diagram::LineRef"));
    add_enum<Diagram::LineType>(
        line_ref,
        "LineType",
        {
            {"incoming", Diagram::incoming},
            {"outgoing", Diagram::outgoing},
            {"propagator", Diagram::propagator},
        }
    );
    line_ref
        .def(
            py::init<Diagram::LineType, std::size_t>(),
            py::arg("type"),
            py::arg("index"),
            pydoc::doc("Diagram::LineRef::LineRef")
        )
        .def(
            py::init<std::string>(),
            py::arg("str"),
            pydoc::doc("Diagram::LineRef::LineRef#2")
        )
        .def("type", &Diagram::LineRef::type, pydoc::doc("Diagram::LineRef::type"))
        .def("index", &Diagram::LineRef::index, pydoc::doc("Diagram::LineRef::index"))
        .def("__repr__", &to_string<Diagram::LineRef>);
    py::implicitly_convertible<std::string, Diagram::LineRef>();
    py::classh<Diagram>(m, "Diagram", pydoc::doc("Diagram"))
        .def(
            py::init<
                std::vector<double>&,
                std::vector<double>&,
                std::vector<Propagator>&,
                std::vector<Diagram::Vertex>&>(),
            py::arg("incoming_masses"),
            py::arg("outgoing_masses"),
            py::arg("propagators"),
            py::arg("vertices"),
            pydoc::doc("Diagram::Diagram")
        )
        .def_property_readonly(
            "incoming_masses",
            &Diagram::incoming_masses,
            pydoc::doc("Diagram::incoming_masses")
        )
        .def_property_readonly(
            "outgoing_masses",
            &Diagram::outgoing_masses,
            pydoc::doc("Diagram::outgoing_masses")
        )
        .def_property_readonly(
            "propagators", &Diagram::propagators, pydoc::doc("Diagram::propagators")
        )
        .def_property_readonly(
            "vertices", &Diagram::vertices, pydoc::doc("Diagram::vertices")
        )
        .def_property_readonly(
            "incoming_vertices",
            &Diagram::incoming_vertices,
            pydoc::doc("Diagram::incoming_vertices")
        )
        .def_property_readonly(
            "outgoing_vertices",
            &Diagram::outgoing_vertices,
            pydoc::doc("Diagram::outgoing_vertices")
        )
        .def_property_readonly(
            "propagator_vertices",
            &Diagram::propagator_vertices,
            pydoc::doc("Diagram::propagator_vertices")
        );
    py::classh<Topology::Decay>(m, "Decay", pydoc::doc("Topology::Decay"))
        .def_readonly(
            "index", &Topology::Decay::index, pydoc::doc("Topology::Decay::index")
        )
        .def_readonly(
            "parent_index",
            &Topology::Decay::parent_index,
            pydoc::doc("Topology::Decay::parent_index")
        )
        .def_readonly(
            "child_indices",
            &Topology::Decay::child_indices,
            pydoc::doc("Topology::Decay::child_indices")
        )
        .def_readonly(
            "mass", &Topology::Decay::mass, pydoc::doc("Topology::Decay::mass")
        )
        .def_readonly(
            "width", &Topology::Decay::width, pydoc::doc("Topology::Decay::width")
        )
        .def_readonly(
            "e_min", &Topology::Decay::e_min, pydoc::doc("Topology::Decay::e_min")
        )
        .def_readonly(
            "e_max", &Topology::Decay::e_max, pydoc::doc("Topology::Decay::e_max")
        )
        .def_readonly(
            "pdg_id", &Topology::Decay::pdg_id, pydoc::doc("Topology::Decay::pdg_id")
        )
        .def_readonly(
            "on_shell",
            &Topology::Decay::on_shell,
            pydoc::doc("Topology::Decay::on_shell")
        )
        .def_readonly(
            "on_shell_boundary",
            &Topology::Decay::on_shell_boundary,
            pydoc::doc("Topology::Decay::on_shell_boundary")
        );
    auto& topology =
        py::classh<Topology>(m, "Topology", pydoc::doc("Topology"))
            .def(
                py::init<const Diagram&>(),
                py::arg("diagram"),
                pydoc::doc("Topology::Topology")
            )
            .def_static(
                "topologies",
                &Topology::topologies,
                py::arg("diagram"),
                pydoc::doc("Topology::topologies")
            )
            .def_property_readonly(
                "t_propagator_count",
                &Topology::t_propagator_count,
                pydoc::doc("Topology::t_propagator_count")
            )
            .def_property_readonly(
                "t_integration_order",
                &Topology::t_integration_order,
                pydoc::doc("Topology::t_integration_order")
            )
            .def_property_readonly(
                "t_propagator_masses",
                &Topology::t_propagator_masses,
                pydoc::doc("Topology::t_propagator_masses")
            )
            .def_property_readonly(
                "t_propagator_widths",
                &Topology::t_propagator_widths,
                pydoc::doc("Topology::t_propagator_widths")
            )
            .def_property_readonly(
                "decays", &Topology::decays, pydoc::doc("Topology::decays")
            )
            .def_property_readonly(
                "decay_integration_order",
                &Topology::decay_integration_order,
                pydoc::doc("Topology::decay_integration_order")
            )
            .def_property_readonly(
                "outgoing_indices",
                &Topology::outgoing_indices,
                pydoc::doc("Topology::outgoing_indices")
            )
            .def_property_readonly(
                "incoming_masses",
                &Topology::incoming_masses,
                pydoc::doc("Topology::incoming_masses")
            )
            .def_property_readonly(
                "outgoing_masses",
                &Topology::outgoing_masses,
                pydoc::doc("Topology::outgoing_masses")
            )
            .def(
                "propagator_momentum_terms",
                &Topology::propagator_momentum_terms,
                py::arg("only_decays") = false,
                pydoc::doc("Topology::propagator_momentum_terms")
            )
            .def("__str__", &Topology::to_string);
    py::classh<PhaseSpaceMapping, Mapping> psmap(
        m, "PhaseSpaceMapping", pydoc::doc("PhaseSpaceMapping")
    );
    add_enum<PhaseSpaceMapping::TChannelMode>(
        psmap,
        "TChannelMode",
        {
            {"propagator", PhaseSpaceMapping::propagator},
            {"rambo", PhaseSpaceMapping::rambo},
            {"chili", PhaseSpaceMapping::chili},
            {"color_ordered", PhaseSpaceMapping::color_ordered},
        }
    );
    psmap
        .def(
            py::init<
                const Topology&,
                double,
                bool,
                double,
                PhaseSpaceMapping::TChannelMode,
                const std::optional<Cuts>&,
                const nested_vector2<std::size_t>&,
                const std::optional<ColorOrderedMapping::Options>&,
                double,
                bool,
                std::optional<double>,
                double,
                bool,
                bool,
                std::optional<double>>(),
            py::arg("topology"),
            py::arg("cm_energy"),
            py::arg("leptonic") = false,
            py::arg("invariant_power") = 0.8,
            py::arg("t_channel_mode") = PhaseSpaceMapping::propagator,
            py::arg("cuts") = std::nullopt,
            py::arg("permutations") = nested_vector2<std::size_t>{},
            py::arg("color_ordered") = std::nullopt,
            py::arg("beam_rapidity") = 0.,
            py::arg("mirror_beams") = false,
            py::arg("s_hat_power") = std::nullopt,
            py::arg("lepton_sampling_power") = 0.,
            py::arg("sqrt_s_hat_min_condition") = false,
            py::arg("sqrt_s_hat_condition") = false,
            py::arg("s_hat_shift") = std::nullopt,
            pydoc::doc("PhaseSpaceMapping::PhaseSpaceMapping")
        )
        .def(
            py::init<
                const std::vector<double>&,
                double,
                bool,
                double,
                PhaseSpaceMapping::TChannelMode,
                std::optional<Cuts>,
                const std::optional<ColorOrderedMapping::Options>&,
                double,
                bool,
                std::optional<double>,
                double,
                bool,
                bool,
                std::optional<double>>(),
            py::arg("external_masses"),
            py::arg("cm_energy"),
            py::arg("leptonic") = false,
            py::arg("invariant_power") = 0.8,
            py::arg("mode") = PhaseSpaceMapping::rambo,
            py::arg("cuts") = std::nullopt,
            py::arg("color_ordered") = std::nullopt,
            py::arg("beam_rapidity") = 0.,
            py::arg("mirror_beams") = false,
            py::arg("s_hat_power") = std::nullopt,
            py::arg("lepton_sampling_power") = 0.,
            py::arg("sqrt_s_hat_min_condition") = false,
            py::arg("sqrt_s_hat_condition") = false,
            py::arg("s_hat_shift") = std::nullopt,
            pydoc::doc("PhaseSpaceMapping::PhaseSpaceMapping#2")
        )
        .def(
            "random_dim",
            &PhaseSpaceMapping::random_dim,
            pydoc::doc("PhaseSpaceMapping::random_dim")
        )
        .def(
            "discrete_dim",
            &PhaseSpaceMapping::discrete_dim,
            pydoc::doc("PhaseSpaceMapping::discrete_dim")
        )
        .def(
            "particle_count",
            &PhaseSpaceMapping::particle_count,
            pydoc::doc("PhaseSpaceMapping::particle_count")
        )
        .def(
            "channel_count",
            &PhaseSpaceMapping::channel_count,
            pydoc::doc("PhaseSpaceMapping::channel_count")
        )
        .def(
            "beam_rapidity",
            &PhaseSpaceMapping::beam_rapidity,
            pydoc::doc("PhaseSpaceMapping::beam_rapidity")
        )
        .def(
            "mirror_beams",
            &PhaseSpaceMapping::mirror_beams,
            pydoc::doc("PhaseSpaceMapping::mirror_beams")
        )
        .def(
            "sqrt_s_hat_min_condition",
            &PhaseSpaceMapping::sqrt_s_hat_min_condition,
            pydoc::doc("PhaseSpaceMapping::sqrt_s_hat_min_condition")
        )
        .def(
            "sqrt_s_hat_condition",
            &PhaseSpaceMapping::sqrt_s_hat_condition,
            pydoc::doc("PhaseSpaceMapping::sqrt_s_hat_condition")
        )
        .def("cuts", &PhaseSpaceMapping::cuts, pydoc::doc("PhaseSpaceMapping::cuts"))
        .def("empty", &PhaseSpaceMapping::empty, pydoc::doc("PhaseSpaceMapping::empty"))
        .def(
            "leptonic",
            &PhaseSpaceMapping::leptonic,
            pydoc::doc("PhaseSpaceMapping::leptonic")
        )
        .def(
            "is_decay",
            &PhaseSpaceMapping::is_decay,
            pydoc::doc("PhaseSpaceMapping::is_decay")
        )
        .def(
            "external_masses",
            &PhaseSpaceMapping::external_masses,
            pydoc::doc("PhaseSpaceMapping::external_masses")
        );

    py::classh<FKSMapping, Mapping>(m, "FKSMapping", pydoc::doc("FKSMapping"))
        .def(
            py::init<
                const PhaseSpaceMapping&,
                std::size_t,
                std::size_t,
                double,
                FKSRadiation::InitialMap,
                const std::vector<std::size_t>&,
                FKSRadiation::XiSampling>(),
            py::arg("born"),
            py::arg("i_fks"),
            py::arg("j_fks"),
            py::arg("s_hat_min") = 0.,
            py::arg("initial_map") = FKSRadiation::asymmetric,
            py::arg("resonance") = std::vector<std::size_t>{},
            py::arg("xi_sampling") = FKSRadiation::quadratic,
            pydoc::doc("FKSMapping::FKSMapping")
        )
        .def(
            "random_dim", &FKSMapping::random_dim, pydoc::doc("FKSMapping::random_dim")
        )
        .def(
            "particle_count",
            &FKSMapping::particle_count,
            pydoc::doc("FKSMapping::particle_count")
        )
        .def("i_fks", &FKSMapping::i_fks, pydoc::doc("FKSMapping::i_fks"))
        .def("j_fks", &FKSMapping::j_fks, pydoc::doc("FKSMapping::j_fks"))
        .def("born", &FKSMapping::born, pydoc::doc("FKSMapping::born"))
        .def("radiation", &FKSMapping::radiation, pydoc::doc("FKSMapping::radiation"))
        .def(
            "counter_event_types",
            &FKSMapping::counter_event_types,
            pydoc::doc("FKSMapping::counter_event_types")
        );

    py::classh<CSMapping, Mapping> cs_mapping(m, "CSMapping", pydoc::doc("CSMapping"));
    add_enum<CSMapping::Family>(
        cs_mapping,
        "Family",
        {
            {"final_final", CSMapping::final_final},
            {"final_initial", CSMapping::final_initial},
            {"initial_final", CSMapping::initial_final},
            {"initial_initial", CSMapping::initial_initial},
            {"final_decay", CSMapping::final_decay},
        }
    );
    cs_mapping
        .def(
            py::init<
                const PhaseSpaceMapping&,
                std::size_t,
                std::size_t,
                std::size_t,
                double>(),
            py::arg("born"),
            py::arg("emitted"),
            py::arg("emitter"),
            py::arg("spectator"),
            py::arg("cutoff") = 0.,
            pydoc::doc("CSMapping::CSMapping")
        )
        .def("random_dim", &CSMapping::random_dim, pydoc::doc("CSMapping::random_dim"))
        .def(
            "particle_count",
            &CSMapping::particle_count,
            pydoc::doc("CSMapping::particle_count")
        )
        .def("emitted", &CSMapping::emitted, pydoc::doc("CSMapping::emitted"))
        .def("emitter", &CSMapping::emitter, pydoc::doc("CSMapping::emitter"))
        .def("spectator", &CSMapping::spectator, pydoc::doc("CSMapping::spectator"))
        .def("family", &CSMapping::family, pydoc::doc("CSMapping::family"))
        .def("cutoff", &CSMapping::cutoff, pydoc::doc("CSMapping::cutoff"))
        .def("born", &CSMapping::born, pydoc::doc("CSMapping::born"))
        .def(
            "real_masses", &CSMapping::real_masses, pydoc::doc("CSMapping::real_masses")
        );

    py::classh<CSDipoles, FunctionGenerator>(m, "CSDipoles", pydoc::doc("CSDipoles"))
        .def(
            py::init<
                const std::vector<CSMapping>&,
                const std::vector<std::string>&,
                const std::vector<double>&,
                double,
                double,
                double,
                double,
                double>(),
            py::arg("mappings"),
            py::arg("kernels"),
            py::arg("symmetry"),
            py::arg("alpha_ff") = 1.,
            py::arg("alpha_fi") = 1.,
            py::arg("alpha_if") = 1.,
            py::arg("alpha_ii") = 1.,
            py::arg("kappa") = 2. / 3.,
            pydoc::doc("CSDipoles::CSDipoles")
        )
        .def(
            "dipole_count",
            &CSDipoles::dipole_count,
            pydoc::doc("CSDipoles::dipole_count")
        )
        .def("mappings", &CSDipoles::mappings, pydoc::doc("CSDipoles::mappings"));

    py::classh<CSInsertion, FunctionGenerator>(
        m, "CSInsertion", pydoc::doc("CSInsertion")
    )
        .def(
            py::init<
                const std::vector<int>&,
                const std::vector<double>&,
                std::size_t,
                double,
                double,
                double,
                std::size_t,
                bool,
                double>(),
            py::arg("pdgs"),
            py::arg("masses"),
            py::arg("born_orders") = 1,
            py::arg("kappa") = 2. / 3.,
            py::arg("alpha_ff") = 1.,
            py::arg("n_f") = 5.,
            py::arg("incoming") = 2,
            py::arg("qed") = false,
            py::arg("n_l") = 0.,
            pydoc::doc("CSInsertion::CSInsertion")
        )
        .def(
            "particle_count",
            &CSInsertion::particle_count,
            pydoc::doc("CSInsertion::particle_count")
        )
        .def(
            "born_order_count",
            &CSInsertion::born_order_count,
            pydoc::doc("CSInsertion::born_order_count")
        )
        .def("qed", &CSInsertion::qed, pydoc::doc("CSInsertion::qed"));

    py::classh<CSCollinear, FunctionGenerator>(
        m, "CSCollinear", pydoc::doc("CSCollinear")
    )
        .def(
            py::init<
                const std::vector<int>&,
                const std::vector<double>&,
                std::size_t,
                double,
                double,
                double,
                double,
                bool,
                double>(),
            py::arg("pdgs"),
            py::arg("masses"),
            py::arg("born_orders") = 1,
            py::arg("alpha_fi") = 1.,
            py::arg("alpha_if") = 1.,
            py::arg("alpha_ii") = 1.,
            py::arg("n_f") = 5.,
            py::arg("qed") = false,
            py::arg("n_l") = 0.,
            pydoc::doc("CSCollinear::CSCollinear")
        )
        .def(
            "particle_count",
            &CSCollinear::particle_count,
            pydoc::doc("CSCollinear::particle_count")
        )
        .def(
            "born_order_count",
            &CSCollinear::born_order_count,
            pydoc::doc("CSCollinear::born_order_count")
        )
        .def("qed", &CSCollinear::qed, pydoc::doc("CSCollinear::qed"));

    m.def(
        "fks_sqrt_s_hat_min",
        &fks_sqrt_s_hat_min,
        py::arg("cuts"),
        py::arg("outgoing_masses"),
        pydoc::doc("fks_sqrt_s_hat_min")
    );

    py::classh<FKSConfigurationMapping, Mapping>(
        m, "FKSConfigurationMapping", pydoc::doc("FKSConfigurationMapping")
    )
        .def(
            py::init<
                const PhaseSpaceMapping&,
                const std::vector<FKSConfigurationMapping::Configuration>&,
                double,
                double,
                const std::optional<LeptonLuminosity>&,
                FKSRadiation::InitialMap,
                const nested_vector3<std::size_t>&,
                FKSRadiation::XiSampling>(),
            py::arg("born"),
            py::arg("configurations"),
            py::arg("s_hat_min") = 0.,
            py::arg("sqrt_s_hat_floor") = 0.,
            py::arg("luminosity") = std::nullopt,
            py::arg("initial_map") = FKSRadiation::asymmetric,
            py::arg("resonances") = nested_vector3<std::size_t>{},
            py::arg("xi_sampling") = FKSRadiation::quadratic,
            pydoc::doc("FKSConfigurationMapping::FKSConfigurationMapping")
        )
        .def(
            py::init<
                const PhaseSpaceMapping&,
                const std::vector<FKSConfiguration>&,
                double,
                double,
                const std::optional<LeptonLuminosity>&,
                FKSRadiation::InitialMap,
                const nested_vector3<std::size_t>&,
                FKSRadiation::XiSampling>(),
            py::arg("born"),
            py::arg("configurations"),
            py::arg("s_hat_min") = 0.,
            py::arg("sqrt_s_hat_floor") = 0.,
            py::arg("luminosity") = std::nullopt,
            py::arg("initial_map") = FKSRadiation::asymmetric,
            py::arg("resonances") = nested_vector3<std::size_t>{},
            py::arg("xi_sampling") = FKSRadiation::quadratic
        )
        .def(
            "luminosity",
            &FKSConfigurationMapping::luminosity,
            pydoc::doc("FKSConfigurationMapping::luminosity")
        )
        .def(
            "initial_map",
            &FKSConfigurationMapping::initial_map,
            pydoc::doc("FKSConfigurationMapping::initial_map")
        )
        .def(
            "xi_sampling",
            &FKSConfigurationMapping::xi_sampling,
            pydoc::doc("FKSConfigurationMapping::xi_sampling")
        )
        .def(
            "resonances",
            &FKSConfigurationMapping::resonances,
            pydoc::doc("FKSConfigurationMapping::resonances")
        )
        .def(
            "born",
            &FKSConfigurationMapping::born,
            pydoc::doc("FKSConfigurationMapping::born")
        )
        .def(
            "configurations",
            &FKSConfigurationMapping::configurations,
            pydoc::doc("FKSConfigurationMapping::configurations")
        )
        .def(
            "s_hat_min",
            &FKSConfigurationMapping::s_hat_min,
            pydoc::doc("FKSConfigurationMapping::s_hat_min")
        )
        .def(
            "sqrt_s_hat_floor",
            &FKSConfigurationMapping::sqrt_s_hat_floor,
            pydoc::doc("FKSConfigurationMapping::sqrt_s_hat_floor")
        )
        .def(
            "random_dim",
            &FKSConfigurationMapping::random_dim,
            pydoc::doc("FKSConfigurationMapping::random_dim")
        )
        .def(
            "particle_count",
            &FKSConfigurationMapping::particle_count,
            pydoc::doc("FKSConfigurationMapping::particle_count")
        )
        .def(
            "counter_event_types",
            &FKSConfigurationMapping::counter_event_types,
            pydoc::doc("FKSConfigurationMapping::counter_event_types")
        );

    py::classh<FKSKinematics, FunctionGenerator>(
        m, "FKSKinematics", pydoc::doc("FKSKinematics")
    )
        .def(
            py::init([](const FKSMapping& mapping) { return FKSKinematics(mapping); }),
            py::arg("mapping"),
            pydoc::doc("FKSKinematics::FKSKinematics")
        )
        .def(
            py::init([](const FKSConfigurationMapping& mapping) {
                return FKSKinematics(mapping);
            }),
            py::arg("mapping")
        )
        .def(
            "mapping",
            [](const FKSKinematics& kinematics) {
                return std::visit(
                    [](const auto& mapping) { return py::cast(mapping); },
                    kinematics.mapping()
                );
            },
            pydoc::doc("FKSKinematics::mapping")
        );

    py::classh<FKSEikonals, FunctionGenerator>(
        m, "FKSEikonals", pydoc::doc("FKSEikonals")
    )
        .def(
            py::init<const std::vector<FKSConfiguration>&, bool>(),
            py::arg("configurations"),
            py::arg("resonance") = false,
            pydoc::doc("FKSEikonals::FKSEikonals")
        )
        .def(
            "configuration_count",
            &FKSEikonals::configuration_count,
            pydoc::doc("FKSEikonals::configuration_count")
        )
        .def(
            "particle_count",
            &FKSEikonals::particle_count,
            pydoc::doc("FKSEikonals::particle_count")
        )
        .def(
            "max_pair_count",
            &FKSEikonals::max_pair_count,
            pydoc::doc("FKSEikonals::max_pair_count")
        )
        .def(
            "pairs",
            &FKSEikonals::pairs,
            py::arg("index"),
            pydoc::doc("FKSEikonals::pairs")
        )
        .def(
            "born_pairs",
            &FKSEikonals::born_pairs,
            py::arg("index"),
            pydoc::doc("FKSEikonals::born_pairs")
        );

    py::classh<FKSSplittingKernels, FunctionGenerator>(
        m, "FKSSplittingKernels", pydoc::doc("FKSSplittingKernels")
    )
        .def(
            py::init<const std::vector<FKSConfiguration>&, bool>(),
            py::arg("configurations"),
            py::arg("resonance") = false,
            pydoc::doc("FKSSplittingKernels::FKSSplittingKernels")
        )
        .def(
            "configuration_count",
            &FKSSplittingKernels::configuration_count,
            pydoc::doc("FKSSplittingKernels::configuration_count")
        )
        .def(
            "particle_count",
            &FKSSplittingKernels::particle_count,
            pydoc::doc("FKSSplittingKernels::particle_count")
        )
        .def(
            "splitting_kind",
            &FKSSplittingKernels::splitting_kind,
            py::arg("index"),
            pydoc::doc("FKSSplittingKernels::splitting_kind")
        )
        .def(
            "factors",
            &FKSSplittingKernels::factors,
            py::arg("index"),
            pydoc::doc("FKSSplittingKernels::factors")
        );

    py::classh<FKSLimits, FunctionGenerator>(m, "FKSLimits", pydoc::doc("FKSLimits"))
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const FKSCouplingOrders&,
                bool,
                bool>(),
            py::arg("configurations"),
            py::arg("orders"),
            py::arg("collinear_born") = false,
            py::arg("resonance") = false,
            pydoc::doc("FKSLimits::FKSLimits")
        )
        .def(
            "collinear_born",
            &FKSLimits::collinear_born,
            pydoc::doc("FKSLimits::collinear_born")
        )
        .def("resonance", &FKSLimits::resonance, pydoc::doc("FKSLimits::resonance"))
        .def(
            "configuration_count",
            &FKSLimits::configuration_count,
            pydoc::doc("FKSLimits::configuration_count")
        )
        .def(
            "particle_count",
            &FKSLimits::particle_count,
            pydoc::doc("FKSLimits::particle_count")
        )
        .def(
            "born_order_count",
            &FKSLimits::born_order_count,
            pydoc::doc("FKSLimits::born_order_count")
        )
        .def(
            "born_input_count",
            &FKSLimits::born_input_count,
            pydoc::doc("FKSLimits::born_input_count")
        )
        .def(
            "nlo_order_count",
            &FKSLimits::nlo_order_count,
            pydoc::doc("FKSLimits::nlo_order_count")
        )
        .def("soft", &FKSLimits::soft, py::arg("index"), pydoc::doc("FKSLimits::soft"))
        .def("qed", &FKSLimits::qed, py::arg("index"), pydoc::doc("FKSLimits::qed"))
        .def(
            "coupling",
            &FKSLimits::coupling,
            py::arg("index"),
            py::arg("splitting") = 0,
            pydoc::doc("FKSLimits::coupling")
        )
        .def(
            "born_index",
            &FKSLimits::born_index,
            py::arg("index"),
            py::arg("splitting") = 0,
            pydoc::doc("FKSLimits::born_index")
        )
        .def(
            "collinear",
            &FKSLimits::collinear,
            py::arg("index"),
            pydoc::doc("FKSLimits::collinear")
        )
        .def("eikonals", &FKSLimits::eikonals, pydoc::doc("FKSLimits::eikonals"))
        .def(
            "splitting_kernels",
            &FKSLimits::splitting_kernels,
            pydoc::doc("FKSLimits::splitting_kernels")
        );

    py::classh<FKSPrefactors, FunctionGenerator>(
        m, "FKSPrefactors", pydoc::doc("FKSPrefactors")
    )
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                double,
                double,
                double,
                double,
                double,
                bool>(),
            py::arg("configurations"),
            py::arg("xicut") = 0.5,
            py::arg("xi_s_cut") = 0.5,
            py::arg("delta_o") = 1.,
            py::arg("delta_i") = 1.,
            py::arg("delta_s") = 1.,
            py::arg("resonance") = false,
            pydoc::doc("FKSPrefactors::FKSPrefactors")
        )
        .def(
            "configuration_count",
            &FKSPrefactors::configuration_count,
            pydoc::doc("FKSPrefactors::configuration_count")
        )
        .def(
            "particle_count",
            &FKSPrefactors::particle_count,
            pydoc::doc("FKSPrefactors::particle_count")
        );

    py::classh<FKSSectorFunction, FunctionGenerator>(
        m, "FKSSectorFunction", pydoc::doc("FKSSectorFunction")
    )
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                double,
                double,
                bool,
                bool,
                double,
                double>(),
            py::arg("configurations"),
            py::arg("fks_a") = 1.5,
            py::arg("fks_b") = 1.5,
            py::arg("use_energy") = true,
            py::arg("use_beta") = true,
            py::arg("h_damp_one") = 0.01,
            py::arg("h_damp_power") = 1.,
            pydoc::doc("FKSSectorFunction::FKSSectorFunction")
        )
        .def(
            "configuration_count",
            &FKSSectorFunction::configuration_count,
            pydoc::doc("FKSSectorFunction::configuration_count")
        )
        .def(
            "particle_count",
            &FKSSectorFunction::particle_count,
            pydoc::doc("FKSSectorFunction::particle_count")
        )
        .def(
            "pairs",
            &FKSSectorFunction::pairs,
            py::arg("index"),
            pydoc::doc("FKSSectorFunction::pairs")
        );

    py::classh<FKSSubtraction, FunctionGenerator> fks_subtraction(
        m, "FKSSubtraction", pydoc::doc("FKSSubtraction")
    );
    add_enum<FKSSubtraction::PdfScheme>(
        fks_subtraction,
        "PdfScheme",
        {
            {"msbar", FKSSubtraction::msbar},
            {"dis", FKSSubtraction::dis},
            {"eta", FKSSubtraction::eta},
            {"beta", FKSSubtraction::beta},
            {"mixed", FKSSubtraction::mixed},
            {"nobeta", FKSSubtraction::nobeta},
            {"delta", FKSSubtraction::delta},
            {"upc", FKSSubtraction::upc},
        }
    );
    fks_subtraction
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const FKSCouplingOrders&,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                bool,
                bool,
                double,
                double,
                double,
                FKSSubtraction::PdfScheme,
                double,
                const std::vector<double>&,
                bool,
                bool,
                bool>(),
            py::arg("configurations"),
            py::arg("orders"),
            py::arg("xicut") = 0.5,
            py::arg("xi_s_cut") = 0.5,
            py::arg("delta_o") = 1.,
            py::arg("delta_i") = 1.,
            py::arg("delta_s") = 1.,
            py::arg("fks_a") = 1.5,
            py::arg("fks_b") = 1.5,
            py::arg("use_energy") = true,
            py::arg("use_beta") = true,
            py::arg("h_damp_one") = 0.01,
            py::arg("h_damp_power") = 1.,
            py::arg("tiny") = 1e-6,
            py::arg("pdf_scheme") = FKSSubtraction::msbar,
            py::arg("n_f") = 5.,
            py::arg("upc_radii") = std::vector<double>{},
            py::arg("collinear_born") = false,
            py::arg("resonance") = false,
            py::arg("mcatnlo") = false,
            pydoc::doc("FKSSubtraction::FKSSubtraction")
        )
        .def(
            "configuration_count",
            &FKSSubtraction::configuration_count,
            pydoc::doc("FKSSubtraction::configuration_count")
        )
        .def("mcatnlo", &FKSSubtraction::mcatnlo, pydoc::doc("FKSSubtraction::mcatnlo"))
        .def(
            "particle_count",
            &FKSSubtraction::particle_count,
            pydoc::doc("FKSSubtraction::particle_count")
        )
        .def(
            "sector_function",
            &FKSSubtraction::sector_function,
            pydoc::doc("FKSSubtraction::sector_function")
        )
        .def("limits", &FKSSubtraction::limits, pydoc::doc("FKSSubtraction::limits"))
        .def(
            "prefactors",
            &FKSSubtraction::prefactors,
            pydoc::doc("FKSSubtraction::prefactors")
        );

    py::classh<FKSSoftVirtual, FunctionGenerator>(
        m, "FKSSoftVirtual", pydoc::doc("FKSSoftVirtual")
    )
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const FKSCouplingOrders&,
                double,
                double,
                double,
                double>(),
            py::arg("configurations"),
            py::arg("orders"),
            py::arg("xicut") = 0.5,
            py::arg("delta_o") = 1.,
            py::arg("n_f") = 5.,
            py::arg("n_l") = 3.,
            pydoc::doc("FKSSoftVirtual::FKSSoftVirtual")
        )
        .def(
            "particle_count",
            &FKSSoftVirtual::particle_count,
            pydoc::doc("FKSSoftVirtual::particle_count")
        )
        .def(
            "born_order_count",
            &FKSSoftVirtual::born_order_count,
            pydoc::doc("FKSSoftVirtual::born_order_count")
        )
        .def(
            "nlo_order_count",
            &FKSSoftVirtual::nlo_order_count,
            pydoc::doc("FKSSoftVirtual::nlo_order_count")
        );

    py::classh<FKSWeights, FunctionGenerator>(m, "FKSWeights", pydoc::doc("FKSWeights"))
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const FKSCouplingOrders&,
                std::size_t,
                int>(),
            py::arg("configurations"),
            py::arg("orders"),
            py::arg("ew_sudakov_modes") = 0,
            py::arg("ew_sudakov_power") = 0,
            pydoc::doc("FKSWeights::FKSWeights")
        )
        .def(
            "particle_count",
            &FKSWeights::particle_count,
            pydoc::doc("FKSWeights::particle_count")
        )
        .def("incoming", &FKSWeights::incoming, pydoc::doc("FKSWeights::incoming"))
        .def(
            "born_order_count",
            &FKSWeights::born_order_count,
            pydoc::doc("FKSWeights::born_order_count")
        )
        .def(
            "nlo_order_count",
            &FKSWeights::nlo_order_count,
            pydoc::doc("FKSWeights::nlo_order_count")
        )
        .def(
            "ew_sudakov_mode_count",
            &FKSWeights::ew_sudakov_mode_count,
            pydoc::doc("FKSWeights::ew_sudakov_mode_count")
        )
        .def(
            "ew_sudakov_power",
            &FKSWeights::ew_sudakov_power,
            pydoc::doc("FKSWeights::ew_sudakov_power")
        );

    py::classh<NLOCuts, FunctionGenerator>(m, "NLOCuts", pydoc::doc("NLOCuts"))
        .def(
            py::init<
                const nested_vector2<int>&,
                std::size_t,
                std::size_t,
                double,
                double,
                double,
                double,
                int,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                bool,
                bool,
                double,
                double,
                bool,
                bool,
                const std::vector<int>&>(),
            py::arg("layouts"),
            py::arg("incoming") = 2,
            py::arg("unresolved") = 1,
            py::arg("jetalgo") = 1.,
            py::arg("jetradius") = 0.7,
            py::arg("ptj") = 0.,
            py::arg("etaj") = -1.,
            py::arg("maxjetflavor") = 4,
            py::arg("ptl") = 0.,
            py::arg("etal") = -1.,
            py::arg("drll") = 0.,
            py::arg("drll_sf") = 0.,
            py::arg("mll") = 0.,
            py::arg("mll_sf") = 0.,
            py::arg("ptgmin") = 0.,
            py::arg("etagamma") = -1.,
            py::arg("r0gamma") = 0.4,
            py::arg("xn") = 1.,
            py::arg("epsgamma") = 1.,
            py::arg("isoem") = true,
            py::arg("gamma_is_j") = false,
            py::arg("rphreco") = 0.1,
            py::arg("etaphreco") = -1.,
            py::arg("lepphreco") = false,
            py::arg("quarkphreco") = false,
            py::arg("isolated_photons") = std::vector<int>{},
            pydoc::doc("NLOCuts::NLOCuts")
        )
        .def_readonly_static(
            "jet_parton_max",
            &NLOCuts::jet_parton_max,
            pydoc::doc("NLOCuts::jet_parton_max")
        )
        .def_readonly_static(
            "particle_max", &NLOCuts::particle_max, pydoc::doc("NLOCuts::particle_max")
        )
        .def(
            "isolated_photons",
            &NLOCuts::isolated_photons,
            pydoc::doc("NLOCuts::isolated_photons")
        )
        .def(
            "particle_count",
            &NLOCuts::particle_count,
            pydoc::doc("NLOCuts::particle_count")
        )
        .def("incoming", &NLOCuts::incoming, pydoc::doc("NLOCuts::incoming"))
        .def("unresolved", &NLOCuts::unresolved, pydoc::doc("NLOCuts::unresolved"))
        .def("layouts", &NLOCuts::layouts, pydoc::doc("NLOCuts::layouts"))
        .def("options", &NLOCuts::options, pydoc::doc("NLOCuts::options"));

    py::classh<NLOJets, FunctionGenerator>(m, "NLOJets", pydoc::doc("NLOJets"))
        .def(
            py::init<
                const nested_vector2<int>&,
                std::size_t,
                std::size_t,
                double,
                double,
                double,
                double,
                int>(),
            py::arg("layouts"),
            py::arg("jet_slots") = 0,
            py::arg("incoming") = 2,
            py::arg("jetalgo") = -1.,
            py::arg("jetradius") = 0.4,
            py::arg("ptj") = 0.,
            py::arg("etaj") = -1.,
            py::arg("maxjetflavor") = 4,
            pydoc::doc("NLOJets::NLOJets")
        )
        .def(
            "particle_count",
            &NLOJets::particle_count,
            pydoc::doc("NLOJets::particle_count")
        )
        .def(
            "jet_particle_count",
            &NLOJets::jet_particle_count,
            pydoc::doc("NLOJets::jet_particle_count")
        )
        .def("slot_count", &NLOJets::slot_count, pydoc::doc("NLOJets::slot_count"))
        .def("incoming", &NLOJets::incoming, pydoc::doc("NLOJets::incoming"))
        .def("pids", &NLOJets::pids, pydoc::doc("NLOJets::pids"))
        .def("options", &NLOJets::options, pydoc::doc("NLOJets::options"))
        .def_readonly_static(
            "parton_max", &NLOJets::parton_max, pydoc::doc("NLOJets::parton_max")
        )
        .def_static(
            "parton_count",
            &NLOJets::parton_count,
            py::arg("layout"),
            py::arg("incoming"),
            py::arg("maxjetflavor"),
            pydoc::doc("NLOJets::parton_count")
        );

    py::classh<NLOHistograms, FunctionGenerator> nlo_histograms(
        m, "NLOHistograms", pydoc::doc("NLOHistograms")
    );
    py::classh<NLOHistograms::HistItem>(
        nlo_histograms, "HistItem", pydoc::doc("NLOHistograms::HistItem")
    )
        .def(
            py::init(
                [](double min, double max, std::size_t bin_count, std::size_t jets) {
                    return NLOHistograms::HistItem{min, max, bin_count, jets};
                }
            ),
            py::arg("min"),
            py::arg("max"),
            py::arg("bin_count"),
            py::arg("jet_count") = 0
        )
        .def_readonly(
            "min",
            &NLOHistograms::HistItem::min,
            pydoc::doc("NLOHistograms::HistItem::min")
        )
        .def_readonly(
            "max",
            &NLOHistograms::HistItem::max,
            pydoc::doc("NLOHistograms::HistItem::max")
        )
        .def_readonly(
            "bin_count",
            &NLOHistograms::HistItem::bin_count,
            pydoc::doc("NLOHistograms::HistItem::bin_count")
        )
        .def_readonly(
            "jet_count",
            &NLOHistograms::HistItem::jet_count,
            pydoc::doc("NLOHistograms::HistItem::jet_count")
        );
    nlo_histograms
        .def(
            py::init<const std::vector<NLOHistograms::HistItem>&, std::size_t>(),
            py::arg("histograms"),
            py::arg("kinematics_count"),
            pydoc::doc("NLOHistograms::NLOHistograms")
        )
        .def(
            "histograms",
            &NLOHistograms::histograms,
            pydoc::doc("NLOHistograms::histograms")
        )
        .def(
            "kinematics_count",
            &NLOHistograms::kinematics_count,
            pydoc::doc("NLOHistograms::kinematics_count")
        );

    py::classh<FKSObservableHistograms, FunctionGenerator> fks_observable_histograms(
        m, "FKSObservableHistograms", pydoc::doc("FKSObservableHistograms")
    );
    py::classh<FKSObservableHistograms::HistItem>(
        fks_observable_histograms,
        "HistItem",
        pydoc::doc("FKSObservableHistograms::HistItem")
    )
        .def(
            py::init([](const Observable& observable,
                        double min,
                        double max,
                        std::size_t bin_count,
                        std::size_t jets) {
                return FKSObservableHistograms::HistItem{
                    observable, min, max, bin_count, jets
                };
            }),
            py::arg("observable"),
            py::arg("min"),
            py::arg("max"),
            py::arg("bin_count"),
            py::arg("jet_count") = 0
        )
        .def_readonly(
            "observable",
            &FKSObservableHistograms::HistItem::observable,
            pydoc::doc("FKSObservableHistograms::HistItem::observable")
        )
        .def_readonly(
            "min",
            &FKSObservableHistograms::HistItem::min,
            pydoc::doc("FKSObservableHistograms::HistItem::min")
        )
        .def_readonly(
            "max",
            &FKSObservableHistograms::HistItem::max,
            pydoc::doc("FKSObservableHistograms::HistItem::max")
        )
        .def_readonly(
            "bin_count",
            &FKSObservableHistograms::HistItem::bin_count,
            pydoc::doc("FKSObservableHistograms::HistItem::bin_count")
        )
        .def_readonly(
            "jet_count",
            &FKSObservableHistograms::HistItem::jet_count,
            pydoc::doc("FKSObservableHistograms::HistItem::jet_count")
        );
    fks_observable_histograms
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const std::vector<FKSObservableHistograms::HistItem>&,
                double,
                double,
                double,
                double,
                int>(),
            py::arg("configurations"),
            py::arg("histograms"),
            py::arg("jetalgo") = -1.,
            py::arg("jetradius") = 0.4,
            py::arg("ptj") = 0.,
            py::arg("etaj") = -1.,
            py::arg("maxjetflavor") = 4,
            pydoc::doc("FKSObservableHistograms::FKSObservableHistograms")
        )
        .def(
            "histograms",
            &FKSObservableHistograms::histograms,
            pydoc::doc("FKSObservableHistograms::histograms")
        )
        .def(
            "jets",
            &FKSObservableHistograms::jets,
            py::return_value_policy::reference_internal,
            pydoc::doc("FKSObservableHistograms::jets")
        )
        .def(
            "born_jets",
            &FKSObservableHistograms::born_jets,
            py::return_value_policy::reference_internal,
            pydoc::doc("FKSObservableHistograms::born_jets")
        )
        .def_readonly_static(
            "kinematics",
            &FKSObservableHistograms::kinematics,
            pydoc::doc("FKSObservableHistograms::kinematics")
        );

    py::classh<NLOScale, FunctionGenerator>(m, "NLOScale", pydoc::doc("NLOScale"))
        .def(
            py::init<
                std::size_t,
                int,
                bool,
                bool,
                double,
                double,
                double,
                double,
                double,
                double,
                std::size_t>(),
            py::arg("particle_count"),
            py::arg("dynamical_scale_choice") = -1,
            py::arg("fixed_ren_scale") = false,
            py::arg("fixed_fac_scale") = false,
            py::arg("mur_ref_fixed") = 91.118,
            py::arg("muf1_ref_fixed") = 91.118,
            py::arg("muf2_ref_fixed") = 91.118,
            py::arg("mur_over_ref") = 1.,
            py::arg("muf1_over_ref") = 1.,
            py::arg("muf2_over_ref") = 1.,
            py::arg("incoming") = 2,
            pydoc::doc("NLOScale::NLOScale")
        )
        .def_readonly_static(
            "min_scale", &NLOScale::min_scale, pydoc::doc("NLOScale::min_scale")
        )
        .def(
            "particle_count",
            &NLOScale::particle_count,
            pydoc::doc("NLOScale::particle_count")
        )
        .def("incoming", &NLOScale::incoming, pydoc::doc("NLOScale::incoming"))
        .def("user", &NLOScale::user, pydoc::doc("NLOScale::user"))
        .def("options", &NLOScale::options, pydoc::doc("NLOScale::options"))
        .def(
            "with_particle_count",
            &NLOScale::with_particle_count,
            py::arg("particle_count"),
            pydoc::doc("NLOScale::with_particle_count")
        );

    py::classh<MCatNLOColorFlow, FunctionGenerator>(
        m, "MCatNLOColorFlow", pydoc::doc("MCatNLOColorFlow")
    )
        .def(
            py::init<const std::vector<bool>&>(),
            py::arg("leading"),
            pydoc::doc("MCatNLOColorFlow::MCatNLOColorFlow")
        )
        .def(
            "leading",
            &MCatNLOColorFlow::leading,
            pydoc::doc("MCatNLOColorFlow::leading")
        );

    py::classh<MCatNLOSpinVector, FunctionGenerator>(
        m, "MCatNLOSpinVector", pydoc::doc("MCatNLOSpinVector")
    )
        .def(
            py::init<const std::vector<FKSConfiguration>&>(),
            py::arg("configurations"),
            pydoc::doc("MCatNLOSpinVector::MCatNLOSpinVector")
        );

    py::classh<MCatNLOBorn, FunctionGenerator>(
        m, "MCatNLOBorn", pydoc::doc("MCatNLOBorn")
    )
        .def(
            py::init<const std::vector<FKSConfiguration>&, const FKSCouplingOrders&>(),
            py::arg("configurations"),
            py::arg("orders"),
            pydoc::doc("MCatNLOBorn::MCatNLOBorn")
        );

    py::classh<MCatNLOCounterterm, FunctionGenerator>(
        m, "MCatNLOCounterterm", pydoc::doc("MCatNLOCounterterm")
    )
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const nested_vector3<int>&,
                const std::vector<double>&,
                std::size_t,
                const std::string&,
                double,
                double,
                double,
                double,
                double,
                double>(),
            py::arg("configurations"),
            py::arg("born_color_flows"),
            py::arg("born_masses"),
            py::arg("nlo_order_count"),
            py::arg("shower"),
            py::arg("soft_alpha") = 1.,
            py::arg("soft_beta") = -0.1,
            py::arg("azimuthal_alpha") = -1.,
            py::arg("azimuthal_beta") = -0.1,
            py::arg("delta_initial") = 1.,
            py::arg("delta_final") = 1.,
            pydoc::doc("MCatNLOCounterterm::MCatNLOCounterterm")
        )
        .def(
            "configuration_count",
            &MCatNLOCounterterm::configuration_count,
            pydoc::doc("MCatNLOCounterterm::configuration_count")
        )
        .def(
            "shower",
            &MCatNLOCounterterm::shower,
            pydoc::doc("MCatNLOCounterterm::shower")
        );

    py::classh<MCatNLOSubtraction, FunctionGenerator>(
        m, "MCatNLOSubtraction", pydoc::doc("MCatNLOSubtraction")
    )
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const FKSCouplingOrders&,
                double,
                double,
                bool>(),
            py::arg("configurations"),
            py::arg("orders"),
            py::arg("h_damp_one") = 0.01,
            py::arg("h_damp_power") = 1.,
            py::arg("delta") = false,
            pydoc::doc("MCatNLOSubtraction::MCatNLOSubtraction")
        );

    py::classh<MCatNLOShowerScale, FunctionGenerator>(
        m, "MCatNLOShowerScale", pydoc::doc("MCatNLOShowerScale")
    )
        .def(
            py::init<
                const std::vector<int>&,
                const nested_vector3<int>&,
                const nested_vector3<double>&,
                const std::unordered_map<int, double>&,
                const std::unordered_map<int, int>&,
                bool,
                double,
                double,
                int,
                double,
                bool>(),
            py::arg("pdgs"),
            py::arg("forests"),
            py::arg("propagators"),
            py::arg("masses"),
            py::arg("colors"),
            py::arg("lepton_collider"),
            py::arg("collider_energy"),
            py::arg("shower_scale_factor") = 1.,
            py::arg("max_jet_flavor") = 4,
            py::arg("bw_cutoff") = 15.,
            py::arg("partonic_frame") = true,
            pydoc::doc("MCatNLOShowerScale::MCatNLOShowerScale")
        )
        .def(
            "channel_count",
            &MCatNLOShowerScale::channel_count,
            pydoc::doc("MCatNLOShowerScale::channel_count")
        )
        .def(
            "particle_count",
            &MCatNLOShowerScale::particle_count,
            pydoc::doc("MCatNLOShowerScale::particle_count")
        );

    py::classh<MCatNLOHEventScale, FunctionGenerator>(
        m, "MCatNLOHEventScale", pydoc::doc("MCatNLOHEventScale")
    )
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const nested_vector4<int>&,
                const nested_vector3<int>&,
                const std::vector<double>&,
                const std::string&,
                double,
                double>(),
            py::arg("configurations"),
            py::arg("event_colors"),
            py::arg("born_color_flows"),
            py::arg("born_masses"),
            py::arg("shower"),
            py::arg("shower_scale_factor"),
            py::arg("collider_energy"),
            pydoc::doc("MCatNLOHEventScale::MCatNLOHEventScale")
        )
        .def(
            "configuration_count",
            &MCatNLOHEventScale::configuration_count,
            pydoc::doc("MCatNLOHEventScale::configuration_count")
        )
        .def(
            "real_masses",
            &MCatNLOHEventScale::real_masses,
            pydoc::doc("MCatNLOHEventScale::real_masses")
        );

    py::classh<FKSCrossSection, FunctionGenerator> fks_cross_section(
        m, "FKSCrossSection", pydoc::doc("FKSCrossSection")
    );
    fks_cross_section
        .def(
            py::init<
                const FKSSubtraction&,
                const FKSSoftVirtual&,
                const FKSWeights&,
                const std::optional<NLOCuts>&,
                const std::optional<NLOCuts>&>(),
            py::arg("subtraction"),
            py::arg("soft_virtual"),
            py::arg("weights"),
            py::arg("cuts") = std::nullopt,
            py::arg("nbody_cuts") = std::nullopt,
            pydoc::doc("FKSCrossSection::FKSCrossSection")
        )
        .def(
            "subtraction",
            &FKSCrossSection::subtraction,
            pydoc::doc("FKSCrossSection::subtraction")
        )
        .def(
            "soft_virtual",
            &FKSCrossSection::soft_virtual,
            pydoc::doc("FKSCrossSection::soft_virtual")
        )
        .def(
            "weights", &FKSCrossSection::weights, pydoc::doc("FKSCrossSection::weights")
        )
        .def("cuts", &FKSCrossSection::cuts, pydoc::doc("FKSCrossSection::cuts"))
        .def(
            "nbody_cuts",
            &FKSCrossSection::nbody_cuts,
            pydoc::doc("FKSCrossSection::nbody_cuts")
        )
        .def("scale", &FKSCrossSection::scale, pydoc::doc("FKSCrossSection::scale"));

    py::classh<EWSudakovAmplitude>(
        m, "EWSudakovAmplitude", pydoc::doc("EWSudakovAmplitude")
    )
        .def(
            py::init([](const std::string& type,
                        std::size_t base,
                        const std::vector<std::size_t>& legs,
                        const std::vector<int>& old_pdgs,
                        const std::vector<int>& new_pdgs) {
                return EWSudakovAmplitude{type, base, legs, old_pdgs, new_pdgs};
            }),
            py::arg("type"),
            py::arg("base") = 0,
            py::arg("legs") = std::vector<std::size_t>{},
            py::arg("old_pdgs") = std::vector<int>{},
            py::arg("new_pdgs") = std::vector<int>{}
        )
        .def_readwrite(
            "type", &EWSudakovAmplitude::type, pydoc::doc("EWSudakovAmplitude::type")
        )
        .def_readwrite(
            "base", &EWSudakovAmplitude::base, pydoc::doc("EWSudakovAmplitude::base")
        )
        .def_readwrite(
            "legs", &EWSudakovAmplitude::legs, pydoc::doc("EWSudakovAmplitude::legs")
        )
        .def_readwrite(
            "old_pdgs",
            &EWSudakovAmplitude::old_pdgs,
            pydoc::doc("EWSudakovAmplitude::old_pdgs")
        )
        .def_readwrite(
            "new_pdgs",
            &EWSudakovAmplitude::new_pdgs,
            pydoc::doc("EWSudakovAmplitude::new_pdgs")
        );

    py::classh<EWSudakovProcess>(m, "EWSudakovProcess", pydoc::doc("EWSudakovProcess"))
        .def(
            py::init([](const std::vector<int>& pdgs,
                        const nested_vector2<int>& helicities,
                        const std::vector<EWSudakovAmplitude>& goldstone,
                        const std::vector<EWSudakovAmplitude>& interference,
                        bool has_lo1,
                        bool has_lo2,
                        int lo2_qcd_power,
                        std::size_t incoming) {
                return EWSudakovProcess{
                    pdgs,
                    incoming,
                    helicities,
                    goldstone,
                    interference,
                    has_lo1,
                    has_lo2,
                    lo2_qcd_power
                };
            }),
            py::arg("pdgs"),
            py::arg("helicities"),
            py::arg("goldstone") = std::vector<EWSudakovAmplitude>{},
            py::arg("interference") = std::vector<EWSudakovAmplitude>{},
            py::arg("has_lo1") = true,
            py::arg("has_lo2") = false,
            py::arg("lo2_qcd_power") = 0,
            py::arg("incoming") = 2
        )
        .def_readwrite(
            "pdgs", &EWSudakovProcess::pdgs, pydoc::doc("EWSudakovProcess::pdgs")
        )
        .def_readwrite(
            "incoming",
            &EWSudakovProcess::incoming,
            pydoc::doc("EWSudakovProcess::incoming")
        )
        .def_readwrite(
            "helicities",
            &EWSudakovProcess::helicities,
            pydoc::doc("EWSudakovProcess::helicities")
        )
        .def_readwrite(
            "goldstone",
            &EWSudakovProcess::goldstone,
            pydoc::doc("EWSudakovProcess::goldstone")
        )
        .def_readwrite(
            "interference",
            &EWSudakovProcess::interference,
            pydoc::doc("EWSudakovProcess::interference")
        )
        .def_readwrite(
            "has_lo1",
            &EWSudakovProcess::has_lo1,
            pydoc::doc("EWSudakovProcess::has_lo1")
        )
        .def_readwrite(
            "has_lo2",
            &EWSudakovProcess::has_lo2,
            pydoc::doc("EWSudakovProcess::has_lo2")
        )
        .def_readwrite(
            "lo2_qcd_power",
            &EWSudakovProcess::lo2_qcd_power,
            pydoc::doc("EWSudakovProcess::lo2_qcd_power")
        );

    add_enum<EWSudakovScheme>(
        m,
        "EWSudakovScheme",
        {
            {"alpha_mz", EWSudakovScheme::alpha_mz},
            {"gmu", EWSudakovScheme::gmu},
        },
        "",
        pydoc::doc("EWSudakovScheme")
    );

    py::classh<EWSudakovParameters>(
        m, "EWSudakovParameters", pydoc::doc("EWSudakovParameters")
    )
        .def(
            py::init([](double mw,
                        double mz,
                        double mh,
                        double mt,
                        double alpha,
                        double gf,
                        EWSudakovScheme scheme,
                        double mb) {
                return EWSudakovParameters{mw, mz, mh, mt, mb, alpha, gf, scheme};
            }),
            py::arg("mw"),
            py::arg("mz"),
            py::arg("mh"),
            py::arg("mt"),
            py::arg("alpha"),
            py::arg("gf") = 1.16639e-5,
            py::arg("scheme") = EWSudakovScheme::gmu,
            py::arg("mb") = 0.
        )
        .def_readwrite(
            "mw", &EWSudakovParameters::mw, pydoc::doc("EWSudakovParameters::mw")
        )
        .def_readwrite(
            "mz", &EWSudakovParameters::mz, pydoc::doc("EWSudakovParameters::mz")
        )
        .def_readwrite(
            "mh", &EWSudakovParameters::mh, pydoc::doc("EWSudakovParameters::mh")
        )
        .def_readwrite(
            "mt", &EWSudakovParameters::mt, pydoc::doc("EWSudakovParameters::mt")
        )
        .def_readwrite(
            "mb", &EWSudakovParameters::mb, pydoc::doc("EWSudakovParameters::mb")
        )
        .def_readwrite(
            "alpha",
            &EWSudakovParameters::alpha,
            pydoc::doc("EWSudakovParameters::alpha")
        )
        .def_readwrite(
            "gf", &EWSudakovParameters::gf, pydoc::doc("EWSudakovParameters::gf")
        )
        .def_readwrite(
            "scheme",
            &EWSudakovParameters::scheme,
            pydoc::doc("EWSudakovParameters::scheme")
        );

    py::classh<EWSudakovMode>(m, "EWSudakovMode", pydoc::doc("EWSudakovMode"))
        .def(
            py::init([](int sud_mod, bool s_to_rij, bool rij_ge_mw) {
                return EWSudakovMode{sud_mod, s_to_rij, rij_ge_mw};
            }),
            py::arg("sud_mod") = 0,
            py::arg("s_to_rij") = true,
            py::arg("rij_ge_mw") = true
        )
        .def_readwrite(
            "sud_mod", &EWSudakovMode::sud_mod, pydoc::doc("EWSudakovMode::sud_mod")
        )
        .def_readwrite(
            "s_to_rij", &EWSudakovMode::s_to_rij, pydoc::doc("EWSudakovMode::s_to_rij")
        )
        .def_readwrite(
            "rij_ge_mw",
            &EWSudakovMode::rij_ge_mw,
            pydoc::doc("EWSudakovMode::rij_ge_mw")
        );

    py::classh<EWSudakov, FunctionGenerator>(m, "EWSudakov", pydoc::doc("EWSudakov"))
        .def(
            py::init<
                const EWSudakovProcess&,
                const EWSudakovParameters&,
                const std::vector<EWSudakovMode>&>(),
            py::arg("process"),
            py::arg("parameters"),
            py::arg_v(
                "modes",
                std::vector<EWSudakovMode>{{0, true, true}, {1, true, true}},
                "[EWSudakovMode(sud_mod=0), EWSudakovMode(sud_mod=1)]"
            ),
            pydoc::doc("EWSudakov::EWSudakov")
        )
        .def(
            "particle_count",
            &EWSudakov::particle_count,
            pydoc::doc("EWSudakov::particle_count")
        )
        .def(
            "helicity_count",
            &EWSudakov::helicity_count,
            pydoc::doc("EWSudakov::helicity_count")
        )
        .def("mode_count", &EWSudakov::mode_count, pydoc::doc("EWSudakov::mode_count"))
        .def(
            "helicity_bases",
            &EWSudakov::helicity_bases,
            pydoc::doc("EWSudakov::helicity_bases")
        )
        .def(
            "interference_terms",
            &EWSudakov::interference_terms,
            pydoc::doc("EWSudakov::interference_terms")
        );

    py::classh<MultiChannelFunction, FunctionGenerator>(
        m, "MultiChannelFunction", pydoc::doc("MultiChannelFunction")
    )
        .def(
            py::init<std::vector<std::shared_ptr<FunctionGenerator>>&, bool>(),
            py::arg("functions"),
            py::arg("return_batch_sizes") = false,
            pydoc::doc("MultiChannelFunction::MultiChannelFunction")
        );

    py::classh<MatrixElement, FunctionGenerator> matrix_element(
        m, "MatrixElement", pydoc::doc("MatrixElement")
    );
    add_enum<MatrixElement::MatrixElementInput>(
        matrix_element,
        "MatrixElementInput",
        {
            {"momenta_in", MatrixElement::momenta_in},
            {"g_strong_in", MatrixElement::g_strong_in},
            {"g_ew_in", MatrixElement::g_ew_in},
            {"alpha_s_in", MatrixElement::alpha_s_in},
            {"flavor_in", MatrixElement::flavor_in},
            {"random_color_in", MatrixElement::random_color_in},
            {"random_helicity_in", MatrixElement::random_helicity_in},
            {"random_diagram_in", MatrixElement::random_diagram_in},
            {"helicity_in", MatrixElement::helicity_in},
            {"diagram_in", MatrixElement::diagram_in},
            {"channel_in", MatrixElement::channel_in},
            {"particle_count_in", MatrixElement::particle_count_in},
            {"pdg_ids_in", MatrixElement::pdg_ids_in},
            {"momentum_fraction_in", MatrixElement::momentum_fraction_in},
            {"scale_in", MatrixElement::scale_in},
            {"pdg_id_in", MatrixElement::pdg_id_in},
            {"beam_index_in", MatrixElement::beam_index_in},
            {"random_flavor_in", MatrixElement::random_flavor_in},
            {"parton_densities_in", MatrixElement::parton_densities_in},
            {"spin_legs_in", MatrixElement::spin_legs_in},
            {"spin_vectors_in", MatrixElement::spin_vectors_in},
        }
    );
    add_enum<MatrixElement::MatrixElementOutput>(
        matrix_element,
        "MatrixElementOutput",
        {
            {"squared_orders_out", MatrixElement::squared_orders_out},
            {"matrix_element_out", MatrixElement::matrix_element_out},
            {"diagram_amp2_out", MatrixElement::diagram_amp2_out},
            {"color_index_out", MatrixElement::color_index_out},
            {"helicity_index_out", MatrixElement::helicity_index_out},
            {"diagram_index_out", MatrixElement::diagram_index_out},
            {"cut_out", MatrixElement::cut_out},
            {"ren_scale_out", MatrixElement::ren_scale_out},
            {"fact_scale1_out", MatrixElement::fact_scale1_out},
            {"fact_scale2_out", MatrixElement::fact_scale2_out},
            {"pdf_out", MatrixElement::pdf_out},
            {"bias_out", MatrixElement::bias_out},
            {"matrix_element_ratio_out", MatrixElement::matrix_element_ratio_out},
            {"flavor_index_out", MatrixElement::flavor_index_out},
            {"color_correlated_out", MatrixElement::color_correlated_out},
            {"spin_correlated_out", MatrixElement::spin_correlated_out},
            {"loop_out", MatrixElement::loop_out},
            {"ew_sudakov_diagonal_out", MatrixElement::ew_sudakov_diagonal_out},
            {"ew_sudakov_lo2_out", MatrixElement::ew_sudakov_lo2_out},
            {"ew_sudakov_derivatives_out", MatrixElement::ew_sudakov_derivatives_out},
            {"ew_sudakov_interference_out", MatrixElement::ew_sudakov_interference_out},
            {"color_flow_weights_out", MatrixElement::color_flow_weights_out},
            {"loop_return_code_out", MatrixElement::loop_return_code_out},
            {"loop_accuracy_out", MatrixElement::loop_accuracy_out},
        }
    );
    matrix_element
        .def(
            py::init<
                std::size_t,
                std::size_t,
                const std::vector<MatrixElement::MatrixElementInput>&,
                const std::vector<MatrixElement::MatrixElementOutput>&,
                std::size_t,
                bool,
                const std::vector<me_int_t>&,
                std::size_t,
                me_int_t,
                std::size_t,
                std::size_t,
                std::size_t,
                std::size_t,
                std::size_t,
                bool,
                const std::vector<me_int_t>&,
                const std::vector<me_int_t>&,
                const std::vector<me_int_t>&,
                me_int_t>(),
            py::arg("matrix_element_index"),
            py::arg("particle_count"),
            // C++ defaults are {momenta_in} / {matrix_element_out}; required in Python
            // because pybind11-stubgen cannot render enum-list defaults.
            py::arg("inputs"),
            py::arg("outputs"),
            py::arg("diagram_count") = 1,
            py::arg("sample_random_inputs") = false,
            py::arg("me_frame") = std::vector<me_int_t>{},
            py::arg("incoming_count") = 2,
            py::arg("channel") = -1,
            py::arg("squared_order_count") = 0,
            py::arg("color_pair_count") = 0,
            py::arg("helicity_count") = 0,
            py::arg("interference_count") = 0,
            py::arg("color_flow_count") = 0,
            py::arg("spin_from_flips") = false,
            py::arg("flip_legs") = std::vector<me_int_t>{},
            py::arg("flip_references") = std::vector<me_int_t>{},
            py::arg("diagrams") = std::vector<me_int_t>{},
            py::arg("flavor") = -1,
            pydoc::doc("MatrixElement::MatrixElement")
        )
        .def(
            py::init<
                const MatrixElementApi&,
                const std::vector<MatrixElement::MatrixElementInput>&,
                const std::vector<MatrixElement::MatrixElementOutput>&,
                bool,
                const std::vector<me_int_t>&,
                std::size_t,
                me_int_t,
                const std::vector<me_int_t>&,
                me_int_t>(),
            py::arg("matrix_element_api"),
            py::arg("inputs"),
            py::arg("outputs"),
            py::arg("sample_random_inputs") = false,
            py::arg("me_frame") = std::vector<me_int_t>{},
            py::arg("incoming_count") = 2,
            py::arg("channel") = -1,
            py::arg("diagrams") = std::vector<me_int_t>{},
            py::arg("flavor") = -1,
            pydoc::doc("MatrixElement::MatrixElement#2")
        )
        .def(
            "matrix_element_index",
            &MatrixElement::matrix_element_index,
            pydoc::doc("MatrixElement::matrix_element_index")
        )
        .def(
            "diagram_count",
            &MatrixElement::diagram_count,
            pydoc::doc("MatrixElement::diagram_count")
        )
        .def(
            "particle_count",
            &MatrixElement::particle_count,
            pydoc::doc("MatrixElement::particle_count")
        )
        .def(
            "squared_order_count",
            &MatrixElement::squared_order_count,
            pydoc::doc("MatrixElement::squared_order_count")
        )
        .def(
            "color_pair_count",
            &MatrixElement::color_pair_count,
            pydoc::doc("MatrixElement::color_pair_count")
        )
        .def(
            "helicity_count",
            &MatrixElement::helicity_count,
            pydoc::doc("MatrixElement::helicity_count")
        )
        .def(
            "interference_count",
            &MatrixElement::interference_count,
            pydoc::doc("MatrixElement::interference_count")
        )
        .def(
            "color_flow_count",
            &MatrixElement::color_flow_count,
            pydoc::doc("MatrixElement::color_flow_count")
        )
        .def("inputs", &MatrixElement::inputs, pydoc::doc("MatrixElement::inputs"))
        .def("outputs", &MatrixElement::outputs, pydoc::doc("MatrixElement::outputs"))
        .def("channel", &MatrixElement::channel, pydoc::doc("MatrixElement::channel"))
        .def(
            "external_inputs",
            &MatrixElement::external_inputs,
            pydoc::doc("MatrixElement::external_inputs")
        )
        .def(
            "frame_mask",
            &MatrixElement::frame_mask,
            pydoc::doc("MatrixElement::frame_mask")
        )
        .def(
            "reference_mask",
            &MatrixElement::reference_mask,
            pydoc::doc("MatrixElement::reference_mask")
        );

    py::classh<MLP, FunctionGenerator> mlp(m, "MLP", pydoc::doc("MLP"));
    add_enum<MLP::Activation>(
        mlp,
        "Activation",
        {
            {"relu", MLP::relu},
            {"leaky_relu", MLP::leaky_relu},
            {"elu", MLP::elu},
            {"gelu", MLP::gelu},
            {"sigmoid", MLP::sigmoid},
            {"softplus", MLP::softplus},
            {"linear", MLP::linear},
        }
    );
    mlp.def(
           py::init<
               std::size_t,
               std::size_t,
               std::size_t,
               std::size_t,
               MLP::Activation,
               const std::string&,
               DataType>(),
           py::arg("input_dim"),
           py::arg("output_dim"),
           py::arg("hidden_dim") = 32,
           py::arg("layers") = 3,
           py::arg("activation") = MLP::leaky_relu,
           py::arg("prefix") = "",
           py::arg("precision") = DataType::dt_float64,
           pydoc::doc("MLP::MLP")
    )
        .def("input_dim", &MLP::input_dim, pydoc::doc("MLP::input_dim"))
        .def("output_dim", &MLP::output_dim, pydoc::doc("MLP::output_dim"))
        .def("precision", &MLP::precision, pydoc::doc("MLP::precision"))
        .def(
            "initialize_globals",
            &MLP::initialize_globals,
            py::arg("context"),
            py::arg("seed") = std::nullopt,
            pydoc::doc("MLP::initialize_globals")
        )
        .def(
            "last_layer_bias_name",
            &MLP::last_layer_bias_name,
            pydoc::doc("MLP::last_layer_bias_name")
        )
        .def("global_names", &MLP::global_names, pydoc::doc("MLP::global_names"));

    py::classh<Flow, Mapping>(m, "Flow", pydoc::doc("Flow"))
        .def(
            py::init<
                std::size_t,
                std::size_t,
                const std::string&,
                std::size_t,
                std::size_t,
                std::size_t,
                MLP::Activation,
                bool,
                DataType>(),
            py::arg("input_dim"),
            py::arg("condition_dim") = 0,
            py::arg("prefix") = "",
            py::arg("bin_count") = 10,
            py::arg("subnet_hidden_dim") = 32,
            py::arg("subnet_layers") = 3,
            py::arg("subnet_activation") = MLP::leaky_relu,
            py::arg("invert_spline") = true,
            py::arg("subnet_precision") = DataType::dt_float64,
            pydoc::doc("Flow::Flow")
        )
        .def("input_dim", &Flow::input_dim, pydoc::doc("Flow::input_dim"))
        .def("condition_dim", &Flow::condition_dim, pydoc::doc("Flow::condition_dim"))
        .def(
            "initialize_globals",
            &Flow::initialize_globals,
            py::arg("context"),
            py::arg("seed") = std::nullopt,
            pydoc::doc("Flow::initialize_globals")
        )
        .def(
            "initialize_from_vegas",
            &Flow::initialize_from_vegas,
            py::arg("context"),
            py::arg("grid_name"),
            py::arg("seed") = std::nullopt,
            pydoc::doc("Flow::initialize_from_vegas")
        );

    py::classh<PropagatorChannelWeights, FunctionGenerator>(
        m, "PropagatorChannelWeights", pydoc::doc("PropagatorChannelWeights")
    )
        .def(
            py::init<
                const std::vector<Topology>&,
                const nested_vector3<std::size_t>&,
                const nested_vector2<std::size_t>&>(),
            py::arg("topologies"),
            py::arg("permutations"),
            py::arg("channel_indices"),
            pydoc::doc("PropagatorChannelWeights::PropagatorChannelWeights")
        );

    py::classh<SubchannelWeights, FunctionGenerator>(
        m, "SubchannelWeights", pydoc::doc("SubchannelWeights")
    )
        .def(
            py::init<
                const nested_vector2<Topology>&,
                const nested_vector3<std::size_t>&,
                const nested_vector2<std::size_t>>(),
            py::arg("topologies"),
            py::arg("permutations"),
            py::arg("channel_indices"),
            pydoc::doc("SubchannelWeights::SubchannelWeights")
        )
        .def(
            "channel_count",
            &SubchannelWeights::channel_count,
            pydoc::doc("SubchannelWeights::channel_count")
        );

    py::classh<MappingChannelWeights, FunctionGenerator>(
        m, "MappingChannelWeights", pydoc::doc("MappingChannelWeights")
    )
        .def(
            py::init<
                const std::vector<PhaseSpaceMapping>&,
                const nested_vector2<double>&,
                const std::vector<me_int_t>&,
                const nested_vector2<double>&,
                const std::vector<PhaseSpaceMapping>&>(),
            py::arg("mappings"),
            py::arg("flavor_masks"),
            py::arg("diagram_channels") = std::vector<me_int_t>{},
            py::arg("flavor_diagram_masks") = nested_vector2<double>{},
            py::arg("partner_mappings") = std::vector<PhaseSpaceMapping>{},
            pydoc::doc("MappingChannelWeights::MappingChannelWeights")
        )
        .def(
            "channel_count",
            &MappingChannelWeights::channel_count,
            pydoc::doc("MappingChannelWeights::channel_count")
        )
        .def(
            "mirror_beams",
            &MappingChannelWeights::mirror_beams,
            pydoc::doc("MappingChannelWeights::mirror_beams")
        )
        .def(
            "has_diagrams",
            &MappingChannelWeights::has_diagrams,
            pydoc::doc("MappingChannelWeights::has_diagrams")
        )
        .def(
            "has_partners",
            &MappingChannelWeights::has_partners,
            pydoc::doc("MappingChannelWeights::has_partners")
        );

    py::classh<MomentumPreprocessing, FunctionGenerator>(
        m, "MomentumPreprocessing", pydoc::doc("MomentumPreprocessing")
    )
        .def(
            py::init<std::size_t>(),
            py::arg("particle_count"),
            pydoc::doc("MomentumPreprocessing::MomentumPreprocessing")
        )
        .def(
            "output_dim",
            &MomentumPreprocessing::output_dim,
            pydoc::doc("MomentumPreprocessing::output_dim")
        );

    py::classh<ChannelWeightNetwork, FunctionGenerator>(
        m, "ChannelWeightNetwork", pydoc::doc("ChannelWeightNetwork")
    )
        .def(
            py::init<
                std::size_t,
                std::size_t,
                std::size_t,
                std::size_t,
                MLP::Activation,
                const std::string&,
                bool,
                DataType>(),
            py::arg("channel_count"),
            py::arg("particle_count"),
            py::arg("hidden_dim") = 32,
            py::arg("layers") = 3,
            py::arg("activation") = MLP::leaky_relu,
            py::arg("prefix") = "",
            py::arg("include_preprocessing") = true,
            py::arg("precision") = DataType::dt_float64,
            pydoc::doc("ChannelWeightNetwork::ChannelWeightNetwork")
        )
        .def("mlp", &ChannelWeightNetwork::mlp, pydoc::doc("ChannelWeightNetwork::mlp"))
        .def(
            "preprocessing",
            &ChannelWeightNetwork::preprocessing,
            pydoc::doc("ChannelWeightNetwork::preprocessing")
        )
        .def(
            "mask_name",
            &ChannelWeightNetwork::mask_name,
            pydoc::doc("ChannelWeightNetwork::mask_name")
        )
        .def(
            "initialize_globals",
            &ChannelWeightNetwork::initialize_globals,
            py::arg("context"),
            py::arg("seed") = std::nullopt,
            pydoc::doc("ChannelWeightNetwork::initialize_globals")
        );

    py::classh<DiscreteHistogram, FunctionGenerator>(
        m, "DiscreteHistogram", pydoc::doc("DiscreteHistogram")
    )
        .def(
            py::init<std::vector<std::size_t>>(),
            py::arg("option_counts"),
            pydoc::doc("DiscreteHistogram::DiscreteHistogram")
        );

    py::classh<DiscreteSampler, Mapping>(
        m, "DiscreteSampler", pydoc::doc("DiscreteSampler")
    )
        .def(
            py::init<
                const std::vector<std::size_t>&,
                const std::string&,
                const std::vector<std::size_t>&>(),
            py::arg("option_counts"),
            py::arg("prefix") = "",
            py::arg("dims_with_prior") = std::vector<std::size_t>{},
            pydoc::doc("DiscreteSampler::DiscreteSampler")
        )
        .def(
            "option_counts",
            &DiscreteSampler::option_counts,
            pydoc::doc("DiscreteSampler::option_counts")
        )
        .def(
            "prob_names",
            &DiscreteSampler::prob_names,
            pydoc::doc("DiscreteSampler::prob_names")
        )
        .def(
            "initialize_globals",
            &DiscreteSampler::initialize_globals,
            py::arg("context"),
            pydoc::doc("DiscreteSampler::initialize_globals")
        );

    py::classh<DiscreteFlow, Mapping>(m, "DiscreteFlow", pydoc::doc("DiscreteFlow"))
        .def(
            py::init<
                const std::vector<std::size_t>&,
                const std::string&,
                const std::vector<std::size_t>&,
                std::size_t,
                std::size_t,
                std::size_t,
                MLP::Activation,
                DataType,
                const std::string&,
                double,
                double>(),
            py::arg("option_counts"),
            py::arg("prefix") = "",
            py::arg("dims_with_prior") = std::vector<std::size_t>{},
            py::arg("condition_dim") = 0,
            py::arg("subnet_hidden_dim") = 32,
            py::arg("subnet_layers") = 3,
            py::arg("subnet_activation") = MLP::leaky_relu,
            py::arg("subnet_precision") = DataType::dt_float64,
            py::arg("prior_name") = "",
            py::arg("prior_floor") = 0.,
            py::arg("logit_bound") = 0.,
            pydoc::doc("DiscreteFlow::DiscreteFlow")
        )
        .def(
            "option_counts",
            &DiscreteFlow::option_counts,
            pydoc::doc("DiscreteFlow::option_counts")
        )
        .def(
            "condition_dim",
            &DiscreteFlow::condition_dim,
            pydoc::doc("DiscreteFlow::condition_dim")
        )
        .def(
            "initialize_globals",
            &DiscreteFlow::initialize_globals,
            py::arg("context"),
            py::arg("seed") = std::nullopt,
            pydoc::doc("DiscreteFlow::initialize_globals")
        );

    py::classh<DiscreteFlavorLevels, Mapping>(
        m, "DiscreteFlavorLevels", pydoc::doc("DiscreteFlavorLevels")
    )
        .def(
            py::init<
                const std::vector<me_int_t>&,
                const std::vector<me_int_t>&,
                const std::vector<double>&,
                const std::string&,
                std::size_t,
                double,
                double,
                std::size_t,
                std::size_t,
                MLP::Activation,
                DataType>(),
            py::arg("flavor_initials"),
            py::arg("flavor_contents"),
            py::arg("flavor_weights"),
            py::arg("prefix"),
            py::arg("condition_dim"),
            py::arg("prior_floor") = 0.,
            py::arg("logit_bound") = 0.,
            py::arg("subnet_hidden_dim") = 32,
            py::arg("subnet_layers") = 3,
            py::arg("subnet_activation") = MLP::leaky_relu,
            py::arg("subnet_precision") = DataType::dt_float64,
            pydoc::doc("DiscreteFlavorLevels::DiscreteFlavorLevels")
        )
        .def(
            "flavor_count",
            &DiscreteFlavorLevels::flavor_count,
            pydoc::doc("DiscreteFlavorLevels::flavor_count")
        )
        .def(
            "initial_count",
            &DiscreteFlavorLevels::initial_count,
            pydoc::doc("DiscreteFlavorLevels::initial_count")
        )
        .def(
            "content_count",
            &DiscreteFlavorLevels::content_count,
            pydoc::doc("DiscreteFlavorLevels::content_count")
        )
        .def(
            "condition_dim",
            &DiscreteFlavorLevels::condition_dim,
            pydoc::doc("DiscreteFlavorLevels::condition_dim")
        )
        .def(
            "initialize_globals",
            &DiscreteFlavorLevels::initialize_globals,
            py::arg("context"),
            py::arg("seed") = std::nullopt,
            pydoc::doc("DiscreteFlavorLevels::initialize_globals")
        );

    py::classh<ClusteringLine>(m, "ClusteringLine")
        .def(
            py::init<int, int, double, double>(),
            py::arg("mask"),
            py::arg("pdg_id"),
            py::arg("mass") = 0.,
            py::arg("width") = 0.
        )
        .def_readonly("mask", &ClusteringLine::mask)
        .def_readonly("pdg_id", &ClusteringLine::pdg_id)
        .def_readonly("mass", &ClusteringLine::mass)
        .def_readonly("width", &ClusteringLine::width);
    py::classh<ClusteringClass>(m, "ClusteringClass")
        .def(
            py::init<std::vector<int>, nested_vector2<ClusteringLine>>(),
            py::arg("external_pdg_ids"),
            py::arg("diagrams")
        )
        .def_readonly("external_pdg_ids", &ClusteringClass::external_pdg_ids)
        .def_readonly("diagrams", &ClusteringClass::diagrams);
    py::classh<MLMClustering, FunctionGenerator> mlm(m, "MLMClustering");
    add_enum<ScaleScheme>(
        mlm,
        "ScaleScheme",
        {
            {"clustering_mean", ScaleScheme::clustering_mean},
            {"madevent", ScaleScheme::madevent},
        }
    );
    add_enum<JetScaleScheme>(
        mlm,
        "JetScaleScheme",
        {
            {"emission", JetScaleScheme::emission},
            {"production", JetScaleScheme::production},
        }
    );
    add_enum<AlphasScheme>(
        mlm,
        "AlphasScheme",
        {
            {"none", AlphasScheme::none},
            {"per_vertex", AlphasScheme::per_vertex},
            {"geometric_mean", AlphasScheme::geometric_mean},
        }
    );
    add_enum<ClusteringMeasure>(
        mlm,
        "ClusteringMeasure",
        {
            {"fxfx", ClusteringMeasure::fxfx},
            {"madevent", ClusteringMeasure::madevent},
        }
    );
    add_enum<ClusteringHistory>(
        mlm,
        "ClusteringHistory",
        {
            {"all_diagrams", ClusteringHistory::all_diagrams},
            {"diagram", ClusteringHistory::diagram},
            {"madevent", ClusteringHistory::madevent},
        }
    );
    add_enum<ClusteringDiagramWeight>(
        mlm,
        "ClusteringDiagramWeight",
        {
            {"amplitude", ClusteringDiagramWeight::amplitude},
            {"propagator", ClusteringDiagramWeight::propagator},
        }
    );
    add_enum<PartonLineScheme>(
        mlm,
        "PartonLineScheme",
        {
            {"flavor", PartonLineScheme::flavor},
            {"goodjet", PartonLineScheme::goodjet},
        }
    );
    mlm.def(
           py::init<
               std::vector<Topology>,
               nested_vector3<std::size_t>,
               nested_vector2<std::size_t>,
               double,
               JetScaleScheme,
               ScaleScheme,
               std::unordered_map<int, int>,
               double,
               double,
               double,
               bool,
               std::vector<int>,
               int,
               PartonLineScheme,
               AlphasScheme,
               bool,
               ClusteringMeasure,
               ClusteringHistory,
               bool,
               ClusteringDiagramWeight>(),
           py::arg("topologies"),
           py::arg("permutations"),
           py::arg("diagram_indices"),
           py::arg("cm_energy"),
           py::arg("jet_scale_scheme") = JetScaleScheme::production,
           py::arg("scale_scheme") = ScaleScheme::clustering_mean,
           py::arg("pdg_color_types") = std::unordered_map<int, int>{},
           py::arg("xqcut") = 0.,
           py::arg("bw_cutoff") = 15.,
           py::arg("jet_radius") = 1.0,
           py::arg("hadronic") = true,
           py::arg("external_pdg_ids") = std::vector<int>{},
           py::arg("max_jet_flavor") = 4,
           py::arg("parton_line_scheme") = PartonLineScheme::goodjet,
           py::arg("alphas_scheme") = AlphasScheme::per_vertex,
           py::arg("pdf_reweighting") = true,
           py::arg("clustering_measure") = ClusteringMeasure::fxfx,
           py::arg("clustering_history") = ClusteringHistory::all_diagrams,
           py::arg("clustering_mean_pdf_ladder") = true,
           py::arg("diagram_weight") = ClusteringDiagramWeight::amplitude
    )
        .def(
            py::init<
                std::vector<ClusteringClass>,
                std::vector<me_int_t>,
                std::vector<double>,
                double,
                JetScaleScheme,
                ScaleScheme,
                std::unordered_map<int, int>,
                double,
                double,
                double,
                bool,
                int,
                PartonLineScheme,
                AlphasScheme,
                bool,
                ClusteringMeasure,
                bool,
                ClusteringHistory>(),
            py::arg("classes"),
            py::arg("flavor_classes"),
            py::arg("external_masses"),
            py::arg("cm_energy"),
            py::arg("jet_scale_scheme") = JetScaleScheme::production,
            py::arg("scale_scheme") = ScaleScheme::clustering_mean,
            py::arg("pdg_color_types") = std::unordered_map<int, int>{},
            py::arg("xqcut") = 0.,
            py::arg("bw_cutoff") = 15.,
            py::arg("jet_radius") = 1.0,
            py::arg("hadronic") = true,
            py::arg("max_jet_flavor") = 4,
            py::arg("parton_line_scheme") = PartonLineScheme::goodjet,
            py::arg("alphas_scheme") = AlphasScheme::per_vertex,
            py::arg("pdf_reweighting") = true,
            py::arg("clustering_measure") = ClusteringMeasure::fxfx,
            py::arg("clustering_mean_pdf_ladder") = true,
            py::arg("clustering_history") = ClusteringHistory::all_diagrams
        )
        .def_property_readonly("class_start_states", &MLMClustering::class_start_states)
        .def_property_readonly("flavor_classes", &MLMClustering::flavor_classes)
        .def_property(
            "global_name", &MLMClustering::global_name, &MLMClustering::set_global_name
        )
        .def(
            "initialize_globals", &MLMClustering::initialize_globals, py::arg("context")
        )
        .def_property_readonly("pdf_absolute_pdgs", &MLMClustering::pdf_absolute_pdgs)
        .def_property_readonly("clustering_measure", &MLMClustering::clustering_measure)
        .def_property_readonly("clustering_history", &MLMClustering::clustering_history)
        .def_property_readonly("diagram_weight", &MLMClustering::diagram_weight)
        .def_property_readonly("picks_diagram", &MLMClustering::picks_diagram)
        .def_property_readonly("pick_tables", &MLMClustering::pick_tables)
        .def_property_readonly("propagator_masses", &MLMClustering::propagator_masses)
        .def_property_readonly("propagator_widths", &MLMClustering::propagator_widths)
        .def_property_readonly(
            "diagram_start_states", &MLMClustering::diagram_start_states
        )
        .def_property_readonly(
            "cluster_state_machine", &MLMClustering::cluster_state_machine
        )
        .def_property_readonly("external_masses", &MLMClustering::external_masses)
        .def_property_readonly("bw_masses", &MLMClustering::bw_masses)
        .def_property_readonly("bw_widths", &MLMClustering::bw_widths);

    py::classh<MLMClusteringAlongDiagram, FunctionGenerator>(
        m, "MLMClusteringAlongDiagram"
    )
        .def(py::init<const MLMClustering&>(), py::arg("clustering"));

    py::classh<MLMClusteringWithFlavors, FunctionGenerator>(
        m, "MLMClusteringWithFlavors"
    )
        .def(
            py::init<const MLMClustering&, std::vector<me_int_t>>(),
            py::arg("clustering"),
            py::arg("leg_flavors")
        );

    py::classh<VegasGridOptimizer>(
        m, "VegasGridOptimizer", pydoc::doc("VegasGridOptimizer")
    )
        .def(
            "add_data",
            [](VegasGridOptimizer& opt, py::object values, py::object counts) {
                // the outputs of VegasHistogram, shape (1, dims, bins)
                opt.add_data(
                    dlpack_to_tensor(values, std::nullopt, 0),
                    dlpack_to_tensor(counts, std::nullopt, 1)
                );
            },
            py::arg("values"),
            py::arg("counts"),
            pydoc::doc("VegasGridOptimizer::add_data")
        )
        .def(
            "optimize",
            &VegasGridOptimizer::optimize,
            pydoc::doc("VegasGridOptimizer::optimize")
        )
        .def(
            py::init<const std::vector<ContextPtr>&, const std::string&, double>(),
            py::arg("contexts"),
            py::arg("grid_name"),
            py::arg("damping"),
            pydoc::doc("VegasGridOptimizer::VegasGridOptimizer")
        );

    py::classh<DiscreteOptimizer>(
        m, "DiscreteOptimizer", pydoc::doc("DiscreteOptimizer")
    )
        .def(
            "add_data",
            [](DiscreteOptimizer& opt, std::vector<py::object> values_and_counts) {
                // the outputs of DiscreteHistogram, shape (1, options)
                TensorVec input_tensors;
                for (std::size_t i = 0; auto& input : values_and_counts) {
                    input_tensors.push_back(dlpack_to_tensor(input, std::nullopt, i));
                    ++i;
                }
                opt.add_data(input_tensors);
            },
            py::arg("values_and_counts"),
            pydoc::doc("DiscreteOptimizer::add_data")
        )
        .def(
            "optimize",
            &DiscreteOptimizer::optimize,
            pydoc::doc("DiscreteOptimizer::optimize")
        )
        .def(
            py::init<
                const std::vector<ContextPtr>&,
                const std::vector<std::string>&,
                const std::vector<std::size_t>&>(),
            py::arg("contexts"),
            py::arg("prob_names"),
            py::arg("min_zero_counts") = std::vector<std::size_t>{},
            pydoc::doc("DiscreteOptimizer::DiscreteOptimizer")
        );

    py::classh<AdamOptimizer> adam(m, "AdamOptimizer", pydoc::doc("AdamOptimizer"));
    add_enum<AdamOptimizer::LRSchedule>(
        adam,
        "LRSchedule",
        {
            {"none", AdamOptimizer::none},
            {"cosine", AdamOptimizer::cosine},
        },
        "",
        pydoc::doc("AdamOptimizer::LRSchedule")
    );
    adam.def(
            py::init<
                const Function&,
                ContextPtr,
                double,
                AdamOptimizer::LRSchedule,
                std::size_t,
                double,
                double,
                double,
                double,
                double>(),
            py::arg("function"),
            py::arg("context"),
            py::arg("learning_rate"),
            py::arg("schedule") = AdamOptimizer::none,
            py::arg("step_count") = 0,
            py::arg("beta1") = 0.9,
            py::arg("beta2") = 0.999,
            py::arg("eps") = 1e-8,
            py::arg("grad_clip_threshold") = 0.0,
            py::arg("weight_decay") = 0.0,
            pydoc::doc("AdamOptimizer::AdamOptimizer")
    )
        .def(
            "step",
            [](AdamOptimizer& opt, std::vector<py::object> inputs) {
                DevicePtr device = opt.context()->device();
                TensorVec tensors;
                tensors.reserve(inputs.size());
                bool dlpack_version_cache = false;
                for (std::size_t i = 0;
                     auto [input, type] : zip(inputs, opt.input_types())) {
                    tensors.push_back(
                        dlpack_to_tensor(input, type, i, device, &dlpack_version_cache)
                    );
                    ++i;
                }
                py::gil_scoped_release release;
                return opt.step(tensors);
            },
            py::arg("inputs"),
            pydoc::doc("AdamOptimizer::step")
        )
        .def(
            "learning_rate",
            &AdamOptimizer::learning_rate,
            pydoc::doc("AdamOptimizer::learning_rate")
        )
        .def(
            "input_types",
            &AdamOptimizer::input_types,
            pydoc::doc("AdamOptimizer::input_types")
        )
        .def("context", &AdamOptimizer::context, pydoc::doc("AdamOptimizer::context"));

    py::classh<PdfGrid>(m, "PdfGrid", pydoc::doc("PdfGrid"))
        .def(
            py::init<const std::string&>(),
            py::arg("file"),
            pydoc::doc("PdfGrid::PdfGrid")
        )
        .def_readonly("x", &PdfGrid::x, pydoc::doc("PdfGrid::x"))
        .def_readonly("logx", &PdfGrid::logx, pydoc::doc("PdfGrid::logx"))
        .def_readonly("q", &PdfGrid::q, pydoc::doc("PdfGrid::q"))
        .def_readonly("logq2", &PdfGrid::logq2, pydoc::doc("PdfGrid::logq2"))
        .def_readonly("pids", &PdfGrid::pids, pydoc::doc("PdfGrid::pids"))
        .def_readonly("values", &PdfGrid::values, pydoc::doc("PdfGrid::values"))
        .def_readonly(
            "region_sizes", &PdfGrid::region_sizes, pydoc::doc("PdfGrid::region_sizes")
        )
        .def_property_readonly(
            "grid_point_count",
            &PdfGrid::grid_point_count,
            pydoc::doc("PdfGrid::grid_point_count")
        )
        .def_property_readonly(
            "q_count", &PdfGrid::q_count, pydoc::doc("PdfGrid::q_count")
        )
        .def(
            "coefficients_shape",
            &PdfGrid::coefficients_shape,
            py::arg("batch_dim") = false,
            pydoc::doc("PdfGrid::coefficients_shape")
        )
        .def(
            "logx_shape",
            &PdfGrid::logx_shape,
            py::arg("batch_dim") = false,
            pydoc::doc("PdfGrid::logx_shape")
        )
        .def(
            "logq2_shape",
            &PdfGrid::logq2_shape,
            py::arg("batch_dim") = false,
            pydoc::doc("PdfGrid::logq2_shape")
        )
        .def(
            "initialize_globals",
            &PdfGrid::initialize_globals,
            py::arg("context"),
            py::arg("prefix") = "",
            pydoc::doc("PdfGrid::initialize_globals")
        );

    py::classh<PartonDensity, FunctionGenerator>(
        m, "PartonDensity", pydoc::doc("PartonDensity")
    )
        .def(
            py::init<
                const PdfGrid&,
                const std::vector<int>&,
                bool,
                const std::string&>(),
            py::arg("grid"),
            py::arg("pids"),
            py::arg("dynamic_pid") = false,
            py::arg("prefix") = "",
            pydoc::doc("PartonDensity::PartonDensity")
        )
        .def(
            py::init<const CustomPdf&, const std::vector<int>&, int, bool>(),
            py::arg("custom_pdf"),
            py::arg("pids"),
            py::arg("beam_index"),
            py::arg("dynamic_pid") = false,
            pydoc::doc("PartonDensity::PartonDensity#2")
        );

    py::classh<EEPartonDensity, FunctionGenerator>(
        m, "EEPartonDensity", pydoc::doc("EEPartonDensity")
    )
        .def(
            py::init<
                const PdfGrid&,
                const std::vector<int>&,
                const std::vector<double>&,
                double,
                double,
                const std::string&>(),
            py::arg("grid"),
            py::arg("pids"),
            py::arg("exponent_offsets"),
            py::arg("alpha_em") = 0.007562397,
            py::arg("lepton_mass") = 0.511e-3,
            py::arg("prefix") = "",
            pydoc::doc("EEPartonDensity::EEPartonDensity")
        )
        .def(
            "initialize_globals",
            &EEPartonDensity::initialize_globals,
            py::arg("context"),
            pydoc::doc("EEPartonDensity::initialize_globals")
        );

    py::classh<EELuminosity, FunctionGenerator>(
        m, "EELuminosity", pydoc::doc("EELuminosity")
    )
        .def(
            py::init<
                const PdfGrid&,
                const std::vector<int>&,
                const std::vector<int>&,
                const std::vector<double>&,
                const std::vector<double>&,
                double,
                double,
                const std::string&,
                bool>(),
            py::arg("grid"),
            py::arg("pids1"),
            py::arg("pids2"),
            py::arg("exponent_offsets1"),
            py::arg("exponent_offsets2"),
            py::arg("alpha_em") = 0.007562397,
            py::arg("lepton_mass") = 0.511e-3,
            py::arg("prefix") = "",
            py::arg("beam_scales") = false,
            pydoc::doc("EELuminosity::EELuminosity")
        )
        .def_property_readonly(
            "beam_scales",
            &EELuminosity::beam_scales,
            pydoc::doc("EELuminosity::beam_scales")
        );

    py::classh<TabulatedLuminosity, FunctionGenerator>(
        m, "TabulatedLuminosity", pydoc::doc("TabulatedLuminosity")
    )
        .def(
            py::init<const PdfGrid&, const std::string&>(),
            py::arg("grid"),
            py::arg("prefix") = "",
            pydoc::doc("TabulatedLuminosity::TabulatedLuminosity")
        );

    py::classh<AlphaSGrid>(m, "AlphaSGrid", pydoc::doc("AlphaSGrid"))
        .def(
            py::init<const std::string&>(),
            py::arg("file"),
            pydoc::doc("AlphaSGrid::AlphaSGrid")
        )
        .def_readonly("q", &AlphaSGrid::q, pydoc::doc("AlphaSGrid::q"))
        .def_readonly("logq2", &AlphaSGrid::logq2, pydoc::doc("AlphaSGrid::logq2"))
        .def_readonly("values", &AlphaSGrid::values, pydoc::doc("AlphaSGrid::values"))
        .def_readonly(
            "region_sizes",
            &AlphaSGrid::region_sizes,
            pydoc::doc("AlphaSGrid::region_sizes")
        )
        .def_property_readonly(
            "q_count", &AlphaSGrid::q_count, pydoc::doc("AlphaSGrid::q_count")
        )
        .def(
            "coefficients_shape",
            &AlphaSGrid::coefficients_shape,
            py::arg("batch_dim") = false,
            pydoc::doc("AlphaSGrid::coefficients_shape")
        )
        .def(
            "logq2_shape",
            &AlphaSGrid::logq2_shape,
            py::arg("batch_dim") = false,
            pydoc::doc("AlphaSGrid::logq2_shape")
        )
        .def(
            "initialize_globals",
            &AlphaSGrid::initialize_globals,
            py::arg("context"),
            py::arg("prefix") = "",
            pydoc::doc("AlphaSGrid::initialize_globals")
        );

    py::classh<ElasticPhotonDensity, FunctionGenerator>(
        m, "ElasticPhotonDensity", pydoc::doc("ElasticPhotonDensity")
    )
        .def(py::init<>(), pydoc::doc("ElasticPhotonDensity::ElasticPhotonDensity"));

    py::classh<RunningCoupling, FunctionGenerator>(
        m, "RunningCoupling", pydoc::doc("RunningCoupling")
    )
        .def(
            py::init<const AlphaSGrid&, const std::string&>(),
            py::arg("grid"),
            py::arg("prefix") = "",
            pydoc::doc("RunningCoupling::RunningCoupling")
        );

    // the parts of the FKS integrand that take a PdfGrid or a RunningCoupling,
    // after these for their names in the signatures
    py::classh<NLOLuminosity, FunctionGenerator>(
        m, "NLOLuminosity", pydoc::doc("NLOLuminosity")
    )
        .def(
            py::init<
                const nested_vector3<me_int_t>&,
                const std::optional<PdfGrid>&,
                const std::optional<PdfGrid>&,
                const std::string&,
                const std::array<bool, 2>&,
                bool,
                const nested_vector2<double>&,
                const std::optional<EELuminosity>&,
                const std::array<int, 2>&,
                const std::string&,
                const std::array<bool, 2>&,
                bool>(),
            py::arg("flavors"),
            py::arg("pdf_grid") = std::nullopt,
            py::arg("pdf_grid2") = std::nullopt,
            py::arg("pdf2_prefix") = "beam2",
            py::arg("densities") = std::array<bool, 2>{true, true},
            py::arg("sum_flavors") = false,
            py::arg("factors") = nested_vector2<double>{},
            py::arg("lepton_luminosity") = std::nullopt,
            py::arg("lepton_pdgs") = std::array<int, 2>{0, 0},
            py::arg("pdf_prefix") = "",
            py::arg("photon_beams") = std::array<bool, 2>{false, false},
            py::arg("all_groups") = false,
            pydoc::doc("NLOLuminosity::NLOLuminosity")
        )
        .def(
            "sum_flavors",
            &NLOLuminosity::sum_flavors,
            pydoc::doc("NLOLuminosity::sum_flavors")
        )
        .def("lepton", &NLOLuminosity::lepton, pydoc::doc("NLOLuminosity::lepton"))
        .def(
            "group_count",
            &NLOLuminosity::group_count,
            pydoc::doc("NLOLuminosity::group_count")
        )
        .def(
            "all_groups",
            &NLOLuminosity::all_groups,
            pydoc::doc("NLOLuminosity::all_groups")
        )
        .def("has_pdf", &NLOLuminosity::has_pdf, pydoc::doc("NLOLuminosity::has_pdf"));

    fks_cross_section
        .def(
            py::init<
                const FKSSubtraction&,
                const FKSSoftVirtual&,
                const FKSWeights&,
                const std::optional<NLOCuts>&,
                const NLOScale&,
                const RunningCoupling&,
                const NLOLuminosity&,
                const NLOLuminosity&,
                const std::optional<NLOCuts>&,
                const std::vector<std::pair<double, double>>&,
                const std::vector<
                    std::tuple<RunningCoupling, NLOLuminosity, NLOLuminosity>>&>(),
            py::arg("subtraction"),
            py::arg("soft_virtual"),
            py::arg("weights"),
            py::arg("cuts"),
            py::arg("scale"),
            py::arg("running_coupling"),
            py::arg("luminosity"),
            py::arg("born_luminosity"),
            py::arg("nbody_cuts") = std::nullopt,
            py::arg("scale_variations") = std::vector<std::pair<double, double>>{},
            py::arg("pdf_variations") = std::vector<
                std::tuple<RunningCoupling, NLOLuminosity, NLOLuminosity>>{},
            pydoc::doc("FKSCrossSection::FKSCrossSection#2")
        )
        .def(
            "pdf_variation_count",
            [](const FKSCrossSection& self) { return self.pdf_variations().size(); },
            pydoc::doc("FKSCrossSection::pdf_variations")
        )
        .def(
            "scale_variations",
            &FKSCrossSection::scale_variations,
            pydoc::doc("FKSCrossSection::scale_variations")
        )
        .def(
            "running_coupling",
            &FKSCrossSection::running_coupling,
            pydoc::doc("FKSCrossSection::running_coupling")
        )
        .def(
            "luminosity",
            &FKSCrossSection::luminosity,
            pydoc::doc("FKSCrossSection::luminosity")
        )
        .def(
            "born_luminosity",
            &FKSCrossSection::born_luminosity,
            pydoc::doc("FKSCrossSection::born_luminosity")
        );

    py::classh<IterationState>(m, "IterationState", pydoc::doc("IterationState"));
    py::classh<SharedFunction>(m, "SharedFunction", pydoc::doc("SharedFunction"))
        .def(
            "function",
            &SharedFunction::function,
            pydoc::doc("SharedFunction::function")
        );
    py::classh<GeneratorIntegrand>(
        m, "GeneratorIntegrand", pydoc::doc("GeneratorIntegrand")
    )
        .def(
            "unweighted",
            &GeneratorIntegrand::unweighted,
            pydoc::doc("GeneratorIntegrand::unweighted")
        )
        .def(
            "event_types",
            &GeneratorIntegrand::event_types,
            pydoc::doc("GeneratorIntegrand::event_types")
        )
        .def(
            "common_part",
            &GeneratorIntegrand::common_part,
            pydoc::doc("GeneratorIntegrand::common_part")
        )
        .def(
            "shares_common_part",
            &GeneratorIntegrand::shares_common_part,
            pydoc::doc("GeneratorIntegrand::shares_common_part")
        );

    py::classh<CSBornChannelIntegrand, FunctionGenerator>(
        m, "CSBornChannelIntegrand", pydoc::doc("CSBornChannelIntegrand")
    )
        .def(
            py::init<
                const PhaseSpaceMapping&,
                const NLOCuts&,
                const NLOScale&,
                const RunningCoupling&,
                const NLOLuminosity&,
                const MatrixElement&,
                const std::optional<MatrixElement>&,
                const std::vector<int>&,
                std::size_t,
                double,
                double,
                const std::vector<double>&,
                const std::vector<double>&,
                const std::optional<CSInsertion>&,
                const std::optional<CSInsertion>&,
                const std::vector<bool>&,
                const std::vector<bool>&,
                const std::optional<CSCollinear>&,
                const std::optional<CSCollinear>&,
                const std::vector<NLOLuminosity>&,
                double,
                const std::optional<CustomFunction>&>(),
            py::arg("mapping"),
            py::arg("cuts"),
            py::arg("scale"),
            py::arg("running_coupling"),
            py::arg("luminosity"),
            py::arg("born"),
            py::arg("loop"),
            py::arg("color_representations"),
            py::arg("channel"),
            py::arg("g_ew"),
            py::arg("alpha"),
            py::arg("born_powers"),
            py::arg("nlo_powers"),
            py::arg("insertion"),
            py::arg("insertion_qed"),
            py::arg("qcd_corrected"),
            py::arg("qed_corrected"),
            py::arg("collinear"),
            py::arg("collinear_qed"),
            py::arg("convolution"),
            py::arg("energy"),
            py::arg("reference_scale") = std::nullopt,
            pydoc::doc("CSBornChannelIntegrand::CSBornChannelIntegrand")
        )
        .def(
            "random_dim",
            &CSBornChannelIntegrand::random_dim,
            pydoc::doc("CSBornChannelIntegrand::random_dim")
        )
        .def(
            "born_order_count",
            &CSBornChannelIntegrand::born_order_count,
            pydoc::doc("CSBornChannelIntegrand::born_order_count")
        )
        .def(
            "nlo_order_count",
            &CSBornChannelIntegrand::nlo_order_count,
            pydoc::doc("CSBornChannelIntegrand::nlo_order_count")
        )
        .def(
            "convolves",
            &CSBornChannelIntegrand::convolves,
            pydoc::doc("CSBornChannelIntegrand::convolves")
        );

    py::class_<CSRealDipole>(m, "CSRealDipole", pydoc::doc("CSRealDipole"))
        .def(
            py::init<
                const MatrixElement&,
                const NLOCuts&,
                const NLOScale&,
                const std::vector<std::size_t>&,
                std::size_t,
                std::size_t,
                const std::vector<int>&,
                const std::vector<double>&,
                const std::vector<bool>&,
                bool,
                double,
                double,
                double,
                int,
                int,
                const std::optional<CustomFunction>&>(),
            py::arg("born"),
            py::arg("cuts"),
            py::arg("scale"),
            py::arg("order"),
            py::arg("emitter"),
            py::arg("spectator"),
            py::arg("color_representations"),
            py::arg("born_powers"),
            py::arg("corrected"),
            py::arg("qed") = false,
            py::arg("charge") = 0.,
            py::arg("alpha") = 0.,
            py::arg("factor") = 1.,
            py::arg("spin_leg") = -1,
            py::arg("swap") = -1,
            py::arg("reference_scale") = std::nullopt,
            pydoc::doc("CSRealDipole::CSRealDipole")
        )
        .def_readonly("color_pair", &CSRealDipole::color_pair);

    py::classh<CSRealProcess, FunctionGenerator>(
        m, "CSRealProcess", pydoc::doc("CSRealProcess")
    )
        .def(
            py::init<
                const CSDipoles&,
                const std::vector<CSRealDipole>&,
                const std::vector<CSMapping>&,
                const std::vector<PhaseSpaceMapping>&,
                const NLOCuts&,
                const NLOScale&,
                const RunningCoupling&,
                const NLOLuminosity&,
                const MatrixElement&,
                const std::vector<double>&,
                double,
                double,
                const std::optional<CustomFunction>&>(),
            py::arg("dipoles"),
            py::arg("borns"),
            py::arg("dipole_channels"),
            py::arg("real_channels"),
            py::arg("cuts"),
            py::arg("scale"),
            py::arg("running_coupling"),
            py::arg("luminosity"),
            py::arg("real"),
            py::arg("real_powers"),
            py::arg("g_ew"),
            py::arg("energy"),
            py::arg("reference_scale") = std::nullopt,
            pydoc::doc("CSRealProcess::CSRealProcess")
        )
        .def(
            "channel_count",
            &CSRealProcess::channel_count,
            pydoc::doc("CSRealProcess::channel_count")
        )
        .def(
            "dipole_count",
            &CSRealProcess::dipole_count,
            pydoc::doc("CSRealProcess::dipole_count")
        );

    py::classh<CSRealChannelIntegrand, FunctionGenerator>(
        m, "CSRealChannelIntegrand", pydoc::doc("CSRealChannelIntegrand")
    )
        .def(
            py::init([](std::shared_ptr<CSRealProcess> process, std::size_t channel) {
                return std::make_unique<CSRealChannelIntegrand>(process, channel);
            }),
            py::arg("process"),
            py::arg("channel"),
            pydoc::doc("CSRealChannelIntegrand::CSRealChannelIntegrand")
        )
        .def(
            "random_dim",
            &CSRealChannelIntegrand::random_dim,
            pydoc::doc("CSRealChannelIntegrand::random_dim")
        )
        .def(
            "channel",
            &CSRealChannelIntegrand::channel,
            pydoc::doc("CSRealChannelIntegrand::channel")
        );

    py::classh<FKSChannelIntegrand, FunctionGenerator>(
        m, "FKSChannelIntegrand", pydoc::doc("FKSChannelIntegrand")
    )
        .def(
            py::init<
                const FKSKinematics&,
                const FKSSplittingKernels&,
                const NLOCuts&,
                const NLOScale&,
                const FKSCrossSection&,
                const MatrixElement&,
                const std::vector<MatrixElement>&,
                const std::optional<MatrixElement>&,
                const std::vector<me_int_t>&,
                const std::vector<me_int_t>&,
                const std::vector<int>&,
                std::size_t,
                double,
                double,
                const std::vector<double>&,
                const std::vector<double>&,
                double,
                const std::optional<CustomFunction>&,
                const std::vector<MatrixElement>&,
                const std::vector<me_int_t>&,
                const std::vector<me_int_t>&,
                const std::optional<EWSudakov>&,
                const std::optional<MatrixElement>&,
                double>(),
            py::arg("kinematics"),
            py::arg("kernels"),
            py::arg("cuts"),
            py::arg("born_scale"),
            py::arg("cross_section"),
            py::arg("born"),
            py::arg("reals"),
            py::arg("loop"),
            py::arg("real_indices"),
            py::arg("spin_legs"),
            py::arg("color_representations"),
            py::arg("channel"),
            py::arg("g_ew"),
            py::arg("alpha"),
            py::arg("tagged_nlo") = std::vector<double>{},
            py::arg("tagged_born") = std::vector<double>{},
            py::arg("tagged_alpha") = 1.,
            py::arg("reference_scale") = std::nullopt,
            py::arg("extras") = std::vector<MatrixElement>{},
            py::arg("extra_indices") = std::vector<me_int_t>{},
            py::arg("extra_spin_legs") = std::vector<me_int_t>{},
            py::arg("ew_sudakov") = std::nullopt,
            py::arg("ew_sudakov_blocks") = std::nullopt,
            py::arg("ew_sudakov_factor") = 1.,
            pydoc::doc("FKSChannelIntegrand::FKSChannelIntegrand")
        )
        .def(
            "born_input_count",
            &FKSChannelIntegrand::born_input_count,
            pydoc::doc("FKSChannelIntegrand::born_input_count")
        )
        .def(
            "configuration_count",
            &FKSChannelIntegrand::configuration_count,
            pydoc::doc("FKSChannelIntegrand::configuration_count")
        )
        .def(
            "born_order_count",
            &FKSChannelIntegrand::born_order_count,
            pydoc::doc("FKSChannelIntegrand::born_order_count")
        )
        .def(
            "nlo_order_count",
            &FKSChannelIntegrand::nlo_order_count,
            pydoc::doc("FKSChannelIntegrand::nlo_order_count")
        )
        .def(
            "born_particle_count",
            &FKSChannelIntegrand::born_particle_count,
            pydoc::doc("FKSChannelIntegrand::born_particle_count")
        );

    py::classh<MCatNLOSudakov>(m, "MCatNLOSudakov", pydoc::doc("MCatNLOSudakov"))
        .def(
            py::init<
                const std::vector<double>&,
                const std::vector<double>&,
                const std::vector<double>&>(),
            py::arg("scales"),
            py::arg("masses"),
            py::arg("values"),
            pydoc::doc("MCatNLOSudakov::MCatNLOSudakov")
        )
        .def_readonly(
            "scales", &MCatNLOSudakov::scales, pydoc::doc("MCatNLOSudakov::scales")
        )
        .def_readonly(
            "masses", &MCatNLOSudakov::masses, pydoc::doc("MCatNLOSudakov::masses")
        )
        .def_readonly(
            "values", &MCatNLOSudakov::values, pydoc::doc("MCatNLOSudakov::values")
        )
        .def(
            "initialize_globals",
            &MCatNLOSudakov::initialize_globals,
            py::arg("context"),
            py::arg("prefix") = "",
            pydoc::doc("MCatNLOSudakov::initialize_globals")
        );

    py::classh<MCatNLODelta, FunctionGenerator>(
        m, "MCatNLODelta", pydoc::doc("MCatNLODelta")
    )
        .def(
            py::init<
                const std::vector<FKSConfiguration>&,
                const nested_vector4<int>&,
                const nested_vector3<int>&,
                const std::vector<double>&,
                const std::vector<int>&,
                const nested_vector2<int>&,
                const MCatNLOSudakov&,
                const std::optional<PdfGrid>&,
                const std::optional<PdfGrid>&,
                const std::array<bool, 2>&,
                double,
                double,
                int,
                double,
                double,
                const std::string&,
                const std::string&,
                const std::string&>(),
            py::arg("configurations"),
            py::arg("event_colors"),
            py::arg("born_color_flows"),
            py::arg("born_masses"),
            py::arg("born_pdgs"),
            py::arg("beam_flavors"),
            py::arg("sudakov"),
            py::arg("pdf_grid"),
            py::arg("pdf_grid2") = std::nullopt,
            py::arg("densities") = std::array<bool, 2>{true, true},
            py::arg("charm_mass") = 0.,
            py::arg("bottom_mass") = 0.,
            py::arg("max_jet_flavor") = 4,
            py::arg("shower_scale_factor") = 1.,
            py::arg("collider_energy") = 13000.,
            py::arg("pdf_prefix") = "",
            py::arg("pdf2_prefix") = "beam2",
            py::arg("sudakov_prefix") = "",
            pydoc::doc("MCatNLODelta::MCatNLODelta")
        );

    py::classh<MCatNLOMassShell, FunctionGenerator>(
        m, "MCatNLOMassShell", pydoc::doc("MCatNLOMassShell")
    )
        .def(
            py::init<
                const std::vector<MCatNLOMassShell::SetMapping>&,
                const nested_vector2<double>&,
                const nested_vector2<double>&,
                const std::vector<me_int_t>&,
                const nested_vector2<me_int_t>&,
                std::size_t,
                double,
                double>(),
            py::arg("mappings"),
            py::arg("mc_masses"),
            py::arg("mg_masses"),
            py::arg("s_sets"),
            py::arg("h_sets"),
            py::arg("random_dim"),
            py::arg("beam_energy1"),
            py::arg("beam_energy2"),
            pydoc::doc("MCatNLOMassShell::MCatNLOMassShell")
        )
        .def(
            "set_count",
            &MCatNLOMassShell::set_count,
            pydoc::doc("MCatNLOMassShell::set_count")
        )
        .def(
            "particle_count",
            &MCatNLOMassShell::particle_count,
            pydoc::doc("MCatNLOMassShell::particle_count")
        )
        .def("kinds", &MCatNLOMassShell::kinds, pydoc::doc("MCatNLOMassShell::kinds"));

    py::classh<MCatNLOChannelIntegrand, FunctionGenerator>(
        m, "MCatNLOChannelIntegrand", pydoc::doc("MCatNLOChannelIntegrand")
    )
        .def(
            py::init<
                const FKSKinematics&,
                const FKSSplittingKernels&,
                const FKSSubtraction&,
                const FKSSoftVirtual&,
                const FKSCouplingOrders&,
                const MCatNLOShowerScale&,
                const std::vector<MCatNLOShowerScale>&,
                const nested_vector2<me_int_t>&,
                const MCatNLOHEventScale&,
                const MCatNLOColorFlow&,
                const MCatNLOSpinVector&,
                const MCatNLOBorn&,
                const MCatNLOCounterterm&,
                const MCatNLOSubtraction&,
                const NLOCuts&,
                const NLOScale&,
                const RunningCoupling&,
                const NLOLuminosity&,
                const nested_vector2<me_int_t>&,
                const std::vector<me_int_t>&,
                const nested_vector2<me_int_t>&,
                const MatrixElement&,
                const std::vector<MatrixElement>&,
                const std::optional<MatrixElement>&,
                const std::vector<me_int_t>&,
                const std::vector<me_int_t>&,
                const std::vector<int>&,
                std::size_t,
                std::size_t,
                double,
                double,
                const std::optional<MCatNLODelta>&>(),
            py::arg("kinematics"),
            py::arg("kernels"),
            py::arg("subtraction"),
            py::arg("soft_virtual"),
            py::arg("orders"),
            py::arg("shower_scale"),
            py::arg("real_shower_scales"),
            py::arg("real_channels"),
            py::arg("h_event_scale"),
            py::arg("color_flow"),
            py::arg("spin_vector"),
            py::arg("mc_born"),
            py::arg("counterterm"),
            py::arg("split"),
            py::arg("cuts"),
            py::arg("scale"),
            py::arg("running_coupling"),
            py::arg("luminosity"),
            py::arg("real_flavors"),
            py::arg("born_flavors"),
            py::arg("real_born_flavors"),
            py::arg("born"),
            py::arg("reals"),
            py::arg("loop"),
            py::arg("real_indices"),
            py::arg("spin_legs"),
            py::arg("color_representations"),
            py::arg("channel"),
            py::arg("nbody_configuration"),
            py::arg("g_ew"),
            py::arg("alpha"),
            py::arg("delta") = std::nullopt,
            pydoc::doc("MCatNLOChannelIntegrand::MCatNLOChannelIntegrand")
        )
        .def(
            "configuration_count",
            &MCatNLOChannelIntegrand::configuration_count,
            pydoc::doc("MCatNLOChannelIntegrand::configuration_count")
        )
        .def(
            "real_flavor_count",
            &MCatNLOChannelIntegrand::real_flavor_count,
            pydoc::doc("MCatNLOChannelIntegrand::real_flavor_count")
        )
        .def(
            "born_flavor_count",
            &MCatNLOChannelIntegrand::born_flavor_count,
            pydoc::doc("MCatNLOChannelIntegrand::born_flavor_count")
        )
        .def(
            "born_order_count",
            &MCatNLOChannelIntegrand::born_order_count,
            pydoc::doc("MCatNLOChannelIntegrand::born_order_count")
        )
        .def(
            "nlo_order_count",
            &MCatNLOChannelIntegrand::nlo_order_count,
            pydoc::doc("MCatNLOChannelIntegrand::nlo_order_count")
        )
        .def(
            "born_particle_count",
            &MCatNLOChannelIntegrand::born_particle_count,
            pydoc::doc("MCatNLOChannelIntegrand::born_particle_count")
        )
        .def(
            "nbody_configuration",
            &MCatNLOChannelIntegrand::nbody_configuration,
            pydoc::doc("MCatNLOChannelIntegrand::nbody_configuration")
        )
        .def_static(
            "line_types",
            &MCatNLOChannelIntegrand::line_types,
            pydoc::doc("MCatNLOChannelIntegrand::line_types")
        );

    py::classh<NLOIterationState, IterationState>(
        m, "NLOIterationState", pydoc::doc("NLOIterationState")
    )
        .def(
            py::init<
                const NamedVector<Type>&,
                const std::string&,
                const std::string&,
                const std::string&,
                std::size_t,
                double,
                double,
                double,
                bool>(),
            py::arg("event_types"),
            py::arg("probability_name"),
            py::arg("fraction_name"),
            py::arg("coefficients_name"),
            py::arg("configuration_count"),
            py::arg("virtual_fraction"),
            py::arg("min_virtual_fraction"),
            py::arg("floor"),
            py::arg("adapt_probabilities") = true,
            pydoc::doc("NLOIterationState::NLOIterationState")
        )
        .def(
            "read_globals",
            &NLOIterationState::read_globals,
            py::arg("context"),
            pydoc::doc("NLOIterationState::read_globals")
        )
        .def(
            "add",
            [](NLOIterationState& state, const std::vector<py::object>& events) {
                TensorVec tensors;
                for (std::size_t i = 0; auto& event : events) {
                    tensors.push_back(
                        dlpack_to_tensor(event, state.event_types().at(i), i + 1)
                    );
                    ++i;
                }
                state.add(tensors);
            },
            py::arg("events"),
            pydoc::doc("NLOIterationState::add")
        )
        .def(
            "end_iteration",
            &NLOIterationState::end_iteration,
            py::arg("contexts"),
            pydoc::doc("NLOIterationState::end_iteration")
        )
        .def("reset", &NLOIterationState::reset, pydoc::doc("NLOIterationState::reset"))
        .def("count", &NLOIterationState::count, pydoc::doc("NLOIterationState::count"))
        .def(
            "value_count",
            &NLOIterationState::value_count,
            pydoc::doc("NLOIterationState::value_count")
        )
        .def(
            "combination",
            &NLOIterationState::combination,
            py::arg("coefficients"),
            pydoc::doc("NLOIterationState::combination")
        )
        .def(
            "has_virtual",
            &NLOIterationState::has_virtual,
            pydoc::doc("NLOIterationState::has_virtual")
        )
        .def(
            "has_choice",
            &NLOIterationState::has_choice,
            pydoc::doc("NLOIterationState::has_choice")
        )
        .def(
            "virtual_fraction",
            &NLOIterationState::virtual_fraction,
            pydoc::doc("NLOIterationState::virtual_fraction")
        )
        .def(
            "virtual_ratios",
            &NLOIterationState::virtual_ratios,
            pydoc::doc("NLOIterationState::virtual_ratios")
        )
        .def(
            "virtual_coefficients",
            &NLOIterationState::virtual_coefficients,
            pydoc::doc("NLOIterationState::virtual_coefficients")
        )
        .def(
            "coefficient_sums_name",
            &NLOIterationState::coefficient_sums_name,
            pydoc::doc("NLOIterationState::coefficient_sums_name")
        )
        .def(
            "configuration_probabilities",
            &NLOIterationState::configuration_probabilities,
            pydoc::doc("NLOIterationState::configuration_probabilities")
        )
        .def(
            "iteration_std",
            &NLOIterationState::iteration_std,
            pydoc::doc("NLOIterationState::iteration_std")
        );

    py::classh<FKSIntegrand, FunctionGenerator, GeneratorIntegrand>(
        m, "FKSIntegrand", pydoc::doc("FKSIntegrand")
    )
        .def(
            py::init<
                const FKSChannelIntegrand&,
                const FKSIntegrand::AdaptiveMapping&,
                const std::string&,
                double,
                double,
                const std::optional<FKSObservableHistograms>&,
                double,
                const FKSIntegrand::AdaptiveDiscrete&,
                bool>(),
            py::arg("integrand"),
            py::arg("adaptive_map"),
            py::arg("prefix"),
            py::arg("virtual_fraction") = 1.,
            py::arg("min_virtual_fraction") = 0.005,
            py::arg("histograms") = std::nullopt,
            py::arg("floor") = 0.1,
            py::arg("discrete") = std::monostate{},
            py::arg("madnis_training") = false,
            pydoc::doc("FKSIntegrand::FKSIntegrand")
        )
        .def(
            "adaptive_map",
            &FKSIntegrand::adaptive_map,
            pydoc::doc("FKSIntegrand::adaptive_map")
        )
        .def("discrete", &FKSIntegrand::discrete, pydoc::doc("FKSIntegrand::discrete"))
        .def(
            "configuration_count",
            &FKSIntegrand::configuration_count,
            pydoc::doc("FKSIntegrand::configuration_count")
        )
        .def(
            "probability",
            &FKSIntegrand::probability,
            pydoc::doc("FKSIntegrand::probability")
        )
        .def(
            "initialize_globals",
            &FKSIntegrand::initialize_globals,
            py::arg("context"),
            pydoc::doc("FKSIntegrand::initialize_globals")
        )
        .def(
            "random_dim",
            &FKSIntegrand::random_dim,
            pydoc::doc("FKSIntegrand::random_dim")
        )
        .def(
            "probability_name",
            &FKSIntegrand::probability_name,
            pydoc::doc("FKSIntegrand::probability_name")
        )
        .def(
            "fraction_name",
            &FKSIntegrand::fraction_name,
            pydoc::doc("FKSIntegrand::fraction_name")
        )
        .def(
            "coefficients_name",
            &FKSIntegrand::coefficients_name,
            pydoc::doc("FKSIntegrand::coefficients_name")
        );

    py::classh<CSObservableHistograms, FunctionGenerator> cs_observable_histograms(
        m, "CSObservableHistograms", pydoc::doc("CSObservableHistograms")
    );
    py::classh<CSObservableHistograms::HistItem>(
        cs_observable_histograms,
        "HistItem",
        pydoc::doc("CSObservableHistograms::HistItem")
    )
        .def(
            py::init([](const std::vector<Observable>& observables,
                        double min,
                        double max,
                        std::size_t bin_count,
                        std::size_t jets) {
                return CSObservableHistograms::HistItem{
                    observables, min, max, bin_count, jets
                };
            }),
            py::arg("observables"),
            py::arg("min"),
            py::arg("max"),
            py::arg("bin_count"),
            py::arg("jet_count") = 0
        )
        .def_readonly(
            "observables",
            &CSObservableHistograms::HistItem::observables,
            pydoc::doc("CSObservableHistograms::HistItem::observables")
        )
        .def_readonly(
            "min",
            &CSObservableHistograms::HistItem::min,
            pydoc::doc("CSObservableHistograms::HistItem::min")
        )
        .def_readonly(
            "max",
            &CSObservableHistograms::HistItem::max,
            pydoc::doc("CSObservableHistograms::HistItem::max")
        )
        .def_readonly(
            "bin_count",
            &CSObservableHistograms::HistItem::bin_count,
            pydoc::doc("CSObservableHistograms::HistItem::bin_count")
        )
        .def_readonly(
            "jet_count",
            &CSObservableHistograms::HistItem::jet_count,
            pydoc::doc("CSObservableHistograms::HistItem::jet_count")
        );
    cs_observable_histograms
        .def(
            py::init<
                const std::vector<NLOJets>&,
                const std::vector<CSObservableHistograms::HistItem>&,
                bool>(),
            py::arg("jets"),
            py::arg("histograms"),
            py::arg("real"),
            pydoc::doc("CSObservableHistograms::CSObservableHistograms")
        )
        .def(
            "histograms",
            &CSObservableHistograms::histograms,
            pydoc::doc("CSObservableHistograms::histograms")
        )
        .def(
            "jets",
            &CSObservableHistograms::jets,
            pydoc::doc("CSObservableHistograms::jets")
        )
        .def(
            "real",
            &CSObservableHistograms::real,
            pydoc::doc("CSObservableHistograms::real")
        );

    py::classh<CSIntegrand, FunctionGenerator, GeneratorIntegrand> cs_integrand(
        m, "CSIntegrand", pydoc::doc("CSIntegrand")
    );
    // one constructor per channel integrand, whose variant has no default
    auto cs_integrand_init = [&]<typename ChannelIntegrand>() {
        cs_integrand.def(
            py::init([](const ChannelIntegrand& integrand,
                        const CSIntegrand::AdaptiveMapping& adaptive_map,
                        const std::string& prefix,
                        double virtual_fraction,
                        double min_virtual_fraction,
                        const std::optional<CSObservableHistograms>& histograms,
                        bool madnis_training) {
                return std::make_unique<CSIntegrand>(
                    integrand,
                    adaptive_map,
                    prefix,
                    virtual_fraction,
                    min_virtual_fraction,
                    histograms,
                    madnis_training
                );
            }),
            py::arg("integrand"),
            py::arg("adaptive_map"),
            py::arg("prefix"),
            py::arg("virtual_fraction") = 1.,
            py::arg("min_virtual_fraction") = 0.005,
            py::arg("histograms") = std::nullopt,
            py::arg("madnis_training") = false,
            pydoc::doc("CSIntegrand::CSIntegrand")
        );
    };
    cs_integrand_init.template operator()<CSBornChannelIntegrand>();
    cs_integrand_init.template operator()<CSRealChannelIntegrand>();
    cs_integrand
        .def(
            "adaptive_map",
            &CSIntegrand::adaptive_map,
            pydoc::doc("CSIntegrand::adaptive_map")
        )
        .def("nbody", &CSIntegrand::nbody, pydoc::doc("CSIntegrand::nbody"))
        .def(
            "probability",
            &CSIntegrand::probability,
            pydoc::doc("CSIntegrand::probability")
        )
        .def(
            "initialize_globals",
            &CSIntegrand::initialize_globals,
            py::arg("context"),
            pydoc::doc("CSIntegrand::initialize_globals")
        )
        .def(
            "random_dim",
            &CSIntegrand::random_dim,
            pydoc::doc("CSIntegrand::random_dim")
        )
        .def(
            "fraction_name",
            &CSIntegrand::fraction_name,
            pydoc::doc("CSIntegrand::fraction_name")
        )
        .def(
            "coefficients_name",
            &CSIntegrand::coefficients_name,
            pydoc::doc("CSIntegrand::coefficients_name")
        );

    py::classh<MCatNLOIntegrand, FunctionGenerator, GeneratorIntegrand>(
        m, "MCatNLOIntegrand", pydoc::doc("MCatNLOIntegrand")
    )
        .def(
            py::init<
                const MCatNLOChannelIntegrand&,
                const MCatNLOIntegrand::AdaptiveMapping&,
                const std::string&,
                double,
                double,
                bool,
                std::size_t,
                bool,
                const std::optional<MCatNLOMassShell>&>(),
            py::arg("integrand"),
            py::arg("adaptive_map"),
            py::arg("prefix"),
            py::arg("virtual_fraction") = 1.,
            py::arg("min_virtual_fraction") = 0.005,
            py::arg("events") = false,
            py::arg("subprocess_offset") = 0,
            py::arg("madnis_training") = false,
            py::arg("mass_shell") = std::nullopt,
            pydoc::doc("MCatNLOIntegrand::MCatNLOIntegrand")
        )
        .def(
            "events", &MCatNLOIntegrand::events, pydoc::doc("MCatNLOIntegrand::events")
        )
        .def(
            "adaptive_map",
            &MCatNLOIntegrand::adaptive_map,
            pydoc::doc("MCatNLOIntegrand::adaptive_map")
        )
        .def(
            "probability",
            &MCatNLOIntegrand::probability,
            pydoc::doc("MCatNLOIntegrand::probability")
        )
        .def(
            "initialize_globals",
            &MCatNLOIntegrand::initialize_globals,
            py::arg("context"),
            pydoc::doc("MCatNLOIntegrand::initialize_globals")
        )
        .def(
            "random_dim",
            &MCatNLOIntegrand::random_dim,
            pydoc::doc("MCatNLOIntegrand::random_dim")
        )
        .def(
            "fraction_name",
            &MCatNLOIntegrand::fraction_name,
            pydoc::doc("MCatNLOIntegrand::fraction_name")
        )
        .def(
            "coefficients_name",
            &MCatNLOIntegrand::coefficients_name,
            pydoc::doc("MCatNLOIntegrand::coefficients_name")
        );

    py::classh<EnergyScale, FunctionGenerator> scale(
        m, "EnergyScale", pydoc::doc("EnergyScale")
    );
    add_enum<EnergyScale::DynamicalScaleType>(
        scale,
        "DynamicalScaleType",
        {
            {"transverse_energy", EnergyScale::transverse_energy},
            {"transverse_mass", EnergyScale::transverse_mass},
            {"half_transverse_mass", EnergyScale::half_transverse_mass},
            {"partonic_energy", EnergyScale::partonic_energy},
        }
    );
    scale
        .def(
            py::init<std::size_t>(),
            py::arg("particle_count"),
            pydoc::doc("EnergyScale::EnergyScale")
        )
        .def(
            py::init<std::size_t, EnergyScale::DynamicalScaleType>(),
            py::arg("particle_count"),
            py::arg("type"),
            pydoc::doc("EnergyScale::EnergyScale#2")
        )
        .def(
            py::init<std::size_t, double>(),
            py::arg("particle_count"),
            py::arg("fixed_scale"),
            pydoc::doc("EnergyScale::EnergyScale#3")
        )
        .def(
            py::init<
                std::size_t,
                EnergyScale::DynamicalScaleType,
                bool,
                bool,
                double,
                double,
                double,
                double,
                const std::optional<CustomFunction>&,
                double,
                double>(),
            py::arg("particle_count"),
            py::arg("dynamical_scale_type"),
            py::arg("ren_scale_fixed"),
            py::arg("fact_scale_fixed"),
            py::arg("ren_scale"),
            py::arg("fact_scale1"),
            py::arg("fact_scale2"),
            py::arg("scale_factor") = 1.,
            py::arg("custom_scale") = std::nullopt,
            py::arg("min_scale") = 0.,
            py::arg("max_scale") = 0.,
            pydoc::doc("EnergyScale::EnergyScale#4")
        )
        .def(
            py::init<const MLMClustering&, double, double>(),
            py::arg("clustering"),
            py::arg("min_scale") = 0.,
            py::arg("max_scale") = 0.,
            pydoc::doc("EnergyScale::EnergyScale#5")
        )
        .def("is_mlm", &EnergyScale::is_mlm, pydoc::doc("EnergyScale::is_mlm"));

    py::classh<DifferentialCrossSection::CachedPdf>(
        m, "CachedPdf", pydoc::doc("DifferentialCrossSection::CachedPdf")
    )
        .def(py::init<>());
    py::classh<DifferentialCrossSection::CachedScale>(
        m, "CachedScale", pydoc::doc("DifferentialCrossSection::CachedScale")
    )
        .def(py::init<>());
    py::classh<DifferentialCrossSection, FunctionGenerator>(
        m, "DifferentialCrossSection", pydoc::doc("DifferentialCrossSection")
    )
        .def(
            py::init<
                const MatrixElement&,
                double,
                const std::optional<RunningCoupling>&,
                const std::variant<
                    std::monostate,
                    EnergyScale,
                    DifferentialCrossSection::CachedScale>&,
                const nested_vector2<me_int_t>&,
                const std::variant<
                    std::monostate,
                    PdfGrid,
                    DifferentialCrossSection::CachedPdf>&,
                const std::variant<
                    std::monostate,
                    PdfGrid,
                    DifferentialCrossSection::CachedPdf>&,
                bool,
                bool,
                bool>(),
            py::arg("matrix_element"),
            py::arg("cm_energy"),
            py::arg("running_coupling"),
            py::arg("energy_scale"),
            py::arg("pid_options") = nested_vector2<me_int_t>{},
            py::arg("pdf1") = std::monostate{},
            py::arg("pdf2") = std::monostate{},
            py::arg("input_momentum_fraction") = true,
            py::arg("decay") = false,
            py::arg("return_matrix_element") = false,
            pydoc::doc("DifferentialCrossSection::DifferentialCrossSection")
        )
        .def(
            "pid_options",
            &DifferentialCrossSection::pid_options,
            pydoc::doc("DifferentialCrossSection::pid_options")
        )
        .def(
            "has_pdf",
            &DifferentialCrossSection::has_pdf,
            py::arg("pdf_index"),
            pydoc::doc("DifferentialCrossSection::has_pdf")
        )
        .def(
            "matrix_element",
            &DifferentialCrossSection::matrix_element,
            pydoc::doc("DifferentialCrossSection::matrix_element")
        )
        .def(
            "running_coupling",
            &DifferentialCrossSection::running_coupling,
            pydoc::doc("DifferentialCrossSection::running_coupling")
        );

    py::classh<Unweighter, FunctionGenerator>(m, "Unweighter", pydoc::doc("Unweighter"))
        .def(
            py::init<const NamedVector<Type>&>(),
            py::arg("types"),
            pydoc::doc("Unweighter::Unweighter")
        );
    py::classh<BufferUnweighter, FunctionGenerator>(
        m, "BufferUnweighter", pydoc::doc("BufferUnweighter")
    )
        .def(
            py::init<const NamedVector<Type>&, double>(),
            py::arg("types"),
            py::arg("quantile") = 0.0,
            pydoc::doc("BufferUnweighter::BufferUnweighter")
        );
    py::classh<Integrand, FunctionGenerator, GeneratorIntegrand>(
        m, "Integrand", pydoc::doc("Integrand")
    )
        .def(
            py::init<
                const PhaseSpaceMapping&,
                const std::vector<DifferentialCrossSection>&,
                const Integrand::AdaptiveMapping&,
                const Integrand::AdaptiveDiscrete&,
                const Integrand::AdaptiveDiscrete&,
                const nested_vector2<me_int_t>&,
                const Integrand::PdfSource&,
                const std::optional<RunningCoupling>&,
                const std::optional<EnergyScale>&,
                const std::optional<PropagatorChannelWeights>&,
                const std::optional<SubchannelWeights>&,
                const std::optional<ChannelWeightNetwork>&,
                const nested_vector2<me_int_t>&,
                std::size_t,
                const std::vector<me_int_t>&,
                std::size_t,
                bool,
                bool,
                bool,
                const std::vector<std::size_t>&,
                const nested_vector2<std::size_t>&,
                const std::vector<std::size_t>&,
                const std::vector<double>&,
                const std::vector<bool>&,
                const std::vector<std::size_t>&,
                const std::vector<std::size_t>&,
                const std::vector<std::size_t>&,
                std::size_t,
                const std::optional<CustomFunction>&,
                const std::optional<PdfGrid>&,
                const std::optional<MappingChannelWeights>&,
                int,
                const std::optional<EELuminosity>&,
                const std::optional<TabulatedLuminosity>&,
                bool,
                const Integrand::AdaptiveDiscrete&>(),
            py::arg("mapping"),
            py::arg("diff_xs"),
            py::arg("adaptive_map") = std::monostate{},
            py::arg("discrete_sym") = std::monostate{},
            py::arg("discrete_flavor") = std::monostate{},
            py::arg("pid_options") = nested_vector2<me_int_t>{},
            py::arg("pdf_grid") = std::monostate{},
            py::arg("running_coupling") = std::nullopt,
            py::arg("energy_scale") = std::nullopt,
            py::arg("prop_chan_weights") = std::nullopt,
            py::arg("subchan_weights") = std::nullopt,
            py::arg("chan_weight_net") = std::nullopt,
            py::arg("first_chan_weight_remap") = nested_vector2<me_int_t>{},
            py::arg("first_remapped_chan_count") = 0,
            py::arg("second_chan_weight_remap") = std::vector<me_int_t>{},
            py::arg("second_remapped_chan_count") = 0,
            py::arg("madnis_training") = false,
            py::arg("drop_cuts_and_rescale") = false,
            py::arg("partial_weights") = false,
            py::arg("channel_indices") = std::vector<std::size_t>{},
            py::arg("active_flavors") = nested_vector2<std::size_t>{},
            py::arg("flavor_remap") = std::vector<std::size_t>{},
            py::arg("flavor_factors") = std::vector<double>{},
            py::arg("flavor_mirror") = std::vector<bool>{},
            py::arg("flavor_diff_xs_indices") = std::vector<std::size_t>{},
            py::arg("flavor_subproc_indices") = std::vector<std::size_t>{},
            py::arg("flavor_per_subproc_remap") = std::vector<std::size_t>{},
            py::arg("compressed_channel_weight_count") = 50,
            py::arg("custom_bias") = std::nullopt,
            py::arg("pdf_grid2") = std::nullopt,
            py::arg("mapping_chan_weights") = std::nullopt,
            py::arg("mlm_history_qcd_power") = -1,
            py::arg("lepton_luminosity") = std::nullopt,
            py::arg("tabulated_luminosity") = std::nullopt,
            py::arg("parton_density_output") = false,
            py::arg("discrete_helicity") = std::monostate{},
            pydoc::doc("Integrand::Integrand")
        )
        .def(
            "particle_count",
            &Integrand::particle_count,
            pydoc::doc("Integrand::particle_count")
        )
        .def(
            "madnis_training",
            &Integrand::madnis_training,
            pydoc::doc("Integrand::madnis_training")
        )
        .def(
            "vegas_grid_name",
            &Integrand::vegas_grid_name,
            pydoc::doc("Integrand::vegas_grid_name")
        )
        .def(
            "vegas_dimension",
            &Integrand::vegas_dimension,
            pydoc::doc("Integrand::vegas_dimension")
        )
        .def(
            "vegas_bin_count",
            &Integrand::vegas_bin_count,
            pydoc::doc("Integrand::vegas_bin_count")
        )
        .def("mapping", &Integrand::mapping, pydoc::doc("Integrand::mapping"))
        .def("diff_xs", &Integrand::diff_xs, pydoc::doc("Integrand::diff_xs"))
        .def(
            "adaptive_map",
            &Integrand::adaptive_map,
            pydoc::doc("Integrand::adaptive_map")
        )
        .def(
            "discrete_sym",
            &Integrand::discrete_sym,
            pydoc::doc("Integrand::discrete_sym")
        )
        .def(
            "discrete_flavor",
            &Integrand::discrete_flavor,
            pydoc::doc("Integrand::discrete_flavor")
        )
        .def(
            "discrete_helicity",
            &Integrand::discrete_helicity,
            pydoc::doc("Integrand::discrete_helicity")
        )
        .def(
            "energy_scale",
            &Integrand::energy_scale,
            pydoc::doc("Integrand::energy_scale")
        )
        .def(
            "mapping_chan_weights",
            &Integrand::mapping_chan_weights,
            pydoc::doc("Integrand::mapping_chan_weights")
        )
        .def(
            "prop_chan_weights",
            &Integrand::prop_chan_weights,
            pydoc::doc("Integrand::prop_chan_weights")
        )
        .def(
            "chan_weight_net",
            &Integrand::chan_weight_net,
            pydoc::doc("Integrand::chan_weight_net")
        )
        .def("random_dim", &Integrand::random_dim, pydoc::doc("Integrand::random_dim"))
        .def(
            "latent_dims", &Integrand::latent_dims, pydoc::doc("Integrand::latent_dims")
        )
        .def(
            "channel_indices",
            &Integrand::channel_indices,
            pydoc::doc("Integrand::channel_indices")
        )
        .def(
            "active_flavors",
            &Integrand::active_flavors,
            pydoc::doc("Integrand::active_flavors")
        )
        .def(
            "set_flavor_prior_factors",
            &Integrand::set_flavor_prior_factors,
            py::arg("factors"),
            pydoc::doc("Integrand::set_flavor_prior_factors")
        )
        .def_readonly_static(
            "matrix_element_inputs",
            &Integrand::matrix_element_inputs,
            pydoc::doc("Integrand::matrix_element_inputs")
        )
        .def_readonly_static(
            "matrix_element_outputs",
            &Integrand::matrix_element_outputs,
            pydoc::doc("Integrand::matrix_element_outputs")
        );
    py::classh<MultiChannelIntegrand, FunctionGenerator>(
        m, "MultiChannelIntegrand", pydoc::doc("MultiChannelIntegrand")
    )
        .def(
            py::init<const std::vector<std::shared_ptr<Integrand>>&, bool>(),
            py::arg("integrands"),
            py::arg("return_sizes") = false,
            pydoc::doc("MultiChannelIntegrand::MultiChannelIntegrand")
        );
    py::classh<IntegrandProbability, FunctionGenerator>(
        m, "IntegrandProbability", pydoc::doc("IntegrandProbability")
    )
        .def(
            py::init<const Integrand&>(),
            py::arg("integrand"),
            pydoc::doc("IntegrandProbability::IntegrandProbability")
        );

    py::classh<MadnisLoss, FunctionGenerator>(m, "MadnisLoss", pydoc::doc("MadnisLoss"))
        .def(
            py::init<
                const std::vector<std::shared_ptr<FunctionGenerator>>&,
                const std::optional<ChannelWeightNetwork>&,
                double,
                std::size_t>(),
            py::arg("functions"),
            py::arg("cwnet"),
            py::arg("softclip_threshold") = 0.0,
            py::arg("compressed_channel_weight_count") = 50,
            pydoc::doc("MadnisLoss::MadnisLoss")
        );

    add_enum<Verbosity>(
        m,
        "Verbosity",
        {
            {"silent", Verbosity::silent},
            {"log", Verbosity::log},
            {"pretty", Verbosity::pretty},
        },
        "",
        pydoc::doc("Verbosity")
    );

    py::classh<MadnisTraining::Config>(
        m, "MadnisConfig", pydoc::doc("MadnisTraining::Config")
    )
        .def(py::init<>())
        .def_readwrite(
            "learning_rate",
            &MadnisTraining::Config::learning_rate,
            pydoc::doc("MadnisTraining::Config::learning_rate")
        )
        .def_readwrite(
            "batches",
            &MadnisTraining::Config::batches,
            pydoc::doc("MadnisTraining::Config::batches")
        )
        .def_readwrite(
            "log_interval",
            &MadnisTraining::Config::log_interval,
            pydoc::doc("MadnisTraining::Config::log_interval")
        )
        .def_readwrite(
            "integration_history_length",
            &MadnisTraining::Config::integration_history_length,
            pydoc::doc("MadnisTraining::Config::integration_history_length")
        )
        .def_readwrite(
            "channel_dropping_interval",
            &MadnisTraining::Config::channel_dropping_interval,
            pydoc::doc("MadnisTraining::Config::channel_dropping_interval")
        )
        .def_readwrite(
            "channel_dropping_threshold",
            &MadnisTraining::Config::channel_dropping_threshold,
            pydoc::doc("MadnisTraining::Config::channel_dropping_threshold")
        )
        .def_readwrite(
            "cpu_generator_batch_size",
            &MadnisTraining::Config::cpu_generator_batch_size,
            pydoc::doc("MadnisTraining::Config::cpu_generator_batch_size")
        )
        .def_readwrite(
            "gpu_generator_batch_size",
            &MadnisTraining::Config::gpu_generator_batch_size,
            pydoc::doc("MadnisTraining::Config::gpu_generator_batch_size")
        )
        .def_readwrite(
            "gpu_generator_batch_granularity",
            &MadnisTraining::Config::gpu_generator_batch_granularity,
            pydoc::doc("MadnisTraining::Config::gpu_generator_batch_granularity")
        )
        .def_readwrite(
            "generator_target_size_factor",
            &MadnisTraining::Config::generator_target_size_factor,
            pydoc::doc("MadnisTraining::Config::generator_target_size_factor")
        )
        .def_readwrite(
            "batch_size_offset",
            &MadnisTraining::Config::batch_size_offset,
            pydoc::doc("MadnisTraining::Config::batch_size_offset")
        )
        .def_readwrite(
            "batch_size_per_channel",
            &MadnisTraining::Config::batch_size_per_channel,
            pydoc::doc("MadnisTraining::Config::batch_size_per_channel")
        )
        .def_readwrite(
            "uniform_channel_ratio",
            &MadnisTraining::Config::uniform_channel_ratio,
            pydoc::doc("MadnisTraining::Config::uniform_channel_ratio")
        )
        .def_readwrite(
            "lr_schedule",
            &MadnisTraining::Config::lr_schedule,
            pydoc::doc("MadnisTraining::Config::lr_schedule")
        )
        .def_readwrite(
            "adam_beta1",
            &MadnisTraining::Config::adam_beta1,
            pydoc::doc("MadnisTraining::Config::adam_beta1")
        )
        .def_readwrite(
            "adam_beta2",
            &MadnisTraining::Config::adam_beta2,
            pydoc::doc("MadnisTraining::Config::adam_beta2")
        )
        .def_readwrite(
            "adam_eps",
            &MadnisTraining::Config::adam_eps,
            pydoc::doc("MadnisTraining::Config::adam_eps")
        )
        .def_readwrite(
            "adam_weight_decay",
            &MadnisTraining::Config::adam_weight_decay,
            pydoc::doc("MadnisTraining::Config::adam_weight_decay")
        )
        .def_readwrite(
            "grad_clip_threshold",
            &MadnisTraining::Config::grad_clip_threshold,
            pydoc::doc("MadnisTraining::Config::grad_clip_threshold")
        )
        .def_readwrite(
            "buffer_capacity",
            &MadnisTraining::Config::buffer_capacity,
            pydoc::doc("MadnisTraining::Config::buffer_capacity")
        )
        .def_readwrite(
            "minimum_buffer_size",
            &MadnisTraining::Config::minimum_buffer_size,
            pydoc::doc("MadnisTraining::Config::minimum_buffer_size")
        )
        .def_readwrite(
            "buffered_steps_fraction",
            &MadnisTraining::Config::buffered_steps_fraction,
            pydoc::doc("MadnisTraining::Config::buffered_steps_fraction")
        )
        .def_readwrite(
            "buffer_skip_batches",
            &MadnisTraining::Config::buffer_skip_batches,
            pydoc::doc("MadnisTraining::Config::buffer_skip_batches")
        )
        .def_readwrite(
            "buffer_unweighting_quantile",
            &MadnisTraining::Config::buffer_unweighting_quantile,
            pydoc::doc("MadnisTraining::Config::buffer_unweighting_quantile")
        )
        .def_readwrite(
            "fixed_cwnet_fraction",
            &MadnisTraining::Config::fixed_cwnet_fraction,
            pydoc::doc("MadnisTraining::Config::fixed_cwnet_fraction")
        )
        .def_readwrite(
            "softclip_threshold",
            &MadnisTraining::Config::softclip_threshold,
            pydoc::doc("MadnisTraining::Config::softclip_threshold")
        )
        .def_readwrite(
            "compressed_channel_weight_count",
            &MadnisTraining::Config::compressed_channel_weight_count,
            pydoc::doc("MadnisTraining::Config::compressed_channel_weight_count")
        );

    py::classh<MadnisTraining>(m, "MadnisTraining", pydoc::doc("MadnisTraining"))
        .def(
            py::init<
                ContextPtr,
                ContextPtr,
                const MadnisTraining::Config&,
                const std::vector<std::shared_ptr<GeneratorIntegrand>>&,
                const std::optional<ChannelWeightNetwork>&,
                std::optional<std::uint64_t>,
                std::size_t,
                const nested_vector2<std::size_t>&>(),
            py::arg("generator_context"),
            py::arg("optimizer_context"),
            py::arg("config"),
            py::arg("integrands"),
            py::arg("cwnet"),
            py::arg("seed") = std::nullopt,
            py::arg("channel_index_offset") = 0,
            py::arg("channel_resonances") = nested_vector2<std::size_t>{},
            pydoc::doc("MadnisTraining::MadnisTraining")
        )
        .def(
            "train_step",
            &MadnisTraining::train_step,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("batch_index"),
            pydoc::doc("MadnisTraining::train_step")
        )
        .def(
            "active_channels",
            &MadnisTraining::active_channels,
            pydoc::doc("MadnisTraining::active_channels")
        )
        .def(
            "active_channel_count",
            &MadnisTraining::active_channel_count,
            pydoc::doc("MadnisTraining::active_channel_count")
        )
        .def_property_readonly(
            "config", &MadnisTraining::config, pydoc::doc("MadnisTraining::config")
        );

    py::classh<StatusFile>(m, "StatusFile", pydoc::doc("StatusFile"))
        .def(
            py::init<const std::string&, double>(),
            py::arg("file_name"),
            py::arg("min_interval_sec") = 10.0,
            pydoc::doc("StatusFile::StatusFile")
        )
        .def(
            "write",
            [](StatusFile& status_file, const std::string& content, bool force_write) {
                status_file.write(nlohmann::json::parse(content), force_write);
            },
            py::arg("content"),
            py::arg("force_write") = false,
            pydoc::doc("StatusFile::write")
        );

    py::classh<MultiMadnisTraining::TrainingArgs>(
        m, "TrainingArgs", pydoc::doc("MultiMadnisTraining::TrainingArgs")
    )
        .def(
            py::init<
                const MadnisTraining::Config&,
                const std::vector<std::shared_ptr<GeneratorIntegrand>>&,
                const std::optional<ChannelWeightNetwork>&,
                const nested_vector2<std::size_t>&>(),
            py::arg("config"),
            py::arg("integrands"),
            py::arg("cwnet"),
            py::arg("channel_resonances") = nested_vector2<std::size_t>{}
        );

    py::classh<MultiMadnisTraining>(
        m, "MultiMadnisTraining", pydoc::doc("MultiMadnisTraining")
    )
        .def(
            py::init<
                ContextPtr,
                ContextPtr,
                const std::vector<MultiMadnisTraining::TrainingArgs>&,
                Verbosity,
                std::shared_ptr<StatusFile>,
                std::optional<std::uint64_t>>(),
            py::arg("generator_context"),
            py::arg("optimizer_context"),
            py::arg("training_args"),
            py::arg("verbosity"),
            py::arg("status_file") = std::shared_ptr<StatusFile>(),
            py::arg("seed") = std::nullopt,
            pydoc::doc("MultiMadnisTraining::MultiMadnisTraining")
        )
        .def(
            "train",
            &MultiMadnisTraining::train,
            py::call_guard<py::gil_scoped_release>(),
            pydoc::doc("MultiMadnisTraining::train")
        )
        .def(
            "active_channels",
            &MultiMadnisTraining::active_channels,
            pydoc::doc("MultiMadnisTraining::active_channels")
        );

    py::classh<GeneratorConfig>(m, "GeneratorConfig", pydoc::doc("GeneratorConfig"))
        .def(py::init<>())
        .def_readwrite(
            "target_count",
            &GeneratorConfig::target_count,
            pydoc::doc("GeneratorConfig::target_count")
        )
        .def_readwrite(
            "vegas_damping",
            &GeneratorConfig::vegas_damping,
            pydoc::doc("GeneratorConfig::vegas_damping")
        )
        .def_readwrite(
            "adaptive_discrete",
            &GeneratorConfig::adaptive_discrete,
            pydoc::doc("GeneratorConfig::adaptive_discrete")
        )
        .def_readwrite(
            "vegas_absolute_weights",
            &GeneratorConfig::vegas_absolute_weights,
            pydoc::doc("GeneratorConfig::vegas_absolute_weights")
        )
        .def_readwrite(
            "vegas_adaptive",
            &GeneratorConfig::vegas_adaptive,
            pydoc::doc("GeneratorConfig::vegas_adaptive")
        )
        .def_readwrite(
            "max_overweight_truncation",
            &GeneratorConfig::max_overweight_truncation,
            pydoc::doc("GeneratorConfig::max_overweight_truncation")
        )
        .def_readwrite(
            "freeze_max_weight_after",
            &GeneratorConfig::freeze_max_weight_after,
            pydoc::doc("GeneratorConfig::freeze_max_weight_after")
        )
        .def_readwrite(
            "start_batch_size",
            &GeneratorConfig::start_batch_size,
            pydoc::doc("GeneratorConfig::start_batch_size")
        )
        .def_readwrite(
            "max_batch_size",
            &GeneratorConfig::max_batch_size,
            pydoc::doc("GeneratorConfig::max_batch_size")
        )
        .def_readwrite(
            "survey_min_iters",
            &GeneratorConfig::survey_min_iters,
            pydoc::doc("GeneratorConfig::survey_min_iters")
        )
        .def_readwrite(
            "survey_max_iters",
            &GeneratorConfig::survey_max_iters,
            pydoc::doc("GeneratorConfig::survey_max_iters")
        )
        .def_readwrite(
            "survey_target_precision",
            &GeneratorConfig::survey_target_precision,
            pydoc::doc("GeneratorConfig::survey_target_precision")
        )
        .def_readwrite(
            "optimization_patience",
            &GeneratorConfig::optimization_patience,
            pydoc::doc("GeneratorConfig::optimization_patience")
        )
        .def_readwrite(
            "optimization_threshold",
            &GeneratorConfig::optimization_threshold,
            pydoc::doc("GeneratorConfig::optimization_threshold")
        )
        .def_readwrite(
            "cpu_batch_size",
            &GeneratorConfig::cpu_batch_size,
            pydoc::doc("GeneratorConfig::cpu_batch_size")
        )
        .def_readwrite(
            "gpu_batch_size",
            &GeneratorConfig::gpu_batch_size,
            pydoc::doc("GeneratorConfig::gpu_batch_size")
        )
        .def_readwrite(
            "verbosity",
            &GeneratorConfig::verbosity,
            pydoc::doc("GeneratorConfig::verbosity")
        )
        .def_readwrite(
            "write_live_data",
            &GeneratorConfig::write_live_data,
            pydoc::doc("GeneratorConfig::write_live_data")
        )
        .def_readwrite(
            "combine_thread_count",
            &GeneratorConfig::combine_thread_count,
            pydoc::doc("GeneratorConfig::combine_thread_count")
        )
        .def_readwrite(
            "cut_efficiency_threshold",
            &GeneratorConfig::cut_efficiency_threshold,
            pydoc::doc("GeneratorConfig::cut_efficiency_threshold")
        )
        .def_readwrite(
            "max_cut_repetitions",
            &GeneratorConfig::max_cut_repetitions,
            pydoc::doc("GeneratorConfig::max_cut_repetitions")
        )
        .def_readwrite(
            "finish_remaining_fraction",
            &GeneratorConfig::finish_remaining_fraction,
            pydoc::doc("GeneratorConfig::finish_remaining_fraction")
        )
        .def_readwrite(
            "max_batch_fraction",
            &GeneratorConfig::max_batch_fraction,
            pydoc::doc("GeneratorConfig::max_batch_fraction")
        )
        .def_readwrite(
            "batch_overshoot_sigma",
            &GeneratorConfig::batch_overshoot_sigma,
            pydoc::doc("GeneratorConfig::batch_overshoot_sigma")
        )
        .def_readwrite(
            "mlm_hardest_shower_scale",
            &GeneratorConfig::mlm_hardest_shower_scale,
            pydoc::doc("GeneratorConfig::mlm_hardest_shower_scale")
        )
        .def_readwrite(
            "mlm_collider_energy",
            &GeneratorConfig::mlm_collider_energy,
            pydoc::doc("GeneratorConfig::mlm_collider_energy")
        )
        .def_readwrite(
            "mlm_max_jet_flavor",
            &GeneratorConfig::mlm_max_jet_flavor,
            pydoc::doc("GeneratorConfig::mlm_max_jet_flavor")
        )
        .def_readwrite(
            "alpha_qed",
            &GeneratorConfig::alpha_qed,
            pydoc::doc("GeneratorConfig::alpha_qed")
        );

    m.def(
        "compute_generation_batch_event_count",
        &compute_generation_batch_event_count,
        py::arg("count_target"),
        py::arg("count_unweighted"),
        py::arg("count_requested"),
        py::arg("abs_cross_section_count"),
        py::arg("abs_cross_section_rel_error"),
        py::arg("config"),
        pydoc::doc("compute_generation_batch_event_count")
    );

    m.def(
        "select_combine_channel_index",
        &select_combine_channel_index,
        py::arg("cum_counts"),
        py::arg("random_index"),
        pydoc::doc("select_combine_channel_index")
    );

    py::classh<GeneratorStatus>(m, "GeneratorStatus", pydoc::doc("GeneratorStatus"))
        .def(py::init<>())
        .def_readwrite(
            "subprocess",
            &GeneratorStatus::subprocess,
            pydoc::doc("GeneratorStatus::subprocess")
        )
        .def_readwrite(
            "name", &GeneratorStatus::name, pydoc::doc("GeneratorStatus::name")
        )
        .def_readwrite(
            "mean", &GeneratorStatus::mean, pydoc::doc("GeneratorStatus::mean")
        )
        .def_readwrite(
            "error", &GeneratorStatus::error, pydoc::doc("GeneratorStatus::error")
        )
        .def_readwrite(
            "mean_abs",
            &GeneratorStatus::mean_abs,
            pydoc::doc("GeneratorStatus::mean_abs")
        )
        .def_readwrite(
            "error_abs",
            &GeneratorStatus::error_abs,
            pydoc::doc("GeneratorStatus::error_abs")
        )
        .def_readwrite(
            "rel_std_dev",
            &GeneratorStatus::rel_std_dev,
            pydoc::doc("GeneratorStatus::rel_std_dev")
        )
        .def_readwrite(
            "count", &GeneratorStatus::count, pydoc::doc("GeneratorStatus::count")
        )
        .def_readwrite(
            "count_opt",
            &GeneratorStatus::count_opt,
            pydoc::doc("GeneratorStatus::count_opt")
        )
        .def_readwrite(
            "count_after_cuts",
            &GeneratorStatus::count_after_cuts,
            pydoc::doc("GeneratorStatus::count_after_cuts")
        )
        .def_readwrite(
            "count_after_cuts_opt",
            &GeneratorStatus::count_after_cuts_opt,
            pydoc::doc("GeneratorStatus::count_after_cuts_opt")
        )
        .def_readwrite(
            "count_unweighted",
            &GeneratorStatus::count_unweighted,
            pydoc::doc("GeneratorStatus::count_unweighted")
        )
        .def_readwrite(
            "count_target",
            &GeneratorStatus::count_target,
            pydoc::doc("GeneratorStatus::count_target")
        )
        .def_readwrite(
            "iterations",
            &GeneratorStatus::iterations,
            pydoc::doc("GeneratorStatus::iterations")
        )
        .def_readwrite(
            "iters_without_improvement",
            &GeneratorStatus::iters_without_improvement,
            pydoc::doc("GeneratorStatus::iters_without_improvement")
        )
        .def_readwrite(
            "optimized",
            &GeneratorStatus::optimized,
            pydoc::doc("GeneratorStatus::optimized")
        )
        .def_readwrite(
            "done", &GeneratorStatus::done, pydoc::doc("GeneratorStatus::done")
        )
        .def_readwrite(
            "count_invalid_step_values",
            &GeneratorStatus::count_invalid_step_values,
            pydoc::doc("GeneratorStatus::count_invalid_step_values")
        );

    py::classh<Histogram>(m, "Histogram", pydoc::doc("Histogram"))
        .def_readonly("name", &Histogram::name, pydoc::doc("Histogram::name"))
        .def_readonly("min", &Histogram::min, pydoc::doc("Histogram::min"))
        .def_readonly("max", &Histogram::max, pydoc::doc("Histogram::max"))
        .def_readonly(
            "bin_values", &Histogram::bin_values, pydoc::doc("Histogram::bin_values")
        )
        .def_readonly(
            "bin_errors", &Histogram::bin_errors, pydoc::doc("Histogram::bin_errors")
        );

    py::classh<LHEHeader>(m, "LHEHeader", pydoc::doc("LHEHeader"))
        .def(
            py::init<std::string, std::string, bool>(),
            py::arg("name") = "",
            py::arg("content") = "",
            py::arg("escape_content") = false
        )
        .def_readwrite("name", &LHEHeader::name, pydoc::doc("LHEHeader::name"))
        .def_readwrite("content", &LHEHeader::content, pydoc::doc("LHEHeader::content"))
        .def_readwrite(
            "escape_content",
            &LHEHeader::escape_content,
            pydoc::doc("LHEHeader::escape_content")
        );
    py::classh<LHEProcess>(m, "LHEProcess", pydoc::doc("LHEProcess"))
        .def(
            py::init<double, double, double, int>(),
            py::arg("cross_section") = 0.,
            py::arg("cross_section_error") = 0.,
            py::arg("max_weight") = 0.,
            py::arg("process_id") = 0
        )
        .def_readwrite(
            "cross_section",
            &LHEProcess::cross_section,
            pydoc::doc("LHEProcess::cross_section")
        )
        .def_readwrite(
            "cross_section_error",
            &LHEProcess::cross_section_error,
            pydoc::doc("LHEProcess::cross_section_error")
        )
        .def_readwrite(
            "max_weight", &LHEProcess::max_weight, pydoc::doc("LHEProcess::max_weight")
        )
        .def_readwrite(
            "process_id", &LHEProcess::process_id, pydoc::doc("LHEProcess::process_id")
        );
    py::classh<LHEMeta>(m, "LHEMeta", pydoc::doc("LHEMeta"))
        .def(
            py::init<
                int,
                int,
                double,
                double,
                int,
                int,
                int,
                int,
                int,
                std::vector<LHEProcess>,
                std::vector<LHEHeader>>(),
            py::arg("beam1_pdg_id") = 0,
            py::arg("beam2_pdg_id") = 0,
            py::arg("beam1_energy") = 0.,
            py::arg("beam2_energy") = 0.,
            py::arg("beam1_pdf_authors") = 0,
            py::arg("beam2_pdf_authors") = 0,
            py::arg("beam1_pdf_id") = 0,
            py::arg("beam2_pdf_id") = 0,
            py::arg("weight_mode") = 0,
            py::arg("processes") = std::vector<LHEProcess>{},
            py::arg("headers") = std::vector<LHEHeader>{}
        )
        .def_readwrite(
            "beam1_pdg_id", &LHEMeta::beam1_pdg_id, pydoc::doc("LHEMeta::beam1_pdg_id")
        )
        .def_readwrite(
            "beam2_pdg_id", &LHEMeta::beam2_pdg_id, pydoc::doc("LHEMeta::beam2_pdg_id")
        )
        .def_readwrite(
            "beam1_energy", &LHEMeta::beam1_energy, pydoc::doc("LHEMeta::beam1_energy")
        )
        .def_readwrite(
            "beam2_energy", &LHEMeta::beam2_energy, pydoc::doc("LHEMeta::beam2_energy")
        )
        .def_readwrite(
            "beam1_pdf_authors",
            &LHEMeta::beam1_pdf_authors,
            pydoc::doc("LHEMeta::beam1_pdf_authors")
        )
        .def_readwrite(
            "beam2_pdf_authors",
            &LHEMeta::beam2_pdf_authors,
            pydoc::doc("LHEMeta::beam2_pdf_authors")
        )
        .def_readwrite(
            "beam1_pdf_id", &LHEMeta::beam1_pdf_id, pydoc::doc("LHEMeta::beam1_pdf_id")
        )
        .def_readwrite(
            "beam2_pdf_id", &LHEMeta::beam2_pdf_id, pydoc::doc("LHEMeta::beam2_pdf_id")
        )
        .def_readwrite(
            "weight_mode", &LHEMeta::weight_mode, pydoc::doc("LHEMeta::weight_mode")
        )
        .def_readwrite(
            "processes", &LHEMeta::processes, pydoc::doc("LHEMeta::processes")
        )
        .def_readwrite("headers", &LHEMeta::headers, pydoc::doc("LHEMeta::headers"));
    py::classh<LHEParticle>(m, "LHEParticle", pydoc::doc("LHEParticle"))
        .def(
            py::init<
                int,
                int,
                int,
                int,
                int,
                int,
                double,
                double,
                double,
                double,
                double,
                double,
                double>(),
            py::arg("pdg_id") = 0,
            py::arg("status_code") = 0,
            py::arg("mother1") = 0,
            py::arg("mother2") = 0,
            py::arg("color") = 0,
            py::arg("anti_color") = 0,
            py::arg("px") = 0.,
            py::arg("py") = 0.,
            py::arg("pz") = 0.,
            py::arg("energy") = 0.,
            py::arg("mass") = 0.,
            py::arg("lifetime") = 0.,
            py::arg("spin") = 0.
        )
        .def_readonly_static("status_incoming", &LHEParticle::status_incoming)
        .def_readonly_static("status_outgoing", &LHEParticle::status_outgoing)
        .def_readonly_static(
            "status_intermediate_resonance", &LHEParticle::status_intermediate_resonance
        )
        .def_readwrite(
            "pdg_id", &LHEParticle::pdg_id, pydoc::doc("LHEParticle::pdg_id")
        )
        .def_readwrite(
            "status_code",
            &LHEParticle::status_code,
            pydoc::doc("LHEParticle::status_code")
        )
        .def_readwrite(
            "mother1", &LHEParticle::mother1, pydoc::doc("LHEParticle::mother1")
        )
        .def_readwrite(
            "mother2", &LHEParticle::mother2, pydoc::doc("LHEParticle::mother2")
        )
        .def_readwrite("color", &LHEParticle::color, pydoc::doc("LHEParticle::color"))
        .def_readwrite(
            "anti_color",
            &LHEParticle::anti_color,
            pydoc::doc("LHEParticle::anti_color")
        )
        .def_readwrite("px", &LHEParticle::px, pydoc::doc("LHEParticle::px"))
        .def_readwrite("py", &LHEParticle::py, pydoc::doc("LHEParticle::py"))
        .def_readwrite("pz", &LHEParticle::pz, pydoc::doc("LHEParticle::pz"))
        .def_readwrite(
            "energy", &LHEParticle::energy, pydoc::doc("LHEParticle::energy")
        )
        .def_readwrite("mass", &LHEParticle::mass, pydoc::doc("LHEParticle::mass"))
        .def_readwrite(
            "lifetime", &LHEParticle::lifetime, pydoc::doc("LHEParticle::lifetime")
        )
        .def_readwrite("spin", &LHEParticle::spin, pydoc::doc("LHEParticle::spin"))
        .def_readwrite(
            "cluster_scale",
            &LHEParticle::cluster_scale,
            pydoc::doc("LHEParticle::cluster_scale")
        );
    py::classh<LHEEvent>(m, "LHEEvent", pydoc::doc("LHEEvent"))
        .def(
            py::init<int, double, double, double, double, std::vector<LHEParticle>>(),
            py::arg("process_id") = 0,
            py::arg("weight") = 0.,
            py::arg("scale") = 0.,
            py::arg("alpha_qed") = 0.,
            py::arg("alpha_qcd") = 0.,
            py::arg("particles") = std::vector<LHEParticle>{}
        )
        .def_readwrite(
            "process_id", &LHEEvent::process_id, pydoc::doc("LHEEvent::process_id")
        )
        .def_readwrite("weight", &LHEEvent::weight, pydoc::doc("LHEEvent::weight"))
        .def_readwrite("scale", &LHEEvent::scale, pydoc::doc("LHEEvent::scale"))
        .def_readwrite(
            "alpha_qed", &LHEEvent::alpha_qed, pydoc::doc("LHEEvent::alpha_qed")
        )
        .def_readwrite(
            "alpha_qcd", &LHEEvent::alpha_qcd, pydoc::doc("LHEEvent::alpha_qcd")
        )
        .def_readwrite(
            "particles", &LHEEvent::particles, pydoc::doc("LHEEvent::particles")
        )
        .def_readwrite(
            "rwgt_ids", &LHEEvent::rwgt_ids, pydoc::doc("LHEEvent::rwgt_ids")
        )
        .def_readwrite("rwgt", &LHEEvent::rwgt, pydoc::doc("LHEEvent::rwgt"))
        .def_readwrite(
            "beamstrahlung",
            &LHEEvent::beamstrahlung,
            pydoc::doc("LHEEvent::beamstrahlung")
        )
        .def_readwrite("comment", &LHEEvent::comment, pydoc::doc("LHEEvent::comment"))
        .def_readwrite(
            "has_cluster_scales",
            &LHEEvent::has_cluster_scales,
            pydoc::doc("LHEEvent::has_cluster_scales")
        )
        .def_readwrite("mu_r", &LHEEvent::mu_r, pydoc::doc("LHEEvent::mu_r"))
        .def_readwrite("mu_f1", &LHEEvent::mu_f1, pydoc::doc("LHEEvent::mu_f1"))
        .def_readwrite("mu_f2", &LHEEvent::mu_f2, pydoc::doc("LHEEvent::mu_f2"))
        .def_readwrite(
            "has_scales", &LHEEvent::has_scales, pydoc::doc("LHEEvent::has_scales")
        )
        .def(
            "format",
            [](const LHEEvent& event) {
                std::string buffer;
                event.format_to(buffer);
                return buffer;
            },
            pydoc::doc("LHEEvent::format_to")
        );
    m.def(
        "apply_mlm_hardest_shower_scale",
        &apply_mlm_hardest_shower_scale,
        py::arg("event"),
        py::arg("collider_energy"),
        py::arg("max_jet_flavor"),
        pydoc::doc("apply_mlm_hardest_shower_scale")
    );
    m.def(
        "apply_mlm_collider_shower_scale",
        &apply_mlm_collider_shower_scale,
        py::arg("event"),
        py::arg("collider_energy"),
        py::arg("max_jet_flavor"),
        pydoc::doc("apply_mlm_collider_shower_scale")
    );
    py::classh<LHECompleter::SubprocArgs>(
        m, "SubprocArgs", pydoc::doc("LHECompleter::SubprocArgs")
    )
        .def(
            py::init<
                int,
                std::vector<Topology>,
                nested_vector3<std::size_t>,
                nested_vector2<std::size_t>,
                nested_vector3<std::size_t>,
                nested_vector2<std::tuple<int, int>>,
                std::unordered_map<int, int>,
                nested_vector2<double>,
                nested_vector3<int>,
                nested_vector3<int>,
                nested_vector2<double>,
                std::string>(),
            py::arg("process_id") = 0,
            py::arg("topologies") = std::vector<Topology>{},
            py::arg("permutations") = nested_vector3<std::size_t>{},
            py::arg("diagram_indices") = nested_vector2<std::size_t>{},
            py::arg("diagram_color_indices") = nested_vector3<std::size_t>{},
            py::arg("color_flows") = nested_vector2<std::tuple<int, int>>{},
            py::arg("pdg_color_types") = std::unordered_map<int, int>{},
            py::arg("helicities") = nested_vector2<double>{},
            py::arg("pdg_ids") = nested_vector3<int>{},
            py::arg("diagram_propagator_pdgs") = nested_vector3<int>{},
            py::arg("pdg_id_weights") = nested_vector2<double>{},
            py::arg("event_comment") = std::string()
        )
        .def_readwrite(
            "event_comment",
            &LHECompleter::SubprocArgs::event_comment,
            pydoc::doc("LHECompleter::SubprocArgs::event_comment")
        )
        .def_readwrite(
            "process_id",
            &LHECompleter::SubprocArgs::process_id,
            pydoc::doc("LHECompleter::SubprocArgs::process_id")
        )
        .def_readwrite(
            "topologies",
            &LHECompleter::SubprocArgs::topologies,
            pydoc::doc("LHECompleter::SubprocArgs::topologies")
        )
        .def_readwrite(
            "permutations",
            &LHECompleter::SubprocArgs::permutations,
            pydoc::doc("LHECompleter::SubprocArgs::permutations")
        )
        .def_readwrite(
            "diagram_indices",
            &LHECompleter::SubprocArgs::diagram_indices,
            pydoc::doc("LHECompleter::SubprocArgs::diagram_indices")
        )
        .def_readwrite(
            "diagram_color_indices",
            &LHECompleter::SubprocArgs::diagram_color_indices,
            pydoc::doc("LHECompleter::SubprocArgs::diagram_color_indices")
        )
        .def_readwrite(
            "color_flows",
            &LHECompleter::SubprocArgs::color_flows,
            pydoc::doc("LHECompleter::SubprocArgs::color_flows")
        )
        .def_readwrite(
            "pdg_color_types",
            &LHECompleter::SubprocArgs::pdg_color_types,
            pydoc::doc("LHECompleter::SubprocArgs::pdg_color_types")
        )
        .def_readwrite(
            "helicities",
            &LHECompleter::SubprocArgs::helicities,
            pydoc::doc("LHECompleter::SubprocArgs::helicities")
        )
        .def_readwrite(
            "pdg_ids",
            &LHECompleter::SubprocArgs::pdg_ids,
            pydoc::doc("LHECompleter::SubprocArgs::pdg_ids")
        )
        .def_readwrite(
            "diagram_propagator_pdgs",
            &LHECompleter::SubprocArgs::diagram_propagator_pdgs,
            pydoc::doc("LHECompleter::SubprocArgs::diagram_propagator_pdgs")
        )
        .def_readwrite(
            "pdg_id_weights",
            &LHECompleter::SubprocArgs::pdg_id_weights,
            pydoc::doc("LHECompleter::SubprocArgs::pdg_id_weights")
        );
    py::classh<MixMaxRandom>(m, "MixMaxRandom", pydoc::doc("MixMaxRandom"))
        .def(py::init<>(), pydoc::doc("MixMaxRandom::MixMaxRandom"))
        .def(
            py::init<std::uint64_t>(),
            py::arg("seed"),
            pydoc::doc("MixMaxRandom::MixMaxRandom#3")
        );
    py::classh<LHECompleter>(m, "LHECompleter", pydoc::doc("LHECompleter"))
        .def(
            py::init<const std::vector<LHECompleter::SubprocArgs>&, double>(),
            py::arg("subproc_args"),
            py::arg("bw_cutoff"),
            pydoc::doc("LHECompleter::LHECompleter")
        )
        .def(
            "complete_event_data",
            &LHECompleter::complete_event_data,
            py::arg("event"),
            py::arg("subprocess_index"),
            py::arg("diagram_index"),
            py::arg("color_index"),
            py::arg("flavor_index"),
            py::arg("helicity_index"),
            py::arg("rand_gen"),
            pydoc::doc("LHECompleter::complete_event_data")
        )
        .def(
            "save",
            &LHECompleter::save,
            py::arg("file"),
            pydoc::doc("LHECompleter::save")
        )
        .def_static(
            "load",
            &LHECompleter::load,
            py::arg("file"),
            pydoc::doc("LHECompleter::load")
        )
        .def_property_readonly(
            "max_particle_count",
            &LHECompleter::max_particle_count,
            pydoc::doc("LHECompleter::max_particle_count")
        );
    py::classh<LHEFileWriter>(m, "LHEFileWriter", pydoc::doc("LHEFileWriter"))
        .def(
            py::init<const std::string&, const LHEMeta&, DevicePtr, int>(),
            py::arg("file_name"),
            py::arg("meta"),
            py::arg("gzip_device") = nullptr,
            py::arg("gzip_algorithm") = default_gzip_algorithm,
            pydoc::doc("LHEFileWriter::LHEFileWriter")
        )
        .def(
            "write",
            &LHEFileWriter::write,
            py::arg("event"),
            pydoc::doc("LHEFileWriter::write")
        )
        .def(
            "write_string",
            &LHEFileWriter::write_string,
            py::arg("str"),
            pydoc::doc("LHEFileWriter::write_string")
        )
        .def("close", &LHEFileWriter::close, pydoc::doc("LHEFileWriter::close"));

    m.def(
        "format_si_prefix",
        &format_si_prefix,
        py::arg("value"),
        pydoc::doc("format_si_prefix")
    );
    m.def(
        "format_with_error",
        &format_with_error,
        py::arg("value"),
        py::arg("error"),
        pydoc::doc("format_with_error")
    );
    m.def(
        "format_progress",
        &format_progress,
        py::arg("progress"),
        py::arg("width"),
        pydoc::doc("format_progress")
    );
    py::classh<PrettyBox>(m, "PrettyBox", pydoc::doc("PrettyBox"))
        .def(
            py::init<
                const std::string&,
                std::size_t,
                const std::vector<std::size_t>&,
                std::size_t,
                std::size_t>(),
            py::arg("title"),
            py::arg("rows"),
            py::arg("columns"),
            py::arg("offset") = 0,
            py::arg("box_width") = 91,
            pydoc::doc("PrettyBox::PrettyBox#2")
        )
        .def(
            "set_row",
            &PrettyBox::set_row,
            py::arg("row"),
            py::arg("values"),
            pydoc::doc("PrettyBox::set_row")
        )
        .def(
            "set_column",
            &PrettyBox::set_column,
            py::arg("column"),
            py::arg("values"),
            pydoc::doc("PrettyBox::set_column")
        )
        .def(
            "set_cell",
            &PrettyBox::set_cell,
            py::arg("row"),
            py::arg("column"),
            py::arg("value"),
            pydoc::doc("PrettyBox::set_cell")
        )
        .def(
            "print_first", &PrettyBox::print_first, pydoc::doc("PrettyBox::print_first")
        )
        .def(
            "print_update",
            &PrettyBox::print_update,
            pydoc::doc("PrettyBox::print_update")
        )
        .def_property_readonly(
            "line_count", &PrettyBox::line_count, pydoc::doc("PrettyBox::line_count")
        );

    py::classh<ChannelEventGenerator>(
        m, "ChannelEventGenerator", pydoc::doc("ChannelEventGenerator")
    )
        .def_static(
            "load",
            &ChannelEventGenerator::load,
            py::arg("channel_file"),
            py::arg("contexts"),
            py::arg("event_file"),
            py::arg("weight_file"),
            py::arg("config"),
            pydoc::doc("ChannelEventGenerator::load")
        )
        .def_static(
            "load_json",
            &ChannelEventGenerator::load_json,
            py::arg("channel_json"),
            py::arg("contexts"),
            py::kw_only(),
            py::arg("event_file") = "",
            py::arg("weight_file") = "",
            py::arg("config"),
            pydoc::doc("ChannelEventGenerator::load_json")
        )
        .def(
            py::init<
                const std::vector<ContextPtr>&,
                const GeneratorIntegrand&,
                const std::string&,
                const std::string&,
                const GeneratorConfig&,
                std::size_t,
                const std::string&,
                const std::optional<ObservableHistograms>&>(),
            py::arg("contexts"),
            py::arg("integrand"),
            py::arg("event_file"),
            py::arg("weight_file"),
            py::arg("config"),
            py::arg("subprocess_index"),
            py::arg("name"),
            py::arg("histograms"),
            pydoc::doc("ChannelEventGenerator::ChannelEventGenerator")
        )
        .def(
            "status",
            &ChannelEventGenerator::status,
            pydoc::doc("ChannelEventGenerator::status")
        )
        .def(
            "unweighted",
            &ChannelEventGenerator::unweighted,
            pydoc::doc("ChannelEventGenerator::unweighted")
        )
        .def(
            "iteration_state",
            &ChannelEventGenerator::iteration_state,
            pydoc::doc("ChannelEventGenerator::iteration_state")
        )
        .def(
            "cross_section",
            [](const ChannelEventGenerator& channel) {
                auto& integral = channel.cross_section();
                double error = integral.count() > 1 ? integral.error() : 0.;
                return std::make_tuple(integral.mean(), error, integral.count());
            },
            pydoc::doc("ChannelEventGenerator::cross_section")
        )
        .def(
            "histograms",
            &ChannelEventGenerator::histograms,
            pydoc::doc("ChannelEventGenerator::histograms")
        )
        .def(
            "save",
            &ChannelEventGenerator::save,
            py::arg("save"),
            pydoc::doc("ChannelEventGenerator::save")
        )
        .def(
            "to_json",
            &ChannelEventGenerator::to_json,
            py::arg("include_estimates") = false,
            pydoc::doc("ChannelEventGenerator::to_json")
        )
        .def(
            "set_fixed_max_weight",
            &ChannelEventGenerator::set_fixed_max_weight,
            py::arg("max_weight"),
            pydoc::doc("ChannelEventGenerator::set_fixed_max_weight")
        )
        .def(
            "max_weight",
            &ChannelEventGenerator::max_weight,
            pydoc::doc("ChannelEventGenerator::max_weight")
        )
        .def(
            "step_max_weight",
            &ChannelEventGenerator::step_max_weight,
            py::arg("step"),
            pydoc::doc("ChannelEventGenerator::step_max_weight")
        )
        .def(
            "max_overweight_truncation",
            &ChannelEventGenerator::max_overweight_truncation,
            pydoc::doc("ChannelEventGenerator::max_overweight_truncation")
        )
        .def(
            "freeze_max_weight_after",
            &ChannelEventGenerator::freeze_max_weight_after,
            pydoc::doc("ChannelEventGenerator::freeze_max_weight_after")
        )
        .def(
            "set_target_count",
            &ChannelEventGenerator::set_target_count,
            py::arg("target_count"),
            py::arg("tighten_max_weight") = true,
            pydoc::doc("ChannelEventGenerator::set_target_count")
        )
        .def(
            "apply_step_truncation_budgets",
            &ChannelEventGenerator::apply_step_truncation_budgets,
            pydoc::doc("ChannelEventGenerator::apply_step_truncation_budgets")
        )
        .def(
            "set_fixed_step_max_weight",
            &ChannelEventGenerator::set_fixed_step_max_weight,
            py::arg("step"),
            py::arg("max_weight"),
            pydoc::doc("ChannelEventGenerator::set_fixed_step_max_weight")
        );

    py::classh<WeightingStep> weighting_step(
        m, "WeightingStep", pydoc::doc("WeightingStep")
    );
    add_enum<WeightingStep::Mode>(
        weighting_step,
        "Mode",
        {
            {"unweight", WeightingStep::unweight},
            {"reweight", WeightingStep::reweight},
        }
    );
    weighting_step
        .def(
            py::init(
                [](const std::vector<MatrixElement>& matrix_elements,
                   WeightingStep::Mode mode,
                   double max_overweight_truncation,
                   std::size_t freeze_max_weight_after,
                   const std::vector<MatrixElement::MatrixElementOutput>&
                       override_outputs,
                   std::size_t flavor_target_count,
                   me_int_t flavor_offset,
                   const nested_vector2<me_int_t>& switch_diagram_map) {
                    return WeightingStep{
                        .matrix_elements = matrix_elements,
                        .mode = mode,
                        .max_overweight_truncation = max_overweight_truncation,
                        .freeze_max_weight_after = freeze_max_weight_after,
                        .override_outputs = override_outputs,
                        .flavor_target_count = flavor_target_count,
                        .flavor_offset = flavor_offset,
                        .switch_diagram_map = switch_diagram_map,
                    };
                }
            ),
            py::arg("matrix_elements"),
            py::arg("mode") = WeightingStep::unweight,
            py::arg("max_overweight_truncation") = 0.01,
            py::arg("freeze_max_weight_after") = 10000,
            py::arg("override_outputs") =
                std::vector<MatrixElement::MatrixElementOutput>{},
            py::arg("flavor_target_count") = 0,
            py::arg("flavor_offset") = 0,
            py::arg("switch_diagram_map") = nested_vector2<me_int_t>{},
            pydoc::doc("WeightingStep")
        )
        .def_readwrite(
            "matrix_elements",
            &WeightingStep::matrix_elements,
            pydoc::doc("WeightingStep::matrix_elements")
        )
        .def_readwrite("mode", &WeightingStep::mode, pydoc::doc("WeightingStep::mode"))
        .def_readwrite(
            "max_overweight_truncation",
            &WeightingStep::max_overweight_truncation,
            pydoc::doc("WeightingStep::max_overweight_truncation")
        )
        .def_readwrite(
            "freeze_max_weight_after",
            &WeightingStep::freeze_max_weight_after,
            pydoc::doc("WeightingStep::freeze_max_weight_after")
        )
        .def_readwrite(
            "override_outputs",
            &WeightingStep::override_outputs,
            pydoc::doc("WeightingStep::override_outputs")
        )
        .def_readwrite(
            "flavor_target_count",
            &WeightingStep::flavor_target_count,
            pydoc::doc("WeightingStep::flavor_target_count")
        )
        .def_readwrite(
            "flavor_offset",
            &WeightingStep::flavor_offset,
            pydoc::doc("WeightingStep::flavor_offset")
        )
        .def_readwrite(
            "switch_diagram_map",
            &WeightingStep::switch_diagram_map,
            pydoc::doc("WeightingStep::switch_diagram_map")
        )
        .def(
            "returns_ratio",
            &WeightingStep::returns_ratio,
            pydoc::doc("WeightingStep::returns_ratio")
        )
        .def(
            "switches_flavor",
            &WeightingStep::switches_flavor,
            pydoc::doc("WeightingStep::switches_flavor")
        )
        .def(
            "needs_parton_densities",
            &WeightingStep::needs_parton_densities,
            pydoc::doc("WeightingStep::needs_parton_densities")
        );

    py::classh<WeightingGroup>(m, "WeightingGroup", pydoc::doc("WeightingGroup"))
        .def(
            py::init([](const std::vector<std::size_t>& channel_indices,
                        const std::vector<WeightingStep>& steps,
                        std::optional<double> first_pass_max_overweight_truncation,
                        std::optional<std::size_t> first_pass_freeze_max_weight_after) {
                return WeightingGroup{
                    .channel_indices = channel_indices,
                    .steps = steps,
                    .first_pass_max_overweight_truncation =
                        first_pass_max_overweight_truncation,
                    .first_pass_freeze_max_weight_after =
                        first_pass_freeze_max_weight_after,
                };
            }),
            py::arg("channel_indices"),
            py::arg("steps"),
            py::arg("first_pass_max_overweight_truncation") = py::none(),
            py::arg("first_pass_freeze_max_weight_after") = py::none(),
            pydoc::doc("WeightingGroup")
        )
        .def_readwrite(
            "first_pass_max_overweight_truncation",
            &WeightingGroup::first_pass_max_overweight_truncation,
            pydoc::doc("WeightingGroup::first_pass_max_overweight_truncation")
        )
        .def_readwrite(
            "first_pass_freeze_max_weight_after",
            &WeightingGroup::first_pass_freeze_max_weight_after,
            pydoc::doc("WeightingGroup::first_pass_freeze_max_weight_after")
        )
        .def_readwrite(
            "channel_indices",
            &WeightingGroup::channel_indices,
            pydoc::doc("WeightingGroup::channel_indices")
        )
        .def_readwrite(
            "steps", &WeightingGroup::steps, pydoc::doc("WeightingGroup::steps")
        );
    m.def(
        "weighting_groups_to_json",
        &weighting_groups_to_json,
        py::arg("groups"),
        pydoc::doc("weighting_groups_to_json")
    );
    m.def(
        "weighting_groups_from_json",
        &weighting_groups_from_json,
        py::arg("text"),
        pydoc::doc("weighting_groups_from_json")
    );

    py::classh<PdfMemberSpec>(m, "PdfMemberSpec", pydoc::doc("PdfMemberSpec"))
        .def(
            py::init([](const std::string& set_name,
                        int set_lhaid,
                        int member,
                        const std::string& grid_file,
                        const std::string& info_file,
                        const std::string& error_type,
                        const std::string& description) {
                return PdfMemberSpec{
                    set_name,
                    set_lhaid,
                    member,
                    grid_file,
                    info_file,
                    error_type,
                    description
                };
            }),
            py::arg("set_name"),
            py::arg("set_lhaid"),
            py::arg("member"),
            py::arg("grid_file"),
            py::arg("info_file"),
            py::arg("error_type") = "",
            py::arg("description") = ""
        )
        .def_readwrite(
            "set_name", &PdfMemberSpec::set_name, pydoc::doc("PdfMemberSpec::set_name")
        )
        .def_readwrite(
            "set_lhaid",
            &PdfMemberSpec::set_lhaid,
            pydoc::doc("PdfMemberSpec::set_lhaid")
        )
        .def_readwrite(
            "member", &PdfMemberSpec::member, pydoc::doc("PdfMemberSpec::member")
        )
        .def_readwrite(
            "grid_file",
            &PdfMemberSpec::grid_file,
            pydoc::doc("PdfMemberSpec::grid_file")
        )
        .def_readwrite(
            "info_file",
            &PdfMemberSpec::info_file,
            pydoc::doc("PdfMemberSpec::info_file")
        )
        .def_readwrite(
            "error_type",
            &PdfMemberSpec::error_type,
            pydoc::doc("PdfMemberSpec::error_type")
        )
        .def_readwrite(
            "description",
            &PdfMemberSpec::description,
            pydoc::doc("PdfMemberSpec::description")
        );
    py::classh<SystematicsConfig>(
        m, "SystematicsConfig", pydoc::doc("SystematicsConfig")
    )
        .def(py::init<>())
        .def_readwrite(
            "mur", &SystematicsConfig::mur, pydoc::doc("SystematicsConfig::mur")
        )
        .def_readwrite(
            "muf", &SystematicsConfig::muf, pydoc::doc("SystematicsConfig::muf")
        )
        .def_readwrite(
            "alps", &SystematicsConfig::alps, pydoc::doc("SystematicsConfig::alps")
        )
        .def_readwrite(
            "pdf_ladder",
            &SystematicsConfig::pdf_ladder,
            pydoc::doc("SystematicsConfig::pdf_ladder")
        )
        .def_readwrite(
            "ladder_min_scale",
            &SystematicsConfig::ladder_min_scale,
            pydoc::doc("SystematicsConfig::ladder_min_scale")
        )
        .def_readwrite(
            "ladder_max_scale",
            &SystematicsConfig::ladder_max_scale,
            pydoc::doc("SystematicsConfig::ladder_max_scale")
        )
        .def_readwrite(
            "together",
            &SystematicsConfig::together,
            pydoc::doc("SystematicsConfig::together")
        )
        .def_readwrite(
            "dyn_scales",
            &SystematicsConfig::dyn_scales,
            pydoc::doc("SystematicsConfig::dyn_scales")
        )
        .def_readwrite(
            "scale_factor",
            &SystematicsConfig::scale_factor,
            pydoc::doc("SystematicsConfig::scale_factor")
        )
        .def_readwrite(
            "pdf_members",
            &SystematicsConfig::pdf_members,
            pydoc::doc("SystematicsConfig::pdf_members")
        )
        .def_readwrite(
            "nominal_set_name",
            &SystematicsConfig::nominal_set_name,
            pydoc::doc("SystematicsConfig::nominal_set_name")
        )
        .def_readwrite(
            "nominal_lhaid",
            &SystematicsConfig::nominal_lhaid,
            pydoc::doc("SystematicsConfig::nominal_lhaid")
        )
        .def_readwrite(
            "nominal_error_type",
            &SystematicsConfig::nominal_error_type,
            pydoc::doc("SystematicsConfig::nominal_error_type")
        )
        .def_readwrite(
            "nominal_description",
            &SystematicsConfig::nominal_description,
            pydoc::doc("SystematicsConfig::nominal_description")
        )
        .def_readwrite(
            "has_pdf",
            &SystematicsConfig::has_pdf,
            pydoc::doc("SystematicsConfig::has_pdf")
        )
        .def_readwrite(
            "write_inputs",
            &SystematicsConfig::write_inputs,
            pydoc::doc("SystematicsConfig::write_inputs")
        )
        .def_readwrite(
            "first_id",
            &SystematicsConfig::first_id,
            pydoc::doc("SystematicsConfig::first_id")
        )
        .def(
            "to_json",
            [](const SystematicsConfig& config) {
                return nlohmann::json(config).dump();
            }
        )
        .def_static("from_json", [](const std::string& text) {
            return nlohmann::json::parse(text).get<SystematicsConfig>();
        });
    py::classh<SubprocessSystArgs>(
        m, "SubprocessSystArgs", pydoc::doc("SubprocessSystArgs")
    )
        .def(
            py::init([](int qcd_power, const nested_vector2<int>& beam_pdgs) {
                return SubprocessSystArgs{qcd_power, beam_pdgs};
            }),
            py::arg("qcd_power"),
            py::arg("beam_pdgs")
        )
        .def_readwrite(
            "qcd_power",
            &SubprocessSystArgs::qcd_power,
            pydoc::doc("SubprocessSystArgs::qcd_power")
        )
        .def_readwrite(
            "beam_pdgs",
            &SubprocessSystArgs::beam_pdgs,
            pydoc::doc("SubprocessSystArgs::beam_pdgs")
        )
        .def(
            "to_json",
            [](const SubprocessSystArgs& args) { return nlohmann::json(args).dump(); }
        )
        .def_static("from_json", [](const std::string& text) {
            return nlohmann::json::parse(text).get<SubprocessSystArgs>();
        });
    py::classh<Variation>(m, "Variation", pydoc::doc("Variation"))
        .def_readonly("id", &Variation::id, pydoc::doc("Variation::id"))
        .def_readonly("mur", &Variation::mur, pydoc::doc("Variation::mur"))
        .def_readonly("muf", &Variation::muf, pydoc::doc("Variation::muf"))
        .def_readonly(
            "pdf_index", &Variation::pdf_index, pydoc::doc("Variation::pdf_index")
        )
        .def_readonly("dyn", &Variation::dyn, pydoc::doc("Variation::dyn"))
        .def_readonly("alps", &Variation::alps, pydoc::doc("Variation::alps"))
        .def_property_readonly(
            "is_scale", &Variation::is_scale, pydoc::doc("Variation::is_scale")
        )
        .def_property_readonly(
            "is_emission", &Variation::is_emission, pydoc::doc("Variation::is_emission")
        );
    py::classh<PdfGroupInfo>(m, "PdfGroupInfo", pydoc::doc("PdfGroupInfo"))
        .def_readonly(
            "set_name", &PdfGroupInfo::set_name, pydoc::doc("PdfGroupInfo::set_name")
        )
        .def_readonly(
            "set_lhaid", &PdfGroupInfo::set_lhaid, pydoc::doc("PdfGroupInfo::set_lhaid")
        )
        .def_readonly(
            "error_type",
            &PdfGroupInfo::error_type,
            pydoc::doc("PdfGroupInfo::error_type")
        )
        .def_readonly(
            "members", &PdfGroupInfo::members, pydoc::doc("PdfGroupInfo::members")
        );
    py::classh<SystematicsCalculator>(
        m, "SystematicsCalculator", pydoc::doc("SystematicsCalculator")
    )
        .def(
            py::init<
                const SystematicsConfig&,
                const std::vector<SubprocessSystArgs>&,
                const std::optional<PdfGrid>&,
                const std::optional<AlphaSGrid>&,
                ContextPtr,
                const std::vector<std::optional<MatrixElement>>&,
                const nested_vector2<me_int_t>&,
                const std::optional<PdfGrid>&>(),
            py::arg("config"),
            py::arg("subproc_args"),
            py::arg("nominal_pdf") = std::nullopt,
            py::arg("nominal_alpha_s") = std::nullopt,
            py::arg("context") = nullptr,
            py::arg("matrix_elements") = std::vector<std::optional<MatrixElement>>{},
            py::arg("me_flavor_remap") = nested_vector2<me_int_t>{},
            py::arg("nominal_pdf2") = std::nullopt,
            pydoc::doc("SystematicsCalculator::SystematicsCalculator")
        )
        .def_property_readonly(
            "config",
            &SystematicsCalculator::config,
            pydoc::doc("SystematicsCalculator::config")
        )
        .def_property_readonly(
            "scale_variation_indices",
            &SystematicsCalculator::scale_variation_indices,
            pydoc::doc("SystematicsCalculator::scale_variation_indices")
        )
        .def_property_readonly(
            "emission_variation_indices",
            &SystematicsCalculator::emission_variation_indices,
            pydoc::doc("SystematicsCalculator::emission_variation_indices")
        )
        .def_property_readonly(
            "pdf_groups",
            &SystematicsCalculator::pdf_groups,
            pydoc::doc("SystematicsCalculator::pdf_groups")
        )
        .def_static(
            "pdf_uncertainty",
            &SystematicsCalculator::pdf_uncertainty,
            py::arg("error_type"),
            py::arg("central"),
            py::arg("member_values"),
            pydoc::doc("SystematicsCalculator::pdf_uncertainty")
        )
        .def_static(
            "dynamical_scale",
            &SystematicsCalculator::dynamical_scale,
            py::arg("dyn"),
            py::arg("momenta"),
            pydoc::doc("SystematicsCalculator::dynamical_scale")
        )
        .def_property_readonly(
            "variations",
            &SystematicsCalculator::variations,
            pydoc::doc("SystematicsCalculator::variations")
        )
        .def_property_readonly(
            "weight_count",
            &SystematicsCalculator::weight_count,
            pydoc::doc("SystematicsCalculator::weight_count")
        )
        .def_property_readonly(
            "weight_ids",
            &SystematicsCalculator::weight_ids,
            pydoc::doc("SystematicsCalculator::weight_ids")
        )
        .def_property_readonly(
            "members",
            &SystematicsCalculator::members,
            pydoc::doc("SystematicsCalculator::members")
        )
        .def_property_readonly(
            "warnings",
            &SystematicsCalculator::warnings,
            pydoc::doc("SystematicsCalculator::warnings")
        )
        .def(
            "initrwgt",
            &SystematicsCalculator::initrwgt,
            pydoc::doc("SystematicsCalculator::initrwgt")
        )
        .def(
            "summary",
            [](const SystematicsCalculator& calc) { return calc.summary().dump(); },
            pydoc::doc("SystematicsCalculator::summary")
        )
        .def(
            "weights",
            [](const SystematicsCalculator& calc,
               const std::vector<double>& event_weight,
               const std::vector<int>& subprocess_index,
               const std::vector<int>& flavor_index,
               const std::vector<double>& ren_scale,
               const std::vector<double>& x1,
               const std::vector<double>& fact_scale1,
               const std::vector<double>& x2,
               const std::vector<double>& fact_scale2,
               const std::vector<double>& partial_weight_product,
               const nested_vector3<double>& momenta,
               const std::vector<double>& alpha_qcd,
               const nested_vector2<double>& alphas_scales,
               const nested_vector3<double>& ladder,
               const nested_vector2<double>& ladder_lead) {
                // build a combined-layout buffer from columns (testing / scripting)
                std::size_t count = event_weight.size();
                std::size_t particle_count = momenta.empty() ? 0 : momenta.at(0).size();
                // MLM vertex v rides on outgoing particle 2 + v
                for (auto& row : alphas_scales) {
                    particle_count = std::max(particle_count, row.size() + 3);
                }
                // the pdf ladder: step s ([x, pdg, q, info]) on particle s,
                // and [q_lead1, q_lead2] per event
                for (auto& steps : ladder) {
                    particle_count = std::max(particle_count, steps.size());
                }
                if (!ladder_lead.empty()) {
                    particle_count = std::max<std::size_t>(particle_count, 2);
                }
                int particle_flags =
                    (momenta.empty() ? ParticleRecord::f_none
                                     : ParticleRecord::f_particle_data) |
                    (alphas_scales.empty()
                         ? ParticleRecord::f_none
                         : ParticleRecord::f_alphas_scales) |
                    (ladder_lead.empty()
                         ? ParticleRecord::f_none
                         : ParticleRecord::f_pdf_ladder);
                DataLayout layout(
                    EventRecord::layout(
                        EventRecord::f_weight | EventRecord::f_subproc_index |
                        EventRecord::f_event_data | EventRecord::f_beam1 |
                        EventRecord::f_beam2 | EventRecord::f_partial_weights
                    ),
                    ParticleRecord::layout(particle_flags)
                );
                EventBuffer buffer(count, particle_count, layout);
                for (std::size_t i = 0; i < count; ++i) {
                    auto event = buffer.event(i);
                    event.weight() = event_weight.at(i);
                    event.subprocess_index() = subprocess_index.at(i);
                    event.flavor_index() = flavor_index.at(i);
                    event.diagram_index() = 0;
                    event.color_index() = 0;
                    event.helicity_index() = 0;
                    event.ren_scale() = ren_scale.at(i);
                    event.alpha_qcd() = alpha_qcd.empty() ? 0. : alpha_qcd.at(i);
                    event.x1() = x1.at(i);
                    event.fact_scale1() = fact_scale1.at(i);
                    event.x2() = x2.at(i);
                    event.fact_scale2() = fact_scale2.at(i);
                    event.partial_weight_product() = partial_weight_product.at(i);
                    for (std::size_t j = 0;
                         !momenta.empty() && j < momenta.at(i).size();
                         ++j) {
                        auto particle = buffer.particle(i, j);
                        auto& p = momenta.at(i).at(j);
                        particle.energy() = p.at(0);
                        particle.px() = p.at(1);
                        particle.py() = p.at(2);
                        particle.pz() = p.at(3);
                    }
                    for (std::size_t j = 0;
                         !alphas_scales.empty() && j < particle_count;
                         ++j) {
                        auto& row = alphas_scales.at(i);
                        buffer.particle(i, j).alphas_scale() =
                            j >= 2 && j - 2 < row.size() ? row.at(j - 2) : 0.;
                    }
                    for (std::size_t j = 0; !ladder_lead.empty() && j < particle_count;
                         ++j) {
                        auto particle = buffer.particle(i, j);
                        auto& lead = ladder_lead.at(i);
                        particle.ladder_lead_q() = j < 2 ? lead.at(j) : 0.;
                        bool has_step = !ladder.empty() && j < ladder.at(i).size();
                        auto step =
                            has_step ? ladder.at(i).at(j) : std::vector<double>(4, 0.);
                        particle.ladder_x() = step.at(0);
                        particle.ladder_pdg() = step.at(1);
                        particle.ladder_q() = step.at(2);
                        particle.ladder_info() = step.at(3);
                    }
                }
                std::vector<double> weights;
                calc.compute(buffer, weights);
                nested_vector2<double> result(count);
                std::size_t var_count = calc.weight_count();
                for (std::size_t i = 0; i < count; ++i) {
                    result[i].assign(
                        weights.begin() + i * var_count,
                        weights.begin() + (i + 1) * var_count
                    );
                }
                return result;
            },
            py::arg("event_weight"),
            py::arg("subprocess_index"),
            py::arg("flavor_index"),
            py::arg("ren_scale"),
            py::arg("x1"),
            py::arg("fact_scale1"),
            py::arg("x2"),
            py::arg("fact_scale2"),
            py::arg("partial_weight_product"),
            py::arg("momenta") = nested_vector3<double>{},
            py::arg("alpha_qcd") = std::vector<double>{},
            py::arg("alphas_scales") = nested_vector2<double>{},
            py::arg("ladder") = nested_vector3<double>{},
            py::arg("ladder_lead") = nested_vector2<double>{}
        );
    py::classh<EventHistogramSpec>(
        m, "EventHistogramSpec", pydoc::doc("EventHistogramSpec")
    )
        .def(
            py::init([](const std::string& name,
                        double min,
                        double max,
                        std::size_t bin_count,
                        bool from_weight) {
                return EventHistogramSpec{name, min, max, bin_count, from_weight};
            }),
            py::arg("name"),
            py::arg("min"),
            py::arg("max"),
            py::arg("bin_count"),
            py::arg("from_weight") = false
        )
        .def_readwrite(
            "name", &EventHistogramSpec::name, pydoc::doc("EventHistogramSpec::name")
        )
        .def_readwrite(
            "min", &EventHistogramSpec::min, pydoc::doc("EventHistogramSpec::min")
        )
        .def_readwrite(
            "max", &EventHistogramSpec::max, pydoc::doc("EventHistogramSpec::max")
        )
        .def_readwrite(
            "bin_count",
            &EventHistogramSpec::bin_count,
            pydoc::doc("EventHistogramSpec::bin_count")
        )
        .def_readwrite(
            "from_weight",
            &EventHistogramSpec::from_weight,
            pydoc::doc("EventHistogramSpec::from_weight")
        );
    py::classh<SubprocessObservables>(
        m, "SubprocessObservables", pydoc::doc("SubprocessObservables")
    )
        .def(
            py::init([](const ObservableValues& values, std::size_t particle_count) {
                return SubprocessObservables{values, particle_count};
            }),
            py::arg("values"),
            py::arg("particle_count")
        );
    py::classh<EventHistograms>(m, "EventHistograms", pydoc::doc("EventHistograms"))
        .def(
            py::init<
                ContextPtr,
                const std::vector<EventHistogramSpec>&,
                const std::vector<std::optional<SubprocessObservables>>&,
                double>(),
            py::arg("context"),
            py::arg("specs"),
            py::arg("observables"),
            py::arg("reference_weight") = 0.,
            pydoc::doc("EventHistograms::EventHistograms")
        )
        .def_property_readonly(
            "specs", &EventHistograms::specs, pydoc::doc("EventHistograms::specs")
        )
        .def_property_readonly(
            "weight_count",
            &EventHistograms::weight_count,
            pydoc::doc("EventHistograms::weight_count")
        )
        .def(
            "fill",
            [](EventHistograms& hists,
               const std::vector<double>& event_weight,
               const std::vector<int>& subprocess_index,
               const nested_vector3<double>& momenta,
               const nested_vector2<double>& syst_weights) {
                std::size_t count = event_weight.size();
                std::size_t particle_count = momenta.empty() ? 0 : momenta.at(0).size();
                DataLayout layout(
                    EventRecord::layout(
                        EventRecord::f_weight | EventRecord::f_subproc_index |
                        EventRecord::f_event_data
                    ),
                    ParticleRecord::layout(ParticleRecord::f_particle_data)
                );
                EventBuffer buffer(count, particle_count, layout);
                std::size_t weight_count =
                    syst_weights.empty() ? 0 : syst_weights.at(0).size();
                std::vector<double> flat;
                for (std::size_t i = 0; i < count; ++i) {
                    auto event = buffer.event(i);
                    event.weight() = event_weight.at(i);
                    event.subprocess_index() = subprocess_index.at(i);
                    event.diagram_index() = 0;
                    event.color_index() = 0;
                    event.flavor_index() = 0;
                    event.helicity_index() = 0;
                    event.ren_scale() = 0.;
                    event.alpha_qcd() = 0.;
                    for (std::size_t j = 0; j < particle_count; ++j) {
                        auto particle = buffer.particle(i, j);
                        auto& p = momenta.at(i).at(j);
                        particle.energy() = p.at(0);
                        particle.px() = p.at(1);
                        particle.py() = p.at(2);
                        particle.pz() = p.at(3);
                    }
                    if (weight_count > 0) {
                        auto& row = syst_weights.at(i);
                        flat.insert(flat.end(), row.begin(), row.end());
                    }
                }
                // released so fills from Python threads overlap, as in combine
                py::gil_scoped_release release;
                hists.fill(buffer, flat, weight_count);
            },
            py::arg("event_weight"),
            py::arg("subprocess_index"),
            py::arg("momenta"),
            py::arg("syst_weights") = nested_vector2<double>{}
        )
        .def(
            "to_json",
            [](const EventHistograms& hists, const SystematicsCalculator* systematics) {
                py::gil_scoped_release release;
                return hists.to_json(systematics).dump();
            },
            py::arg("systematics") = nullptr,
            pydoc::doc("EventHistograms::to_json")
        );

    py::classh<IntegrationConfig>(
        m, "IntegrationConfig", pydoc::doc("IntegrationConfig")
    )
        .def(py::init<>())
        .def_readwrite(
            "grid_points",
            &IntegrationConfig::grid_points,
            pydoc::doc("IntegrationConfig::grid_points")
        )
        .def_readwrite(
            "grid_iterations",
            &IntegrationConfig::grid_iterations,
            pydoc::doc("IntegrationConfig::grid_iterations")
        )
        .def_readwrite(
            "points",
            &IntegrationConfig::points,
            pydoc::doc("IntegrationConfig::points")
        )
        .def_readwrite(
            "max_iterations",
            &IntegrationConfig::max_iterations,
            pydoc::doc("IntegrationConfig::max_iterations")
        )
        .def_readwrite(
            "accuracy",
            &IntegrationConfig::accuracy,
            pydoc::doc("IntegrationConfig::accuracy")
        );

    py::classh<EventGenerator>(m, "EventGenerator", pydoc::doc("EventGenerator"))
        .def_readonly_static("default_config", &EventGenerator::default_config)
        .def(
            py::init<
                const std::vector<ContextPtr>&,
                const std::vector<std::shared_ptr<ChannelEventGenerator>>&,
                std::uint64_t,
                std::shared_ptr<StatusFile>,
                const GeneratorConfig&,
                const std::vector<WeightingGroup>&>(),
            py::arg("contexts"),
            py::arg("channels"),
            py::arg("seed"),
            py::arg("status_file") = std::shared_ptr<StatusFile>(),
            py::arg_v(
                "config",
                EventGenerator::default_config,
                "EventGenerator.default_config"
            ),
            py::arg("groups") = std::vector<WeightingGroup>{},
            pydoc::doc("EventGenerator::EventGenerator")
        )
        .def(
            "survey",
            &EventGenerator::survey,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("survey_pass") = 0,
            pydoc::doc("EventGenerator::survey")
        )
        .def(
            "integrate",
            &EventGenerator::integrate,
            py::call_guard<py::gil_scoped_release>(),
            py::arg_v("config", IntegrationConfig{}, "IntegrationConfig()"),
            pydoc::doc("EventGenerator::integrate")
        )
        .def(
            "generate",
            &EventGenerator::generate,
            py::call_guard<py::gil_scoped_release>(),
            pydoc::doc("EventGenerator::generate")
        )
        .def_static(
            "request_stop",
            &EventGenerator::request_stop,
            py::arg("stop") = true,
            pydoc::doc("EventGenerator::request_stop")
        )
        .def_static(
            "stop_requested",
            &EventGenerator::stop_requested,
            pydoc::doc("EventGenerator::stop_requested")
        )
        .def(
            "set_target_count",
            &EventGenerator::set_target_count,
            py::arg("target_count"),
            pydoc::doc("EventGenerator::set_target_count")
        )
        .def(
            "set_thread_count",
            &EventGenerator::set_thread_count,
            py::arg("thread_count"),
            pydoc::doc("EventGenerator::set_thread_count")
        )
        .def(
            "cpu_thread_count",
            &EventGenerator::cpu_thread_count,
            pydoc::doc("EventGenerator::cpu_thread_count")
        )
        .def(
            "stop_estimate",
            &EventGenerator::stop_estimate,
            pydoc::doc("EventGenerator::stop_estimate")
        )
        .def(
            "redraw_progress",
            &EventGenerator::redraw_progress,
            pydoc::doc("EventGenerator::redraw_progress")
        )
        .def(
            "optimize",
            &EventGenerator::optimize,
            py::call_guard<py::gil_scoped_release>(),
            pydoc::doc("EventGenerator::optimize")
        )
        .def(
            "fix_max_weights",
            &EventGenerator::fix_max_weights,
            py::call_guard<py::gil_scoped_release>(),
            pydoc::doc("EventGenerator::fix_max_weights")
        )
        .def(
            "combine_to_compact_npy",
            &EventGenerator::combine_to_compact_npy,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("file_name"),
            py::arg("systematics") = nullptr,
            py::arg("histograms") = nullptr,
            pydoc::doc("EventGenerator::combine_to_compact_npy")
        )
        .def(
            "combine_to_lhe_npy",
            &EventGenerator::combine_to_lhe_npy,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("file_name"),
            py::arg("lhe_completer"),
            py::arg("systematics") = nullptr,
            py::arg("histograms") = nullptr,
            pydoc::doc("EventGenerator::combine_to_lhe_npy")
        )
        .def(
            "combine_to_lhe",
            &EventGenerator::combine_to_lhe,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("file_name"),
            py::arg("lhe_completer"),
            py::arg_v("meta", LHEMeta{}, "LHEMeta()"),
            py::arg("systematics") = nullptr,
            py::arg("histograms") = nullptr,
            py::arg("gzip_device") = nullptr,
            py::arg("gzip_algorithm") = default_gzip_algorithm,
            pydoc::doc("EventGenerator::combine_to_lhe")
        )
        .def("status", &EventGenerator::status, pydoc::doc("EventGenerator::status"))
        .def(
            "channel_status",
            &EventGenerator::channel_status,
            pydoc::doc("EventGenerator::channel_status")
        )
        .def(
            "histograms",
            &EventGenerator::histograms,
            pydoc::doc("EventGenerator::histograms")
        )
        .def(
            "used_globals",
            &EventGenerator::used_globals,
            pydoc::doc("EventGenerator::used_globals")
        )
        .def(
            "channels",
            &EventGenerator::channels,
            pydoc::doc("EventGenerator::channels")
        );

    py::classh<EventStream>(m, "EventStream", pydoc::doc("EventStream"))
        .def(
            py::init(
                [](ContextPtr context,
                   const std::vector<std::shared_ptr<ChannelEventGenerator>>& channels,
                   std::uint64_t seed,
                   const LHECompleter& lhe_completer,
                   const GeneratorConfig& config,
                   const std::vector<WeightingGroup>& groups) {
                    // Destroying the stream waits for its running jobs, which can
                    // need the GIL, e.g. for matrix elements in Python
                    return std::shared_ptr<EventStream>(
                        new EventStream(
                            context, channels, seed, lhe_completer, config, groups
                        ),
                        [](EventStream* stream) {
                            if (PyGILState_Check()) {
                                py::gil_scoped_release release;
                                delete stream;
                            } else {
                                delete stream;
                            }
                        }
                    );
                }
            ),
            py::arg("context"),
            py::arg("channels"),
            py::arg("seed"),
            py::arg("lhe_completer"),
            py::arg("config"),
            py::arg("groups") = std::vector<WeightingGroup>{},
            pydoc::doc("EventStream::EventStream")
        )
        .def(
            "next_events",
            &EventStream::next_events,
            py::arg("count"),
            py::call_guard<py::gil_scoped_release>(),
            pydoc::doc("EventStream::next_events")
        )
        .def(
            "next_batch",
            [](EventStream& stream, std::size_t count) {
                std::vector<LHEEvent> events;
                {
                    py::gil_scoped_release release;
                    events = stream.next_events(count);
                }
                return lhe_events_to_numpy(events, stream.max_particle_count());
            },
            py::arg("count"),
            "Like next_events, as a dict of numpy arrays: the LHE event fields "
            "with shape (count,), the LHE particle fields with shape (count, "
            "max_particle_count), padded with zeros, and particle_count."
        )
        .def(
            "close",
            &EventStream::close,
            py::call_guard<py::gil_scoped_release>(),
            pydoc::doc("EventStream::close")
        )
        .def("status", &EventStream::status, pydoc::doc("EventStream::status"))
        .def(
            "channel_status",
            &EventStream::channel_status,
            pydoc::doc("EventStream::channel_status")
        )
        .def(
            "channel_probabilities",
            &EventStream::channel_probabilities,
            pydoc::doc("EventStream::channel_probabilities")
        )
        .def(
            "event_count",
            &EventStream::event_count,
            pydoc::doc("EventStream::event_count")
        )
        .def(
            "max_particle_count",
            &EventStream::max_particle_count,
            pydoc::doc("EventStream::max_particle_count")
        );

    py::classh<Logger> logger(m, "Logger", pydoc::doc("Logger"));
    add_enum<Logger::LogLevel>(
        logger,
        "LogLevel",
        {
            {"level_debug", Logger::level_debug},
            {"level_info", Logger::level_info},
            {"level_warning", Logger::level_warning},
            {"level_error", Logger::level_error},
        },
        "",
        pydoc::doc("Logger::LogLevel")
    );
    logger
        .def_static(
            "log",
            &Logger::log,
            py::arg("level"),
            py::arg("message"),
            pydoc::doc("Logger::log")
        )
        .def_static(
            "debug", &Logger::debug, py::arg("message"), pydoc::doc("Logger::debug")
        )
        .def_static(
            "info", &Logger::info, py::arg("message"), pydoc::doc("Logger::info")
        )
        .def_static(
            "warning",
            &Logger::warning,
            py::arg("message"),
            pydoc::doc("Logger::warning")
        )
        .def_static(
            "error", &Logger::error, py::arg("message"), pydoc::doc("Logger::error")
        )
        .def_static(
            "set_log_handler",
            &Logger::set_log_handler,
            py::arg("func"),
            pydoc::doc("Logger::set_log_handler")
        )
        .def_static(
            "clear_log_handler",
            &Logger::clear_log_handler,
            pydoc::doc("Logger::clear_log_handler")
        );

    // prevent memory error due to static lifetime of log handler
    py::module_::import("atexit").attr("register")(py::cpp_function([]() {
        Logger::clear_log_handler();
    }));

    m.def(
        "initialize_vegas_grid",
        &initialize_vegas_grid,
        py::arg("context"),
        py::arg("grid_name"),
        pydoc::doc("initialize_vegas_grid")
    );
    m.def(
        "set_lib_path", &set_lib_path, py::arg("lib_path"), pydoc::doc("set_lib_path")
    );
    m.def(
        "set_simd_mode",
        &set_simd_mode,
        py::arg("simd_mode"),
        pydoc::doc("set_simd_mode")
    );
    m.def(
        "supported_simd_modes",
        &supported_simd_modes,
        pydoc::doc("supported_simd_modes")
    );

    auto abort_check_function = [] {
        // the long-running calls release the GIL
        py::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) {
            throw py::error_already_set();
        }
    };
    EventGenerator::set_abort_check_function(abort_check_function);
    // EventStream waits with the GIL released
    EventStream::set_abort_check_function([] {
        py::gil_scoped_acquire gil;
        if (PyErr_CheckSignals() != 0) {
            throw py::error_already_set();
        }
    });
    MadnisTraining::set_abort_check_function(abort_check_function);
}
