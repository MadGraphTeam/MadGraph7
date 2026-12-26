// The UMAMI library of one matrix element of the Fortran provider. A copy of it in
// a P* directory of an aMC@NLO output, libfks_<name>.so, gives the matrix element
// <name> of the directory. The code is in libfks_provider.so of the directory above,
// which all the copies share, and with it the worker processes.
#include "fks_provider_umami.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>

namespace {

const struct Library& library();

struct Library {
    void* shared = nullptr;
    const FksProviderApi* api = nullptr;
    void* element = nullptr;

    Library() {
        Dl_info info;
        char path[PATH_MAX];
        if (!dladdr(reinterpret_cast<void*>(&library), &info) ||
            !realpath(info.dli_fname, path)) {
            std::fprintf(stderr, "fks_provider: cannot find the library\n");
            return;
        }
        const std::string file(path);
        const std::size_t slash = file.rfind('/');
        const std::string directory = file.substr(0, slash);
        const std::string prefix = "libfks_", name = file.substr(slash + 1);
        const std::string core =
            directory.substr(0, directory.rfind('/')) + "/libfks_provider.so";
        shared = dlopen(core.c_str(), RTLD_NOW | RTLD_LOCAL);
        void* function = shared ? dlsym(shared, "fks_provider_api") : nullptr;
        if (!function) {
            std::fprintf(stderr, "fks_provider: %s\n", dlerror());
            return;
        }
        api = reinterpret_cast<decltype(&fks_provider_api)>(function)();
        element = api->open(
            directory.c_str(),
            name.substr(prefix.size(), name.rfind('.') - prefix.size()).c_str()
        );
    }
    Library(const Library&) = delete;
    ~Library() {
        if (element) {
            api->close(element);
        }
        if (shared) {
            dlclose(shared);
        }
    }
};

const Library& library() {
    static const Library instance;
    return instance;
}

} // namespace

extern "C" {

UmamiStatus umami_get_meta(UmamiMetaKey meta_key, void* result) {
    const Library& lib = library();
    return lib.element ? lib.api->get_meta(lib.element, meta_key, result) : UMAMI_ERROR;
}

UmamiStatus umami_supported_inputs(bool const** supported, int* count) {
    const Library& lib = library();
    return lib.element
        ? lib.api->supported_inputs(lib.element, supported, count)
        : UMAMI_ERROR;
}

UmamiStatus umami_required_inputs(bool const** required, int* count) {
    const Library& lib = library();
    return lib.element
        ? lib.api->required_inputs(lib.element, required, count)
        : UMAMI_ERROR;
}

UmamiStatus umami_supported_outputs(bool const** supported, int* count) {
    const Library& lib = library();
    return lib.element
        ? lib.api->supported_outputs(lib.element, supported, count)
        : UMAMI_ERROR;
}

UmamiStatus umami_initialize(UmamiHandle* handle, char const* param_card_path) {
    const Library& lib = library();
    return lib.element
        ? lib.api->initialize(lib.element, handle, param_card_path)
        : UMAMI_ERROR;
}

UmamiStatus umami_set_parameter(UmamiHandle, char const*, double, double) {
    return UMAMI_ERROR_UNKNOWN_PARAMETER;
}

UmamiStatus umami_get_parameter(UmamiHandle, char const*, double*, double*) {
    return UMAMI_ERROR_UNKNOWN_PARAMETER;
}

UmamiStatus umami_matrix_element(
    UmamiHandle handle,
    size_t count,
    size_t stride,
    size_t offset,
    size_t input_count,
    UmamiInputKey const* input_keys,
    void const* const* inputs,
    size_t output_count,
    UmamiOutputKey const* output_keys,
    void* const* outputs
) {
    return library().api->matrix_element(
        handle,
        count,
        stride,
        offset,
        input_count,
        input_keys,
        inputs,
        output_count,
        output_keys,
        outputs
    );
}

UmamiStatus umami_free(UmamiHandle handle) { return library().api->free(handle); }
}
