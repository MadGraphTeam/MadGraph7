// The functions of fks_provider_umami.cpp behind each UMAMI library of the Fortran
// provider (fks_provider_library.cpp): those of umami.h with the matrix element,
// opened by its directory and name, as argument.
#ifndef FKS_PROVIDER_UMAMI_H
#define FKS_PROVIDER_UMAMI_H 1

#include "umami.h"

struct FksProviderApi {
    // null if it cannot be opened
    void* (*open)(const char* directory, const char* name);
    void (*close)(void* element);
    UmamiStatus (*get_meta)(void* element, UmamiMetaKey meta_key, void* result);
    UmamiStatus (*supported_inputs)(void* element, bool const** keys, int* count);
    UmamiStatus (*required_inputs)(void* element, bool const** keys, int* count);
    UmamiStatus (*supported_outputs)(void* element, bool const** keys, int* count);
    UmamiStatus (*initialize)(
        void* element, UmamiHandle* handle, char const* param_card_path
    );
    decltype(&umami_matrix_element) matrix_element;
    decltype(&umami_free) free;
};

extern "C" const FksProviderApi* fks_provider_api();

#endif
