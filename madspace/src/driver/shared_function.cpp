#include "madspace/driver/shared_function.hpp"

using namespace madspace;

std::shared_ptr<Runtime> SharedFunction::runtime(const ContextPtr& context) {
    std::lock_guard<std::mutex> lock(_mutex);
    // a runtime keeps its context, so that a context at the address of one that
    // is gone finds no runtime
    for (auto& [known, weak] : _runtimes) {
        if (known != context.get()) {
            continue;
        }
        auto runtime = weak.lock();
        if (!runtime) {
            runtime = build_runtime(_function, context, false);
            weak = runtime;
        }
        return runtime;
    }
    std::shared_ptr<Runtime> runtime = build_runtime(_function, context, false);
    _runtimes.emplace_back(context.get(), runtime);
    return runtime;
}

std::shared_ptr<SharedFunction>
SharedFunctions::get(const std::string& key, const std::function<Function()>& build) {
    std::lock_guard<std::mutex> lock(_mutex);
    auto& weak = _functions[key];
    auto function = weak.lock();
    if (!function) {
        function = std::make_shared<SharedFunction>(build());
        weak = function;
    }
    return function;
}
