#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "madspace/compgraphs.hpp"
#include "madspace/driver/backend.hpp"
#include "madspace/driver/context.hpp"

namespace madspace {

/**
 * A @ref Function with its runtimes, one per context. Several channels can use
 * one, so that the function and its runtimes are built and kept once for all of
 * them.
 */
class SharedFunction {
public:
    /// @param function  The function.
    SharedFunction(const Function& function) : _function(function) {}
    /// The function.
    const Function& function() const { return _function; }
    /// Its runtime for a context, built for the first user that asks for it and
    /// kept as long as one uses it. It runs its instructions one after another
    /// (not `concurrent`), several threads may run it at a time.
    std::shared_ptr<Runtime> runtime(const ContextPtr& context);

private:
    Function _function;
    std::mutex _mutex;
    std::vector<std::pair<const Context*, std::weak_ptr<Runtime>>> _runtimes;
};

/// The @ref SharedFunction of an object by key.
class SharedFunctions {
public:
    /// The function with a key, made from @p build for the first user that asks
    /// for it and kept as long as one uses it.
    std::shared_ptr<SharedFunction>
    get(const std::string& key, const std::function<Function()>& build);

private:
    std::mutex _mutex;
    std::map<std::string, std::weak_ptr<SharedFunction>> _functions;
};

} // namespace madspace
