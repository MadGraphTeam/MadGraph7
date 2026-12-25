#pragma once

#include <span>
#include <string>
#include <string_view>

namespace madspace {

/// nvCOMP gzip algorithm, 0 (fastest) to 5 (smallest output); 3 currently acts as 2.
inline constexpr int default_gzip_algorithm = 2;

/**
 * Gzip compressor for event output, obtained from @ref Device::gzip_compressor.
 *
 * Every call appends complete gzip members, so the output of successive calls
 * concatenates into one valid multi-member `.gz` file (RFC 1952), readable by
 * zcat, zlib and Python's gzip module.
 */
class GzipCompressor {
public:
    virtual ~GzipCompressor() = default;
    /// Append `data`, gzip-compressed, to `out`.
    virtual void compress(std::string_view data, std::string& out) = 0;
    /// Host buffer of `bytes`, owned by the compressor, that @ref compress reads
    /// fastest from (page-locked for a GPU).
    virtual std::span<char> host_buffer(std::size_t bytes) = 0;
};

} // namespace madspace
