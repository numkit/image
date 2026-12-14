// src/image_internal.hpp
//
// Shared internal helpers for numkit_image implementation files.
#pragma once

#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/value.hpp>

namespace numkit::image::detail {

enum class PadMode : keel::u8 {
    Constant = 0u,
    Replicate,
    Symmetric,
    Circular
};

struct AdaptHistEqOptions {
    keel::i32 numTilesR = 8;
    keel::i32 numTilesC = 8;
    keel::f64 clipLimit = 0.01;
    keel::i32 nBins = 256;
    keel::String distribution = keel::String::from("uniform");
    keel::f64 alpha = 0.4;
    keel::String range = keel::String::from("full");
};

Value im2double(const Value &x, keel::Allocator *mr = nullptr);
Value im2single(const Value &x, keel::Allocator *mr = nullptr);
Value im2uint8(const Value &x, keel::Allocator *mr = nullptr);
Value im2uint16(const Value &x, keel::Allocator *mr = nullptr);
Value rgb2gray(const Value &x, keel::Allocator *mr = nullptr);
Value rgb2lab(const Value &x, keel::Allocator *mr = nullptr);
Value lab2rgb(const Value &x, keel::Allocator *mr = nullptr);
Value label2rgbCore(const Value &L, const Value &cmap, const Value &background,
                    keel::Allocator *mr = nullptr);
Value adapthisteq(const Value &I, const AdaptHistEqOptions &opts, keel::Allocator *mr = nullptr);
Value imadjust(const Value &I, keel::f64 low_in, keel::f64 high_in,
               keel::f64 low_out, keel::f64 high_out, keel::f64 gamma,
               keel::Allocator *mr = nullptr);
Value imresize(const Value &A, keel::usize outH, keel::usize outW,
               keel::StringRef method, keel::Allocator *mr = nullptr);
Value axes2pix(keel::f64 n, const Value &extent, const Value &axesCoord,
               keel::Allocator *mr = nullptr);
Value bwconncomp(const Value &BW, keel::i32 conn, keel::Allocator *mr = nullptr);
Value padarray(const Value &x, keel::ArrayRef<keel::i32> padsize, PadMode mode,
               keel::f64 pad_value, keel::StringRef direction, keel::Allocator *mr = nullptr);
Value fspecial(keel::StringRef type, keel::ArrayRef<keel::f64> params,
               keel::Allocator *mr = nullptr);
Value imfilter(const Value &I, const Value &h, PadMode boundary, keel::f64 pad_value,
               bool full, bool flip_kernel, keel::Allocator *mr = nullptr);
Value fromDoubleBufferStdClass(const Dims &dims, keel::ArrayRef<keel::f64> data,
                               ValueType target, keel::Allocator *mr = nullptr);
Value fromDoubleBufferWideClass(const Dims &dims, keel::ArrayRef<keel::f64> data,
                                ValueType target, keel::Allocator *mr = nullptr);
Value fromDoubleBufferTruncClass(const Dims &dims, keel::ArrayRef<keel::f64> data,
                                 ValueType target, keel::Allocator *mr = nullptr);
void registerGaborClass(PluginContext &ctx);
void registerStrelClass(PluginContext &ctx);
bool parseColorSpec(keel::StringRef name, keel::f64 rgb[3]);

} // namespace numkit::image::detail
