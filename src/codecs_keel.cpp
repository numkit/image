// ops/src/image_io/codecs_keel.cpp
//
// Thin PRIVATE adapters bridging NumKit's internal image codec headers
// (PNG, JPEG, BMP, TGA, PNM, TIFF) to keel::imagefile.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/array.h>
#include <keel/fs.h>
#include <keel/string.h>
#include <stem/image.h>
#include "type_gates.hpp"
#include "image_internal.hpp"
#include "png_codec.hpp"
#include "jpeg_codec.hpp"
#include "bmp_codec.hpp"
#include "tga_codec.hpp"
#include "pnm_codec.hpp"
#include "tiff_codec.hpp"
#include "webp_codec.hpp"

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

#include "keel/imagefile.h"


namespace numkit::image {

namespace {

keel::ArrayRef<keel::u8> toRef(const keel::u8 *data, keel::usize len) {
    return keel::ArrayRef<keel::u8>(data, len);
}

keel::String toKeelString(const keel::Array<keel::u8> &arr) {
    return keel::String(keel::StringRef(reinterpret_cast<const char *>(arr.data()), arr.size()));
}

ValueType mapSampleType(keel::imagefile::SampleType st) {
    switch (st) {
        case keel::imagefile::SampleType::U8:  return ValueType::UINT8;
        case keel::imagefile::SampleType::U16: return ValueType::UINT16;
        case keel::imagefile::SampleType::U32: return ValueType::UINT32;
        case keel::imagefile::SampleType::I8:  return ValueType::INT8;
        case keel::imagefile::SampleType::I16: return ValueType::INT16;
        case keel::imagefile::SampleType::I32: return ValueType::INT32;
        case keel::imagefile::SampleType::F32: return ValueType::SINGLE;
        case keel::imagefile::SampleType::F64: return ValueType::DOUBLE;
    }
    return ValueType::UINT8;
}

keel::u8 *typedBytesMut(Value &out, ValueType vt) {
    if (vt == ValueType::UINT8)  return out.dataMut<keel::u8>();
    if (vt == ValueType::UINT16) return reinterpret_cast<keel::u8 *>(out.dataMut<keel::u16>());
    if (vt == ValueType::UINT32) return reinterpret_cast<keel::u8 *>(out.dataMut<keel::u32>());
    if (vt == ValueType::INT8)   return reinterpret_cast<keel::u8 *>(out.dataMut<keel::i8>());
    if (vt == ValueType::INT16)  return reinterpret_cast<keel::u8 *>(out.dataMut<keel::i16>());
    if (vt == ValueType::INT32)  return reinterpret_cast<keel::u8 *>(out.dataMut<keel::i32>());
    if (vt == ValueType::SINGLE) return reinterpret_cast<keel::u8 *>(out.dataMut<keel::f32>());
    return reinterpret_cast<keel::u8 *>(out.dataMut<keel::f64>());
}

const keel::u8 *typedBytesConst(const Value &in, ValueType vt) {
    if (vt == ValueType::UINT8)  return in.data<keel::u8>();
    if (vt == ValueType::UINT16) return reinterpret_cast<const keel::u8 *>(in.data<keel::u16>());
    if (vt == ValueType::UINT32) return reinterpret_cast<const keel::u8 *>(in.data<keel::u32>());
    if (vt == ValueType::INT8)   return reinterpret_cast<const keel::u8 *>(in.data<keel::i8>());
    if (vt == ValueType::INT16)  return reinterpret_cast<const keel::u8 *>(in.data<keel::i16>());
    if (vt == ValueType::INT32)  return reinterpret_cast<const keel::u8 *>(in.data<keel::i32>());
    if (vt == ValueType::SINGLE) return reinterpret_cast<const keel::u8 *>(in.data<keel::f32>());
    return reinterpret_cast<const keel::u8 *>(in.data<keel::f64>());
}

Value keelImageToValue(const keel::imagefile::Image &img, keel::Allocator *mr,
                       bool promoteGaToRgba = false) {
    const keel::usize H = img.height;
    const keel::usize W = img.width;
    const keel::usize C = img.channels;

    if (promoteGaToRgba && C == 2) {
        const keel::usize total = H * W * 4u;
        if (img.sample_type == keel::imagefile::SampleType::U16) {
            Value out = Value::matrix3d(H, W, 4, ValueType::UINT16, mr);
            stem::image::ga_interleaved_to_rgba_planar_u16(
                keel::ArrayRef<keel::u16>(
                    reinterpret_cast<const keel::u16 *>(img.pixels.data()), H * W * 2u),
                H, W, keel::MutArrayRef<keel::u16>(out.dataMut<keel::u16>(), total));
            return out;
        }
        Value out = Value::matrix3d(H, W, 4, ValueType::UINT8, mr);
        stem::image::ga_interleaved_to_rgba_planar_u8(
            img.pixels.as_ref(), H, W,
            keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), total));
        return out;
    }

    const ValueType vt = mapSampleType(img.sample_type);
    Value out = (C == 1)
        ? Value::matrix(H, W, vt, mr)
        : Value::matrix3d(H, W, C, vt, mr);
    const keel::usize elemBytes = keel::imagefile::sample_byte_size(img.sample_type);
    const keel::usize totalBytes = H * W * C * elemBytes;
    stem::image::interleaved_to_planar_bytes(
        img.pixels.as_ref(), H, W, C, elemBytes,
        keel::MutArrayRef<keel::u8>(typedBytesMut(out, vt), totalBytes));
    return out;
}

Value paletteToValue(const keel::imagefile::Image &img, keel::Allocator *mr,
                     bool emptyMatrixWhenNone) {
    if (!img.has_palette()) {
        return emptyMatrixWhenNone ? Value::matrix(0, 0, ValueType::DOUBLE, mr) : Value();
    }
    const keel::usize K = img.palette_entry_count();
    Value cmap = Value::matrix(K, 3, ValueType::DOUBLE, mr);
    const keel::f64 scale = (img.palette_bits == 16) ? (1.0 / 65535.0) : (1.0 / 255.0);
    stem::image::palette_interleaved_to_colmajor(
        img.palette.as_ref(), K, scale,
        keel::MutArrayRef<keel::f64>(cmap.dataMut<keel::f64>(), K * 3u));
    return cmap;
}

struct PackedImageBuffer {
    keel::u32 width = 0;
    keel::u32 height = 0;
    keel::u16 channels = 1;
    keel::imagefile::SampleType sampleType = keel::imagefile::SampleType::U8;
    keel::Array<keel::u8> bytes;

    keel::imagefile::ImageView view() const {
        return keel::imagefile::ImageView{
            .width = width,
            .height = height,
            .channels = channels,
            .sample_type = sampleType,
            .row_stride_bytes = 0,
            .pixels = keel::ArrayRef<keel::u8>(bytes.data(), bytes.size()),
        };
    }
};

PackedImageBuffer packStandardImage(const Value &A, bool allowU16, bool allow4Ch,
                                    keel::StringRef chErrMsg, keel::StringRef chErrId) {
    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (H == 0 || W == 0) {
        throw Error("imwrite: empty image matrix",
                    0, 0, "imwrite", "", "numkit:imwrite:empty");
    }

    keel::usize C = 0;
    if (A.numel() == H * W)                  C = 1;
    else if (A.numel() == H * W * 3)         C = 3;
    else if (allow4Ch && A.numel() == H * W * 4) C = 4;
    else {
        throw Error(chErrMsg, 0, 0, "imwrite", "", chErrId);
    }

    PackedImageBuffer out;
    out.width = keel::as<keel::u32>(W);
    out.height = keel::as<keel::u32>(H);
    out.channels = keel::as<keel::u16>(C);

    const bool is16Bit = allowU16 && (A.type() == ValueType::UINT16);
    if (is16Bit) {
        out.sampleType = keel::imagefile::SampleType::U16;
        const keel::usize nb = H * W * C * 2u;
        out.bytes.resize(nb);
        stem::image::planar_to_interleaved_bytes(
            keel::ArrayRef<keel::u8>(typedBytesConst(A, ValueType::UINT16), nb),
            H, W, C, 2u, out.bytes.as_mut_ref());
    } else {
        out.sampleType = keel::imagefile::SampleType::U8;
        const keel::usize nb = H * W * C;
        out.bytes.resize(nb);
        if (A.type() == ValueType::UINT8) {
            stem::image::planar_to_interleaved_bytes(
                keel::ArrayRef<keel::u8>(A.data<keel::u8>(), nb),
                H, W, C, 1u, out.bytes.as_mut_ref());
        } else {
            keel::ArenaTemp scratch = keel::get_scratch(nullptr);
            stem::image::planar_f64_to_interleaved_u8_clamp(
                coerce::viewDouble(A, scratch), H, W, C, out.bytes.as_mut_ref());
        }
    }
    return out;
}

PackedImageBuffer packTiffImage(const Value &A) {
    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (H == 0 || W == 0) {
        throw Error("imwrite TIFF: empty image",
                    0, 0, "imwrite", "", "numkit:imwrite:empty");
    }

    keel::usize C = 0;
    if (A.numel() == H * W)          C = 1;
    else if (A.numel() == H * W * 3) C = 3;
    else if (A.numel() == H * W * 4) C = 4;
    else {
        throw Error("imwrite TIFF: only 1, 3, or 4 channels supported",
                    0, 0, "imwrite", "", "numkit:imwrite:tiffChannels");
    }

    PackedImageBuffer out;
    out.width = keel::as<keel::u32>(W);
    out.height = keel::as<keel::u32>(H);
    out.channels = keel::as<keel::u16>(C);

    const ValueType vt = A.type();
    auto packTyped = [&](keel::imagefile::SampleType st, keel::usize elemBytes) {
        out.sampleType = st;
        const keel::usize nb = H * W * C * elemBytes;
        out.bytes.resize(nb);
        stem::image::planar_to_interleaved_bytes(
            keel::ArrayRef<keel::u8>(typedBytesConst(A, vt), nb),
            H, W, C, elemBytes, out.bytes.as_mut_ref());
    };

    if      (vt == ValueType::UINT16) packTyped(keel::imagefile::SampleType::U16, 2u);
    else if (vt == ValueType::UINT32) packTyped(keel::imagefile::SampleType::U32, 4u);
    else if (vt == ValueType::INT8)   packTyped(keel::imagefile::SampleType::I8,  1u);
    else if (vt == ValueType::INT16)  packTyped(keel::imagefile::SampleType::I16, 2u);
    else if (vt == ValueType::INT32)  packTyped(keel::imagefile::SampleType::I32, 4u);
    else if (vt == ValueType::SINGLE) packTyped(keel::imagefile::SampleType::F32, 4u);
    else if (vt == ValueType::DOUBLE) packTyped(keel::imagefile::SampleType::F64, 8u);
    else {
        out.sampleType = keel::imagefile::SampleType::U8;
        out.bytes.resize(H * W * C);
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        stem::image::planar_f64_to_interleaved_u8_clamp(
            coerce::viewDouble(A, scratch), H, W, C, out.bytes.as_mut_ref());
    }
    return out;
}

keel::Array<keel::u8> loadFileBytes(keel::StringRef path, keel::StringRef who) {
    auto res = keel::fs_read_file(path);
    if (!res.is_ok()) {
        throw Error(keel::format("{}: cannot open '{}'", who, path),
                    0, 0, who, "", keel::format("numkit:{}:open", who));
    }
    return keel::move(res.value());
}

keel::imagefile::TiffCompression parseTiffCompression(keel::StringRef s) {
    if (s.empty() || s == "none") return keel::imagefile::TiffCompression::None;
    if (s == "packbits")          return keel::imagefile::TiffCompression::PackBits;
    if (s == "lzw")               return keel::imagefile::TiffCompression::Lzw;
    if (s == "deflate")           return keel::imagefile::TiffCompression::Deflate;
    throw Error(keel::format("imwrite TIFF: unknown Compression '{}' (use none, packbits, lzw, or deflate)", s),
                0, 0, "imwrite", "", "numkit:imwrite:tiffCompression");
}

bool fillPeekInfo(const keel::Result<keel::imagefile::ImageInfo> &res,
                  keel::u32 &W, keel::u32 &H,
                  keel::u16 &bitsPerSample, keel::u16 &channels) {
    if (!res) return false;
    const auto &info = res.value();
    W = info.width;
    H = info.height;
    bitsPerSample = info.bits_per_sample;
    channels = info.channels;
    return true;
}

} // anonymous namespace

// ============================================================================
// PNG
// ============================================================================

keel::Pair<Value, Value> readPngWithMap(const keel::u8 *data, keel::usize len,
                                       keel::Allocator *mr) {
    keel::imagefile::ImageDecodeOptions opts;
    opts.expand_indexed = false;
    auto res = keel::imagefile::decode_png(toRef(data, len), opts);
    if (!res) {
        throw Error("imread: failed to decode PNG",
                    0, 0, "imread", "", "numkit:imread:png");
    }
    const auto &img = res.value();
    return {
        keelImageToValue(img, mr, /*promoteGaToRgba=*/true),
        paletteToValue(img, mr, /*emptyMatrixWhenNone=*/false)
    };
}

Value readPng(const keel::u8 *data, keel::usize len,
              keel::Allocator *mr) {
    return readPngWithMap(data, len, mr).first;
}

PngImreadResult readPngForImread(const keel::u8 *data, keel::usize len,
                                 keel::Allocator *mr) {
    keel::imagefile::ImageDecodeOptions opts;
    opts.expand_indexed = false;
    auto res = keel::imagefile::decode_png(toRef(data, len), opts);
    if (!res) {
        throw Error("imread: failed to decode PNG",
                    0, 0, "imread", "", "numkit:imread:png");
    }
    const auto &img = res.value();
    PngImreadResult out;
    out.map = paletteToValue(img, mr, /*emptyMatrixWhenNone=*/true);

    const keel::usize H = img.height;
    const keel::usize W = img.width;
    const keel::usize C = img.channels;
    if (C == 2u || C == 4u) {
        const ValueType vt = mapSampleType(img.sample_type);
        const keel::usize elemBytes = keel::imagefile::sample_byte_size(img.sample_type);
        const keel::usize planeBytes = H * W * elemBytes;
        const keel::usize cColor = C - 1u;

        Value full = keelImageToValue(img, mr, /*promoteGaToRgba=*/false);
        const keel::u8 *srcBytes = typedBytesConst(full, vt);
        out.image = (cColor == 1u) ? Value::matrix(H, W, vt, mr)
                                   : Value::matrix3d(H, W, cColor, vt, mr);
        out.alpha = Value::matrix(H, W, vt, mr);
        keel::copy_n(srcBytes, cColor * planeBytes, typedBytesMut(out.image, vt));
        keel::copy_n(srcBytes + cColor * planeBytes, planeBytes, typedBytesMut(out.alpha, vt));
        return out;
    }

    out.image = keelImageToValue(img, mr, /*promoteGaToRgba=*/false);
    out.alpha = Value::matrix(0, 0, ValueType::DOUBLE, mr);
    return out;
}

keel::String writePngToBytes(const Value &A, keel::i32 level) {
    auto packed = packStandardImage(
        A, /*allowU16=*/true, /*allow4Ch=*/true,
        "imwrite: input must be HxW or HxWx{1,3,4}", "numkit:imwrite:shape");
    keel::imagefile::PngEncodeOptions opts;
    opts.compression_level = level;
    auto res = keel::imagefile::encode_png(packed.view(), opts);
    if (!res) {
        throw Error("imwrite: failed to encode PNG",
                    0, 0, "imwrite", "", "numkit:imwrite:png");
    }
    return toKeelString(res.value());
}

keel::String writePngExToBytes(const Value &A, const Value &cmap,
                               const Value &alpha, keel::i32 level) {
    const bool hasCmap = !cmap.isUnset() && !cmap.isEmpty();
    const bool hasAlpha = !alpha.isUnset() && !alpha.isEmpty();
    if (!hasCmap && !hasAlpha) {
        return writePngToBytes(A, level);
    }

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (H == 0u || W == 0u) {
        throw Error("imwrite: empty image matrix",
                    0, 0, "imwrite", "", "numkit:imwrite:empty");
    }

    if (hasCmap) {
        internal::requireColormap(cmap, "imwrite", 2);
        if (A.dims().is3D() && A.dims().pages() != 1u) {
            throw Error("imwrite: indexed image X must be 2-D",
                        0, 0, "imwrite", "", "numkit:imwrite:indexedShape");
        }
        const keel::usize K = cmap.dims().rows();
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        keel::Array<keel::u16> pal(K * 3u, 0u, scratch.allocator());
        stem::image::colmajor_palette_to_interleaved_u16(
            coerce::viewDouble(cmap, scratch), K, 255.0, pal.as_mut_ref());

        PackedImageBuffer packed;
        packed.width = keel::as<keel::u32>(W);
        packed.height = keel::as<keel::u32>(H);
        packed.channels = 1u;
        packed.sampleType = keel::imagefile::SampleType::U8;
        packed.bytes.resize(H * W);

        if (A.type() == ValueType::UINT8) {
            stem::image::planar_to_interleaved_bytes(
                A.span<keel::u8>(), H, W, 1u, 1u, packed.bytes.as_mut_ref());
        } else {
            keel::Array<keel::u8> idxU8(H * W, 0u, scratch.allocator());
            keel::transform(coerce::viewDouble(A, scratch), [](keel::f64 v) noexcept {
                const keel::f64 z = keel::is_finite(v) ? (keel::round(v) - 1.0) : 0.0;
                return keel::as<keel::u8>(keel::clamp(z, 0.0, 255.0));
            }, idxU8.as_mut_ref());
            stem::image::planar_to_interleaved_bytes(
                idxU8.as_ref(), H, W, 1u, 1u, packed.bytes.as_mut_ref());
        }

        keel::imagefile::PngEncodeOptions opts;
        opts.compression_level = level;
        opts.palette = pal.as_ref();
        auto res = keel::imagefile::encode_png(packed.view(), opts);
        if (!res) {
            throw Error("imwrite: failed to encode indexed PNG",
                        0, 0, "imwrite", "", "numkit:imwrite:png");
        }
        return toKeelString(res.value());
    }

    // PNG with explicit 'Alpha' channel
    const keel::usize C = (A.numel() == H * W) ? 1u : ((A.numel() == H * W * 3u) ? 3u : 0u);
    if (C == 0u) {
        throw Error("imwrite: 'Alpha' requires a 1-channel grayscale or 3-channel RGB image",
                    0, 0, "imwrite", "", "numkit:imwrite:alphaColorShape");
    }
    if (alpha.dims().rows() != H || alpha.dims().cols() != W || alpha.numel() != H * W) {
        throw Error("imwrite: 'Alpha' must be a 2-D matrix with the same H x W size as A",
                    0, 0, "imwrite", "", "numkit:imwrite:alphaShape");
    }

    const bool is16 = (A.type() == ValueType::UINT16) || (alpha.type() == ValueType::UINT16);
    const Value A_conv = is16
        ? ((A.type() == ValueType::UINT16) ? A : im2uint16(A))
        : ((A.type() == ValueType::UINT8)  ? A : detail::im2uint8(A, nullptr));
    const Value al_conv = is16
        ? ((alpha.type() == ValueType::UINT16) ? alpha : im2uint16(alpha))
        : ((alpha.type() == ValueType::UINT8)  ? alpha : detail::im2uint8(alpha, nullptr));

    const ValueType vt = is16 ? ValueType::UINT16 : ValueType::UINT8;
    const keel::usize elemBytes = is16 ? 2u : 1u;
    const keel::usize planeBytes = H * W * elemBytes;

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    keel::Array<keel::u8> planar((C + 1u) * planeBytes, 0u, scratch.allocator());
    keel::copy_n(typedBytesConst(A_conv, vt), C * planeBytes, planar.data());
    keel::copy_n(typedBytesConst(al_conv, vt), planeBytes, planar.data() + C * planeBytes);

    PackedImageBuffer packed;
    packed.width = keel::as<keel::u32>(W);
    packed.height = keel::as<keel::u32>(H);
    packed.channels = keel::as<keel::u16>(C + 1u);
    packed.sampleType = is16 ? keel::imagefile::SampleType::U16 : keel::imagefile::SampleType::U8;
    packed.bytes.resize((C + 1u) * planeBytes);
    stem::image::planar_to_interleaved_bytes(
        planar.as_ref(), H, W, C + 1u, elemBytes, packed.bytes.as_mut_ref());

    keel::imagefile::PngEncodeOptions opts;
    opts.compression_level = level;
    auto res = keel::imagefile::encode_png(packed.view(), opts);
    if (!res) {
        throw Error("imwrite: failed to encode PNG with Alpha",
                    0, 0, "imwrite", "", "numkit:imwrite:png");
    }
    return toKeelString(res.value());
}

bool peekPng(const keel::u8 *data, keel::usize len,
             keel::u32 &W, keel::u32 &H,
             keel::u16 &bitsPerSample, keel::u16 &channels) {
    return fillPeekInfo(keel::imagefile::peek_png(toRef(data, len)), W, H, bitsPerSample, channels);
}

// ============================================================================
// JPEG
// ============================================================================

Value readJpeg(const keel::u8 *data, keel::usize len,
               keel::Allocator *mr) {
    auto res = keel::imagefile::decode_jpeg(toRef(data, len));
    if (!res) {
        throw Error("imread: failed to decode JPEG",
                    0, 0, "imread", "", "numkit:imread:jpeg");
    }
    return keelImageToValue(res.value(), mr);
}

keel::String writeJpegToBytes(const Value &A, keel::i32 quality) {
    auto packed = packStandardImage(
        A, /*allowU16=*/false, /*allow4Ch=*/false,
        "imwrite: JPEG only supports 1 (grayscale) or 3 (RGB) channels",
        "numkit:imwrite:jpegChannels");
    keel::imagefile::JpegEncodeOptions opts;
    opts.quality = quality;
    auto res = keel::imagefile::encode_jpeg(packed.view(), opts);
    if (!res) {
        throw Error("imwrite: failed to encode JPEG",
                    0, 0, "imwrite", "", "numkit:imwrite:jpeg");
    }
    return toKeelString(res.value());
}

bool peekJpeg(const keel::u8 *data, keel::usize len,
              keel::u32 &W, keel::u32 &H,
              keel::u16 &bitsPerSample, keel::u16 &channels) {
    return fillPeekInfo(keel::imagefile::peek_jpeg(toRef(data, len)), W, H, bitsPerSample, channels);
}

// ============================================================================
// BMP
// ============================================================================

Value readBmp(const keel::u8 *data, keel::usize len,
              keel::Allocator *mr) {
    auto res = keel::imagefile::decode_bmp(toRef(data, len));
    if (!res) {
        throw Error("imread: failed to decode BMP",
                    0, 0, "imread", "", "numkit:imread:bmp");
    }
    return keelImageToValue(res.value(), mr);
}

keel::String writeBmpToBytes(const Value &A) {
    auto packed = packStandardImage(
        A, /*allowU16=*/false, /*allow4Ch=*/true,
        "imwrite: input must be HxW or HxWx{1,3,4}", "numkit:imwrite:shape");
    auto res = keel::imagefile::encode_bmp(packed.view());
    if (!res) {
        throw Error("imwrite: failed to encode BMP",
                    0, 0, "imwrite", "", "numkit:imwrite:bmp");
    }
    return toKeelString(res.value());
}

bool peekBmp(const keel::u8 *data, keel::usize len,
             keel::u32 &W, keel::u32 &H,
             keel::u16 &bitsPerSample, keel::u16 &channels) {
    return fillPeekInfo(keel::imagefile::peek_bmp(toRef(data, len)), W, H, bitsPerSample, channels);
}

// ============================================================================
// TGA
// ============================================================================

Value readTga(const keel::u8 *data, keel::usize len,
              keel::Allocator *mr) {
    auto res = keel::imagefile::decode_tga(toRef(data, len));
    if (!res) {
        throw Error("imread: failed to decode TGA",
                    0, 0, "imread", "", "numkit:imread:tga");
    }
    return keelImageToValue(res.value(), mr);
}

keel::String writeTgaToBytes(const Value &A) {
    auto packed = packStandardImage(
        A, /*allowU16=*/false, /*allow4Ch=*/true,
        "imwrite: input must be HxW or HxWx{1,3,4}", "numkit:imwrite:shape");
    auto res = keel::imagefile::encode_tga(packed.view());
    if (!res) {
        throw Error("imwrite: failed to encode TGA",
                    0, 0, "imwrite", "", "numkit:imwrite:tga");
    }
    return toKeelString(res.value());
}

bool peekTga(const keel::u8 *data, keel::usize len,
             keel::u32 &W, keel::u32 &H,
             keel::u16 &bitsPerSample, keel::u16 &channels) {
    return fillPeekInfo(keel::imagefile::peek_tga(toRef(data, len)), W, H, bitsPerSample, channels);
}

// ============================================================================
// PNM
// ============================================================================

Value readPnm(const keel::u8 *data, keel::usize len,
              keel::Allocator *mr) {
    auto res = keel::imagefile::decode_pnm(toRef(data, len));
    if (!res) {
        throw Error("imread: failed to decode PNM",
                    0, 0, "imread", "", "numkit:imread:pnm");
    }
    return keelImageToValue(res.value(), mr);
}

keel::String writePnmToBytes(const Value &A, keel::StringRef /*ext*/) {
    auto packed = packStandardImage(
        A, /*allowU16=*/true, /*allow4Ch=*/false,
        "imwrite: PNM only supports 1 (PGM) or 3 (PPM) channels",
        "numkit:imwrite:pnmChannels");
    keel::imagefile::PnmEncodeOptions opts;
    opts.subformat = keel::imagefile::PnmSubformat::Auto;
    auto res = keel::imagefile::encode_pnm(packed.view(), opts);
    if (!res) {
        throw Error("imwrite: failed to encode PNM",
                    0, 0, "imwrite", "", "numkit:imwrite:pnm");
    }
    return toKeelString(res.value());
}

bool peekPnm(const keel::u8 *data, keel::usize len,
             keel::u32 &W, keel::u32 &H,
             keel::u16 &bitsPerSample, keel::u16 &channels) {
    return fillPeekInfo(keel::imagefile::peek_pnm(toRef(data, len)), W, H, bitsPerSample, channels);
}

// ============================================================================
// WebP
// ============================================================================

Value readWebp(const keel::u8 *data, keel::usize len,
               keel::Allocator *mr) {
    auto res = keel::imagefile::decode_webp(toRef(data, len));
    if (!res) {
        throw Error("imread: failed to decode WebP",
                    0, 0, "imread", "", "numkit:imread:webp");
    }
    return keelImageToValue(res.value(), mr);
}

WebpImreadResult readWebpForImread(const keel::u8 *data, keel::usize len,
                                   keel::Allocator *mr) {
    auto res = keel::imagefile::decode_webp(toRef(data, len));
    if (!res) {
        throw Error("imread: failed to decode WebP",
                    0, 0, "imread", "", "numkit:imread:webp");
    }
    const auto &img = res.value();
    WebpImreadResult out;
    out.map = Value::matrix(0, 0, ValueType::DOUBLE, mr);

    const keel::usize H = img.height;
    const keel::usize W = img.width;
    const keel::usize C = img.channels;
    if (C == 2u || C == 4u) {
        const ValueType vt = mapSampleType(img.sample_type);
        const keel::usize elemBytes = keel::imagefile::sample_byte_size(img.sample_type);
        const keel::usize planeBytes = H * W * elemBytes;
        const keel::usize cColor = C - 1u;

        Value full = keelImageToValue(img, mr, /*promoteGaToRgba=*/false);
        const keel::u8 *srcBytes = typedBytesConst(full, vt);
        out.image = (cColor == 1u) ? Value::matrix(H, W, vt, mr)
                                   : Value::matrix3d(H, W, cColor, vt, mr);
        out.alpha = Value::matrix(H, W, vt, mr);
        keel::copy_n(srcBytes, cColor * planeBytes, typedBytesMut(out.image, vt));
        keel::copy_n(srcBytes + cColor * planeBytes, planeBytes, typedBytesMut(out.alpha, vt));
        return out;
    }

    out.image = keelImageToValue(img, mr, /*promoteGaToRgba=*/false);
    out.alpha = Value::matrix(0, 0, ValueType::DOUBLE, mr);
    return out;
}

keel::String writeWebpToBytes(const Value &A) {
    auto packed = packStandardImage(
        A, /*allowU16=*/false, /*allow4Ch=*/true,
        "imwrite: input must be HxW or HxWx{1,3,4}", "numkit:imwrite:shape");
    auto res = keel::imagefile::encode_webp(packed.view());
    if (!res) {
        throw Error("imwrite: failed to encode WebP",
                    0, 0, "imwrite", "", "numkit:imwrite:webp");
    }
    return toKeelString(res.value());
}

keel::String writeWebpExToBytes(const Value &A, const Value &alpha) {
    if (alpha.isUnset() || alpha.isEmpty()) {
        return writeWebpToBytes(A);
    }

    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    if (H == 0u || W == 0u) {
        throw Error("imwrite: empty image matrix",
                    0, 0, "imwrite", "", "numkit:imwrite:empty");
    }
    const keel::usize C = (A.numel() == H * W) ? 1u : ((A.numel() == H * W * 3u) ? 3u : 0u);
    if (C == 0u) {
        throw Error("imwrite: 'Alpha' requires a 1-channel grayscale or 3-channel RGB image",
                    0, 0, "imwrite", "", "numkit:imwrite:alphaColorShape");
    }
    if (alpha.dims().rows() != H || alpha.dims().cols() != W || alpha.numel() != H * W) {
        throw Error("imwrite: 'Alpha' must be a 2-D matrix with the same H x W size as A",
                    0, 0, "imwrite", "", "numkit:imwrite:alphaShape");
    }

    const Value A_conv = (A.type() == ValueType::UINT8) ? A : detail::im2uint8(A, nullptr);
    const Value al_conv = (alpha.type() == ValueType::UINT8) ? alpha : detail::im2uint8(alpha, nullptr);
    const keel::usize planeBytes = H * W;

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    keel::Array<keel::u8> planar((C + 1u) * planeBytes, 0u, scratch.allocator());
    keel::copy_n(typedBytesConst(A_conv, ValueType::UINT8), C * planeBytes, planar.data());
    keel::copy_n(typedBytesConst(al_conv, ValueType::UINT8), planeBytes, planar.data() + C * planeBytes);

    PackedImageBuffer packed;
    packed.width = keel::as<keel::u32>(W);
    packed.height = keel::as<keel::u32>(H);
    packed.channels = keel::as<keel::u16>(C + 1u);
    packed.sampleType = keel::imagefile::SampleType::U8;
    packed.bytes.resize((C + 1u) * planeBytes);
    stem::image::planar_to_interleaved_bytes(
        planar.as_ref(), H, W, C + 1u, 1u, packed.bytes.as_mut_ref());

    auto res = keel::imagefile::encode_webp(packed.view());
    if (!res) {
        throw Error("imwrite: failed to encode WebP with Alpha",
                    0, 0, "imwrite", "", "numkit:imwrite:webp");
    }
    return toKeelString(res.value());
}

bool peekWebp(const keel::u8 *data, keel::usize len,
              keel::u32 &W, keel::u32 &H,
              keel::u16 &bitsPerSample, keel::u16 &channels) {
    return fillPeekInfo(keel::imagefile::peek_webp(toRef(data, len)), W, H, bitsPerSample, channels);
}

// ============================================================================
// TIFF & BigTIFF
// ============================================================================

bool isTiffBytes(const keel::u8 *data, keel::usize len) {
    return keel::imagefile::is_tiff_bytes(toRef(data, len));
}

bool isTiffBytes(keel::StringRef b) {
    return isTiffBytes(reinterpret_cast<const keel::u8 *>(b.data()), b.size());
}

keel::Pair<Value, Value> readTiffWithMap(keel::ArrayRef<keel::u8> buf, keel::u32 page,
                                        keel::Allocator *mr) {
    if (page == 0) {
        throw Error("imread: page index must be >= 1",
                    0, 0, "imread", "", "numkit:imread:tiffPage");
    }
    keel::imagefile::ImageDecodeOptions opts;
    opts.page = page - 1;
    opts.expand_indexed = false;
    auto res = keel::imagefile::decode_tiff(buf, opts);
    if (!res) {
        if (res.error() == keel::ErrorCode::OutOfRange) {
            throw Error(keel::format("imread: requested TIFF page {} out of range", page),
                        0, 0, "imread", "", "numkit:imread:tiffPage");
        }
        throw Error("imread: failed to decode TIFF",
                    0, 0, "imread", "", "numkit:imread:tiff");
    }
    const auto &img = res.value();
    return {
        keelImageToValue(img, mr),
        paletteToValue(img, mr, /*emptyMatrixWhenNone=*/true)
    };
}

keel::Pair<Value, Value> readTiffWithMap(keel::StringRef path, keel::u32 page,
                                        keel::Allocator *mr) {
    const auto buf = loadFileBytes(path, "imread");
    return readTiffWithMap(buf, page, mr);
}

Value readTiff(keel::ArrayRef<keel::u8> buf, keel::u32 page,
               keel::Allocator *mr) {
    return readTiffWithMap(buf, page, mr).first;
}

Value readTiff(keel::StringRef path, keel::u32 page,
               keel::Allocator *mr) {
    const auto buf = loadFileBytes(path, "imread");
    return readTiff(buf, page, mr);
}

Value readTiff(keel::StringRef path, keel::Allocator *mr) {
    return readTiff(path, 1u, mr);
}

void peekTiff(keel::ArrayRef<keel::u8> buf, keel::u32 &W,
              keel::u32 &H, keel::u16 &bits, keel::u16 &channels) {
    auto res = keel::imagefile::peek_tiff(buf);
    if (!res) {
        throw Error("imfinfo: failed to parse TIFF header",
                    0, 0, "imfinfo", "", "numkit:imfinfo:tiff");
    }
    const auto &info = res.value();
    W = info.width;
    H = info.height;
    bits = info.bits_per_sample;
    channels = info.channels;
}

void peekTiff(keel::StringRef path, keel::u32 &W, keel::u32 &H,
              keel::u16 &bits, keel::u16 &channels) {
    const auto buf = loadFileBytes(path, "imfinfo");
    peekTiff(buf, W, H, bits, channels);
}

keel::u32 tiffNumPages(keel::StringRef path) {
    const auto buf = loadFileBytes(path, "imfinfo");
    auto res = keel::imagefile::tiff_page_count(buf);
    if (!res) {
        throw Error("imfinfo: failed to count TIFF pages",
                    0, 0, "imfinfo", "", "numkit:imfinfo:tiff");
    }
    return res.value();
}

keel::Array<keel::u8> writeTiffToBytes(const Value &A, keel::StringRef compression,
                                       keel::ArrayRef<keel::u8> existing) {
    keel::imagefile::TiffEncodeOptions opts;
    opts.compression = parseTiffCompression(compression);
    auto packed = packTiffImage(A);

    auto res = existing.empty()
        ? keel::imagefile::encode_tiff(packed.view(), opts)
        : keel::imagefile::encode_tiff(packed.view(), existing, opts);
    if (!res) {
        throw Error("imwrite TIFF: failed to encode TIFF",
                    0, 0, "imwrite", "", "numkit:imwrite:tiff");
    }
    return keel::move(res.value());
}

void writeTiff(const Value &A, keel::StringRef path,
               keel::StringRef compression, bool appendMode) {
    keel::Array<keel::u8> existing;
    if (appendMode && keel::fs_exists(path)) {
        existing = loadFileBytes(path, "imwrite");
    }

    const keel::Array<keel::u8> buf = writeTiffToBytes(A, compression, existing);

    auto wres = keel::fs_write_file(path, buf);
    if (!wres.is_ok()) {
        throw Error(keel::format("imwrite TIFF: cannot open '{}' for write", path),
                    0, 0, "imwrite", "", "numkit:imwrite:open");
    }
}

} // namespace numkit::image
