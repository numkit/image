// ops/src/image_io/io.cpp
//
// Image I/O facade (imread, imwrite, imfinfo) backed by keel::imagefile.

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/image.h>
#include <numkit/image.hpp>
#include <numkit/sys/fs_context.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/struct_ops.hpp>

#include "io_detail.hpp"
#include "bmp_codec.hpp"
#include "tga_codec.hpp"
#include "pnm_codec.hpp"
#include "png_codec.hpp"
#include "jpeg_codec.hpp"
#include "tiff_codec.hpp"
#include "webp_codec.hpp"

#include "keel/imagefile.h"


namespace numkit::image {

namespace {

keel::StringRef formatStringFromKeel(keel::imagefile::ImageFormat fmt) {
    switch (fmt) {
        case keel::imagefile::ImageFormat::Png:  return "png";
        case keel::imagefile::ImageFormat::Tiff: return "tif";
        case keel::imagefile::ImageFormat::Jpeg: return "jpg";
        case keel::imagefile::ImageFormat::Bmp:  return "bmp";
        case keel::imagefile::ImageFormat::Gif:  return "gif";
        case keel::imagefile::ImageFormat::Pnm:  return "pnm";
        case keel::imagefile::ImageFormat::Tga:  return "tga";
        case keel::imagefile::ImageFormat::Webp: return "webp";
        case keel::imagefile::ImageFormat::Unknown:
            break;
    }
    return {};
}

Value readGifViaKeel(const keel::u8 *data, keel::usize len,
                     keel::Allocator *mr) {
    keel::imagefile::ImageDecodeOptions opts;
    opts.expand_indexed = false;
    auto res = keel::imagefile::decode_gif(keel::ArrayRef<keel::u8>(data, len), opts);
    if (!res) {
        throw Error("imread: failed to decode GIF",
                    0, 0, "imread", "", "numkit:imread:gif");
    }
    const auto &img = res.value();
    const keel::usize H = img.height;
    const keel::usize W = img.width;
    Value out = Value::matrix(H, W, ValueType::UINT8, mr);
    stem::image::transpose_row_to_col_u8(
        img.pixels.as_ref(), H, W,
        keel::MutArrayRef<keel::u8>(out.dataMut<keel::u8>(), H * W));
    return out;
}

keel::StringRef colorTypeFromChannels(keel::i32 c) {
    switch (c) {
        case 1: return "grayscale";
        case 2: return "grayscalealpha";
        case 3: return "truecolor";
        case 4: return "truecoloralpha";
        default: return "unknown";
    }
}

} // anonymous namespace

Value imreadFromBytes(keel::StringRef bytes, keel::Allocator *mr) {
    const auto *data = reinterpret_cast<const keel::u8 *>(bytes.data());
    const keel::usize len = bytes.size();

    if (len == 0) {
        throw Error("imread: empty image buffer",
                    0, 0, "imread", "", "numkit:imread:empty");
    }

    const keel::imagefile::ImageFormat fmt = keel::imagefile::sniff_image_format(keel::ArrayRef<keel::u8>(data, len));
    switch (fmt) {
        case keel::imagefile::ImageFormat::Png:  return readPng(data, len, mr);
        case keel::imagefile::ImageFormat::Tiff: return readTiff(keel::ArrayRef<keel::u8>(data, len), 1u, mr);
        case keel::imagefile::ImageFormat::Jpeg: return readJpeg(data, len, mr);
        case keel::imagefile::ImageFormat::Bmp:  return readBmp(data, len, mr);
        case keel::imagefile::ImageFormat::Gif:  return readGifViaKeel(data, len, mr);
        case keel::imagefile::ImageFormat::Pnm:  return readPnm(data, len, mr);
        case keel::imagefile::ImageFormat::Tga:  return readTga(data, len, mr);
        case keel::imagefile::ImageFormat::Webp: return readWebp(data, len, mr);
        case keel::imagefile::ImageFormat::Unknown:
            break;
    }

    try { return readPng(data, len, mr); } catch (...) {}
    try { return readBmp(data, len, mr); } catch (...) {}
    try { return readJpeg(data, len, mr); } catch (...) {}
    try { return readTga(data, len, mr); } catch (...) {}
    try { return readWebp(data, len, mr); } catch (...) {}

    throw Error("imread: failed to decode image - unsupported or unknown format",
                0, 0, "imread", "", "numkit:imread:unknownFormat");
}

namespace {

FsContext::ResolvedPath resolvePathCtx(PluginContext *pctx, keel::StringRef path)
{
    return pctx ? pctx->resolvePath(path) : FsContext::defaultNative().resolvePath(path);
}

keel::String imwriteToBytes(const Value &A, keel::StringRef ext,
                            keel::Allocator *mr) {
    if (ext == "png") {
        return writePngToBytes(A, 6);
    }
    if (ext == "bmp") {
        return writeBmpToBytes(A);
    }
    if (ext == "tga") {
        return writeTgaToBytes(A);
    }
    if (ext == "jpg" || ext == "jpeg") {
        return writeJpegToBytes(A, 90);
    }
    if (ext == "pnm" || ext == "ppm" || ext == "pgm" || ext == "pbm") {
        return writePnmToBytes(A, ext);
    }
    if (ext == "tif" || ext == "tiff") {
        const auto buf = writeTiffToBytes(A, "none", {});
        return keel::String(keel::StringRef(reinterpret_cast<const char *>(buf.data()), buf.size()), mr);
    }
    if (ext == "webp") {
        return writeWebpToBytes(A);
    }

    throw Error(keel::format("imwrite: unsupported extension '{}' (supported: .png, .jpg, .bmp, .tga, .pnm, .tif, .webp)", ext),
                0, 0, "imwrite", "", "numkit:imwrite:ext");
}

Value imfinfoFromBytes(keel::StringRef bytes, keel::StringRef filename,
                       keel::Allocator *mr) {
    const auto *data = reinterpret_cast<const keel::u8 *>(bytes.data());
    const keel::usize len = bytes.size();

    keel::u32 W = 0, H = 0;
    keel::u16 bits = 8, channels = 1;
    keel::String fmt = keel::String::from(formatStringFromKeel(
        keel::imagefile::sniff_image_format(keel::ArrayRef<keel::u8>(data, len))), mr);
    if (fmt.empty()) fmt = lowerExt(filename);

    bool ok = false;
    if (fmt == "png") {
        ok = peekPng(data, len, W, H, bits, channels);
    } else if (fmt == "tif" || fmt == "tiff") {
        fmt = keel::String::from("tif", mr);
        peekTiff(keel::ArrayRef<keel::u8>(data, len), W, H, bits, channels);
        ok = true;
    } else if (fmt == "jpg" || fmt == "jpeg") {
        ok = peekJpeg(data, len, W, H, bits, channels);
    } else if (fmt == "bmp") {
        ok = peekBmp(data, len, W, H, bits, channels);
    } else if (fmt == "pnm" || fmt == "ppm" || fmt == "pgm" || fmt == "pbm") {
        ok = peekPnm(data, len, W, H, bits, channels);
    } else if (fmt == "tga") {
        ok = peekTga(data, len, W, H, bits, channels);
    } else if (fmt == "webp") {
        ok = peekWebp(data, len, W, H, bits, channels);
    } else if (fmt == "gif") {
        auto gifInfo = keel::imagefile::peek_gif(keel::ArrayRef<keel::u8>(data, len));
        if (gifInfo) {
            W = gifInfo.value().width;
            H = gifInfo.value().height;
            bits = gifInfo.value().bits_per_sample;
            channels = gifInfo.value().channels;
            ok = true;
        }
    }

    if (!ok) {
        throw Error(keel::format("imfinfo: failed to parse header for '{}'", filename),
                    0, 0, "imfinfo", "", "numkit:imfinfo:read");
    }

    Value s = structs::create(mr);
    structs::fieldMut(s, "Filename")         = Value::fromString(filename, mr);
    structs::fieldMut(s, "Format")           = Value::fromString(fmt, mr);
    structs::fieldMut(s, "Width")            = Value::scalar(keel::f64(W), mr);
    structs::fieldMut(s, "Height")           = Value::scalar(keel::f64(H), mr);
    structs::fieldMut(s, "NumberOfChannels") = Value::scalar(keel::f64(channels), mr);
    structs::fieldMut(s, "NumberOfSamples")  = Value::scalar(keel::f64(channels), mr);
    structs::fieldMut(s, "BitDepth")         = Value::scalar(keel::f64(bits * channels), mr);
    structs::fieldMut(s, "ColorType")        = Value::fromString(colorTypeFromChannels(channels), mr);
    structs::fieldMut(s, "FileSize")         = Value::scalar(keel::f64(bytes.size()), mr);
    return s;
}

} // namespace

void imread(const Value &filename, keel::ArrayRef<Value> opts, PluginContext *pctx,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!filename.isText()) {
        throw Error("imread: path must be a string",
                    0, 0, "imread", "", "numkit:imread:type");
    }
    const keel::String path = filename.toString(mr);
    auto rp = resolvePathCtx(pctx, path);
    if (!rp.fs || !rp.fs->exists(rp.path)) {
        throw Error(keel::format("imread: failed to load '{}' — file not found", path),
                    0, 0, "imread", "", "numkit:imread:load");
    }
    const keel::String bytes = rp.fs->readFileBytes(rp.path);
    const bool tiff = isTiffBytes(bytes);

    keel::u32 page = 1u;
    if (!opts.empty() && !opts[0].isEmpty() && !opts[0].isText()) {
        page = keel::as<keel::u32>(opts[0].toScalar());
        if (!tiff) {
            throw Error("imread: page index only supported for TIFF files",
                        0, 0, "imread", "", "numkit:imread:notTiff");
        }
    }

    if (tiff) {
        keel::ArrayRef<keel::u8> buf(reinterpret_cast<const keel::u8 *>(bytes.data()), bytes.size());
        if (outs.size() >= 2u) {
            auto pair = readTiffWithMap(buf, page, mr);
            outs[0] = keel::move(pair.first);
            outs[1] = keel::move(pair.second);
            if (outs.size() >= 3u) outs[2] = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        } else if (!outs.empty()) {
            outs[0] = readTiff(buf, page, mr);
        }
        return;
    }

    const auto *data = reinterpret_cast<const keel::u8 *>(bytes.data());
    const keel::usize len = bytes.size();
    if (len >= 8u && data[0] == 0x89u && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        auto pngRes = readPngForImread(data, len, mr);
        if (!outs.empty()) outs[0] = keel::move(pngRes.image);
        if (outs.size() >= 2u) outs[1] = keel::move(pngRes.map);
        if (outs.size() >= 3u) outs[2] = keel::move(pngRes.alpha);
        return;
    }
    if (keel::imagefile::sniff_image_format(keel::ArrayRef<keel::u8>(data, len)) == keel::imagefile::ImageFormat::Webp) {
        auto webpRes = readWebpForImread(data, len, mr);
        if (!outs.empty()) outs[0] = keel::move(webpRes.image);
        if (outs.size() >= 2u) outs[1] = keel::move(webpRes.map);
        if (outs.size() >= 3u) outs[2] = keel::move(webpRes.alpha);
        return;
    }
    if (!outs.empty()) {
        outs[0] = imreadFromBytes(bytes, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0, 0, ValueType::DOUBLE, mr);
    }
}

void imwrite(const Value &A, const Value &filename, keel::ArrayRef<Value> opts,
             PluginContext *pctx, keel::Allocator *mr)
{
    const bool isIndexed = !filename.isText() && filename.isNumeric() && !opts.empty() && opts[0].isText();
    const Value cmap = isIndexed ? filename : Value();
    const Value &pathVal = isIndexed ? opts[0] : filename;
    keel::ArrayRef<Value> rem = isIndexed ? opts.slice(1u) : opts;

    if (!pathVal.isText()) {
        throw Error("imwrite: path must be a string",
                    0, 0, "imwrite", "", "numkit:imwrite:type");
    }
    const keel::String path = pathVal.toString(mr);
    keel::String ext = lowerExt(path);
    keel::ArrayRef<Value> nvOpts = rem;
    if (!rem.empty() && rem[0].isText()) {
        const keel::String fmt = rem[0].toString(mr);
        if (fmt.is_one_of_ignore_ascii_case(
                {"png", "tif", "tiff", "bmp", "tga", "jpg", "jpeg", "pnm", "ppm", "pgm", "pbm", "webp"})) {
            ext = keel::String::from(fmt.as_ref(), mr);
            ext.to_ascii_lower_in_place();
            nvOpts = rem.slice(1u);
        }
    }

    if (ext == "tif" || ext == "tiff") {
        keel::String compression = keel::String::from("none", mr);
        bool appendMode = false;
        argcheck::ArgParser ap(nvOpts, "imwrite", isIndexed ? 4 : 3);
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &v) {
            if (key.equals_ignore_ascii_case("compression")) {
                compression = v.toString(mr);
                compression.to_ascii_lower_in_place();
            } else if (key.equals_ignore_ascii_case("writemode")) {
                appendMode = v.toString(mr).equals_ignore_ascii_case("append");
            } else {
                throw Error(keel::format("imwrite TIFF: unknown NV key '{}'", key),
                            0, 0, "imwrite", "", "numkit:imwrite:badNVKey");
            }
        }, "badNVName", "badNVName");

        auto rp = resolvePathCtx(pctx, path);
        if (!rp.fs) {
            throw Error(keel::format("imwrite: no filesystem for '{}'", path),
                        0, 0, "imwrite", "", "numkit:imwrite:write");
        }
        keel::String existingBytes;
        keel::ArrayRef<keel::u8> existingRef;
        if (appendMode && rp.fs->exists(rp.path)) {
            existingBytes = rp.fs->readFileBytes(rp.path);
            existingRef = keel::ArrayRef<keel::u8>(
                reinterpret_cast<const keel::u8 *>(existingBytes.data()),
                existingBytes.size());
        }
        const keel::Array<keel::u8> buf = writeTiffToBytes(A, compression, existingRef);
        rp.fs->writeFileBytes(
            rp.path,
            keel::StringRef(reinterpret_cast<const char *>(buf.data()), buf.size()));
        return;
    }

    if (ext == "png") {
        Value alphaVal;
        argcheck::ArgParser ap(nvOpts, "imwrite", isIndexed ? 4 : 3);
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &v) {
            if (key.equals_ignore_ascii_case("alpha")) {
                alphaVal = v;
            } else {
                throw Error(keel::format("imwrite PNG: unknown NV key '{}'", key),
                            0, 0, "imwrite", "", "numkit:imwrite:badNVKey");
            }
        }, "badNVName", "badNVName");

        auto rp = resolvePathCtx(pctx, path);
        if (!rp.fs) {
            throw Error(keel::format("imwrite: no filesystem for '{}'", path),
                        0, 0, "imwrite", "", "numkit:imwrite:write");
        }
        const keel::String bytes = writePngExToBytes(A, cmap, alphaVal, 6);
        rp.fs->writeFileBytes(rp.path, bytes);
        return;
    }

    if (ext == "webp") {
        Value alphaVal;
        argcheck::ArgParser ap(nvOpts, "imwrite", isIndexed ? 4 : 3);
        ap.forEachRawNvPair([&](keel::StringRef key, const Value &v) {
            if (key.equals_ignore_ascii_case("alpha")) {
                alphaVal = v;
            } else {
                throw Error(keel::format("imwrite WebP: unknown NV key '{}'", key),
                            0, 0, "imwrite", "", "numkit:imwrite:badNVKey");
            }
        }, "badNVName", "badNVName");

        auto rp = resolvePathCtx(pctx, path);
        if (!rp.fs) {
            throw Error(keel::format("imwrite: no filesystem for '{}'", path),
                        0, 0, "imwrite", "", "numkit:imwrite:write");
        }
        const keel::String bytes = writeWebpExToBytes(A, alphaVal);
        rp.fs->writeFileBytes(rp.path, bytes);
        return;
    }

    auto rp = resolvePathCtx(pctx, path);
    if (!rp.fs) {
        throw Error(keel::format("imwrite: no filesystem for '{}'", path),
                    0, 0, "imwrite", "", "numkit:imwrite:write");
    }
    const keel::String bytes = imwriteToBytes(A, ext, mr);
    rp.fs->writeFileBytes(rp.path, bytes);
}

Value imfinfo(const Value &filename, keel::ArrayRef<Value> opts, PluginContext *pctx, keel::Allocator *mr)
{
    keel::unused(opts);
    if (!filename.isText()) {
        throw Error("imfinfo: path must be a string",
                    0, 0, "imfinfo", "", "numkit:imfinfo:type");
    }
    const keel::String path = filename.toString(mr);
    auto rp = resolvePathCtx(pctx, path);
    if (!rp.fs || !rp.fs->exists(rp.path)) {
        throw Error(keel::format("imfinfo: failed to read '{}' — file not found", path),
                    0, 0, "imfinfo", "", "numkit:imfinfo:read");
    }
    const keel::String bytes = rp.fs->readFileBytes(rp.path);
    return imfinfoFromBytes(bytes, path, mr);
}

} // namespace numkit::image
