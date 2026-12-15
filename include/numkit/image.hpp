/// @file image.hpp
/// @defgroup group_image Image Processing Toolbox
/// @brief Image arithmetic, type conversions, color spaces, filtering, quality metrics, texture GLCM, transforms, and image/DICOM I/O.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_IMAGE_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_PLUGIN_BUILD)
#      define NUMKIT_IMAGE_API __declspec(dllexport)
#    elif defined(NUMKIT_IMAGE_STATIC)
#      define NUMKIT_IMAGE_API
#    else
#      define NUMKIT_IMAGE_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_IMAGE_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_IMAGE_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
namespace sys { class RngContext; }
} // namespace numkit

namespace numkit::image {

/// @addtogroup group_image
/// @{

/// @brief Register all `image.*` builtins into a host or standalone plugin context.
/// @param ctx  Target plugin context receiving the `image` namespace entries.
NUMKIT_IMAGE_API void install(PluginContext &ctx);

// ── Image Arithmetic ──────────────────────────────────────────────────────────

/// @brief Add two images or an image and a scalar (`Z = imadd(X, Y[, outputClass])`).
/// @param x         First input numeric or logical image.
/// @param y         Second input image (same shape as @p x) or numeric scalar.
/// @param outclass  Optional output class name (`"double"`, `"single"`, `"uint8"`, etc.).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Saturated/typed sum array.
[[nodiscard]] NUMKIT_IMAGE_API Value imadd(const Value &x, const Value &y, const Value &outclass = Value(), keel::Allocator *mr = nullptr);

/// @brief Subtract an image or scalar from an image (`Z = imsubtract(X, Y)`).
/// @param x   Minuend image (numeric or logical).
/// @param y   Subtrahend image (same shape as @p x) or scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Saturated difference array preserving @p x's class.
[[nodiscard]] NUMKIT_IMAGE_API Value imsubtract(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

/// @brief Multiply two images or an image by a scalar (`Z = immultiply(X, Y)`).
/// @param x   First input image (numeric or logical).
/// @param y   Second input image (same shape as @p x) or scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Saturated elementwise product preserving @p x's class.
[[nodiscard]] NUMKIT_IMAGE_API Value immultiply(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

/// @brief Divide an image by an image or a scalar (`Z = imdivide(X, Y)`).
/// @param x   Dividend image.
/// @param y   Divisor image (same shape as @p x) or scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Saturated elementwise quotient preserving @p x's class.
[[nodiscard]] NUMKIT_IMAGE_API Value imdivide(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

/// @brief Absolute difference of two same-size images (`Z = imabsdiff(X, Y)`).
/// @param x   First input image.
/// @param y   Second input image (same shape as @p x).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Non-negative elementwise absolute difference.
[[nodiscard]] NUMKIT_IMAGE_API Value imabsdiff(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

/// @brief Compute image complement (`J = imcomplement(I)`).
/// @param x   Input image (double/single `[0,1]`, uint8, uint16, int16, or logical).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Complemented image in the same class as @p x.
[[nodiscard]] NUMKIT_IMAGE_API Value imcomplement(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Linear combination of images (`Z = imlincomb(k1, A1, k2, A2, ..., [kN,][outputClass])`).
/// @param k1    Scalar multiplier for @p a1.
/// @param a1    First input image.
/// @param opts  Trailing `(k_i, A_i)` pairs, optional additive scalar, and optional output class string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Rounded and saturated linear combination image.
[[nodiscard]] NUMKIT_IMAGE_API Value imlincomb(const Value &k1, const Value &a1, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Linear colour/channel matrix transform (`Y = imapplymatrix(M, X[, c][, outputClass])`).
/// @param m     Channel transformation matrix (`C_out x C_in`).
/// @param x     Input image (`H x W x C_in` or `N x C_in`).
/// @param opts  Optional additive offset vector/scalar and/or output class name string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Transformed multi-channel image.
[[nodiscard]] NUMKIT_IMAGE_API Value imapplymatrix(const Value &m, const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Image Type Conversion & Predicates ────────────────────────────────────────

/// @brief Convert image to double precision in `[0, 1]` (`J = im2double(I[, 'indexed'])`).
/// @param x    Input image.
/// @param opt  Optional `'indexed'` flag.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `DOUBLE` image.
[[nodiscard]] NUMKIT_IMAGE_API Value im2double(const Value &x, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert image to single precision in `[0, 1]` (`J = im2single(I[, 'indexed'])`).
/// @param x    Input image.
/// @param opt  Optional `'indexed'` flag.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `SINGLE` image.
[[nodiscard]] NUMKIT_IMAGE_API Value im2single(const Value &x, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert image to unsigned 8-bit integer (`J = im2uint8(I[, 'indexed'])`).
/// @param x    Input image.
/// @param opt  Optional `'indexed'` flag.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `UINT8` image.
[[nodiscard]] NUMKIT_IMAGE_API Value im2uint8(const Value &x, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert image to unsigned 16-bit integer (`J = im2uint16(I[, 'indexed'])`).
/// @param x    Input image.
/// @param opt  Optional `'indexed'` flag.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `UINT16` image.
[[nodiscard]] NUMKIT_IMAGE_API Value im2uint16(const Value &x, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert image to signed 16-bit integer (`J = im2int16(I)`).
/// @param x   Input image.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `INT16` image.
[[nodiscard]] NUMKIT_IMAGE_API Value im2int16(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert image to grayscale preserving input class (`I = im2gray(X)`).
/// @param x   Input grayscale or RGB image.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    2-D grayscale image.
[[nodiscard]] NUMKIT_IMAGE_API Value im2gray(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert RGB image or colormap to grayscale using BT.601 luminance (`I = rgb2gray(RGB)`).
/// @param x     `H x W x 3` RGB image or `M x 3` colormap.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Grayscale image or colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2gray(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert matrix to intensity image scaled to `[0, 1]` (`I = mat2gray(A[, [amin amax]])`).
/// @param x      Input numeric or logical matrix.
/// @param range  Optional 2-element scaling bounds `[amin, amax]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Normalized `DOUBLE` intensity image in `[0, 1]`.
[[nodiscard]] NUMKIT_IMAGE_API Value mat2gray(const Value &x, const Value &range = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert positive integer scalar to English ordinal string (`str = iptnum2ordinal(n)`).
/// @param n   Positive integer scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Ordinal string (`"first"`, `"second"`, etc.).
[[nodiscard]] NUMKIT_IMAGE_API Value iptnum2ordinal(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Cast image to another image class with dynamic range scaling (`B = imcast(A, likeType)`).
/// @param I           Input image.
/// @param targetType  Target image class name (`"uint8"`, `"uint16"`, `"int16"`, `"single"`, `"double"`, `"logical"`).
/// @param opts        Trailing optional arguments.
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
/// @return            Scaled image in @p targetType.
[[nodiscard]] NUMKIT_IMAGE_API Value imcast(const Value &I, const Value &targetType, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert grayscale intensity image to indexed image (`[X, map] = gray2ind(I[, n])`).
/// @param I     Input grayscale image.
/// @param n     Optional colormap length (`64` default, or `2` for logical).
/// @param outs  Output slice `[X[, map]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void gray2ind(const Value &I, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I   Input grayscale image.
/// @param n   Optional colormap length (`64` default, or `2` for logical).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Indexed image `X`.
[[nodiscard]] inline Value gray2ind(const Value &I, const Value &n = Value(), keel::Allocator *mr = nullptr) { Value o; gray2ind(I, n, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref gray2ind.
/// @tparam N  Number of outputs (`N == 2u`).
/// @param I   Input grayscale image.
/// @param n   Optional colormap length.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[X, map]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> gray2ind(const Value &I, const Value &n = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; gray2ind(I, n, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert indexed image to grayscale intensity image (`I = ind2gray(X, map)`).
/// @param idx  Indexed image matrix.
/// @param map  `M x 3` colormap.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Grayscale intensity image.
[[nodiscard]] NUMKIT_IMAGE_API Value ind2gray(const Value &idx, const Value &map, keel::Allocator *mr = nullptr);

/// @brief Convert indexed image to RGB truecolor image (`RGB = ind2rgb(X, map)`).
/// @param idx  Indexed image matrix.
/// @param map  `M x 3` colormap.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `H x W x 3` `DOUBLE` RGB image.
[[nodiscard]] NUMKIT_IMAGE_API Value ind2rgb(const Value &idx, const Value &map, keel::Allocator *mr = nullptr);

/// @brief Return default display range for an image's pixel class (`range = getrangefromclass(I)`).
/// @param I   Input image array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    2-element `DOUBLE` row vector `[minVal, maxVal]`.
[[nodiscard]] NUMKIT_IMAGE_API Value getrangefromclass(const Value &I, keel::Allocator *mr = nullptr);

/// @brief Test whether array is a valid binary image (`tf = isbw(BW[, 'nonnan'])`).
/// @param bw    Candidate array.
/// @param opts  Optional mode string (`'logical'` or `'nonnan'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar `true` or `false`.
[[nodiscard]] NUMKIT_IMAGE_API Value isbw(const Value &bw, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Test whether array is a valid intensity image (`tf = isgray(I)`).
/// @param I     Candidate array.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar `true` or `false`.
[[nodiscard]] NUMKIT_IMAGE_API Value isgray(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Test whether array is a valid indexed image (`tf = isind(X)`).
/// @param I     Candidate array.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar `true` or `false`.
[[nodiscard]] NUMKIT_IMAGE_API Value isind(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Test whether array is a valid RGB truecolor image (`tf = isrgb(RGB)`).
/// @param I     Candidate array.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar `true` or `false`.
[[nodiscard]] NUMKIT_IMAGE_API Value isrgb(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Test whether array is a valid `M x 3` colormap (`tf = iscolormap(map)`).
/// @param cmap  Candidate colormap matrix.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar `true` or `false`.
[[nodiscard]] NUMKIT_IMAGE_API Value iscolormap(const Value &cmap, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Map integer pixel values through a lookup table (`B = intlut(A, LUT)`).
/// @param A    Integer pixel array (`uint8`, `uint16`, `int16`).
/// @param lut  Lookup vector whose length matches the dynamic range of @p A.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Mapped image in the class of @p lut.
[[nodiscard]] NUMKIT_IMAGE_API Value intlut(const Value &A, const Value &lut, keel::Allocator *mr = nullptr);

// ── Color Spaces, Bayer CFA & Illuminant Estimation ───────────────────────────

/// @brief Split an `M x N` Bayer CFA mosaic into 4 `(M/2) x (N/2) x 4` sensor planes (`P = raw2planar(cfa)`).
/// @param cfa   2-D Bayer mosaic matrix with even dimensions.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      4-plane array preserving element class.
[[nodiscard]] NUMKIT_IMAGE_API Value raw2planar(const Value &cfa, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Re-interleave 4 sensor planes into a Bayer CFA mosaic (`cfa = planar2raw(P)`).
/// @param I     Input `(M) x (N) x 4` planar sensor array.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Full `(2M) x (2N)` mosaic preserving element class.
[[nodiscard]] NUMKIT_IMAGE_API Value planar2raw(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Demosaic a Bayer-patterned 2-D image to RGB (`RGB = demosaic(I, sensorAlignment[, 'BitsPerSample', bps])`).
/// @param I                2-D integer Bayer mosaic (`uint8`, `uint16`, `uint32`).
/// @param sensorAlignment  Bayer pattern (`"rggb"`, `"bggr"`, `"grbg"`, `"gbrg"`).
/// @param opts             Optional Name-Value pairs (`'BitsPerSample'`).
/// @param mr               Memory resource for output allocation (`nullptr` for process default).
/// @return                 Truecolor `H x W x 3` RGB image preserving element class.
[[nodiscard]] NUMKIT_IMAGE_API Value demosaic(const Value &I, const Value &sensorAlignment, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Apply chromatic adaptation white balance (`B = chromadapt(A, illuminant[, Name, Value, ...])`).
/// @param A           Input `H x W x 3` RGB image.
/// @param illuminant  3-element scene white-point vector.
/// @param opts        Optional Name-Value pairs (`'Method'`, `'ColorSpace'`).
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
/// @return            White-balanced RGB image preserving @p A's class.
[[nodiscard]] NUMKIT_IMAGE_API Value chromadapt(const Value &A, const Value &illuminant, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Estimate scene illuminant using White-Patch Retinex (`illum = illumwhite(A[, P][, 'Mask', M])`).
/// @param A     Input `H x W x 3` RGB image.
/// @param opts  Optional percentile scalar and `'Mask'` Name-Value pair.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `1 x 3` estimated illuminant vector.
[[nodiscard]] NUMKIT_IMAGE_API Value illumwhite(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Estimate scene illuminant using Cheng PCA method (`illum = illumpca(A[, P][, 'Mask', M])`).
/// @param A     Input `H x W x 3` RGB image.
/// @param opts  Optional percentage scalar and `'Mask'` Name-Value pair.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `1 x 3` estimated illuminant vector.
[[nodiscard]] NUMKIT_IMAGE_API Value illumpca(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Estimate scene illuminant using Grey-World assumption (`illum = illumgray(A[, P][, Name, Value])`).
/// @param A     Input `H x W x 3` RGB image.
/// @param opts  Optional percentile scalar/2-vector and `'Mask'` / `'Norm'` Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `1 x 3` estimated illuminant vector.
[[nodiscard]] NUMKIT_IMAGE_API Value illumgray(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Per-pixel CIE94 / CIEDE2000 colour difference (`dE = imcolordiff(I1, I2[, Name, Value])`).
/// @param I1    First RGB or Lab image.
/// @param I2    Second RGB or Lab image.
/// @param opts  Optional Name-Value pairs (`'Standard'`, `'isInputLab'`, `'kL'`, `'kC'`, `'kH'`, `'K1'`, `'K2'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `H x W` `DOUBLE` colour difference map.
[[nodiscard]] NUMKIT_IMAGE_API Value imcolordiff(const Value &I1, const Value &I2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Specialized Filtering & Enhancement ───────────────────────────────────────

/// @brief Hessian-based multiscale tubular vessel enhancement (`J = fibermetric(I[, thickness][, Name, Value])`).
/// @param I     Input 2-D grayscale image.
/// @param opts  Optional thickness vector and `'StructureSensitivity'` / `'ObjectPolarity'` Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Enhanced ridge response map in `[0, 1]`.
[[nodiscard]] NUMKIT_IMAGE_API Value fibermetric(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct 3-D predefined filter kernels (`h = fspecial3(type[, a1[, a2]])`).
/// @param type  Filter type string (`"average"`, `"gaussian"`, `"ellipsoid"`, `"laplacian"`, `"log"`, `"sobel"`, `"prewitt"`).
/// @param a1    Optional size, direction, or parameter argument.
/// @param a2    Optional secondary parameter (such as Gaussian `sigma`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      3-D `DOUBLE` filter kernel.
[[nodiscard]] NUMKIT_IMAGE_API Value fspecial3(const Value &type, const Value &a1 = Value(), const Value &a2 = Value(), keel::Allocator *mr = nullptr);

/// @brief Construct a Gabor filter or Gabor filter bank (`g = gabor(wavelength, orientation[, Name, Value])`).
/// @param opts  Filter wavelength, orientation, and optional Name-Value parameters.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar `gabor` object or `1 x K` `gabor` object array.
[[nodiscard]] NUMKIT_IMAGE_API Value gabor(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D FIR filter design via frequency sampling (`h = fsamp2(Hd)`).
/// @param a1    Frequency response matrix `Hd` (or `f1` in 4-arg form).
/// @param opts  Optional trailing parameters for non-uniform frequency sampling.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` 2-D FIR impulse response matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value fsamp2(const Value &a1, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D FIR filter design via McClellan frequency transformation (`h = ftrans2(b[, t])`).
/// @param b     1-D zero-phase odd-length FIR filter coefficients.
/// @param opts  Optional transformation matrix `t`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      2-D `DOUBLE` FIR filter coefficients.
[[nodiscard]] NUMKIT_IMAGE_API Value ftrans2(const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D FIR filter design via 1-D window (`h = fwind1(Hd, win1[, win2])`).
/// @param hd    2-D desired frequency response matrix.
/// @param win1  1-D window vector (or row window when 2 windows supplied).
/// @param opts  Optional second 1-D window vector `win2`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      2-D `DOUBLE` FIR filter coefficients.
[[nodiscard]] NUMKIT_IMAGE_API Value fwind1(const Value &hd, const Value &win1, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D FIR filter design via 2-D window (`h = fwind2(Hd, win)`).
/// @param hd    2-D desired frequency response matrix.
/// @param win   2-D window matrix.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      2-D `DOUBLE` FIR filter coefficients.
[[nodiscard]] NUMKIT_IMAGE_API Value fwind2(const Value &hd, const Value &win, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Dark-channel-prior single-image dehazing (`[J, T, L] = imreducehaze(I[, amount][, Name, Value])`).
/// @param I     Input hazy grayscale or RGB image.
/// @param opts  Optional scalar `amount` and Name-Value pairs (`'Method'`, `'AtmosphericLight'`, `'ContrastEnhancement'`, `'BoostAmount'`).
/// @param outs  Output slice `[J[, T[, L]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imreducehaze(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I     Input hazy grayscale or RGB image.
/// @param opts  Optional scalar `amount` and Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Dehazed image `J`.
[[nodiscard]] inline Value imreducehaze(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imreducehaze(I, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imreducehaze.
/// @tparam N    Number of outputs (`N` in `[2, 3]`).
/// @param I     Input hazy grayscale or RGB image.
/// @param opts  Optional scalar `amount` and Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[J, T[, L]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> imreducehaze(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imreducehaze(I, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Local Laplacian edge-aware pyramid filtering (`B = locallapfilt(I, sigma, alpha[, beta][, Name, Value])`).
/// @param I      Input grayscale or RGB image.
/// @param sigma  Amplitude threshold separating edges from details.
/// @param alpha  Detail smoothing/enhancement factor.
/// @param opts   Optional `beta` tone-mapping factor and Name-Value pairs (`'NumIntensityLevels'`, `'ColorMode'`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Filtered image preserving input class.
[[nodiscard]] NUMKIT_IMAGE_API Value locallapfilt(const Value &I, const Value &sigma, const Value &alpha, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Image Quality Metrics ─────────────────────────────────────────────────────

/// @brief Mean-squared error between two same-class images (`err = immse(X, Y)`).
/// @param A   First image.
/// @param B   Reference image (same size and class as @p A).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar mean squared error.
[[nodiscard]] NUMKIT_IMAGE_API Value immse(const Value &A, const Value &B, keel::Allocator *mr = nullptr);

/// @brief Peak signal-to-noise ratio in dB (`[peaksnr, snr] = psnr(A, ref[, peakval])`).
/// @param A        Distorted image.
/// @param ref      Reference image (same size and class as @p A).
/// @param peakval  Optional peak pixel value scalar.
/// @param outs     Output slice `[peaksnr[, snr]]`.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void psnr(const Value &A, const Value &ref, const Value &peakval, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref psnr (`peaksnr = psnr(A, ref[, peakval])`).
/// @param A        Distorted image.
/// @param ref      Reference image.
/// @param peakval  Optional peak pixel value scalar.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Scalar PSNR in decibels.
[[nodiscard]] inline Value psnr(const Value &A, const Value &ref, const Value &peakval = Value(), keel::Allocator *mr = nullptr) { Value o; psnr(A, ref, peakval, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed two-output @ref psnr (`[peaksnr, snr] = psnr(A, ref[, peakval])`).
/// @tparam N       Output arity (`N == 2`).
/// @param A        Distorted image.
/// @param ref      Reference image.
/// @param peakval  Optional peak pixel value scalar.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Structured tuple `[peaksnr, snr]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> psnr(const Value &A, const Value &ref, const Value &peakval = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; psnr(A, ref, peakval, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Structural similarity index (`[ssimval, ssimmap] = ssim(A, ref[, Name, Value])`).
/// @param A     Distorted 2-D or 3-D image.
/// @param ref   Reference image (same size and class as @p A).
/// @param opts  Trailing optional Name-Value pairs (`'Radius'`, `'DynamicRange'`, `'Exponents'`, `'RegularizationConstants'`).
/// @param outs  Output slice `[ssimval[, ssimmap]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void ssim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref ssim (`ssimval = ssim(A, ref[, Name, Value])`).
/// @param A     Distorted 2-D or 3-D image.
/// @param ref   Reference image.
/// @param opts  Trailing optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar SSIM index.
[[nodiscard]] inline Value ssim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; ssim(A, ref, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed two-output @ref ssim (`[ssimval, ssimmap] = ssim(A, ref[, Name, Value])`).
/// @tparam N    Output arity (`N == 2`).
/// @param A     Distorted 2-D or 3-D image.
/// @param ref   Reference image.
/// @param opts  Trailing optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[ssimval, ssimmap]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> ssim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; ssim(A, ref, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Average of all matrix elements (`B = mean2(A)`).
/// @param I   Numeric or logical matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `DOUBLE` scalar mean.
[[nodiscard]] NUMKIT_IMAGE_API Value mean2(const Value &I, keel::Allocator *mr = nullptr);

/// @brief Sample standard deviation across all matrix elements (`s = std2(A)`).
/// @param I   Numeric or logical matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `DOUBLE` scalar standard deviation.
[[nodiscard]] NUMKIT_IMAGE_API Value std2(const Value &I, keel::Allocator *mr = nullptr);

/// @brief 2-D Pearson correlation coefficient (`r = corr2(A, B)`).
/// @param A   First matrix.
/// @param B   Second matrix (same shape as @p A).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `DOUBLE` scalar correlation coefficient.
[[nodiscard]] NUMKIT_IMAGE_API Value corr2(const Value &A, const Value &B, keel::Allocator *mr = nullptr);

/// @brief 3-D multi-scale structural similarity index (`[score, qualityMaps] = multissim3(A, ref[, Name, Value])`).
/// @param A     Distorted 3-D volume.
/// @param ref   Reference 3-D volume.
/// @param opts  Optional Name-Value pairs (`'NumScales'`, `'ScaleWeights'`, `'Sigma'`, `'DynamicRange'`).
/// @param outs  Output slice `[score[, qualityMaps]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void multissim3(const Value &A, const Value &ref, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A     Distorted 3-D volume.
/// @param ref   Reference 3-D volume.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar MS-SSIM3 score.
[[nodiscard]] inline Value multissim3(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; multissim3(A, ref, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref multissim3.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param A     Distorted 3-D volume.
/// @param ref   Reference 3-D volume.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[score, qualityMaps]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> multissim3(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; multissim3(A, ref, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief 2-D multi-scale structural similarity index (`[score, qualityMaps] = multissim(A, ref[, Name, Value])`).
/// @param A     Distorted 2-D image.
/// @param ref   Reference 2-D image.
/// @param opts  Optional Name-Value pairs (`'NumScales'`, `'ScaleWeights'`, `'Sigma'`, `'DynamicRange'`).
/// @param outs  Output slice `[score[, qualityMaps]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void multissim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A     Distorted 2-D image.
/// @param ref   Reference 2-D image.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar MS-SSIM score.
[[nodiscard]] inline Value multissim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; multissim(A, ref, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref multissim.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param A     Distorted 2-D image.
/// @param ref   Reference 2-D image.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[score, qualityMaps]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> multissim(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; multissim(A, ref, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Texture Analysis (GLCM) ───────────────────────────────────────────────────

/// @brief Gray-level co-occurrence matrix (`[glcm, SI] = graycomatrix(I[, Name, Value])`).
/// @param I     Input 2-D intensity image.
/// @param opts  Optional Name-Value pairs (`'NumLevels'`, `'Offset'`, `'GrayLimits'`, `'Symmetric'`).
/// @param outs  Output slice `[glcm[, SI]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void graycomatrix(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I     Input 2-D intensity image.
/// @param opts  Optional Name-Value pairs (`'NumLevels'`, `'Offset'`, `'GrayLimits'`, `'Symmetric'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      GLCM matrix or volume (`numLevels x numLevels [x P]`).
[[nodiscard]] inline Value graycomatrix(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; graycomatrix(I, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref graycomatrix.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param I     Input 2-D intensity image.
/// @param opts  Optional Name-Value pairs (`'NumLevels'`, `'Offset'`, `'GrayLimits'`, `'Symmetric'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[glcm, SI]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> graycomatrix(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; graycomatrix(I, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Haralick texture properties of a gray-level co-occurrence matrix (`stats = graycoprops(glcm)`).
/// @param G   Normalized or unnormalized GLCM array.
/// @param p1  Optional property filter argument.
/// @param p2  Optional trailing argument.
/// @param p3  Optional trailing argument.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Struct with fields `Contrast`, `Correlation`, `Energy`, `Homogeneity`.
[[nodiscard]] NUMKIT_IMAGE_API Value graycoprops(const Value &G, const Value &p1 = Value(), const Value &p2 = Value(), const Value &p3 = Value(), keel::Allocator *mr = nullptr);

// ── Image Transforms & Deconvolution ──────────────────────────────────────────

/// @brief Compute 2-D summed-area integral image (`J = integralImage(I[, orientation])`).
/// @param I       Input 2-D image.
/// @param orient  Optional orientation option.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        `(H+1) x (W+1)` integral image in `DOUBLE`.
[[nodiscard]] NUMKIT_IMAGE_API Value integralImage(const Value &I, const Value &orient = Value(), keel::Allocator *mr = nullptr);

/// @brief Compute 3-D summed-volume integral image (`J = integralImage3(V)`).
/// @param V     Input 3-D volume.
/// @param opts  Trailing optional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `(H+1) x (W+1) x (P+1)` integral volume in `DOUBLE`.
[[nodiscard]] NUMKIT_IMAGE_API Value integralImage3(const Value &V, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D discrete cosine transform (`B = dct2(A[, M, N])`).
/// @param A   Input 2-D matrix.
/// @param m   Optional padded row size.
/// @param n   Optional padded column size.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    2-D DCT coefficients.
[[nodiscard]] NUMKIT_IMAGE_API Value dct2(const Value &A, const Value &m = Value(), const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Inverse 2-D discrete cosine transform (`A = idct2(B[, M, N])`).
/// @param B   2-D DCT coefficient matrix.
/// @param m   Optional padded row size.
/// @param n   Optional padded column size.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Reconstructed 2-D spatial matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value idct2(const Value &B, const Value &m = Value(), const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Orthonormal `N x N` discrete cosine transform matrix (`D = dctmtx(N)`).
/// @param n   Positive integer matrix dimension.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `N x N` `DOUBLE` DCT matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value dctmtx(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Shepp-Logan or user-defined head phantom image (`[P, E] = phantom([modelOrE[, n]])`).
/// @param a1    Optional phantom model name (`"Modified Shepp-Logan"` / `"Shepp-Logan"`), ellipse matrix `E`, or dimension `N`.
/// @param a2    Optional output dimension `N` when @p a1 specifies model or ellipse matrix.
/// @param outs  Output slice `[P[, E]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void phantom(const Value &a1, const Value &a2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param a1  Optional phantom model name, ellipse matrix, or dimension.
/// @param a2  Optional output dimension.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Phantom intensity image `P`.
[[nodiscard]] inline Value phantom(const Value &a1 = Value(), const Value &a2 = Value(), keel::Allocator *mr = nullptr) { Value o; phantom(a1, a2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref phantom.
/// @tparam N  Number of outputs (`N == 2u`).
/// @param a1  Optional phantom model name, ellipse matrix, or dimension.
/// @param a2  Optional output dimension.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[P, E]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> phantom(const Value &a1 = Value(), const Value &a2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; phantom(a1, a2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Normalized 2-D cross-correlation (`C = normxcorr2(template, A)`).
/// @param templ  2-D template subimage.
/// @param img    2-D target image.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       `DOUBLE` correlation map with values in `[-1, 1]`.
[[nodiscard]] NUMKIT_IMAGE_API Value normxcorr2(const Value &templ, const Value &img, keel::Allocator *mr = nullptr);

/// @brief Convert point-spread function to optical transfer function (`otf = psf2otf(psf[, outsize])`).
/// @param psf      Point-spread function array.
/// @param outsize  Optional output dimensions vector.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Complex optical transfer function array.
[[nodiscard]] NUMKIT_IMAGE_API Value psf2otf(const Value &psf, const Value &outsize = Value(), keel::Allocator *mr = nullptr);

/// @brief Optimal block dimensions for image block processing (`[mb, nb] = bestblk(siz[, k])`).
/// @param ims   2-element image dimensions `[M, N]`.
/// @param k     Optional maximum block dimension (`100` default).
/// @param outs  Output slice `[[mb nb]]` or `[mb, nb]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void bestblk(const Value &ims, const Value &k, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param ims  2-element image dimensions `[M, N]`.
/// @param k    Optional maximum block dimension (`100` default).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `1 x 2` optimal block size vector.
[[nodiscard]] inline Value bestblk(const Value &ims, const Value &k = Value(), keel::Allocator *mr = nullptr) { Value o; bestblk(ims, k, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bestblk.
/// @tparam N   Number of outputs (`N == 2u`).
/// @param ims  2-element image dimensions `[M, N]`.
/// @param k    Optional maximum block dimension (`100` default).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `[mb, nb]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> bestblk(const Value &ims, const Value &k = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; bestblk(ims, k, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief FFT-accelerated 2-D convolution (`C = fftconv2(A, B[, shape])`).
/// @param A     First 2-D matrix.
/// @param B     Second 2-D kernel matrix.
/// @param opts  Optional output shape string (`"full"`, `"same"`, `"valid"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Convolved 2-D matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value fftconv2(const Value &A, const Value &B, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Taper image edges using autocorrelation of PSF (`J = edgetaper(I, PSF)`).
/// @param I    Input 2-D or 3-D image.
/// @param psf  Point-spread function kernel.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Edge-tapered image preserving @p I's class.
[[nodiscard]] NUMKIT_IMAGE_API Value edgetaper(const Value &I, const Value &psf, keel::Allocator *mr = nullptr);

/// @brief Deblur image using regularized filter (`[J, lagra] = deconvreg(I, PSF[, NP[, lrange[, regop]]])`).
/// @param I       Blurred input image.
/// @param psf     Point-spread function kernel.
/// @param np      Optional noise power scalar (`0` default).
/// @param lrange  Optional Lagrange multiplier search range `[lo, hi]`.
/// @param regop   Optional smoothness regularization operator.
/// @param outs    Output slice `[J[, lagra]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void deconvreg(const Value &I, const Value &psf, const Value &np, const Value &lrange, const Value &regop, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I       Blurred input image.
/// @param psf     Point-spread function kernel.
/// @param np      Optional noise power scalar (`0` default).
/// @param lrange  Optional Lagrange multiplier search range `[lo, hi]`.
/// @param regop   Optional smoothness regularization operator.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Restored image `J`.
[[nodiscard]] inline Value deconvreg(const Value &I, const Value &psf, const Value &np = Value(), const Value &lrange = Value(), const Value &regop = Value(), keel::Allocator *mr = nullptr) { Value o; deconvreg(I, psf, np, lrange, regop, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref deconvreg.
/// @tparam N      Number of outputs (`N == 2u`).
/// @param I       Blurred input image.
/// @param psf     Point-spread function kernel.
/// @param np      Optional noise power scalar.
/// @param lrange  Optional Lagrange multiplier search range.
/// @param regop   Optional smoothness regularization operator.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[J, lagra]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> deconvreg(const Value &I, const Value &psf, const Value &np = Value(), const Value &lrange = Value(), const Value &regop = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; deconvreg(I, psf, np, lrange, regop, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Deblur image using Wiener filter (`J = deconvwnr(I, PSF[, nsr | ncorr, icorr])`).
/// @param I           Blurred input image.
/// @param psf         Point-spread function kernel.
/// @param nsrOrNcorr  Optional scalar noise-to-signal ratio, or noise autocorrelation array.
/// @param icorr       Optional signal autocorrelation array when 4 arguments supplied.
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
/// @return            Restored image `J`.
[[nodiscard]] NUMKIT_IMAGE_API Value deconvwnr(const Value &I, const Value &psf, const Value &nsrOrNcorr = Value(), const Value &icorr = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert optical transfer function to point-spread function (`psf = otf2psf(otf[, outsize])`).
/// @param otf      Optical transfer function array.
/// @param outsize  Optional output PSF dimensions.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Real-valued spatial PSF matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value otf2psf(const Value &otf, const Value &outsize = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate checkerboard test pattern image (`I = checkerboard([n[, p[, q]]])`).
/// @param side  Optional square side length in pixels (`10` default).
/// @param m     Optional row tile count (`4` default) or 2-element `[p, q]` vector.
/// @param n     Optional column tile count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` checkerboard image.
[[nodiscard]] NUMKIT_IMAGE_API Value checkerboard(const Value &side = Value(), const Value &m = Value(), const Value &n = Value(), keel::Allocator *mr = nullptr);

// ── Image & DICOM I/O ─────────────────────────────────────────────────────────

/// @brief Read image data, indexed colormap, and PNG transparency channel (`[A, map, transparency] = imread(filename[, idx])`).
/// @param filename  Path to image file.
/// @param opts      Optional page index or format options.
/// @param pctx      Optional plugin context providing VFS resolution (`nullptr` uses native FS).
/// @param outs      Output slice `[A[, map[, transparency]]]`.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imread(const Value &filename, keel::ArrayRef<Value> opts, PluginContext *pctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param filename  Path to image file.
/// @param opts      Optional page index or format options.
/// @param pctx      Optional plugin context providing VFS resolution.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Decoded image array `A`.
[[nodiscard]] inline Value imread(const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr) { Value o; imread(filename, opts, pctx, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imread.
/// @tparam N        Number of outputs (`N == 2u || N == 3u`).
/// @param filename  Path to image file.
/// @param opts      Optional page index or format options.
/// @param pctx      Optional plugin context providing VFS resolution.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Structured tuple `[A, map]` or `[A, map, transparency]`.
template <keel::usize N> requires (N == 2u || N == 3u)
[[nodiscard]] inline ValueOut<N> imread(const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imread(filename, opts, pctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Write image array to graphics file (`imwrite(A, filename[, fmt][, Name, Value])`).
/// @param A         Image matrix/volume (`uint8` or `uint16`).
/// @param filename  Destination file path.
/// @param opts      Optional format specifier and Name-Value options (`'Compression'`, `'WriteMode'`).
/// @param pctx      Optional plugin context providing VFS resolution (`nullptr` uses native FS).
/// @param mr        Memory resource for temporary allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imwrite(const Value &A, const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Query image file header metadata (`info = imfinfo(filename)`).
/// @param filename  Path to graphics file.
/// @param opts      Trailing optional arguments.
/// @param pctx      Optional plugin context providing VFS resolution (`nullptr` uses native FS).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Struct describing image dimensions, format, bit depth, and size.
[[nodiscard]] NUMKIT_IMAGE_API Value imfinfo(const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Test whether file has a valid DICOM header (`tf = isdicom(filename)`).
/// @param filename  Candidate file path.
/// @param pctx      Optional plugin context providing VFS resolution (`nullptr` uses native FS).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Logical scalar `true` or `false`.
[[nodiscard]] NUMKIT_IMAGE_API Value isdicom(const Value &filename, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Generate a globally unique DICOM UID (`uid = dicomuid()`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    UID string scalar starting with `"2.25."`.
[[nodiscard]] NUMKIT_IMAGE_API Value dicomuid(keel::Allocator *mr = nullptr);

/// @brief Read DICOM header metadata into a struct (`info = dicominfo(filename[, Name, Value])`).
/// @param filename  Path to DICOM file.
/// @param opts      Optional Name-Value pairs (`'Dictionary'`, `'UseDictionaryVR'`, `'UseVRHeuristic'`).
/// @param pctx      Optional plugin context providing VFS resolution (`nullptr` uses native FS).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Metadata struct describing the DICOM dataset.
[[nodiscard]] NUMKIT_IMAGE_API Value dicominfo(const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Decode DICOM image pixels and optional palette map (`[X, map] = dicomread(source[, Name, Value])`).
/// @param filename  DICOM filename or metadata struct with a `Filename` field.
/// @param opts      Optional Name-Value pairs (`'Frames'`).
/// @param pctx      Optional plugin context providing VFS resolution (`nullptr` uses native FS).
/// @param outs      Output slice `[X[, map]]`.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void dicomread(const Value &filename, keel::ArrayRef<Value> opts, PluginContext *pctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param filename  DICOM filename or metadata struct with a `Filename` field.
/// @param opts      Optional Name-Value pairs (`'Frames'`).
/// @param pctx      Optional plugin context providing VFS resolution.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Decoded DICOM image array `X`.
[[nodiscard]] inline Value dicomread(const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr) { Value o; dicomread(filename, opts, pctx, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref dicomread.
/// @tparam N        Number of outputs (`N` in `[2, 4]`).
/// @param filename  DICOM filename or metadata struct.
/// @param opts      Optional Name-Value pairs (`'Frames'`).
/// @param pctx      Optional plugin context providing VFS resolution.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Structured tuple `[X, map, ...]`.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> dicomread(const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr) { Value outBuf_[N]; dicomread(filename, opts, pctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Write image and optional metadata struct to a DICOM Part 10 file (`dicomwrite(X, filename[, metadata][, Name, Value])`).
/// @param X         Image pixel array.
/// @param filename  Destination DICOM file path.
/// @param opts      Optional leading metadata struct and Name-Value tag options.
/// @param pctx      Optional plugin context providing VFS resolution (`nullptr` uses native FS).
/// @param mr        Memory resource for temporary allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void dicomwrite(const Value &X, const Value &filename, keel::ArrayRef<Value> opts = {}, PluginContext *pctx = nullptr, keel::Allocator *mr = nullptr);

// ── Color Conversions, Colormaps & Fusion ─────────────────────────────────────

/// @brief Split a multi-plane image into individual channel planes (`[p1, p2, ...] = imsplit(I)`).
/// @param I     Input image (`H x W` or `H x W x P`).
/// @param opts  Trailing option arguments.
/// @param outs  Output slice `[p1, p2, ...]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imsplit(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I     Input image (`H x W` or `H x W x P`).
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      First channel plane `p1`.
[[nodiscard]] inline Value imsplit(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imsplit(I, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imsplit.
/// @tparam N    Number of outputs (`N` in `[2, 64]`).
/// @param I     Input image (`H x W` or `H x W x P`).
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[p1, p2, ...]`.
template <keel::usize N> requires (N >= 2u && N <= 64u)
[[nodiscard]] inline ValueOut<N> imsplit(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imsplit(I, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert RGB image or colormap to HSV (`hsv = rgb2hsv(rgb)`).
/// @param x     Input RGB image or `N x 3` colormap.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` HSV image or colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2hsv(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert HSV image or colormap to RGB (`rgb = hsv2rgb(hsv)`).
/// @param x     Input HSV image or `N x 3` colormap.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` RGB image or colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value hsv2rgb(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert RGB image or colormap to YCbCr (`ycbcr = rgb2ycbcr(rgb)`).
/// @param x   Input RGB image or `N x 3` colormap.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    YCbCr image or colormap in the input's normalized range.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2ycbcr(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert YCbCr image or colormap to RGB (`rgb = ycbcr2rgb(ycbcr)`).
/// @param x   Input YCbCr image or `N x 3` colormap.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    RGB image or colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value ycbcr2rgb(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert RGB image or colormap to NTSC YIQ (`yiq = rgb2ntsc(rgb)`).
/// @param x   Input RGB image or `N x 3` colormap.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `DOUBLE` YIQ array.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2ntsc(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert NTSC YIQ array to RGB (`rgb = ntsc2rgb(yiq)`).
/// @param x   Input YIQ array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `DOUBLE` RGB image or colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value ntsc2rgb(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert CIE Lab data to `DOUBLE` (`lab2 = lab2double(lab)`).
/// @param x   Input Lab array (`uint8`, `uint16`, `single`, or `double`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `DOUBLE` CIE Lab array.
[[nodiscard]] NUMKIT_IMAGE_API Value lab2double(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert CIE Lab data to `SINGLE` (`lab2 = lab2single(lab)`).
/// @param x     Input Lab array.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `SINGLE` CIE Lab array.
[[nodiscard]] NUMKIT_IMAGE_API Value lab2single(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE Lab data to `UINT8` (`lab8 = lab2uint8(lab)`).
/// @param x   Input Lab array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `UINT8` encoded Lab array.
[[nodiscard]] NUMKIT_IMAGE_API Value lab2uint8(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert CIE Lab data to `UINT16` (`lab16 = lab2uint16(lab)`).
/// @param x   Input Lab array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `UINT16` encoded Lab array.
[[nodiscard]] NUMKIT_IMAGE_API Value lab2uint16(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Convert sRGB image or colormap to CIE XYZ (`xyz = rgb2xyz(rgb)`).
/// @param x     Input sRGB image or `N x 3` colormap.
/// @param opts  Optional ColorSpace / WhitePoint Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` CIE XYZ array.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2xyz(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE XYZ image or colormap to sRGB (`rgb = xyz2rgb(xyz)`).
/// @param x     Input CIE XYZ image or `N x 3` colormap.
/// @param opts  Optional ColorSpace / WhitePoint / OutputType Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      sRGB array.
[[nodiscard]] NUMKIT_IMAGE_API Value xyz2rgb(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert sRGB image or colormap to CIE Lab (`lab = rgb2lab(rgb)`).
/// @param x     Input sRGB image or `N x 3` colormap.
/// @param opts  Optional ColorSpace / WhitePoint Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` CIE Lab array.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2lab(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE Lab image or colormap to sRGB (`rgb = lab2rgb(lab)`).
/// @param x     Input CIE Lab image or `N x 3` colormap.
/// @param opts  Optional ColorSpace / WhitePoint / OutputType Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      sRGB array.
[[nodiscard]] NUMKIT_IMAGE_API Value lab2rgb(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE XYZ image or colormap to CIE Lab (`lab = xyz2lab(xyz)`).
/// @param x     Input CIE XYZ array.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` CIE Lab array.
[[nodiscard]] NUMKIT_IMAGE_API Value xyz2lab(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE Lab image or colormap to CIE XYZ (`xyz = lab2xyz(lab)`).
/// @param x     Input CIE Lab array.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` CIE XYZ array.
[[nodiscard]] NUMKIT_IMAGE_API Value lab2xyz(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute CIE lightness `L*` channel from sRGB image (`L = rgb2lightness(RGB)`).
/// @param x     Input sRGB image.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      2-D `L*` plane.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2lightness(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert RGB image to indexed image (`[X, map] = rgb2ind(RGB, in2[, ditherOpt])`).
/// @param RGB        Input RGB image (`H x W x 3`).
/// @param in2        Explicit `K x 3` colormap.
/// @param ditherOpt  Optional dithering flag (`"nodither"`).
/// @param outs       Output slice `[X[, map]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void rgb2ind(const Value &RGB, const Value &in2, const Value &ditherOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param RGB        Input RGB image (`H x W x 3`).
/// @param in2        Explicit `K x 3` colormap.
/// @param ditherOpt  Optional dithering flag (`"nodither"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Indexed image `X`.
[[nodiscard]] inline Value rgb2ind(const Value &RGB, const Value &in2, const Value &ditherOpt = Value(), keel::Allocator *mr = nullptr) { Value o; rgb2ind(RGB, in2, ditherOpt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref rgb2ind.
/// @tparam N         Number of outputs (`N == 2u`).
/// @param RGB        Input RGB image (`H x W x 3`).
/// @param in2        Explicit `K x 3` colormap.
/// @param ditherOpt  Optional dithering flag (`"nodither"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[X, map]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> rgb2ind(const Value &RGB, const Value &in2, const Value &ditherOpt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; rgb2ind(RGB, in2, ditherOpt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert 2-D label matrix to RGB visualization or triplets (`RGB = label2rgb(L, ...)`).
/// @param L     2-D non-negative label matrix.
/// @param opts  Optional positional arguments (`map`, `zerocolor`, `order`) and Name-Value pairs (`'OutputFormat'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `H x W x 3` `UINT8` RGB image or `(H*W) x 3` colormap triplets.
[[nodiscard]] NUMKIT_IMAGE_API Value label2rgb(const Value &L, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute angular difference in degrees between two RGB images (`angle = colorangle(RGB1, RGB2)`).
/// @param a     First RGB image or color matrix.
/// @param b     Second RGB image or color matrix.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Angle matrix in degrees.
[[nodiscard]] NUMKIT_IMAGE_API Value colorangle(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert optical wavelengths in nanometres to sRGB (`rgb = wavelength2rgb(lambda[, cls[, gamma]])`).
/// @param x     Array of wavelengths in `[380, 780]` nm.
/// @param opts  Optional `[outputClass[, gamma]]` trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      RGB color values.
[[nodiscard]] NUMKIT_IMAGE_API Value wavelength2rgb(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Generate an interpolated colormap across key RGB colors (`cmap = colorgradient(C[, w][, n])`).
/// @param x     `K x 3` key RGB colors.
/// @param opts  Optional weight vector `w` and/or sample count `n`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value colorgradient(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert RGB colormap to grayscale intensity values (`graymap = cmap2gray(map)`).
/// @param x   Input `N x 3` RGB colormap.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `N x 3` grayscale `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value cmap2gray(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Generate linear grayscale colormap (`map = gray([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value gray(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate black-red-yellow-white colormap (`map = hot([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value hot(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate cyan-magenta colormap (`map = cool([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value cool(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate magenta-yellow colormap (`map = spring([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value spring(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate green-yellow colormap (`map = summer([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value summer(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate red-orange-yellow colormap (`map = autumn([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value autumn(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate blue-green colormap (`map = winter([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value winter(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate linear copper-tone colormap (`map = copper([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value copper(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate pastel pink colormap (`map = pink([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value pink(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate hue-saturation-value colormap (`map = hsv([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value hsv(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate alternating red-white-blue-black flag colormap (`map = flag([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value flag(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate repeating six-color prism colormap (`map = prism([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value prism(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate discrete plot line-color cycle colormap (`map = lines([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value lines(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate gray-scale bone colormap with blue tint (`map = bone([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value bone(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Generate constant all-white colormap (`map = white([n])`).
/// @param n   Optional colormap row count (`256` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `n x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value white(const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Linearize gamma-encoded sRGB / Adobe RGB values (`B = rgb2lin(A)`).
/// @param x     Input gamma-encoded RGB array.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Linearized RGB array.
[[nodiscard]] NUMKIT_IMAGE_API Value rgb2lin(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Apply sRGB / gamma encoding to linear RGB values (`B = lin2rgb(A)`).
/// @param x     Input linear RGB array.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Gamma-encoded RGB array.
[[nodiscard]] NUMKIT_IMAGE_API Value lin2rgb(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Query CIE 1931 XYZ chromaticity coordinates for a standard illuminant (`wp = whitepoint([str])`).
/// @param opts  Optional illuminant name (`"icc"`, `"d50"`, `"d55"`, `"d65"`, `"a"`, `"c"`, `"e"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `1 x 3` `DOUBLE` XYZ tristimulus white point.
[[nodiscard]] NUMKIT_IMAGE_API Value whitepoint(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute CIE76 color difference between two Lab or RGB arrays (`dE = deltaE(A, B)`).
/// @param A     First color array.
/// @param B     Second color array.
/// @param opts  Optional Name-Value pairs (`'isInputLab'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Per-pixel `DOUBLE` or `SINGLE` Delta-E matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value deltaE(const Value &A, const Value &B, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert wide-gamut RGB image to YCbCr (`YCBCR = rgbwide2ycbcr(RGB, bps)`).
/// @param a     Wide-gamut RGB image.
/// @param b     Bit depth scalar (`8`, `10`, `12`, or `16`).
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Wide-gamut YCbCr image.
[[nodiscard]] NUMKIT_IMAGE_API Value rgbwide2ycbcr(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert wide-gamut YCbCr image to RGB (`RGB = ycbcr2rgbwide(YCBCR, bps)`).
/// @param a     Wide-gamut YCbCr image.
/// @param b     Bit depth scalar (`8`, `10`, `12`, or `16`).
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Wide-gamut RGB image.
[[nodiscard]] NUMKIT_IMAGE_API Value ycbcr2rgbwide(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert wide-gamut RGB image to CIE XYZ (`XYZ = rgbwide2xyz(RGB, bps[, Name, Value])`).
/// @param a     Wide-gamut RGB image.
/// @param b     Bit depth scalar (`8`, `10`, `12`, or `16`).
/// @param opts  Optional Name-Value pairs (`'ColorSpace'`, `'LinearizationFcn'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` CIE XYZ image.
[[nodiscard]] NUMKIT_IMAGE_API Value rgbwide2xyz(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE XYZ image to wide-gamut RGB (`RGB = xyz2rgbwide(XYZ, bps[, Name, Value])`).
/// @param a     CIE XYZ image.
/// @param b     Bit depth scalar (`8`, `10`, `12`, or `16`).
/// @param opts  Optional Name-Value pairs (`'ColorSpace'`, `'LinearizationFcn'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Wide-gamut RGB image.
[[nodiscard]] NUMKIT_IMAGE_API Value xyz2rgbwide(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Eliminate duplicate and unused colormap entries (`[Y, newmap] = cmunique(X[, map])`).
/// @param in1   Input RGB, intensity, or indexed image `X`.
/// @param in2   Optional input colormap when `in1` is indexed.
/// @param outs  Output slice `[Y[, newmap]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void cmunique(const Value &in1, const Value &in2, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param in1  Input RGB, intensity, or indexed image `X`.
/// @param in2  Optional input colormap when `in1` is indexed.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Re-indexed matrix `Y`.
[[nodiscard]] inline Value cmunique(const Value &in1, const Value &in2 = Value(), keel::Allocator *mr = nullptr) { Value o; cmunique(in1, in2, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cmunique.
/// @tparam N   Number of outputs (`N == 2u`).
/// @param in1  Input RGB, intensity, or indexed image `X`.
/// @param in2  Optional input colormap when `in1` is indexed.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `[Y, newmap]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> cmunique(const Value &in1, const Value &in2 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; cmunique(in1, in2, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Composite two images using falsecolor, blend, diff, checkerboard, or montage (`C = imfuse(A, B[, method][, Name, Value])`).
/// @param a     First input image.
/// @param b     Second input image.
/// @param opts  Optional method string and `'Scaling'` / `'ColorChannels'` Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Composite RGB `UINT8` image.
[[nodiscard]] NUMKIT_IMAGE_API Value imfuse(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Render high dynamic range RGB or grayscale image for display (`RGB = tonemap(HDR[, Name, Value])`).
/// @param x     Input floating-point HDR image.
/// @param opts  Optional Name-Value pairs (`'AdjustLightness'`, `'AdjustSaturation'`, `'NumberOfTiles'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Tone-mapped `UINT8` image.
[[nodiscard]] NUMKIT_IMAGE_API Value tonemap(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Overlay label matrix colors onto grayscale or RGB image (`B = labeloverlay(A, L[, Name, Value])`).
/// @param a     Base image `A`.
/// @param b     2-D label matrix `L`.
/// @param opts  Optional Name-Value pairs (`'Colormap'`, `'ColorAssignment'`, `'IncludedLabels'`, `'Transparency'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Blended `UINT8` RGB overlay image.
[[nodiscard]] NUMKIT_IMAGE_API Value labeloverlay(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE XYZ array to `DOUBLE` (`xyz2 = xyz2double(xyz)`).
/// @param x     Input CIE XYZ array.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` CIE XYZ array.
[[nodiscard]] NUMKIT_IMAGE_API Value xyz2double(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert CIE XYZ array to `UINT16` (`xyz16 = xyz2uint16(xyz)`).
/// @param x     Input CIE XYZ array.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `UINT16` encoded CIE XYZ array.
[[nodiscard]] NUMKIT_IMAGE_API Value xyz2uint16(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Brighten or darken a colormap (`newmap = brighten(map, beta)`).
/// @param a     Input `N x 3` colormap.
/// @param b     Brightness factor in `(-1, 1)`.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Adjusted `N x 3` `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value brighten(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Generate high-contrast grayscale colormap for an image (`cmap = contrast(X[, m])`).
/// @param x     Reference image matrix.
/// @param opts  Optional colormap row count scalar (`64` default).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `m x 3` grayscale `DOUBLE` colormap.
[[nodiscard]] NUMKIT_IMAGE_API Value contrast(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Contrast, Histograms & Thresholding ───────────────────────────────────────

/// @brief Compute image histogram (`[counts, binLocations] = imhist(I[, n])`).
/// @param I     Input image.
/// @param n     Optional bin count scalar.
/// @param outs  Output slice `[counts[, binLocations]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imhist(const Value &I, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I   Input image.
/// @param n   Optional bin count scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Histogram counts column vector.
[[nodiscard]] inline Value imhist(const Value &I, const Value &n = Value(), keel::Allocator *mr = nullptr) { Value o; imhist(I, n, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imhist.
/// @tparam N  Number of outputs (`N == 2u`).
/// @param I   Input image.
/// @param n   Optional bin count scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[counts, binLocations]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imhist(const Value &I, const Value &n = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; imhist(I, n, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Match histogram of image `A` to reference image `ref` (`[B, hgram] = imhistmatch(A, ref[, nbins])`).
/// @param A     Input grayscale or RGB image.
/// @param ref   Reference image whose histogram is matched.
/// @param opts  Optional bin count scalar and trailing Name-Value pairs.
/// @param outs  Output slice `[B[, hgram]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imhistmatch(const Value &A, const Value &ref, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A     Input grayscale or RGB image.
/// @param ref   Reference image whose histogram is matched.
/// @param opts  Optional bin count scalar and trailing Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Histogram-matched image `B`.
[[nodiscard]] inline Value imhistmatch(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imhistmatch(A, ref, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imhistmatch.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param A     Input grayscale or RGB image.
/// @param ref   Reference image whose histogram is matched.
/// @param opts  Optional bin count scalar and trailing Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[B, hgram]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imhistmatch(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imhistmatch(A, ref, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Match histogram of N-D image `A` to reference `ref` (`[B, hgram] = imhistmatchn(A, ref[, nbins])`).
/// @param A     Input N-D image.
/// @param ref   Reference image.
/// @param opts  Optional bin count scalar and trailing Name-Value pairs.
/// @param outs  Output slice `[B[, hgram]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imhistmatchn(const Value &A, const Value &ref, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A     Input N-D image.
/// @param ref   Reference image.
/// @param opts  Optional bin count scalar and trailing Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Histogram-matched N-D image `B`.
[[nodiscard]] inline Value imhistmatchn(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imhistmatchn(A, ref, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imhistmatchn.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param A     Input N-D image.
/// @param ref   Reference image.
/// @param opts  Optional bin count scalar and trailing Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[B, hgram]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imhistmatchn(const Value &A, const Value &ref, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imhistmatchn(A, ref, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Find saturation limits for contrast stretching (`lim = stretchlim(I[, tol])`).
/// @param I    Input image.
/// @param tol  Optional scalar or 2-element saturation tolerance (`[0.01, 0.99]` default).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `2 x 1` or `2 x 3` normalized limits in `[0, 1]`.
[[nodiscard]] NUMKIT_IMAGE_API Value stretchlim(const Value &I, const Value &tol = Value(), keel::Allocator *mr = nullptr);

/// @brief Adjust image intensity values or colormap (`J = imadjust(I[, lowHighIn[, lowHighOut[, gamma]]])`).
/// @param I           Input grayscale or RGB image.
/// @param lowHighIn   Optional input range `[low_in, high_in]` (`stretchlim` if omitted; `[0, 1]` if empty `[]`).
/// @param lowHighOut  Optional output range `[low_out, high_out]`.
/// @param gamma       Optional gamma exponent scalar (`1.0` default).
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
/// @return            Contrast-adjusted image of the same class as @p I.
[[nodiscard]] NUMKIT_IMAGE_API Value imadjust(const Value &I, const Value &lowHighIn = Value(), const Value &lowHighOut = Value(), const Value &gamma = Value(), keel::Allocator *mr = nullptr);

/// @brief Adjust N-D intensity values (`J = imadjustn(V[, lowHighIn[, lowHighOut[, gamma]]])`).
/// @param V           Input N-D image array.
/// @param lowHighIn   Optional input range `[low_in, high_in]`.
/// @param lowHighOut  Optional output range `[low_out, high_out]`.
/// @param gamma       Optional gamma exponent scalar (`1.0` default).
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
/// @return            Contrast-adjusted N-D array.
[[nodiscard]] NUMKIT_IMAGE_API Value imadjustn(const Value &V, const Value &lowHighIn = Value(), const Value &lowHighOut = Value(), const Value &gamma = Value(), keel::Allocator *mr = nullptr);

/// @brief Enhance contrast using histogram equalization (`[J, T] = histeq(I[, n | hgram])`).
/// @param I     Input grayscale or indexed image.
/// @param arg2  Optional discrete bin count (`64` default), target histogram, or colormap.
/// @param arg3  Optional third argument slot (bin count when @p arg2 is colormap).
/// @param outs  Output slice `[J[, T]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void histeq(const Value &I, const Value &arg2, const Value &arg3, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I     Input grayscale or indexed image.
/// @param arg2  Optional discrete bin count (`64` default), target histogram, or colormap.
/// @param arg3  Optional third argument slot (bin count when @p arg2 is colormap).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Histogram-equalized image `J`.
[[nodiscard]] inline Value histeq(const Value &I, const Value &arg2 = Value(), const Value &arg3 = Value(), keel::Allocator *mr = nullptr) { Value o; histeq(I, arg2, arg3, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref histeq.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param I     Input grayscale or indexed image.
/// @param arg2  Optional discrete bin count (`64` default), target histogram, or colormap.
/// @param arg3  Optional third argument slot (bin count when @p arg2 is colormap).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[J, T]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> histeq(const Value &I, const Value &arg2 = Value(), const Value &arg3 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; histeq(I, arg2, arg3, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Contrast-limited adaptive histogram equalization (`J = adapthisteq(I[, Name, Value])`).
/// @param I     2-D grayscale image.
/// @param opts  Optional Name-Value pairs (`'NumTiles'`, `'ClipLimit'`, `'NBins'`, `'Distribution'`, `'Alpha'`, `'Range'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Contrast-enhanced image of the same class as @p I.
[[nodiscard]] NUMKIT_IMAGE_API Value adapthisteq(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute locally adaptive threshold for binarization (`T = adaptthresh(I[, sens[, Name, Value]])`).
/// @param I     Input 2-D or 3-D grayscale image.
/// @param opts  Optional sensitivity, neighborhood size, and statistic options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` threshold array in `[0, 1]`.
[[nodiscard]] NUMKIT_IMAGE_API Value adaptthresh(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D Gaussian shading correction for uneven illumination (`[B, shading] = imflatfield(I, sigma[, mask])`).
/// @param I      Input grayscale or RGB image.
/// @param sigma  Gaussian smoothing standard deviation scalar.
/// @param opts   Optional mask matrix and trailing arguments.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Illumination-corrected image of the same class as @p I.
[[nodiscard]] NUMKIT_IMAGE_API Value imflatfield(const Value &I, const Value &sigma, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Slice grayscale image into contour levels (`X = grayslice(I, n | levels)`).
/// @param I   Input grayscale image.
/// @param n   Positive integer level count or vector of threshold boundaries in `(0, 1)`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Indexed slice matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value grayslice(const Value &I, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Compute Shannon entropy of grayscale image (`E = entropy(I)`).
/// @param I   Input numeric or logical image.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar `DOUBLE` entropy in bits.
[[nodiscard]] NUMKIT_IMAGE_API Value entropy(const Value &I, keel::Allocator *mr = nullptr);

/// @brief Extended pseudocolor scaling for matrix quantization (`Y = wcodemat(X[, nb[, opt[, absol]]])`).
/// @param X      Input numeric matrix.
/// @param nb     Optional number of quantization levels (`16` default).
/// @param opt    Optional scaling mode (`"mat"`, `"row"`, `"col"`).
/// @param absol  Optional flag (`1` for absolute values, `0` otherwise).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Scaled matrix in `1..nb`.
[[nodiscard]] NUMKIT_IMAGE_API Value wcodemat(const Value &X, const Value &nb = Value(), const Value &opt = Value(), const Value &absol = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert image to binary image by threshold (`BW = im2bw(I[, map][, level])`).
/// @param I     Input grayscale, RGB, or indexed image.
/// @param arg2  Optional threshold level (`0.5` default) or colormap for indexed input.
/// @param arg3  Optional threshold level when colormap is supplied.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` binary image.
[[nodiscard]] NUMKIT_IMAGE_API Value im2bw(const Value &I, const Value &arg2 = Value(), const Value &arg3 = Value(), keel::Allocator *mr = nullptr);

/// @brief Global Otsu threshold from grayscale image (`[level, em] = graythresh(I)`).
/// @param I     Input grayscale image.
/// @param outs  Output slice `[level[, em]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void graythresh(const Value &I, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I   Input grayscale image.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Normalized threshold scalar in `[0, 1]`.
[[nodiscard]] inline Value graythresh(const Value &I, keel::Allocator *mr = nullptr) { Value o; graythresh(I, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref graythresh.
/// @tparam N  Number of outputs (`N == 2u`).
/// @param I   Input grayscale image.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `[level, em]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> graythresh(const Value &I, keel::Allocator *mr = nullptr) { Value outBuf_[N]; graythresh(I, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Global Otsu threshold from histogram counts (`[level, em] = otsuthresh(counts)`).
/// @param counts  Histogram bin counts vector.
/// @param outs    Output slice `[level[, em]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void otsuthresh(const Value &counts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param counts  Histogram bin counts vector.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Normalized threshold scalar in `[0, 1]`.
[[nodiscard]] inline Value otsuthresh(const Value &counts, keel::Allocator *mr = nullptr) { Value o; otsuthresh(counts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref otsuthresh.
/// @tparam N      Number of outputs (`N == 2u`).
/// @param counts  Histogram bin counts vector.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[level, em]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> otsuthresh(const Value &counts, keel::Allocator *mr = nullptr) { Value outBuf_[N]; otsuthresh(counts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Multilevel Otsu thresholding (`[thresh, metric] = multithresh(A[, N])`).
/// @param A          Input numeric image.
/// @param numThresh  Optional number of thresholds (`1` default).
/// @param outs       Output slice `[thresh[, metric]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void multithresh(const Value &A, const Value &numThresh, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A          Input numeric image.
/// @param numThresh  Optional number of thresholds (`1` default).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Sorted threshold vector in the scale of @p A.
[[nodiscard]] inline Value multithresh(const Value &A, const Value &numThresh = Value(), keel::Allocator *mr = nullptr) { Value o; multithresh(A, numThresh, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref multithresh.
/// @tparam N         Number of outputs (`N == 2u`).
/// @param A          Input numeric image.
/// @param numThresh  Optional number of thresholds (`1` default).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[thresh, metric]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> multithresh(const Value &A, const Value &numThresh = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; multithresh(A, numThresh, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Binarize 2-D or 3-D grayscale image (`BW = imbinarize(I[, method | T][, Name, Value])`).
/// @param I     Input grayscale image.
/// @param opts  Optional threshold, `"global"` / `"adaptive"` method string, and NV options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` binary image.
[[nodiscard]] NUMKIT_IMAGE_API Value imbinarize(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Quantize image using specified threshold levels (`[quantA, index] = imquantize(A, levels[, values])`).
/// @param A       Input image array.
/// @param levels  Ascending threshold vector.
/// @param values  Optional output intensity vector (`numel(levels)+1`).
/// @param outs    Output slice `[quantA[, index]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imquantize(const Value &A, const Value &levels, const Value &values, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A       Input image array.
/// @param levels  Ascending threshold vector.
/// @param values  Optional output intensity vector.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Quantized image array.
[[nodiscard]] inline Value imquantize(const Value &A, const Value &levels, const Value &values = Value(), keel::Allocator *mr = nullptr) { Value o; imquantize(A, levels, values, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imquantize.
/// @tparam N      Number of outputs (`N == 2u`).
/// @param A       Input image array.
/// @param levels  Ascending threshold vector.
/// @param values  Optional output intensity vector.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[quantA, index]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imquantize(const Value &A, const Value &levels, const Value &values = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; imquantize(A, levels, values, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Geometric Transforms ──────────────────────────────────────────────────────

/// @brief Resize 2-D or indexed image (`[Y, newmap] = imresize(A, [map, ] scale | [rows cols][, method][, NV...])`).
/// @param in1   Input image (or indexed image `X` when @p in2 is a colormap).
/// @param in2   Scale / `[outRows, outCols]`, or colormap `map` for indexed syntax.
/// @param opts  Optional scale/size (when indexed), interpolation method, and Name-Value options.
/// @param outs  Output slice (1 output `Y`, or `[Y, newmap]` for indexed resize).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imresize(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref imresize (`Y = imresize(A, scale | [rows cols][, ...])`).
/// @param in1   Input image.
/// @param in2   Scale factor or `[outRows, outCols]`.
/// @param opts  Optional interpolation method and Name-Value arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Resized image.
[[nodiscard]] inline Value imresize(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imresize(in1, in2, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imresize (`[Y, newmap] = imresize(X, map, ...)`).
/// @tparam N    Output arity (`2`).
/// @param in1   Indexed image `X`.
/// @param in2   Input `M x 3` colormap `map`.
/// @param opts  Scale / `[outRows, outCols]` and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `ValueOut<2>` containing `{Y, newmap}`.
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imresize(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imresize(in1, in2, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Resize 3-D volume (`B = imresize3(V, scale | [r c d][, method][, Name, Value])`).
/// @param V     Input 3-D volume.
/// @param opts  Scale / `[r c d]`, optional interpolation method, and Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Resampled 3-D volume preserving the element class of @p V.
[[nodiscard]] NUMKIT_IMAGE_API Value imresize3(const Value &V, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Crop rectangular spatial sub-region of 2-D or indexed image (`[X, Y, I2, rect] = imcrop(...)`).
/// @param in1   Input image (or world x-bounds when using spatial-reference syntax).
/// @param in2   Crop rectangle `[xmin, ymin, width, height]`, colormap `map`, or world y-bounds.
/// @param opts  Remaining positional arguments for indexed/world-coordinate syntax.
/// @param outs  Output slice (1: `I2`, 2: `{I2, rect}`, 3: `{X, Y, I2}`, 4: `{X, Y, I2, rect}`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imcrop(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref imcrop (`I2 = imcrop(I, rect)`).
/// @param in1   Input image (or world x-bounds).
/// @param in2   Crop rectangle `[xmin, ymin, width, height]` (or colormap / world y-bounds).
/// @param opts  Remaining arguments up to 5 total inputs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Cropped image preserving the element class of the input image.
[[nodiscard]] inline Value imcrop(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imcrop(in1, in2, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imcrop (`[I2, rect]`, `[X, Y, I2]`, or `[X, Y, I2, rect]`).
/// @tparam N    Output arity (`2`..`4`).
/// @param in1   Input image or world x-bounds.
/// @param in2   Crop rectangle, colormap, or world y-bounds.
/// @param opts  Remaining positional arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `ValueOut<N>` containing requested crop outputs.
template <keel::usize N>
requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> imcrop(const Value &in1, const Value &in2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imcrop(in1, in2, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Crop 3-D cuboid region (`Vout = imcrop3(V, cuboid)`).
/// @param V       Input 3-D / 4-D volume.
/// @param cuboid  6-element `[xmin, ymin, zmin, width, height, depth]` vector.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Cropped sub-volume preserving element class of @p V.
[[nodiscard]] NUMKIT_IMAGE_API Value imcrop3(const Value &V, const Value &cuboid, keel::Allocator *mr = nullptr);

/// @brief Rotate 2-D image counter-clockwise (`B = imrotate(A, angle[, method][, bbox])`).
/// @param A      Input image.
/// @param angle  Rotation angle in degrees (CCW).
/// @param arg3   Optional interpolation method or bounding-box keyword (`"loose"` / `"crop"`).
/// @param arg4   Optional bounding-box keyword when @p arg3 specifies method.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Rotated image preserving element class of @p A.
[[nodiscard]] NUMKIT_IMAGE_API Value imrotate(const Value &A, const Value &angle, const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr);

/// @brief Rotate 3-D volume around arbitrary axis (`B = imrotate3(V, angle, W[, method[, bbox]][, 'FillValues', v])`).
/// @param V      Input 3-D numeric volume.
/// @param angle  Rotation angle in degrees.
/// @param W      3-element axis vector `[Wx, Wy, Wz]`.
/// @param opts   Optional method (`"linear"`), bbox (`"loose"`), and `'FillValues'` Name-Value option.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Rotated volume preserving element class of @p V.
[[nodiscard]] NUMKIT_IMAGE_API Value imrotate3(const Value &V, const Value &angle, const Value &W, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Translate 2-D image by `(dx, dy)` offset (`B = imtranslate(A, [dx dy])`).
/// @param A            Input image.
/// @param translation  2-element `[dx, dy]` translation vector.
/// @param opts         Trailing option arguments.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Translated image preserving size and class of @p A.
[[nodiscard]] NUMKIT_IMAGE_API Value imtranslate(const Value &A, const Value &translation, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Gaussian image pyramid reduction or expansion (`B = impyramid(A, direction)`).
/// @param A          Input 2-D / 3-D image.
/// @param direction  `"reduce"` or `"expand"`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Downsampled or upsampled pyramid level.
[[nodiscard]] NUMKIT_IMAGE_API Value impyramid(const Value &A, const Value &direction, keel::Allocator *mr = nullptr);

/// @brief Convert world axes coordinates to 1-based intrinsic pixel coordinates (`pix = axes2pix(n, extent, axesCoord)`).
/// @param n          Sample count along the axis.
/// @param extent     2-element `[low, high]` bounds vector.
/// @param axesCoord  Array of axis coordinates to convert.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Pixel coordinates in the shape of @p axesCoord.
[[nodiscard]] NUMKIT_IMAGE_API Value axes2pix(const Value &n, const Value &extent, const Value &axesCoord, keel::Allocator *mr = nullptr);

// ── Gradients, Edges, Corners & Hough / Circle Detection ──────────────────────

/// @brief Directional 2-D image gradients (`[Gx, Gy] = imgradientxy(I[, method])`).
/// @param I       2-D grayscale image.
/// @param method  Optional gradient filter (`"sobel"`, `"prewitt"`, `"central"`, `"intermediate"`).
/// @param outs    Output slice `[Gx[, Gy]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imgradientxy(const Value &I, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I       2-D grayscale image.
/// @param method  Optional gradient filter method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Horizontal gradient `Gx`.
[[nodiscard]] inline Value imgradientxy(const Value &I, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value o; imgradientxy(I, method, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imgradientxy.
/// @tparam N      Number of outputs (`N == 2u`).
/// @param I       2-D grayscale image.
/// @param method  Optional gradient filter method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[Gx, Gy]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imgradientxy(const Value &I, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; imgradientxy(I, method, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief 2-D gradient magnitude and direction (`[Gmag, Gdir] = imgradient(I[, method])`).
/// @param I       2-D grayscale image.
/// @param method  Optional gradient filter method (`"sobel"` default).
/// @param outs    Output slice `[Gmag[, Gdir]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imgradient(const Value &I, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I       2-D grayscale image.
/// @param method  Optional gradient filter method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Gradient magnitude `Gmag`.
[[nodiscard]] inline Value imgradient(const Value &I, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value o; imgradient(I, method, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imgradient.
/// @tparam N      Number of outputs (`N == 2u`).
/// @param I       2-D grayscale image.
/// @param method  Optional gradient filter method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[Gmag, Gdir]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imgradient(const Value &I, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; imgradient(I, method, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Directional 3-D volume gradients (`[Gx, Gy, Gz] = imgradientxyz(I[, method])`).
/// @param I     3-D grayscale volume.
/// @param opts  Optional method string (`"sobel"`, `"prewitt"`, `"central"`, `"intermediate"`).
/// @param outs  Output slice `[Gx[, Gy[, Gz]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imgradientxyz(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I     3-D grayscale volume.
/// @param opts  Optional method string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      First directional derivative `Gx`.
[[nodiscard]] inline Value imgradientxyz(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imgradientxyz(I, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imgradientxyz.
/// @tparam N    Number of outputs (`N` in `[2, 3]`).
/// @param I     3-D grayscale volume.
/// @param opts  Optional method string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[Gx, Gy[, Gz]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> imgradientxyz(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imgradientxyz(I, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief 3-D gradient magnitude, azimuth, and elevation (`[Gmag, Gaz, Gelev] = imgradient3(I[, method] | Gx, Gy, Gz)`).
/// @param in1   3-D volume `I` or horizontal component `Gx`.
/// @param in2   Optional method string or vertical component `Gy`.
/// @param in3   Optional depth component `Gz`.
/// @param outs  Output slice `[Gmag[, Gaz[, Gelev]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imgradient3(const Value &in1, const Value &in2, const Value &in3, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param in1  3-D volume `I` or horizontal component `Gx`.
/// @param in2  Optional method string or vertical component `Gy`.
/// @param in3  Optional depth component `Gz`.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     3-D gradient magnitude `Gmag`.
[[nodiscard]] inline Value imgradient3(const Value &in1, const Value &in2 = Value(), const Value &in3 = Value(), keel::Allocator *mr = nullptr) { Value o; imgradient3(in1, in2, in3, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imgradient3.
/// @tparam N   Number of outputs (`N` in `[2, 3]`).
/// @param in1  3-D volume `I` or horizontal component `Gx`.
/// @param in2  Optional method string or vertical component `Gy`.
/// @param in3  Optional depth component `Gz`.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `[Gmag, Gaz[, Gelev]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> imgradient3(const Value &in1, const Value &in2 = Value(), const Value &in3 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; imgradient3(in1, in2, in3, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Find edges in 2-D grayscale image (`[BW, threshOut, Gv, Gh] = edge(I[, method[, thresh[, ...]]])`).
/// @param I     Input 2-D grayscale image.
/// @param opts  Optional detector name (`"sobel"`, `"prewitt"`, `"roberts"`, `"log"`, `"zerocross"`, `"canny"`, `"approxcanny"`) and options.
/// @param outs  Output slice `[BW[, threshOut[, Gv[, Gh]]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void edge(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I     Input 2-D grayscale image.
/// @param opts  Optional detector name and options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` binary edge map @p BW.
[[nodiscard]] inline Value edge(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; edge(I, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref edge.
/// @tparam N    Number of outputs (`2 <= N <= 4`).
/// @param I     Input 2-D grayscale image.
/// @param opts  Optional detector name and options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[BW, threshOut[, Gv, Gh]]`.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> edge(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; edge(I, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Create corner metric matrix via Harris or Shi-Tomasi detector (`C = cornermetric(I[, method][, Name, Value])`).
/// @param I     Input 2-D grayscale image.
/// @param opts  Optional method (`"Harris"` / `"MinimumEigenvalue"`) and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `DOUBLE` cornerness response matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value cornermetric(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Find corner locations in 2-D grayscale image (`C = corner(I[, method][, N][, Name, Value])`).
/// @param I     Input 2-D grayscale image.
/// @param opts  Optional method, max corner count `N`, and Name-Value options (`'QualityLevel'`, `'SensitivityFactor'`, `'FilterCoefficients'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `K x 2` `(x, y)` corner coordinates.
[[nodiscard]] NUMKIT_IMAGE_API Value corner(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Standard Hough transform of binary image (`[H, theta, rho] = hough(BW[, Name, Value])`).
/// @param BW    Input 2-D binary image.
/// @param opts  Optional Name-Value pairs (`'RhoResolution'`, `'Theta'`, `'ThetaResolution'`).
/// @param outs  Output slice `[H[, theta[, rho]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void hough(const Value &BW, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param BW    Input 2-D binary image.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Hough accumulator matrix `H`.
[[nodiscard]] inline Value hough(const Value &BW, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; hough(BW, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref hough.
/// @tparam N    Number of outputs (`N` in `[2, 3]`).
/// @param BW    Input 2-D binary image.
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[H, theta[, rho]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> hough(const Value &BW, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; hough(BW, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Compute 2-D Radon transform projections (`[R, xp] = radon(I[, theta[, n]])`).
/// @param I      Input 2-D numeric or logical intensity image.
/// @param theta  Optional vector of projection angles in degrees (default `0:179`).
/// @param nOpt   Optional scalar number of radial bins.
/// @param outs   Output slice `[R[, xp]]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void radon(const Value &I, const Value &theta, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I      Input 2-D intensity image.
/// @param theta  Optional projection angle vector in degrees.
/// @param nOpt   Optional scalar radial bin count.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Radon projection matrix `R`.
[[nodiscard]] inline Value radon(const Value &I, const Value &theta = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) { Value o; radon(I, theta, nOpt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed two-output @ref radon (`[R, xp] = radon(I[, theta[, n]])`).
/// @tparam N     Output arity (`N == 2`).
/// @param I      Input 2-D intensity image.
/// @param theta  Optional projection angle vector in degrees.
/// @param nOpt   Optional scalar radial bin count.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `[R, xp]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> radon(const Value &I, const Value &theta = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; radon(I, theta, nOpt, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Identify peaks in a Hough transform accumulator (`peaks = houghpeaks(H[, numpeaks][, Name, Value])`).
/// @param H     Hough transform matrix.
/// @param opts  Optional max peak count and Name-Value pairs (`'Threshold'`, `'NHoodSize'`, `'Theta'`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `P x 2` `(row, col)` peak coordinates.
[[nodiscard]] NUMKIT_IMAGE_API Value houghpeaks(const Value &H, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Extract line segments from Hough peaks (`lines = houghlines(BW, theta, rho, peaks[, Name, Value])`).
/// @param BW     Binary edge image.
/// @param theta  Angle vector in degrees returned by @ref hough.
/// @param rho    Radial distance vector returned by @ref hough.
/// @param peaks  `P x 2` peak index matrix from @ref houghpeaks.
/// @param opts   Optional Name-Value pairs (`'FillGap'`, `'MinLength'`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Struct array of detected line segments.
[[nodiscard]] NUMKIT_IMAGE_API Value houghlines(const Value &BW, const Value &theta, const Value &rho, const Value &peaks, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Find circles using circular Hough transform (`[centers, radii, metric] = imfindcircles(A, radiusRange[, Name, Value])`).
/// @param A            Input 2-D grayscale or RGB image.
/// @param radiusRange  Scalar radius or 2-element `[rmin, rmax]`.
/// @param opts         Optional Name-Value pairs (`'ObjectPolarity'`, `'Method'`, `'Sensitivity'`, `'EdgeThreshold'`).
/// @param outs         Output slice `[centers[, radii[, metric]]]`.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imfindcircles(const Value &A, const Value &radiusRange, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A            Input 2-D grayscale or RGB image.
/// @param radiusRange  Scalar radius or 2-element `[rmin, rmax]`.
/// @param opts         Optional Name-Value pairs.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             `K x 2` `(x, y)` circle centers.
[[nodiscard]] inline Value imfindcircles(const Value &A, const Value &radiusRange, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imfindcircles(A, radiusRange, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imfindcircles.
/// @tparam N           Number of outputs (`N` in `[2, 3]`).
/// @param A            Input 2-D grayscale or RGB image.
/// @param radiusRange  Scalar radius or 2-element `[rmin, rmax]`.
/// @param opts         Optional Name-Value pairs.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Structured tuple `[centers, radii[, metric]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> imfindcircles(const Value &A, const Value &radiusRange, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imfindcircles(A, radiusRange, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

// ── Connected Components & Region Analysis ────────────────────────────────────

/// @brief Label 2-D connected components (`[L, num] = bwlabel(BW[, conn])`).
/// @param BW    Binary 2-D image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param outs  Output slice `[L[, num]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void bwlabel(const Value &BW, const Value &conn, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param BW    Binary 2-D image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Label matrix `L`.
[[nodiscard]] inline Value bwlabel(const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr) { Value o; bwlabel(BW, conn, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bwlabel.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param BW    Binary 2-D image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[L, num]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> bwlabel(const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; bwlabel(BW, conn, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Label N-D connected components (`[L, num] = bwlabeln(BW[, conn])`).
/// @param BW    Binary N-D image.
/// @param conn  Optional neighborhood connectivity (`4`, `8`, `6`, `18`, `26`).
/// @param outs  Output slice `[L[, num]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void bwlabeln(const Value &BW, const Value &conn, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param BW    Binary N-D image.
/// @param conn  Optional neighborhood connectivity.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Label matrix `L`.
[[nodiscard]] inline Value bwlabeln(const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr) { Value o; bwlabeln(BW, conn, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bwlabeln.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param BW    Binary N-D image.
/// @param conn  Optional neighborhood connectivity.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[L, num]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> bwlabeln(const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; bwlabeln(BW, conn, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Find connected components in binary image (`CC = bwconncomp(BW[, conn])`).
/// @param BW    Binary 2-D image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Connected-component descriptor struct.
[[nodiscard]] NUMKIT_IMAGE_API Value bwconncomp(const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Create compact integer label matrix from connected components (`L = labelmatrix(CC)`).
/// @param CC    Connected-component struct returned by @ref bwconncomp.
/// @param opts  Trailing option arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Integer label matrix (`uint8`, `uint16`, or `uint32`).
[[nodiscard]] NUMKIT_IMAGE_API Value labelmatrix(const Value &CC, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert connected-components struct to binary mask (`BW = cc2bw(CC[, 'ObjectsToKeep', idx])`).
/// @param CC    Connected-component struct returned by @ref bwconncomp.
/// @param opts  Optional `'ObjectsToKeep'` Name-Value selection vector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` binary mask.
[[nodiscard]] NUMKIT_IMAGE_API Value cc2bw(const Value &CC, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Extract objects from binary image by region properties (`BW2 = bwpropfilt(BW | CC[, I], attrib, range | n[, keep][, conn])`).
/// @param in1   Input binary image or connected-component struct `CC`.
/// @param in2   Attribute name string, or intensity image `I`.
/// @param in3   Numeric `[min, max]` range / count `n`, or attribute name when `I` was supplied.
/// @param opts  Remaining range/count, `'largest'`/`'smallest'`, and optional connectivity args.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` filtered binary image.
[[nodiscard]] NUMKIT_IMAGE_API Value bwpropfilt(const Value &in1, const Value &in2, const Value &in3, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Estimate area of objects in binary image (`total = bwarea(BW)`).
/// @param BW  Binary 2-D image.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scalar `DOUBLE` weighted object area.
[[nodiscard]] NUMKIT_IMAGE_API Value bwarea(const Value &BW, keel::Allocator *mr = nullptr);

/// @brief Find perimeter pixels of objects in binary image (`BW2 = bwperim(BW[, conn])`).
/// @param BW    Binary 2-D image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` perimeter image.
[[nodiscard]] NUMKIT_IMAGE_API Value bwperim(const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Remove small objects from binary image (`BW2 = bwareaopen(BW, P[, conn])`).
/// @param BW    Binary 2-D image.
/// @param P     Minimum component area scalar in pixels.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` filtered binary image.
[[nodiscard]] NUMKIT_IMAGE_API Value bwareaopen(const Value &BW, const Value &P, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Trace outer and hole region boundaries in binary image (`[B, L, N, A] = bwboundaries(BW[, conn][, options])`).
/// @param BW         Binary 2-D image.
/// @param connOrOpt  Optional connectivity (`4` / `8`) or mode string.
/// @param opt3       Optional third argument slot.
/// @param outs       Output slice `[B[, L[, N[, A]]]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void bwboundaries(const Value &BW, const Value &connOrOpt, const Value &opt3, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param BW         Binary 2-D image.
/// @param connOrOpt  Optional connectivity (`4` / `8`) or mode string.
/// @param opt3       Optional third argument slot.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Cell array `B` of boundary `[row, col]` coordinate matrices.
[[nodiscard]] inline Value bwboundaries(const Value &BW, const Value &connOrOpt = Value(), const Value &opt3 = Value(), keel::Allocator *mr = nullptr) { Value o; bwboundaries(BW, connOrOpt, opt3, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bwboundaries.
/// @tparam N         Number of outputs (`N` in `[2, 4]`).
/// @param BW         Binary 2-D image.
/// @param connOrOpt  Optional connectivity (`4` / `8`) or mode string.
/// @param opt3       Optional third argument slot.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[B, L[, N[, A]]]`.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> bwboundaries(const Value &BW, const Value &connOrOpt = Value(), const Value &opt3 = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; bwboundaries(BW, connOrOpt, opt3, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Measure properties of image regions (`stats = regionprops(BW | L[, I], properties)`).
/// @param BW_or_L  Binary image, label matrix, or connected-components struct.
/// @param opts     Optional intensity matrix `I` and requested property name arguments.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Struct array of per-region measurements.
[[nodiscard]] NUMKIT_IMAGE_API Value regionprops(const Value &BW_or_L, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Distance transform of binary image (`[D, IDX] = bwdist(BW[, method])`).
/// @param BW      Binary 2-D image.
/// @param method  Optional distance metric (`"euclidean"`, `"cityblock"`, `"chessboard"`, `"quasi-euclidean"`).
/// @param outs    Output slice `[D[, IDX]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void bwdist(const Value &BW, const Value &method, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param BW      Binary 2-D image.
/// @param method  Optional distance metric string.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Distance matrix `D`.
[[nodiscard]] inline Value bwdist(const Value &BW, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value o; bwdist(BW, method, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bwdist.
/// @tparam N      Number of outputs (`N == 2u`).
/// @param BW      Binary 2-D image.
/// @param method  Optional distance metric string.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[D, IDX]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> bwdist(const Value &BW, const Value &method = Value(), keel::Allocator *mr = nullptr) { Value outBuf_[N]; bwdist(BW, method, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Compute Euler number of binary image (`eul = bweuler(BW[, conn])`).
/// @param BW    Binary 2-D image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar `DOUBLE` Euler characteristic (`objects - holes`).
[[nodiscard]] NUMKIT_IMAGE_API Value bweuler(const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Extract binary objects within an area range or top-k size (`BW2 = bwareafilt(BW, range | n[, keep][, conn])`).
/// @param BW        Binary 2-D image.
/// @param rangeOrN  2-element `[low, high]` area range or scalar object count `n`.
/// @param opt1      Optional `"largest"` / `"smallest"` or connectivity scalar.
/// @param opt2      Optional connectivity scalar (`4` or `8`).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          `LOGICAL` filtered binary image.
[[nodiscard]] NUMKIT_IMAGE_API Value bwareafilt(const Value &BW, const Value &rangeOrN, const Value &opt1 = Value(), const Value &opt2 = Value(), keel::Allocator *mr = nullptr);

/// @brief Select objects containing given seed coordinates (`[BW2, idx] = bwselect(BW, c, r[, conn])`).
/// @param BW    Binary 2-D image.
/// @param c     1-based column coordinates of seeds.
/// @param r     1-based row coordinates of seeds.
/// @param opts  Optional connectivity (`4` or `8`) and trailing option args.
/// @param outs  Output slice `[BW2[, idx]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void bwselect(const Value &BW, const Value &c, const Value &r, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param BW    Binary 2-D image.
/// @param c     1-based column coordinates of seeds.
/// @param r     1-based row coordinates of seeds.
/// @param opts  Optional connectivity and trailing option args.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Selected binary components mask `BW2`.
[[nodiscard]] inline Value bwselect(const Value &BW, const Value &c, const Value &r, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; bwselect(BW, c, r, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bwselect.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param BW    Binary 2-D image.
/// @param c     1-based column coordinates of seeds.
/// @param r     1-based row coordinates of seeds.
/// @param opts  Optional connectivity and trailing option args.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[BW2, idx]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> bwselect(const Value &BW, const Value &c, const Value &r, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; bwselect(BW, c, r, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Compute Freeman chain code of closed 2-D pixel boundary (`cc = fchcode(P)`).
/// @param bound  `N x 2` boundary point matrix `[row, col]`.
/// @param opts   Trailing option arguments.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Struct containing `fcc`, `diff`, `mm`, `diffmm`, and `x0y0`.
[[nodiscard]] NUMKIT_IMAGE_API Value fchcode(const Value &bound, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Select region of interest by color/intensity range (`BW = roicolor(A, lowOrV[, high])`).
/// @param A       Input 2-D numeric array.
/// @param lowOrV  Lower bound scalar `[low, high]`, or list of discrete values `v`.
/// @param high    Optional upper bound scalar when defining an interval.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        `LOGICAL` selection mask.
[[nodiscard]] NUMKIT_IMAGE_API Value roicolor(const Value &A, const Value &lowOrV, const Value &high = Value(), keel::Allocator *mr = nullptr);

// ── Image Filtering & Neighbourhood Operations ──────────────────────────────

/// @brief Pad an image array along specified dimensions (`B = padarray(A, padsize[, methodOrPadval, direction])`).
/// @param A               Input numeric or logical array.
/// @param padsize         Non-negative integer pad widths per dimension.
/// @param methodOrPadval  Padding method (`"circular"`, `"replicate"`, `"symmetric"`) or scalar constant pad value.
/// @param direction       Padding direction (`"both"`, `"pre"`, or `"post"`).
/// @param mr              Memory resource for output allocation (`nullptr` for process default).
/// @return                Padded array matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value padarray(const Value &A, const Value &padsize, const Value &methodOrPadval = Value(), const Value &direction = Value(), keel::Allocator *mr = nullptr);

/// @brief Create a predefined 2-D correlation kernel (`H = fspecial(type[, p2, p3])`).
/// @param type  Filter preset name (`"average"`, `"gaussian"`, `"laplacian"`, `"log"`, `"sobel"`, `"prewitt"`, `"disk"`, `"unsharp"`, `"motion"`).
/// @param p2    Optional size vector `[rows cols]`, radius, alpha, or motion length.
/// @param p3    Optional standard deviation or motion angle.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      2-D `DOUBLE` filter kernel matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value fspecial(const Value &type, const Value &p2 = Value(), const Value &p3 = Value(), keel::Allocator *mr = nullptr);

/// @brief Filter an N-D image with a 2-D kernel (`B = imfilter(A, h, ...)`).
/// @param A     Input numeric or logical image.
/// @param h     2-D filter kernel (`DOUBLE`).
/// @param opts  Optional boundary mode/pad value, output size (`"same"`, `"full"`), and filter mode (`"corr"`, `"conv"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Filtered image matching class of @p A (or `COMPLEX` if complex).
[[nodiscard]] NUMKIT_IMAGE_API Value imfilter(const Value &A, const Value &h, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D Gaussian smoothing filter (`B = imgaussfilt(A[, sigma, ...])`).
/// @param A     Input 2-D or 3-D numeric image.
/// @param opts  Optional standard deviation @p sigma and Name-Value options (`"FilterSize"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Gaussian-smoothed image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imgaussfilt(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D box (mean) smoothing filter (`B = imboxfilt(A[, filterSize])`).
/// @param A     Input numeric image.
/// @param opts  Optional odd filter window size and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Box-filtered image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imboxfilt(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D box filter using a precomputed integral image (`B = integralBoxFilter(intA[, filterSize, ...])`).
/// @param intA  Integral image computed by @ref integralImage.
/// @param opts  Optional odd `[fH fW]` filter size and `"NormalizationFactor"` Name-Value pair.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Valid-region `DOUBLE` box-filtered response.
[[nodiscard]] NUMKIT_IMAGE_API Value integralBoxFilter(const Value &intA, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 3-D box filter using a precomputed integral volume (`B = integralBoxFilter3(intV[, filterSize, ...])`).
/// @param intV  Integral volume computed by @ref integralImage3.
/// @param opts  Optional odd `[fH fW fP]` filter size and `"NormalizationFactor"` Name-Value pair.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Valid-region `DOUBLE` box-filtered volume.
[[nodiscard]] NUMKIT_IMAGE_API Value integralBoxFilter3(const Value &intV, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D or 3-D neighbourhood mode filter (`B = modefilt(A[, nhood, padopt])`).
/// @param A             Input 2-D or 3-D image.
/// @param nhoodOrPadopt Optional odd neighbourhood size vector `[fH fW[ fD]]` or padding option string.
/// @param padopt        Optional padding mode (`"symmetric"`, `"replicate"`, or `"zeros"`).
/// @param mr            Memory resource for output allocation (`nullptr` for process default).
/// @return              Mode-filtered image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value modefilt(const Value &A, const Value &nhoodOrPadopt = Value(), const Value &padopt = Value(), keel::Allocator *mr = nullptr);

/// @brief Filter a polygonal/masked region of interest (`J = roifilt2(h, I, BW)` or `(I, BW, fun)`).
/// @param arg1  2-D filter kernel @p h (filter form) or 2-D image @p I (function-handle form).
/// @param arg2  2-D image @p I (filter form) or logical mask @p BW (function-handle form).
/// @param arg3  Logical mask @p BW (filter form) or function handle @p fun (function-handle form).
/// @param opts  Trailing extra arguments forwarded in function-handle mode.
/// @param ctx   Plugin context for function-handle invocation (`nullptr` allowed only in kernel mode).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Image with filtered values inside the ROI mask and original values outside.
[[nodiscard]] NUMKIT_IMAGE_API Value roifilt2(const Value &arg1, const Value &arg2, const Value &arg3, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Edge-preserving guided image filter (`B = imguidedfilter(A[, G, ...])`).
/// @param A     2-D input image to filter.
/// @param opts  Optional guidance image @p G and Name-Value options (`"NeighborhoodSize"`, `"DegreeOfSmoothing"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Guided-filtered image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imguidedfilter(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Perona-Malik anisotropic diffusion smoothing (`B = imdiffusefilt(I, ...)`).
/// @param I     2-D or 3-D real numeric image/volume.
/// @param opts  Name-Value pairs (`"GradientThreshold"`, `"NumberOfIterations"`, `"Connectivity"`, `"ConductionMethod"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Anisotropically smoothed image or volume matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imdiffusefilt(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Apply 2-D Gabor filter or filter bank (`[mag, phase] = imgaborfilt(A, gaborBank)` or `(A, wavelength, orientation, ...)`).
/// @param A                 2-D real image.
/// @param wavelengthOrBank  Gabor filter bank object or wavelength scalar (`>= 2`).
/// @param opts              Orientation and optional Name-Value pairs when @p wavelengthOrBank is scalar.
/// @param outs              Output slice `[mag[, phase]]`.
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imgaborfilt(const Value &A, const Value &wavelengthOrBank, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A                 2-D real image.
/// @param wavelengthOrBank  Gabor filter bank object or wavelength scalar (`>= 2`).
/// @param opts              Orientation and optional Name-Value pairs when @p wavelengthOrBank is scalar.
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
/// @return                  Magnitude response matrix or 3-D bank @p mag.
[[nodiscard]] inline Value imgaborfilt(const Value &A, const Value &wavelengthOrBank, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imgaborfilt(A, wavelengthOrBank, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imgaborfilt.
/// @tparam N                Number of outputs (`N == 2u`).
/// @param A                 2-D real image.
/// @param wavelengthOrBank  Gabor filter bank object or wavelength scalar (`>= 2`).
/// @param opts              Orientation and optional Name-Value pairs when @p wavelengthOrBank is scalar.
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
/// @return                  Structured tuple `[mag, phase]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imgaborfilt(const Value &A, const Value &wavelengthOrBank, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imgaborfilt(A, wavelengthOrBank, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Non-local means denoising (`[J, estDoS] = imnlmfilt(A, ...)`).
/// @param A     2-D grayscale image (at least `21 x 21`).
/// @param opts  Optional Name-Value pairs (`"DegreeOfSmoothing"`, `"SearchWindowSize"`, `"ComparisonWindowSize"`).
/// @param outs  Output slice `[J[, estDoS]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void imnlmfilt(const Value &A, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param A     2-D grayscale image (at least `21 x 21`).
/// @param opts  Optional Name-Value pairs (`"DegreeOfSmoothing"`, `"SearchWindowSize"`, `"ComparisonWindowSize"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Denoised image @p J.
[[nodiscard]] inline Value imnlmfilt(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; imnlmfilt(A, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref imnlmfilt.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param A     2-D grayscale image (at least `21 x 21`).
/// @param opts  Optional Name-Value pairs (`"DegreeOfSmoothing"`, `"SearchWindowSize"`, `"ComparisonWindowSize"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[J, estDoS]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> imnlmfilt(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; imnlmfilt(A, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief 3-D box (mean) smoothing filter (`B = imboxfilt3(V[, filterSize, ...])`).
/// @param V     3-D input volume.
/// @param opts  Optional box size scalar or 3-vector `[fH fW fP]` and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Box-filtered volume matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imboxfilt3(const Value &V, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D full convolution matrix (`T = convmtx2(h, m, n)` or `convmtx2(h, [m n])`).
/// @param h      2-D convolution kernel matrix.
/// @param mOrSz  Image row count scalar @p m or 2-element `[m n]` vector.
/// @param n      Optional image column count scalar @p n.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Dense `DOUBLE` convolution matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value convmtx2(const Value &h, const Value &mOrSz, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief 2-D frequency response of a filter kernel (`[H, f1, f2] = freqz2(h[, n1, n2, ...])`).
/// @param h     2-D filter kernel matrix.
/// @param opts  Optional grid size scalar `n`, `[M N]` vector, or separate `M, N` arguments.
/// @param outs  Output slice `[H[, f1, f2]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void freqz2(const Value &h, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param h     2-D filter kernel matrix.
/// @param opts  Optional grid size arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Complex 2-D frequency response @p H.
[[nodiscard]] inline Value freqz2(const Value &h, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; freqz2(h, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref freqz2.
/// @tparam N    Number of outputs (`2u <= N <= 3u`).
/// @param h     2-D filter kernel matrix.
/// @param opts  Optional grid size arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[H, f1[, f2]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> freqz2(const Value &h, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; freqz2(h, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief 3-D Gaussian smoothing filter (`B = imgaussfilt3(V[, sigma, ...])`).
/// @param V     3-D input volume.
/// @param opts  Optional standard deviation scalar or 3-vector `[sigH sigW sigP]` and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Gaussian-smoothed volume matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imgaussfilt3(const Value &V, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 3-D median filter (`B = medfilt3(V[, [M N P], ...])`).
/// @param V     3-D input volume.
/// @param opts  Optional odd neighbourhood scalar or 3-vector `[M N P]` and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Median-filtered volume matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value medfilt3(const Value &V, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D median filter (`B = medfilt2(A[, [m n], padopt])`).
/// @param A       2-D input image.
/// @param mn      Optional neighbourhood scalar or `[m n]` vector (default `[3 3]`).
/// @param padopt  Optional padding option argument.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Median-filtered 2-D image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value medfilt2(const Value &A, const Value &mn = Value(), const Value &padopt = Value(), keel::Allocator *mr = nullptr);

/// @brief Unsharp masking image sharpening (`B = imsharpen(A, ...)`).
/// @param A     Input numeric image.
/// @param opts  Optional positional or Name-Value parameters (`"Radius"`, `"Amount"`, `"Threshold"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Sharpened image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imsharpen(const Value &A, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Add synthetic noise to an image (`J = imnoise(I[, type, p1, p2])`).
/// @param I     Input numeric image.
/// @param type  Noise model (`"gaussian"`, `"localvar"`, `"salt & pepper"`, `"speckle"`, `"poisson"`).
/// @param p1    Optional first noise parameter (mean / density / local variance / speckle variance).
/// @param p2    Optional second noise parameter (Gaussian variance).
/// @param rng   Optional RNG context (`nullptr` falls back to a local transient generator).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Noisy image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imnoise(const Value &I, const Value &type = Value(), const Value &p1 = Value(), const Value &p2 = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Local neighbourhood standard deviation filter (`B = stdfilt(I[, nhood])`).
/// @param I      Input 2-D image.
/// @param nhood  Optional binary neighbourhood mask (default `ones(3)`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       `DOUBLE` matrix of local standard deviations.
[[nodiscard]] NUMKIT_IMAGE_API Value stdfilt(const Value &I, const Value &nhood = Value(), keel::Allocator *mr = nullptr);

/// @brief Local neighbourhood range (`max - min`) filter (`B = rangefilt(I[, nhood])`).
/// @param I      Input 2-D image.
/// @param nhood  Optional binary neighbourhood mask (default `true(3)`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Local range matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value rangefilt(const Value &I, const Value &nhood = Value(), keel::Allocator *mr = nullptr);

/// @brief Local neighbourhood Shannon entropy filter (`B = entropyfilt(I[, nhood])`).
/// @param I      Non-empty 2-D input image.
/// @param nhood  Optional binary neighbourhood mask (default `ones(9)`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       `DOUBLE` matrix of local entropy values in bits.
[[nodiscard]] NUMKIT_IMAGE_API Value entropyfilt(const Value &I, const Value &nhood = Value(), keel::Allocator *mr = nullptr);

/// @brief Smooth an image using named kernel presets (`J = imsmooth(I[, name, sigma])`).
/// @param I     Input 2-D or 3-D image.
/// @param opts  Optional filter name / scalar sigma (`"Gaussian"`, sigma).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Smoothed image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imsmooth(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Adaptive 2-D Wiener noise removal filter (`[J, noise] = wiener2(I[, [m n], noise])`).
/// @param I     2-D grayscale image.
/// @param opts  Optional `[nh nw]` neighbourhood size and/or scalar noise power estimate.
/// @param outs  Output slice `[J[, noise]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void wiener2(const Value &I, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param I     2-D grayscale image.
/// @param opts  Optional `[nh nw]` neighbourhood size and/or scalar noise power estimate.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Denoised image @p J.
[[nodiscard]] inline Value wiener2(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; wiener2(I, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref wiener2.
/// @tparam N    Number of outputs (`N == 2u`).
/// @param I     2-D grayscale image.
/// @param opts  Optional `[nh nw]` neighbourhood size and/or scalar noise power estimate.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[J, noise]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> wiener2(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; wiener2(I, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief General sliding-neighbourhood callback operation (`B = nlfilter(A, [m n], fun)`).
/// @param A     2-D input image.
/// @param arg2  `[m n]` neighbourhood size or `'indexed'` flag string.
/// @param arg3  Function handle `fun` or `[m n]` neighbourhood size when `'indexed'` is supplied.
/// @param opts  Function handle and/or extra trailing arguments forwarded to `fun`.
/// @param ctx   Plugin context used to evaluate `fun`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Filtered 2-D matrix whose class matches the first output of `fun`.
[[nodiscard]] NUMKIT_IMAGE_API Value nlfilter(const Value &A, const Value &arg2, const Value &arg3, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Column-wise neighbourhood callback operation (`B = colfilt(A, [m n], blockType, fun)`).
/// @param A     2-D input image.
/// @param arg2  `[m n]` block size or `'indexed'` flag string.
/// @param arg3  Block type (`"sliding"` / `"distinct"`), optional `[mblock nblock]`, or `[m n]`.
/// @param arg4  Function handle, block type, or optional `[mblock nblock]`.
/// @param opts  Trailing function handle / extra callback arguments.
/// @param ctx   Plugin context used to evaluate `fun`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Filtered 2-D matrix whose class matches the output of `fun`.
[[nodiscard]] NUMKIT_IMAGE_API Value colfilt(const Value &A, const Value &arg2, const Value &arg3, const Value &arg4, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief 2-D order-statistic filter (`B = ordfilt2(A, order, domain[, S, padopt])`).
/// @param A          2-D input image.
/// @param order      1-based order-statistic index among active elements of @p domain.
/// @param domain     Binary neighbourhood mask or scalar square size.
/// @param sOrPadopt  Optional additive offset matrix @p S, padding mode string, or scalar pad value.
/// @param padopt     Optional padding mode string (`"replicate"`, `"symmetric"`, `"circular"`) or scalar pad value.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Filtered 2-D image matching class of @p A.
[[nodiscard]] NUMKIT_IMAGE_API Value ordfilt2(const Value &A, const Value &order, const Value &domain, const Value &sOrPadopt = Value(), const Value &padopt = Value(), keel::Allocator *mr = nullptr);

/// @brief Rearrange 2-D image neighbourhoods into matrix columns (`B = im2col(A, [m n][, mode])`).
/// @param A        2-D input image.
/// @param blockSz  Block size scalar or `[m n]` vector.
/// @param mode     Optional mode (`"sliding"` or `"distinct"`).
/// @param padopt   Optional trailing compatibility argument.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Column-stacked neighbourhood matrix matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value im2col(const Value &A, const Value &blockSz, const Value &mode = Value(), const Value &padopt = Value(), keel::Allocator *mr = nullptr);

/// @brief Inverse of @ref im2col (`A = col2im(B, [m n], [mm nn][, mode])`).
/// @param B        Column-stacked matrix produced by @ref im2col.
/// @param blockSz  Block size `[m n]` vector or scalar.
/// @param matSz    Target image size `[mm nn]` vector or scalar.
/// @param opts     Optional mode (`"sliding"` or `"distinct"`) and trailing options.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Reconstructed 2-D image.
[[nodiscard]] NUMKIT_IMAGE_API Value col2im(const Value &B, const Value &blockSz, const Value &matSz, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Edge-preserving bilateral filter (`B = imbilatfilt(I[, degreeOfSmoothing, spatialSigma, ...])`).
/// @param I     Input 2-D grayscale or 3-channel RGB image.
/// @param opts  Optional smoothing degree, spatial sigma, and Name-Value options (`"NeighborhoodSize"`, `"Padding"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Bilateral-filtered image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imbilatfilt(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Mathematical Morphology ─────────────────────────────────────────────────

/// @brief Construct a morphological structuring element (`SE = strel(shape, params...)` or `strel(nhood)`).
/// @param shape  Structuring element shape (`"square"`, `"rectangle"`, `"diamond"`, `"disk"`, `"line"`, `"octagon"`, `"sphere"`, `"cube"`, `"cuboid"`, `"arbitrary"`) or an arbitrary neighbourhood array.
/// @param p1     First shape parameter or arbitrary neighbourhood mask.
/// @param p2     Optional second shape parameter (line angle, disk line count, or rectangle width).
/// @param p3     Optional third compatibility parameter.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       `strel` object with `Neighborhood` and `Dimensionality` properties.
[[nodiscard]] NUMKIT_IMAGE_API Value strel(const Value &shape = Value(), const Value &p1 = Value(), const Value &p2 = Value(), const Value &p3 = Value(), keel::Allocator *mr = nullptr);

/// @brief Morphological erosion (`J = imerode(A, se, ...)`).
/// @param A     Binary or grayscale image.
/// @param se    Structuring element struct or logical/numeric mask.
/// @param opt1  Optional compatibility trailing argument.
/// @param opt2  Optional compatibility trailing argument.
/// @param opt3  Optional compatibility trailing argument.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Eroded image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imerode(const Value &A, const Value &se, const Value &opt1 = Value(), const Value &opt2 = Value(), const Value &opt3 = Value(), keel::Allocator *mr = nullptr);

/// @brief Morphological dilation (`J = imdilate(A, se, ...)`).
/// @param A     Binary or grayscale image.
/// @param se    Structuring element struct or logical/numeric mask.
/// @param opt1  Optional compatibility trailing argument.
/// @param opt2  Optional compatibility trailing argument.
/// @param opt3  Optional compatibility trailing argument.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Dilated image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imdilate(const Value &A, const Value &se, const Value &opt1 = Value(), const Value &opt2 = Value(), const Value &opt3 = Value(), keel::Allocator *mr = nullptr);

/// @brief Apply binary morphological operations (`BW2 = bwmorph(BW, operation[, n])`).
/// @param BW         2-D binary image.
/// @param operation  Named operation (`"skel"`, `"thin"`, `"endpoints"`, `"branchpoints"`, `"clean"`, etc.).
/// @param n          Optional iteration count or `Inf` (default `1`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Transformed `LOGICAL` binary image.
[[nodiscard]] NUMKIT_IMAGE_API Value bwmorph(const Value &BW, const Value &operation, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief Trace a connected binary object boundary (`B = bwtraceboundary(BW, P, fstep[, conn, n, dir])`).
/// @param BW     2-D binary image.
/// @param P      Starting `[row, col]` foreground pixel (1-based).
/// @param fstep  Initial search direction (`"N"`, `"NE"`, `"E"`, `"SE"`, `"S"`, `"SW"`, `"W"`, `"NW"`).
/// @param conn   Optional connectivity (`4` or `8`, default `8`).
/// @param n      Optional maximum boundary points or `Inf`.
/// @param dir    Optional traversal direction (`"clockwise"` or `"counterclockwise"`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       `Q x 2` `DOUBLE` matrix of traced `[row, col]` coordinates.
[[nodiscard]] NUMKIT_IMAGE_API Value bwtraceboundary(const Value &BW, const Value &P, const Value &fstep, const Value &conn = Value(), const Value &n = Value(), const Value &dir = Value(), keel::Allocator *mr = nullptr);

/// @brief Morphological opening (`J = imopen(A, se)`).
/// @param A   Binary or grayscale image.
/// @param se  Structuring element struct or mask.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Opened image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imopen(const Value &A, const Value &se, keel::Allocator *mr = nullptr);

/// @brief Morphological closing (`J = imclose(A, se)`).
/// @param A   Binary or grayscale image.
/// @param se  Structuring element struct or mask.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Closed image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imclose(const Value &A, const Value &se, keel::Allocator *mr = nullptr);

/// @brief Morphological reconstruction (`J = imreconstruct(marker, mask[, conn])`).
/// @param marker  Marker image (same class and shape as @p mask).
/// @param mask    Mask image.
/// @param conn    Optional connectivity (`4` or `8`, default `8`).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Reconstructed image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imreconstruct(const Value &marker, const Value &mask, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Fill holes or connected background regions from seeds (`J = imfill(BW, 'holes' | locations[, conn])`).
/// @param BW                2-D or 3-D binary or numeric image.
/// @param locationsOrHoles  Mode string (`"holes"`) or 1-based seed coordinates/linear indices.
/// @param conn              Optional connectivity (`4`/`8` for 2-D, `6`/`18`/`26` for 3-D).
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
/// @return                  Filled image.
[[nodiscard]] NUMKIT_IMAGE_API Value imfill(const Value &BW, const Value &locationsOrHoles, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Find regional maxima (`BW = imregionalmax(I[, conn])`).
/// @param I     Input image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` regional maxima mask.
[[nodiscard]] NUMKIT_IMAGE_API Value imregionalmax(const Value &I, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Find regional minima (`BW = imregionalmin(I[, conn])`).
/// @param I     Input image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` regional minima mask.
[[nodiscard]] NUMKIT_IMAGE_API Value imregionalmin(const Value &I, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief H-maxima transform (`J = imhmax(I, h[, conn])`).
/// @param I     Input numeric image.
/// @param h     Non-negative height threshold.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      H-maxima filtered image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imhmax(const Value &I, const Value &h, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief H-minima transform (`J = imhmin(I, h[, conn])`).
/// @param I     Input numeric image.
/// @param h     Non-negative depth threshold.
/// @param opts  Optional connectivity (`4` or `8`) and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      H-minima filtered image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imhmin(const Value &I, const Value &h, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Extended-maxima transform (`BW = imextendedmax(I, h[, conn])`).
/// @param I     Input numeric image.
/// @param h     Non-negative peak height threshold.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` extended-maxima mask.
[[nodiscard]] NUMKIT_IMAGE_API Value imextendedmax(const Value &I, const Value &h, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Extended-minima transform (`BW = imextendedmin(I, h[, conn])`).
/// @param I     Input numeric image.
/// @param h     Non-negative trough depth threshold.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` extended-minima mask.
[[nodiscard]] NUMKIT_IMAGE_API Value imextendedmin(const Value &I, const Value &h, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Minima imposition (`J = imimposemin(I, BW[, conn])`).
/// @param I     Grayscale numeric image.
/// @param BW    Binary marker mask matching shape of @p I.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Image with imposed regional minima matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imimposemin(const Value &I, const Value &BW, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Suppress light structures connected to image border (`J = imclearborder(I[, conn])`).
/// @param I     Binary or grayscale image.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Border-cleared image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imclearborder(const Value &I, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Retain only light structures connected to image border (`J = imkeepborder(I[, conn])`).
/// @param I     Binary or grayscale image.
/// @param opts  Optional connectivity (`4` or `8`) and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Border-touching structures matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imkeepborder(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief White top-hat filtering (`J = imtophat(I, se)`).
/// @param I   Input image.
/// @param se  Structuring element struct or mask.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Top-hat image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imtophat(const Value &I, const Value &se, keel::Allocator *mr = nullptr);

/// @brief Black bottom-hat filtering (`J = imbothat(I, se)`).
/// @param I   Input image.
/// @param se  Structuring element struct or mask.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Bottom-hat image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value imbothat(const Value &I, const Value &se, keel::Allocator *mr = nullptr);

/// @brief Binary hit-or-miss transform (`J = bwhitmiss(BW, interval)` or `bwhitmiss(BW, se1, se2)`).
/// @param BW             2-D binary image.
/// @param se1OrInterval  Hit structuring element @p se1 or ternary `{-1, 0, 1}` interval matrix.
/// @param se2            Optional miss structuring element @p se2.
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               `LOGICAL` hit-or-miss mask.
[[nodiscard]] NUMKIT_IMAGE_API Value bwhitmiss(const Value &BW, const Value &se1OrInterval, const Value &se2 = Value(), keel::Allocator *mr = nullptr);

/// @brief Neighbourhood lookup table binary filter (`A = applylut(BW, lut)`).
/// @param BW   2-D binary image.
/// @param lut  Lookup vector of length `2^(n^2)`.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Filtered matrix matching class of @p lut.
[[nodiscard]] NUMKIT_IMAGE_API Value applylut(const Value &BW, const Value &lut, keel::Allocator *mr = nullptr);

/// @brief Neighbourhood lookup table binary filter (`A = bwlookup(BW, lut)`).
/// @param BW   2-D binary image.
/// @param lut  Lookup vector of length `16` (`2 x 2`) or `512` (`3 x 3`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Filtered matrix matching class of @p lut.
[[nodiscard]] NUMKIT_IMAGE_API Value bwlookup(const Value &BW, const Value &lut, keel::Allocator *mr = nullptr);

/// @brief Construct a lookup table for @ref bwlookup (`lut = makelut(fun, n)`).
/// @param fun   Function handle accepting an `n x n` logical matrix and returning a scalar.
/// @param n     Neighbourhood side length (`2` or `3`).
/// @param opts  Trailing extra arguments forwarded to @p fun.
/// @param ctx   Plugin context used to evaluate @p fun.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `2^(n^2) x 1` `DOUBLE` lookup vector.
[[nodiscard]] NUMKIT_IMAGE_API Value makelut(const Value &fun, const Value &n, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief 3-D binary morphological operations (`J = bwmorph3(V, operation)`).
/// @param V          2-D or 3-D binary volume.
/// @param operation  Operation string (`"branchpoints"`, `"clean"`, `"endpoints"`, `"fill"`, `"majority"`, `"remove"`).
/// @param opts       Trailing compatibility options.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Transformed `LOGICAL` volume.
[[nodiscard]] NUMKIT_IMAGE_API Value bwmorph3(const Value &V, const Value &operation, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Morphological gradient (`G = mmgradm(I[, seDil, seEro])`).
/// @param I     Input binary or grayscale image.
/// @param opts  Optional dilation structuring element and erosion structuring element.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Morphological gradient image matching input class.
[[nodiscard]] NUMKIT_IMAGE_API Value mmgradm(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Pack 2-D binary image rows into 32-bit unsigned integers (`BWP = bwpack(BW)`).
/// @param BW  2-D binary image.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Bit-packed `UINT32` matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value bwpack(const Value &BW, keel::Allocator *mr = nullptr);

/// @brief Unpack bit-packed `UINT32` binary image (`BW = bwunpack(BWP[, M])`).
/// @param BWP  Bit-packed `UINT32` matrix produced by @ref bwpack.
/// @param M    Optional original row count @p M.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Unpacked `LOGICAL` matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value bwunpack(const Value &BWP, const Value &M = Value(), keel::Allocator *mr = nullptr);

// ── Image Segmentation ──────────────────────────────────────────────────────

/// @brief Sorensen-Dice similarity coefficient (`d = dice(BW1, BW2)`).
/// @param BW1   First binary mask.
/// @param BW2   Second binary mask matching dimensions of @p BW1.
/// @param opts  Trailing compatibility options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar similarity score in `[0, 1]`.
[[nodiscard]] NUMKIT_IMAGE_API Value dice(const Value &BW1, const Value &BW2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Jaccard similarity index (`j = jaccard(BW1, BW2)`).
/// @param BW1   First binary mask.
/// @param BW2   Second binary mask matching dimensions of @p BW1.
/// @param opts  Trailing compatibility options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar IoU score in `[0, 1]`.
[[nodiscard]] NUMKIT_IMAGE_API Value jaccard(const Value &BW1, const Value &BW2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute region boundary mask of a label or binary image (`BW = boundarymask(L[, conn])`).
/// @param L     Label or binary matrix.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` boundary mask.
[[nodiscard]] NUMKIT_IMAGE_API Value boundarymask(const Value &L, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @brief Extract cell array of 1-based linear pixel index lists per positive label (`idx = label2idx(L)`).
/// @param L     Label matrix.
/// @param opts  Trailing compatibility options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column `CELL` array of 1-based `DOUBLE` index column vectors.
[[nodiscard]] NUMKIT_IMAGE_API Value label2idx(const Value &L, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Intensity-threshold connected flood fill (`BW = grayconnected(I, row, col[, tol])`).
/// @param I     2-D real grayscale image.
/// @param row   1-based seed row coordinate.
/// @param col   1-based seed column coordinate.
/// @param opts  Optional intensity tolerance and trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` connected region mask.
[[nodiscard]] NUMKIT_IMAGE_API Value grayconnected(const Value &I, const Value &row, const Value &col, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Burn a binary mask overlay colour onto an image (`J = imoverlay(A, BW, color)`).
/// @param A      2-D grayscale or RGB image.
/// @param BW     2-D logical/numeric overlay mask.
/// @param color  3-element RGB overlay colour triple.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       `H x W x 3` `UINT8` composited RGB image.
[[nodiscard]] NUMKIT_IMAGE_API Value imoverlay(const Value &A, const Value &BW, const Value &color, keel::Allocator *mr = nullptr);

/// @brief Fast-marching pixel weights from grayscale difference (`W = graydiffweight(I, ...)`).
/// @param I             2-D or 3-D grayscale image.
/// @param refOrMaskOrC  Scalar reference intensity, logical seed mask, or seed column vector @p C.
/// @param opts          Optional `R[, P]` seed coordinates and Name-Value pairs (`"RolloffFactor"`, `"GrayDifferenceCutoff"`).
/// @param mr            Memory resource for output allocation (`nullptr` for process default).
/// @return              Weight array (`SINGLE` if @p I is single, else `DOUBLE`).
[[nodiscard]] NUMKIT_IMAGE_API Value graydiffweight(const Value &I, const Value &refOrMaskOrC, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Fast-marching pixel weights from image gradient magnitude (`W = gradientweight(I[, sigma, ...])`).
/// @param I     2-D grayscale image.
/// @param opts  Optional sigma and Name-Value pairs (`"RolloffFactor"`, `"WeightCutoff"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Weight matrix (`SINGLE` if @p I is single, else `DOUBLE`).
[[nodiscard]] NUMKIT_IMAGE_API Value gradientweight(const Value &I, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Inpaint masked image regions via Laplace interpolation (`J = regionfill(I, mask)` or `(I, X, Y)`).
/// @param I        2-D grayscale image (at least `3 x 3`).
/// @param maskOrX  2-D logical mask or polygon X coordinates.
/// @param Y        Optional polygon Y coordinates when polygon form is used.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Inpainted image matching class of @p I.
[[nodiscard]] NUMKIT_IMAGE_API Value regionfill(const Value &I, const Value &maskOrX, const Value &Y = Value(), keel::Allocator *mr = nullptr);

/// @brief Rasterize a polygon into an `M x N` binary mask (`BW = poly2mask(x, y, m, n)`).
/// @param x   Polygon X vertex coordinates.
/// @param y   Polygon Y vertex coordinates.
/// @param m   Output row count @p M.
/// @param n   Output column count @p N.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `M x N` `LOGICAL` mask.
[[nodiscard]] NUMKIT_IMAGE_API Value poly2mask(const Value &x, const Value &y, const Value &m, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Simplify polyline/polygon vertices via Ramer-Douglas-Peucker (`P2 = reducepoly(P[, tolerance])`).
/// @param P          `n x 2` vertex coordinate matrix.
/// @param tolerance  Optional normalized tolerance in `[0, 1]` (default `0.001`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Reduced `m x 2` matrix matching class of @p P.
[[nodiscard]] NUMKIT_IMAGE_API Value reducepoly(const Value &P, const Value &tolerance = Value(), keel::Allocator *mr = nullptr);

/// @brief Create a polygonal region-of-interest binary mask (`BW = roipoly(A, xi, yi)`).
/// @param arg1  Target image @p A, row count @p M, or world X-extents vector @p x.
/// @param opts  Remaining positional arguments `(N, xi, yi)`, `(y, A, xi, yi)`, etc.
/// @param outs  Output slice `[BW]`, `[BW, xi[, yi]]`, or `[x, y, BW, xi[, yi]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_IMAGE_API void roipoly(const Value &arg1, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param arg1  Target image @p A, row count @p M, or world X-extents vector @p x.
/// @param opts  Remaining positional arguments `(N, xi, yi)`, `(y, A, xi, yi)`, etc.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `LOGICAL` polygonal ROI mask `BW`.
[[nodiscard]] inline Value roipoly(const Value &arg1, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; roipoly(arg1, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref roipoly.
/// @tparam N    Number of outputs (`2u <= N <= 5u`).
/// @param arg1  Target image @p A, row count @p M, or world X-extents vector @p x.
/// @param opts  Remaining positional arguments `(N, xi, yi)`, `(y, A, xi, yi)`, etc.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[BW, xi[, yi]]` or `[x, y, BW, xi[, yi]]`.
template <keel::usize N> requires (N >= 2u && N <= 5u)
[[nodiscard]] inline ValueOut<N> roipoly(const Value &arg1, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value outBuf_[N]; roipoly(arg1, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Gray-weighted geodesic distance transform (`T = graydist(A, maskOrInd[, rOrMethod, method])`).
/// @param A     2-D real grayscale image.
/// @param arg2  Logical seed mask, 1-based linear index vector, or seed column vector @p C.
/// @param arg3  Optional seed row vector @p R or method string (`"chessboard"`, `"cityblock"`, `"quasi-euclidean"`).
/// @param arg4  Optional method string when `(A, C, R, method)` form is used.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Geodesic distance matrix (`DOUBLE` for double input, else `SINGLE`).
[[nodiscard]] NUMKIT_IMAGE_API Value graydist(const Value &A, const Value &arg2, const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr);

/// @brief Binary geodesic distance transform (`D = bwdistgeodesic(BW, maskOrInd[, rOrMethod, method])`).
/// @param BW    2-D logical image.
/// @param arg2  Logical seed mask, 1-based linear index vector, or seed column vector @p C.
/// @param arg3  Optional seed row vector @p R or method string (`"chessboard"`, `"cityblock"`, `"quasi-euclidean"`).
/// @param arg4  Optional method string when `(BW, C, R, method)` form is used.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `SINGLE` geodesic distance matrix.
[[nodiscard]] NUMKIT_IMAGE_API Value bwdistgeodesic(const Value &BW, const Value &arg2, const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr);

/// @brief Meyer watershed segmentation transform (`L = watershed(A[, conn])`).
/// @param A     2-D non-NaN real numeric or logical matrix.
/// @param conn  Optional connectivity (`4` or `8`, default `8`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Integer label matrix (`UINT8`, `UINT16`, or `UINT32`).
[[nodiscard]] NUMKIT_IMAGE_API Value watershed(const Value &A, const Value &conn = Value(), keel::Allocator *mr = nullptr);

/// @}
} // namespace numkit::image
