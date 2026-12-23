// src/module.cpp — Table-driven Image Processing Toolbox registration & plugin entry point.

#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/image.hpp>
#include "image_internal.hpp"
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::image {
namespace {

using sys::entry;
using sys::entryMulti;
using sys::entryMultiOpts;
using sys::entryMultiOptsCtx;

constexpr BuiltinEntry kImageEntries[] = {
    // Arithmetic (8)
    entry<"imadd",         &imadd,         2u>(),
    entry<"imsubtract",    &imsubtract>(),
    entry<"immultiply",    &immultiply>(),
    entry<"imdivide",      &imdivide>(),
    entry<"imabsdiff",     &imabsdiff>(),
    entry<"imcomplement",  &imcomplement>(),
    entry<"imlincomb",     &imlincomb,     2u>(),
    entry<"imapplymatrix", &imapplymatrix, 2u>(),

    // Type conversion & predicates (20)
    entry<"im2double",         &im2double, 1u>(),
    entry<"im2single",         &im2single, 1u>(),
    entry<"im2uint8",          &im2uint8,  1u>(),
    entry<"im2uint16",         &im2uint16, 1u>(),
    entry<"im2int16",          &im2int16>(),
    entry<"im2gray",           &im2gray>(),
    entry<"rgb2gray",          &rgb2gray,  1u>(),
    entry<"mat2gray",          &mat2gray,  1u>(),
    entry<"iptnum2ordinal",    &iptnum2ordinal>(),
    entry<"imcast",            &imcast,    2u>(),
    entryMulti<"gray2ind", 1u, 2u, 2u, &gray2ind>(),
    entry<"ind2gray",          &ind2gray>(),
    entry<"ind2rgb",           &ind2rgb>(),
    entry<"getrangefromclass", &getrangefromclass>(),
    entry<"isbw",              &isbw,       1u>(),
    entry<"isgray",            &isgray,     1u>(),
    entry<"isind",             &isind,      1u>(),
    entry<"isrgb",             &isrgb,      1u>(),
    entry<"iscolormap",        &iscolormap, 1u>(),
    entry<"intlut",            &intlut>(),

    // Color spaces, Bayer CFA & illuminant estimation (8)
    entry<"raw2planar",  &raw2planar,  1u>(),
    entry<"planar2raw",  &planar2raw,  1u>(),
    entry<"demosaic",    &demosaic,    2u>(),
    entry<"chromadapt",  &chromadapt,  2u>(),
    entry<"illumwhite",  &illumwhite,  1u>(),
    entry<"illumpca",    &illumpca,    1u>(),
    entry<"illumgray",   &illumgray,   1u>(),
    entry<"imcolordiff", &imcolordiff, 2u>(),

    // Specialized filtering & enhancement (9)
    entry<"fibermetric",  &fibermetric,  1u>(),
    entry<"fspecial3",    &fspecial3,    1u>(),
    entry<"gabor",        &gabor,        0u>(),
    entry<"fsamp2",       &fsamp2,       1u>(),
    entry<"ftrans2",      &ftrans2,      1u>(),
    entry<"fwind1",       &fwind1,       2u>(),
    entry<"fwind2",       &fwind2,       2u>(),
    entryMultiOpts<"imreducehaze", 1u, 1u, 3u, &imreducehaze>(),
    entry<"locallapfilt", &locallapfilt, 3u>(),

    // Quality metrics (8)
    entry<"immse",  &immse>(),
    entryMulti<"psnr", 2u, 3u, 2u, &psnr>(),
    entryMultiOpts<"ssim", 2u, 2u, 2u, &ssim>(),
    entry<"mean2",  &mean2>(),
    entry<"std2",   &std2>(),
    entry<"corr2",  &corr2>(),
    entryMultiOpts<"multissim3", 2u, 2u, 2u, &multissim3>(),
    entryMultiOpts<"multissim",  2u, 2u, 2u, &multissim>(),

    // Texture analysis (2)
    entryMultiOpts<"graycomatrix", 1u, 1u, 2u, &graycomatrix>(),
    entry<"graycoprops",  &graycoprops,  1u>(),

    // Transforms & deconvolution (15)
    entry<"integralImage",  &integralImage,  1u>(),
    entry<"integralImage3", &integralImage3, 1u>(),
    entry<"dct2",           &dct2,           1u>(),
    entry<"idct2",          &idct2,          1u>(),
    entry<"dctmtx",         &dctmtx>(),
    entryMulti<"phantom", 0u, 2u, 2u, &phantom>(),
    entry<"normxcorr2",     &normxcorr2>(),
    entry<"psf2otf",        &psf2otf,        1u>(),
    entryMulti<"bestblk", 1u, 2u, 2u, &bestblk>(),
    entry<"fftconv2",       &fftconv2,       2u>(),
    entry<"edgetaper",      &edgetaper>(),
    entryMulti<"deconvreg", 2u, 5u, 2u, &deconvreg>(),
    entry<"deconvwnr",      &deconvwnr,      2u>(),
    entry<"otf2psf",        &otf2psf,        1u>(),
    entry<"checkerboard",   &checkerboard,   0u>(),

    // Image & DICOM I/O (8)
    entryMultiOptsCtx<"imread",    1u, 1u, 3u, &imread>(),
    entry<"imwrite",  &imwrite,  2u>(),
    entry<"imfinfo",  &imfinfo,  1u>(),
    entry<"isdicom",  &isdicom>(),
    entry<"dicomuid", &dicomuid>(),
    entry<"dicominfo", &dicominfo, 1u>(),
    entryMultiOptsCtx<"dicomread", 1u, 1u, 4u, &dicomread>(),
    entry<"dicomwrite", &dicomwrite, 2u>(),

    // Color Conversions, Colormaps & Fusion (55)
    entryMultiOpts<"imsplit", 1u, 1u, 64u, &imsplit>(),
    entry<"rgb2hsv",       &rgb2hsv, 1u>(),
    entry<"hsv2rgb",       &hsv2rgb, 1u>(),
    entry<"rgb2ycbcr",     &rgb2ycbcr>(),
    entry<"ycbcr2rgb",     &ycbcr2rgb>(),
    entry<"rgb2ntsc",      &rgb2ntsc>(),
    entry<"ntsc2rgb",      &ntsc2rgb>(),
    entry<"lab2double",    &lab2double>(),
    entry<"lab2single",    &lab2single, 1u>(),
    entry<"lab2uint8",     &lab2uint8>(),
    entry<"lab2uint16",    &lab2uint16>(),
    entry<"rgb2xyz",       &rgb2xyz, 1u>(),
    entry<"xyz2rgb",       &xyz2rgb, 1u>(),
    entry<"rgb2lab",       &rgb2lab, 1u>(),
    entry<"lab2rgb",       &lab2rgb, 1u>(),
    entry<"xyz2lab",       &xyz2lab, 1u>(),
    entry<"lab2xyz",       &lab2xyz, 1u>(),
    entry<"rgb2lightness", &rgb2lightness, 1u>(),
    entryMulti<"rgb2ind", 2u, 3u, 2u, &rgb2ind>(),
    entry<"label2rgb",     &label2rgb, 1u>(),
    entry<"colorangle",    &colorangle, 2u>(),
    entry<"wavelength2rgb",&wavelength2rgb, 1u>(),
    entry<"colorgradient", &colorgradient, 1u>(),
    entry<"cmap2gray",     &cmap2gray>(),
    entry<"gray",          &gray,   0u>(),
    entry<"hot",           &hot,    0u>(),
    entry<"cool",          &cool,   0u>(),
    entry<"spring",        &spring, 0u>(),
    entry<"summer",        &summer, 0u>(),
    entry<"autumn",        &autumn, 0u>(),
    entry<"winter",        &winter, 0u>(),
    entry<"copper",        &copper, 0u>(),
    entry<"pink",          &pink,   0u>(),
    entry<"hsv",           &hsv,    0u>(),
    entry<"flag",          &flag,   0u>(),
    entry<"prism",         &prism,  0u>(),
    entry<"lines",         &lines,  0u>(),
    entry<"bone",          &bone,   0u>(),
    entry<"white",         &white,  0u>(),
    entry<"rgb2lin",       &rgb2lin, 1u>(),
    entry<"lin2rgb",       &lin2rgb, 1u>(),
    entry<"whitepoint",    &whitepoint, 0u>(),
    entry<"deltaE",        &deltaE, 2u>(),
    entry<"rgbwide2ycbcr", &rgbwide2ycbcr, 2u>(),
    entry<"ycbcr2rgbwide", &ycbcr2rgbwide, 2u>(),
    entry<"rgbwide2xyz",   &rgbwide2xyz, 2u>(),
    entry<"xyz2rgbwide",   &xyz2rgbwide, 2u>(),
    entryMulti<"cmunique", 1u, 2u, 2u, &cmunique>(),
    entry<"imfuse",        &imfuse, 2u>(),
    entry<"tonemap",       &tonemap, 1u>(),
    entry<"labeloverlay",  &labeloverlay, 2u>(),
    entry<"xyz2double",    &xyz2double, 1u>(),
    entry<"xyz2uint16",    &xyz2uint16, 1u>(),
    entry<"brighten",      &brighten, 2u>(),
    entry<"contrast",      &contrast, 1u>(),

    // Contrast, Histograms & Thresholding (19)
    entryMulti<"imhist", 1u, 2u, 2u, &imhist>(),
    entryMultiOpts<"imhistmatch",  2u, 2u, 2u, &imhistmatch>(),
    entryMultiOpts<"imhistmatchn", 2u, 2u, 2u, &imhistmatchn>(),
    entry<"stretchlim",  &stretchlim, 1u>(),
    entry<"imadjust",    &imadjust,   1u>(),
    entry<"imadjustn",   &imadjustn,  1u>(),
    entryMulti<"histeq", 1u, 3u, 2u, &histeq>(),
    entry<"adapthisteq", &adapthisteq, 1u>(),
    entry<"adaptthresh", &adaptthresh, 1u>(),
    entry<"imflatfield", &imflatfield, 2u>(),
    entry<"grayslice",   &grayslice>(),
    entry<"entropy",     &entropy>(),
    entry<"wcodemat",    &wcodemat, 1u>(),
    entry<"im2bw",       &im2bw,    1u>(),
    entryMulti<"graythresh",  1u, 1u, 2u, &graythresh>(),
    entryMulti<"otsuthresh",  1u, 1u, 2u, &otsuthresh>(),
    entryMulti<"multithresh", 1u, 2u, 2u, &multithresh>(),
    entry<"imbinarize",  &imbinarize, 1u>(),
    entryMulti<"imquantize",  2u, 3u, 2u, &imquantize>(),

    // Geometric Transforms (9)
    entryMultiOpts<"imresize", 2u, 2u, 2u, &imresize>(),
    entry<"imresize3",   &imresize3,   2u>(),
    entryMultiOpts<"imcrop", 2u, 2u, 4u, &imcrop>(),
    entry<"imcrop3",     &imcrop3>(),
    entry<"imrotate",    &imrotate,    2u>(),
    entry<"imrotate3",   &imrotate3,   3u>(),
    entry<"imtranslate", &imtranslate, 2u>(),
    entry<"impyramid",   &impyramid>(),
    entry<"axes2pix",    &axes2pix>(),

    // Gradients, Edges, Corners & Hough / Circle Detection (11)
    entryMulti<"imgradientxy", 1u, 2u, 2u, &imgradientxy>(),
    entryMulti<"imgradient",   1u, 2u, 2u, &imgradient>(),
    entryMultiOpts<"imgradientxyz", 1u, 1u, 3u, &imgradientxyz>(),
    entryMulti<"imgradient3",  1u, 3u, 3u, &imgradient3>(),
    entryMultiOpts<"edge", 1u, 1u, 4u, &edge>(),
    entry<"cornermetric", &cornermetric, 1u>(),
    entry<"corner",       &corner,       1u>(),
    entryMultiOpts<"hough",         1u, 1u, 3u, &hough>(),
    entry<"houghpeaks",   &houghpeaks,   1u>(),
    entry<"houghlines",   &houghlines,   4u>(),
    entryMulti<"radon", 1u, 3u, 2u, &radon>(),
    entryMultiOpts<"imfindcircles", 2u, 2u, 3u, &imfindcircles>(),

    // Connected Components & Region Analysis (17)
    entryMulti<"bwlabel",  1u, 2u, 2u, &bwlabel>(),
    entryMulti<"bwlabeln", 1u, 2u, 2u, &bwlabeln>(),
    entry<"bwconncomp", &bwconncomp, 1u>(),
    entry<"labelmatrix",&labelmatrix, 1u>(),
    entry<"cc2bw",      &cc2bw,      1u>(),
    entry<"bwpropfilt", &bwpropfilt, 3u>(),
    entry<"bwarea",     &bwarea>(),
    entry<"bwperim",    &bwperim,    1u>(),
    entry<"bwareaopen", &bwareaopen, 2u>(),
    entryMulti<"bwboundaries", 1u, 3u, 4u, &bwboundaries>(),
    entry<"regionprops",&regionprops,1u>(),
    entryMulti<"bwdist", 1u, 2u, 2u, &bwdist>(),
    entry<"bweuler",    &bweuler,    1u>(),
    entry<"bwareafilt", &bwareafilt, 2u>(),
    entryMultiOpts<"bwselect", 3u, 3u, 2u, &bwselect>(),
    entry<"fchcode",    &fchcode,    1u>(),
    entry<"roicolor",   &roicolor,   2u>(),

    // Filtering & neighbourhood operations (32)
    entry<"padarray",          &padarray,          2u>(),
    entry<"fspecial",          &fspecial,          1u>(),
    entry<"imfilter",          &imfilter,          2u>(),
    entry<"imgaussfilt",       &imgaussfilt,       1u>(),
    entry<"imboxfilt",         &imboxfilt,         1u>(),
    entry<"integralBoxFilter", &integralBoxFilter, 1u>(),
    entry<"integralBoxFilter3",&integralBoxFilter3,1u>(),
    entry<"modefilt",          &modefilt,          1u>(),
    entry<"roifilt2",          &roifilt2,          3u>(),
    entry<"imguidedfilter",    &imguidedfilter,    1u>(),
    entry<"imdiffusefilt",     &imdiffusefilt,     1u>(),
    entryMultiOpts<"imgaborfilt", 2u, 2u, 2u, &imgaborfilt>(),
    entryMultiOpts<"imnlmfilt",   1u, 1u, 2u, &imnlmfilt>(),
    entry<"imboxfilt3",        &imboxfilt3,        1u>(),
    entry<"convmtx2",          &convmtx2,          2u>(),
    entryMultiOpts<"freqz2",      1u, 1u, 3u, &freqz2>(),
    entry<"imgaussfilt3",      &imgaussfilt3,      1u>(),
    entry<"medfilt3",          &medfilt3,          1u>(),
    entry<"medfilt2",          &medfilt2,          1u>(),
    entry<"imsharpen",         &imsharpen,         1u>(),
    entry<"imnoise",           &imnoise,           1u>(),
    entry<"stdfilt",           &stdfilt,           1u>(),
    entry<"rangefilt",         &rangefilt,         1u>(),
    entry<"entropyfilt",       &entropyfilt,       1u>(),
    entry<"imsmooth",          &imsmooth,          1u>(),
    entryMultiOpts<"wiener2",     1u, 1u, 2u, &wiener2>(),
    entry<"nlfilter",          &nlfilter,          3u>(),
    entry<"colfilt",           &colfilt,           4u>(),
    entry<"ordfilt2",          &ordfilt2,          3u>(),
    entry<"im2col",            &im2col,            2u>(),
    entry<"col2im",            &col2im,            3u>(),
    entry<"imbilatfilt",       &imbilatfilt,       1u>(),

    // Mathematical morphology (28)
    entry<"strel",           &strel,           0u>(),
    entry<"imerode",         &imerode,         2u>(),
    entry<"imdilate",        &imdilate,        2u>(),
    entry<"bwmorph",         &bwmorph,         2u>(),
    entry<"bwtraceboundary", &bwtraceboundary, 3u>(),
    entry<"imopen",          &imopen>(),
    entry<"imclose",         &imclose>(),
    entry<"imreconstruct",   &imreconstruct,   2u>(),
    entry<"imfill",          &imfill,          2u>(),
    entry<"imregionalmax",   &imregionalmax,   1u>(),
    entry<"imregionalmin",   &imregionalmin,   1u>(),
    entry<"imhmax",          &imhmax,          2u>(),
    entry<"imhmin",          &imhmin,          2u>(),
    entry<"imextendedmax",   &imextendedmax,   2u>(),
    entry<"imextendedmin",   &imextendedmin,   2u>(),
    entry<"imimposemin",     &imimposemin,     2u>(),
    entry<"imclearborder",   &imclearborder,   1u>(),
    entry<"imkeepborder",    &imkeepborder,    1u>(),
    entry<"imtophat",        &imtophat>(),
    entry<"imbothat",        &imbothat>(),
    entry<"bwhitmiss",       &bwhitmiss,       2u>(),
    entry<"applylut",        &applylut>(),
    entry<"bwlookup",        &bwlookup>(),
    entry<"makelut",         &makelut,         2u>(),
    entry<"bwmorph3",        &bwmorph3,        2u>(),
    entry<"mmgradm",         &mmgradm,         1u>(),
    entry<"bwpack",          &bwpack>(),
    entry<"bwunpack",        &bwunpack,        1u>(),

    // Image segmentation (15)
    entry<"dice",           &dice,           2u>(),
    entry<"jaccard",        &jaccard,        2u>(),
    entry<"boundarymask",   &boundarymask,   1u>(),
    entry<"label2idx",      &label2idx,      1u>(),
    entry<"grayconnected",  &grayconnected,  3u>(),
    entry<"imoverlay",      &imoverlay>(),
    entry<"graydiffweight", &graydiffweight, 2u>(),
    entry<"gradientweight", &gradientweight, 1u>(),
    entry<"regionfill",     &regionfill,     2u>(),
    entry<"poly2mask",      &poly2mask>(),
    entry<"reducepoly",     &reducepoly,     1u>(),
    entryMultiOpts<"roipoly", 1u, 1u, 5u, &roipoly>(),
    entry<"graydist",       &graydist,       2u>(),
    entry<"bwdistgeodesic", &bwdistgeodesic, 2u>(),
    entry<"watershed",      &watershed,      1u>(),
};

} // namespace

void install(PluginContext &ctx)
{
    detail::registerGaborClass(ctx);
    detail::registerStrelClass(ctx);
    ctx.registerFunctions("image", keel::ArrayRef<BuiltinEntry>(kImageEntries));
}

} // namespace numkit::image

#if !defined(NUMKIT_STATIC_PLUGIN)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::image::install(ctx);
    return true;
}
#endif
