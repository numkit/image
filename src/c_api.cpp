// src/c_api.cpp
//
// Self-contained C-ABI implementation for `numkit/image`.
#include <keel/memory.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <numkit/image/c_api.h>
#include <numkit/image.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/sys/lite_context.hpp>
#include <numkit/value/c_api_bridge.hpp>

#include <exception>

struct numkit_image_ctx_s {
    numkit::sys::RngContext rng;
    numkit::sys::LitePluginContext ctx;

    numkit_image_ctx_s() : ctx(&rng)
    {
        numkit::image::install(ctx);
    }
};

namespace {

constexpr const char *kToolboxNs = "image";

template <typename InvokeFn>
int runDispatch(const numkit_val *const *args,
                size_t nargs,
                size_t nargout,
                numkit_val **outs,
                numkit_error *err,
                InvokeFn &&doInvoke) noexcept
{
    return numkit::c_abi::runDispatch(args, nargs, nargout, outs, err,
                                      "Unknown C++ exception in numkit_image",
                                      keel::forward<InvokeFn>(doInvoke));
}

} // namespace

extern "C" {

numkit_image_ctx *numkit_image_ctx_create(numkit_error *err)
{
    numkit::c_abi::clearError(err);
    try {
        return new numkit_image_ctx_s();
    } catch (const std::exception &ex) {
        numkit::c_abi::setError(err, 1, ex.what());
        return nullptr;
    } catch (...) {
        numkit::c_abi::setError(err, 1, "Unknown C++ exception in numkit_image_ctx_create");
        return nullptr;
    }
}

void numkit_image_ctx_destroy(numkit_image_ctx *ctx)
{
    delete ctx;
}

void numkit_image_seed_rng(numkit_image_ctx *ctx, uint64_t seed)
{
    if (ctx) ctx->rng.seed(seed);
}

int numkit_image_has_function(const numkit_image_ctx *ctx, const char *name)
{
    if (!ctx || !name || !*name) return 0;
    try {
        return ctx->ctx.hasFunction(kToolboxNs, name) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int numkit_image_register_fn(numkit_image_ctx *ctx,
                            const char *name,
                            numkit_host_fn fn,
                            void *user_data,
                            numkit_error *err)
{
    numkit::c_abi::clearError(err);
    if (!ctx || !name || !*name || !fn) {
        numkit::c_abi::setError(err, 1, "Invalid arguments to numkit_image_register_fn");
        return 1;
    }
    try {
        ctx->ctx.registerHostCallback(
            kToolboxNs,
            name,
            &numkit::c_abi::hostCallbackTrampoline<numkit::CallContext>,
            reinterpret_cast<numkit::OpaqueFnPtr>(fn),
            user_data);
        return 0;
    } catch (const std::exception &ex) {
        numkit::c_abi::setError(err, 1, ex.what());
        return 1;
    } catch (...) {
        numkit::c_abi::setError(err, 1, "Unknown C++ exception in numkit_image_register_fn");
        return 1;
    }
}

const numkit_fn *numkit_image_resolve(const numkit_image_ctx *ctx, const char *name)
{
    if (!ctx || !name || !*name) return nullptr;
    try {
        const numkit::ExternalFunc *fn = ctx->ctx.resolve(kToolboxNs, name);
        return reinterpret_cast<const numkit_fn *>(fn);
    } catch (...) {
        return nullptr;
    }
}

int numkit_image_invoke(numkit_image_ctx *ctx,
                       const numkit_fn *fn,
                       const numkit_val *const *args,
                       size_t nargs,
                       size_t nargout,
                       numkit_val **outs,
                       numkit_error *err)
{
    if (!ctx || !fn) {
        numkit::c_abi::setError(err, 1, "Null context or pre-resolved function pointer");
        return 1;
    }
    const auto *extFn = reinterpret_cast<const numkit::ExternalFunc *>(fn);
    return runDispatch(args, nargs, nargout, outs, err,
                       [&](keel::ArrayRef<numkit::Value> inSpan,
                           keel::usize nOut,
                           keel::MutArrayRef<numkit::Value> outSpan) {
                           ctx->ctx.invokeResolved(extFn, inSpan, nOut, outSpan);
                       });
}

int numkit_image_call(numkit_image_ctx *ctx,
                     const char *name,
                     const numkit_val *const *args,
                     size_t nargs,
                     size_t nargout,
                     numkit_val **outs,
                     numkit_error *err)
{
    if (!ctx || !name || !*name) {
        numkit::c_abi::setError(err, 1, "Null context or empty function name");
        return 1;
    }
    return runDispatch(args, nargs, nargout, outs, err,
                       [&](keel::ArrayRef<numkit::Value> inSpan,
                           keel::usize nOut,
                           keel::MutArrayRef<numkit::Value> outSpan) {
                           ctx->ctx.invoke(kToolboxNs, name, inSpan, nOut, outSpan);
                       });
}

size_t numkit_image_format(const numkit_image_ctx *ctx,
                          const numkit_val *v,
                          char *buf,
                          size_t buf_cap)
{
    if (!ctx || !v) {
        if (buf && buf_cap > 0) buf[0] = '\0';
        return 0;
    }
    try {
        keel::String s = ctx->ctx.formatValue(numkit::c_abi::unboxValue(v));
        if (!buf || buf_cap == 0) return s.size();
        keel::usize n = keel::min(s.size(), buf_cap - 1);
        if (n > 0) keel::mem_copy(buf, s.data(), n);
        buf[n] = '\0';
        return s.size();
    } catch (...) {
        if (buf && buf_cap > 0) buf[0] = '\0';
        return 0;
    }
}

} // extern "C"
