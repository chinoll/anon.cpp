#pragma once

#include "anon/backend.hpp"
#include "anon/http_server.hpp"
#include "anon/scheduler.hpp"
#include "anon/tokenizer.hpp"

#include <cstdint>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace anon {

// ============================================================================
// ABI-Versioned Dynamic Plugin Contract (Zero Built-In Backend!)
//
// A user or Optimization Skill builds a shared library `.so` and exports:
//   - Required: `anon_plugin_abi_version()` & `anon_create_backend()`
//   - Optional: `anon_create_tokenizer()`        (custom ITokenizer)
//   - Optional: `anon_create_scheduler_policy()` (custom ISchedulerPolicy)
//   - Optional: `anon_create_protocol_adapter()` (custom IProtocolAdapter)
//
// Convenience 1-line registration macro for backend authors:
//   ANON_DEFINE_BACKEND_PLUGIN(MyCustomBackend)
// ============================================================================

inline constexpr uint32_t kPluginAbiVersion = 1;

#define ANON_DEFINE_BACKEND_PLUGIN(BackendType)                           \
    extern "C" uint32_t anon_plugin_abi_version() {                       \
        return anon::kPluginAbiVersion;                                   \
    }                                                                         \
    extern "C" anon::IModelBackend* anon_create_backend() {           \
        return new BackendType();                                             \
    }

#define ANON_DEFINE_TOKENIZER_PLUGIN(TokenizerType)                       \
    extern "C" anon::ITokenizer* anon_create_tokenizer() {            \
        return new TokenizerType();                                           \
    }

#define ANON_DEFINE_SCHEDULER_PLUGIN(PolicyType)                          \
    extern "C" anon::ISchedulerPolicy* anon_create_scheduler_policy() { \
        return new PolicyType();                                              \
    }

#define ANON_DEFINE_PROTOCOL_PLUGIN(AdapterType)                          \
    extern "C" anon::IProtocolAdapter* anon_create_protocol_adapter() { \
        return new AdapterType();                                             \
    }

class BackendPluginLoader {
public:
    BackendPluginLoader() = default;
    ~BackendPluginLoader() { unload(); }
    BackendPluginLoader(const BackendPluginLoader&) = delete;
    BackendPluginLoader& operator=(const BackendPluginLoader&) = delete;

    void load(const std::string& so_path) {
        unload();
        // RTLD_NODELETE: keeps GPU/CUDA plugin fatbins safely registered across shutdown
        // (calling dlclose on a CUDA-linked .so corrupts libcudart atexit cleanup).
        dl_ = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        if (!dl_) {
            const char* err = ::dlerror();
            throw std::runtime_error("Failed to dlopen plugin '" + so_path + "': " +
                                     (err ? err : "unknown error"));
        }

        auto abi_fn = reinterpret_cast<AbiFn>(::dlsym(dl_, "anon_plugin_abi_version"));
        if (abi_fn) {
            uint32_t got = abi_fn();
            if (got != kPluginAbiVersion) {
                unload();
                throw std::runtime_error("Plugin ABI mismatch in '" + so_path + "': expected v" +
                                         std::to_string(kPluginAbiVersion) + ", got v" + std::to_string(got));
            }
        }

        create_backend_   = reinterpret_cast<CreateBackendFn>(::dlsym(dl_, "anon_create_backend"));
        create_tokenizer_ = reinterpret_cast<CreateTokenizerFn>(::dlsym(dl_, "anon_create_tokenizer"));
        create_policy_    = reinterpret_cast<CreatePolicyFn>(::dlsym(dl_, "anon_create_scheduler_policy"));
        create_adapter_   = reinterpret_cast<CreateAdapterFn>(::dlsym(dl_, "anon_create_protocol_adapter"));

        if (!create_backend_) {
            unload();
            throw std::runtime_error("Plugin missing required 'anon_create_backend': " + so_path);
        }
        so_path_ = so_path;
    }

    void unload() {
        create_backend_ = nullptr;
        create_tokenizer_ = nullptr;
        create_policy_ = nullptr;
        create_adapter_ = nullptr;
        if (dl_) { ::dlclose(dl_); dl_ = nullptr; }
        so_path_.clear();
    }

    BackendFactoryFn backend_factory() const {
        if (!create_backend_) throw std::runtime_error("BackendPluginLoader not loaded");
        CreateBackendFn fn = create_backend_;
        return [fn]() -> std::unique_ptr<IModelBackend> {
            IModelBackend* raw = fn();
            if (!raw) throw std::runtime_error("anon_create_backend() returned nullptr");
            return std::unique_ptr<IModelBackend>(raw);
        };
    }

    // Backwards-compatible alias
    BackendFactoryFn factory() const { return backend_factory(); }

    bool has_custom_tokenizer() const { return create_tokenizer_ != nullptr; }
    bool has_custom_scheduler_policy() const { return create_policy_ != nullptr; }
    bool has_custom_protocol_adapter() const { return create_adapter_ != nullptr; }

    std::unique_ptr<ITokenizer> make_tokenizer() const {
        return create_tokenizer_ ? std::unique_ptr<ITokenizer>(create_tokenizer_()) : nullptr;
    }

    SchedulerPolicyFactoryFn policy_factory() const {
        if (!create_policy_) return {};
        CreatePolicyFn fn = create_policy_;
        return [fn]() -> std::unique_ptr<ISchedulerPolicy> {
            return std::unique_ptr<ISchedulerPolicy>(fn());
        };
    }

    std::unique_ptr<IProtocolAdapter> make_protocol_adapter() const {
        return create_adapter_ ? std::unique_ptr<IProtocolAdapter>(create_adapter_()) : nullptr;
    }

    // Helper: populate PoolExtensions from any optional hooks exported by this plugin
    PoolExtensions build_pool_extensions() const {
        PoolExtensions ext;
        if (has_custom_tokenizer()) ext.custom_tokenizer = make_tokenizer();
        if (has_custom_scheduler_policy()) ext.policy_factory = policy_factory();
        return ext;
    }

    const std::string& path() const { return so_path_; }
    bool is_loaded() const { return dl_ != nullptr && create_backend_ != nullptr; }

private:
    using AbiFn             = uint32_t (*)();
    using CreateBackendFn   = IModelBackend* (*)();
    using CreateTokenizerFn = ITokenizer* (*)();
    using CreatePolicyFn    = ISchedulerPolicy* (*)();
    using CreateAdapterFn   = IProtocolAdapter* (*)();

    void* dl_ = nullptr;
    CreateBackendFn   create_backend_   = nullptr;
    CreateTokenizerFn create_tokenizer_ = nullptr;
    CreatePolicyFn    create_policy_    = nullptr;
    CreateAdapterFn   create_adapter_   = nullptr;
    std::string so_path_;
};

} // namespace anon
