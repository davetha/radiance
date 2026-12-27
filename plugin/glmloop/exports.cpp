/* plugin/glmloop/exports.cpp -- kernel plugin export block.
 * Device rows are production kernels (rad_kernel_reference 0); host rows are their oracles (1). */
#include "glmloop.h"
#include "rad_abi_layout.h"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef GLMLOOP_WITH_DEVICE
#include "../../libr4d/r4d_emit.h"
/* Defined locally because plugins load RTLD_LOCAL and cannot resolve libr4d's globals. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;
enum { N_DEV = GLMLOOP_N_OPS + 2 };
#else
enum { N_DEV = 0 };
#endif
enum { N_REF = GLMLOOP_N_OPS };

#ifndef GLMLOOP_BUILD_TARGET
#define GLMLOOP_BUILD_TARGET "host"
#endif

namespace {
const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "glmloop", "0.2.0",
    "GLM-5.4 loop kernels: split/rotated low-bit MLA KV store, single/two-bank absorbed "
    "MLA attention, loop gate/blend, and DFlash2 head_dim=64 paged attention",
    GLMLOOP_BUILD_TARGET,
};

RadKernelInfo ref_row(int op, RadLaunchFn launch, const char* name) {
    RadKernelInfo x = glmloop_row(op, launch, nullptr);
    x.name = name;
    x.domain = RAD_DOMAIN_HOST;
    x.priority = 0;
    return x;
}
}  /* namespace */

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }

extern "C" int glmloop_machine_check(const char* root) {
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    bool card = false, gfx12 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "gfx_target_version") || v == 0) continue;
            card = true;
            if (v >= 120000ull && v < 130000ull) gfx12 = true;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" int rad_plugin_open(void) {
#ifdef GLMLOOP_WITH_DEVICE
    return glmloop_machine_check("/sys/class/kfd/kfd/topology/nodes");
#else
    return RAD_OK;
#endif
}

extern "C" int rad_kernel_reference(int i) { return (i >= 0 && i < N_DEV) ? 0 : 1; }

extern "C" int rad_kernel_schema_count(void) { return glmloop_schema_count(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return glmloop_schema_at(i); }
extern "C" int rad_kernel_count(void) { return (int)N_DEV + (int)N_REF; }

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef GLMLOOP_WITH_DEVICE
    static const RadKernelInfo dev[N_DEV] = {
        glmloop_row(GLMLOOP_OP_ATTN2,    glmloop_attn2_launch,    glmloop_attn2_scratch),
        glmloop_row(GLMLOOP_OP_GATE,     glmloop_gate_launch,     nullptr),
        glmloop_row(GLMLOOP_OP_BLEND,    glmloop_blend_launch,    nullptr),
        glmloop_row(GLMLOOP_OP_KV_STORE, glmloop_kv_store_launch, nullptr),
        glmloop_row(GLMLOOP_OP_ATTN1,    glmloop_attn1_launch,    glmloop_attn1_scratch),
        glmloop_attn_h64_row(false, glmloop_attn_h64_bf16_launch),
        glmloop_attn_h64_row(true,  glmloop_attn_h64_i8_launch),
    };
    if (i >= 0 && i < N_DEV) return &dev[i];
#endif
    i -= N_DEV;
    static const RadKernelInfo ref[N_REF] = {
        ref_row(GLMLOOP_OP_ATTN2,    glmloop_ref_attn2,    "ref_glmloop_mla_attn2"),
        ref_row(GLMLOOP_OP_GATE,     glmloop_ref_gate,     "ref_glmloop_gate"),
        ref_row(GLMLOOP_OP_BLEND,    glmloop_ref_blend,    "ref_glmloop_blend"),
        ref_row(GLMLOOP_OP_KV_STORE, glmloop_ref_kv_store, "ref_glmloop_kv_store"),
        ref_row(GLMLOOP_OP_ATTN1,    glmloop_ref_attn1,    "ref_glmloop_mla_attn1"),
    };
    if (i < 0 || i >= N_REF) return nullptr;
    return &ref[i];
}
