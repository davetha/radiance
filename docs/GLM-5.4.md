# GLM-5.4 (`glmloop`)

GLM-5.4 (`zai-org/GLM-5.4`, `model_type: glm_loop`) is a 754B-parameter sparse MoE language model
with a 2x looped middle region, DSA-indexed absorbed MLA attention, and an optional DFlash2
drafter (`Inferact/GLM-5.4-DFlash2`). Text serving is implemented by `arch/glmloop` and
`plugin/glmloop`.

## Model Facts

- **Backbone:** 78 physical layers executed over **106 visits** (`hidden_size = 6144`,
  `vocab_size = 154880`, untied `lm_head`):
  - Prelude: layers `0..25` (visits `0..25`)
  - Loop cycle 0: layers `26..53` (visits `26..53`)
  - Loop cycle 1: layers `26..53` again (visits `54..81`)
  - Coda: layers `54..77` (visits `82..105`)
- **FFN / MoE:** Dense SwiGLU (`intermediate_size = 12288`) on layers `0..2`; sparse MoE on layers
  `3..77` (`256` routed experts, `top_k = 8`, `moe_intermediate_size = 2048`, sigmoid router with
  `e_score_correction_bias`, `routed_scaling_factor = 2.5`, plus 1 ungated shared expert).
- **Attention & Indexer:** Absorbed MLA (`64` heads, `q_lora_rank = 2048`, `kv_lora_rank = 512`,
  `qk_nope = 192`, `qk_rope = 64`, `v_head_dim = 256`, `kv_b` row stride `448`, GPT-J interleaved
  RoPE `theta = 8e6`, scale `1/16`, replicated across TP ranks). Lightning indexer (`32` heads,
  `head_dim = 128`, GPT-J RoPE on `[0, 64)`, `top_k = 2048`, `window = 0`) runs on 21 full layers
  (`0, 1, 2, 6, 10, ..., 74`); the remaining 57 shared layers reuse the most recent full layer's
  selection.
- **Parallelism:** TP1 and TP2 (attention replicated). At TP2 the routed experts are split by
  width across both ranks (each rank holds half of every expert's FFN), which balances PCIe traffic
  exactly and lets half-size experts fill VRAM gaps. Whole experts per rank (EP2) are still used
  with `--weights-disk-tier`, `--expert-split`, BF16 checkpoints, or `RAD_GLMLOOP_EP2=1`. On 2x
  R9700 with `i6r` KV, width sharding took decode from 4.52 to 5.65 tok/s with no speculation.

## Loop Semantics

At the start of each loop cycle `c in {0, 1}` (entering visit `26` or `54`), the residual stream
`x` is saved to `x_in` and passed to `glm_loop_gate`:

```
beta = sigmoid(dot(w_c, x_in / sqrt(mean(x_in^2) + FLT_EPSILON)) + b_c)
```

At the end of cycle `c` (leaving visit `53` or `81`), `glm_loop_blend` updates the residual stream
in place in `f32` with a single `bf16` rounding:

```
h = x_in + beta * (h - x_in)
```

During cycle 1 (visits `54..81`), each loop layer stores its newly projected latent row into a
dedicated `kv_loop2_latent` group (28 layers, block size 1) and runs `glm_loop_mla_attn2` under a
single `f32` online softmax over two banks:
- **Bank A:** the first pass's `kv_dsa_latent` cache at the first pass's top-2048 selection.
- **Bank B:** the layer's `kv_loop2_latent` rows in the 128-token sliding window `[p-127, p]`.

Positions present in both banks contribute twice, matching `llama.cpp` PR #35707 (`GLM_LOOP`).

## KV Cache Formats

GLM-5.4's `kv_a_layernorm.weight` has very small norm on early layers (`L00..L07` RMS `0.0023` to
`0.0104`, up to `404x` smaller than `k_rope`). Stock `kv_store(head_dim=288)` shares one `f16`
scale across `latent[288..511]` and `k_rope[0..63]`, collapsing early-layer latents to near-zero
(`KL ~ 0.10-0.17`, top-1 failure on long prompts).

`plugin/glmloop` replaces latent storage with `glm_loop_kv_store` (always separating latent and
`k_rope` scales, with subnormal-preserving IEEE `f16` scales) and `glm_loop_mla_attn1`/`attn2`.
Row sizes are declared via `RadKVGroupDecl::state_dim[0]` (`rad_kv_group_row_elems`), requiring no
Radiance core changes or model re-conversion. `kv_dsa_index` (21 full layers, `132 B/tok`,
`2.71 KiB/tok` total) has balanced `k_norm` halves (`1.00-1.26x`) and stays in stock WHT+FP8.

| `--kv-cache-dtype` | Format (`GLMLOOP_KV_FMT`) | Bytes/L | Total KiB/tok | 128K GiB/card | `mini-bf16` `p3` KL vs bf16 | Top-1 (13 steps) |
|---|---|---:|---:|---:|---:|---:|
| `bf16` | `bf16` | 1,152 | 121.96 | 15.24* | `0` | 13/13 |
| `i8` | `i8_split` | 580 | 62.75 | 7.84 | `5.15e-5` | 13/13 |
| `fp8` | `fp8_s` | 580 | 62.75 | 7.84 | `1.13e-4` | 13/13 |
| **`i6r`** | **`i6r_r8`** | **452** | **49.50** | **6.19** | **`1.98e-4`** | **13/13** |
| **`i4r`** | **`i4r_g64_r8`** | **340** | **37.90** | **4.74** | **`4.41e-3`** | **13/13** |

*\*Exceeds 32 GiB R9700 elastic VRAM at 128K (caps at 116K with 0 permanent expert slots).*

All 14 `GlmLoopKvFmt` variants (`bf16`, `i8_split`, `i8_g64`, `fp8_unscaled`, `fp8_s`, `fp8_bf16r`,
`i6r_split`, `i6r_r8`, `i4r_split`, `i4r_r8`, `i4_norot_r8`, `i4r_g64_r8`, `i4r_g64_r16`,
`mxfp4_r8`) can also be selected directly via `GLMLOOP_KV_FMT`. For `i6r_*`/`i4r_*`/`mxfp4_r8`,
orthogonal signed Hadamard `R_512 = H_512 D_512 / sqrt(512)` commutes with absorbed MLA: queries
rotate once in registers, attention accumulates in the rotated basis, and outputs un-rotate once.

**Recommendations:**
- **`--kv-cache-dtype i6r` (`i6r_r8`)** for general serving (16K-64K ctx): near-lossless (`p3` KL
  `1.98e-4`, word-for-word 5.4K needle match vs `bf16` on the full 754B model), 21% smaller than
  `i8` (`+125` permanent expert slots/card at 128K), and faster decode than `bf16` and `i8`.
- **`--kv-cache-dtype i4r` (`i4r_g64_r8`)** for long-context serving (64K-128K+ ctx): `4.74 GiB`
  at 128K (`+235` permanent expert slots/card vs `i8`, `+666` vs `bf16`), 100% needle recall on
  the 754B model at 128K with DFlash2.

## Verification vs `llama.cpp` PR #35707

Verified on a 7-layer / 10-visit cut-down BF16 checkpoint (`mini-bf16`, real GLM-5.4 weights
covering dense L0, MoE L1-L6, full and shared indexers, and a 3-layer 2x loop) against `llama.cpp`
PR #35707 (`GLM_LOOP`) across short (17 tok), window (171 tok > 128 SWA), and sparse top-k
(2,211 tok > 2,048 indexer top-k) prompts:
- **BF16 KV:** `13/13` top-1 agreement, `cos >= 0.999`, `p2/p3` logit KL `1.15e-3` / `2.30e-3`,
  indexer top-2048 overlap `99.4-100.0%`.
- **`i8_split` / `i6r_r8` / `i4r_g64_r8`:** `13/13` top-1 agreement vs both `bf16`-KV and
  `llama.cpp` (`p3` KL vs `llama.cpp`: `2.31e-3`, `2.41e-3`, `6.42e-3`).
- **Full 754B IQ3R-V4 TP2 (`2x R9700`, 32 GiB each):** Greedy math smoke, 907-tok needle, and
  5,397-tok 4-needle prompts pass 100% across `bf16`, `i8_split`, `i6r_r8`, and `i4r_g64_r8`, both
  no-spec and DFlash2, at 16K and 128K context.

## DFlash2 Drafter (`Inferact/GLM-5.4-DFlash2`)

The drafter declares `aux_hidden_state_layer_ids = [82, 88, 94, 100, 106]` in **106-visit**
numbering following vLLM's aux convention: aux id `i` is the residual stream **entering** visit
`i` (i.e. after visit `i - 1` completes, post-blend at loop boundary `82`, and after final visit
`105` before final norm at `106`). Its 5 windowed attention layers (`head_dim = 64, gqa = 8,
block_size = 16`, window `2048`) are served by `plugin/glmloop`'s `attn_paged` rows; `kv_draft`
clamps to `i8` (`15.59 MiB`) whenever the trunk uses `fp8`/`i6r`/`i4r`.

## Convert & Serve

```sh
# Convert (IQ3R-V4 RTN experts + IQ8R trunk + optional DFlash2 drafter)
rad-convert /path/to/GLM-5.4 \
  --draft-model /path/to/GLM-5.4-DFlash2 \
  --recipe data/recipes/glm54-iq3r-v4-df2.recipe \
  --kv-cache-dtype i6r \
  -o glm54-iq3r-v4-df2.rad
```

```yaml
server:
  kernels: glmloop,libr4d,libavx,libgeneric,spechub
models:
  glm-5.4:
    model: /path/to/glm54-iq3r-v4-df2.rad
    tp: 2
    placement: expert_tiered
    host-pool-mib: 266000
    embedding-placement: ram
    copyless-residents: true
    kv-cache-dtype: i6r
    max-model-len: 131072
    max-num-seqs: 1
    num-speculative-tokens: 7
    draft-short-from: 1
```
