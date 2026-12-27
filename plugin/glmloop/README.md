# plugin/glmloop

RDNA4 (`^gfx12`) kernel plugin and host reference oracles for GLM-5.4 (`arch/glmloop`).

## Kernels

| Op | Device Row | Notes |
|---|---|---|
| `glm_loop_kv_store` | `glmloop_kv_store` | Quantizes `[latent 512 \| k_rope 64]` with separate latent/rope scales (all 14 `GlmLoopKvFmt` layouts) and scatters to paged cache. |
| `glm_loop_mla_attn1` | `glmloop_mla_attn1` | Single-bank sparse absorbed MLA MQA over any `GlmLoopKvFmt` cache (`f32` online softmax; rotates query/output in registers for Hadamard formats). |
| `glm_loop_mla_attn2` | `glmloop_mla_attn2` | Two-bank absorbed MLA MQA (bank A first-pass top-k + bank B loop2 128-token window) under one `f32` softmax; BF16 WMMA prefill fast path. |
| `glm_loop_gate` | `glmloop_gate` | Loop entry gate: `sigmoid(dot(w, x / sqrt(mean(x^2) + eps)) + b)`. |
| `glm_loop_blend` | `glmloop_blend` | Loop exit blend in place: `h = x_in + beta * (h - x_in)` in `f32`, single `bf16` rounding. |
| `attn_paged` (`h64, gqa8`) | `glmloop_attn_paged_h64_gqa8_{bf16,i8}` | Non-causal/causal windowed paged attention for `Inferact/GLM-5.4-DFlash2`. |

## Load

```yaml
server:
  kernels: glmloop,libr4d,libavx,libgeneric,spechub
```

All five `glm_loop_*` ops are private to `arch/glmloop`, and `attn_paged` constrains `head_dim=64, gqa=8, block_size=16`, so placing `glmloop` first does not alter selection for other models. See [`docs/GLM-5.4.md`](../../docs/GLM-5.4.md) for KV format details and serving guidance.
