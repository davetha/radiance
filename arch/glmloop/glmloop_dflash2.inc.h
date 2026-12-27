/* glmloop_dflash2.inc.h -- DFlash2 drafter (Inferact/GLM-5.4-DFlash2) inside arch/glmloop.
 * Aux ids [82, 88, 94, 100, 106] use 106-visit numbering: aux id i is the residual stream entering
 * visit i (after visit i-1 and after loop blend at 82). Draft KV layers start at base_layer 78. */
static constexpr int kDfMaxTaps = 8;

static int df_buffers(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!rad_ctx_draft_head(ctx) || dflash_kind(meta) != 2) return RAD_OK;
    const char* aux = rad_meta_gets(meta, "draft.aux_hidden_state_layer_ids", nullptr);
    if (!aux) {
        fprintf(stderr, "radiance: glmloop: the DFlash2 drafter states no aux_hidden_state_layer_ids; "
                        "GLM-5.4's drafter taps visits 82, 88, 94, 100, 106\n");
        return RAD_E_FORMAT;
    }
    int raw[kDfMaxTaps];
    const int n = parse_layer_ids(aux, m.n_visits + 1, raw, kDfMaxTaps);
    if (n <= 0) {
        fprintf(stderr, "radiance: glmloop: the DFlash2 drafter's aux ids '%s' name no visit of "
                        "this model (0..%d)\n", aux, m.n_visits);
        return RAD_E_UNSUPPORTED;
    }
    for (int i = 0; i < n; ++i) {
        if (raw[i] < 1 || (i > 0 && raw[i] <= raw[i - 1])) {
            fprintf(stderr, "radiance: glmloop: DFlash2 aux id %d: the ids must be ascending visit "
                            "boundaries 1..%d\n", raw[i], m.n_visits);
            return RAD_E_UNSUPPORTED;
        }
        m.tap_visit[i] = raw[i];
    }
    m.n_taps = n;
    /* PERSIST: written across the trunk pass and read by the separate drafter context pass. */
    m.tap_src = decl_b(b, m.nm.f("draft_src"), RAD_BF16, { m.g.max_tok, (int64_t)n * kEmbd },
                       RAD_BUF_PERSIST);
    m.op_tap = cast_op(b, m.g.max_tok, kEmbd, "bf16", "bf16", m.x, m.tap_src);
    return m.tap_src && m.op_tap ? RAD_OK : RAD_E_INVAL;
}

static int df_declare(RadBuilder* b, Model& m, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (m.n_taps <= 0) {
        if (ctx->max_spec > 0 && rad_ctx_draft_head(ctx)) {
            fprintf(stderr, "radiance: glmloop: --num-speculative-tokens %d and the container carries "
                            "no DFlash2 drafter (convert with --draft-model "
                            "Inferact/GLM-5.4-DFlash2), so it serves with speculation off only\n",
                    ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
        return RAD_OK;
    }
    Dflash2MetaOpts o{};
    o.tag          = "GLM-5.4 DFlash2";
    o.log_prefix   = "radiance: glmloop";
    o.ck_head      = "lm_head.weight";
    o.base_layer   = (int)m.n_layers;
    o.n_taps       = m.n_taps;
    o.trained_blk  = dflash_block(meta);
    o.src_buf      = m.tap_src;
    o.tok_embd     = m.token;
    o.head_w       = m.head;
    o.rerank_bf16  = true;
    o.kv_repl_ok   = true;
    o.check_embd   = true;
    o.speculators  = true;
    o.probe_i8     = true;
    o.short_block  = true;
    /* DFlash2's 5 windowed layers (head_dim=64, gqa=8) serve bf16 or i8 only (15.6 MiB at i8);
     * clamp kv_dtype for the drafter when the trunk uses fp8/i6r/i4r or a named kv_fmt. */
    RadBuildCtx df_ctx = *ctx;
    Geom df_g = m.g;
    if (m.kv_fmt == GLMLOOP_KV_BF16) {
        df_ctx.kv_dtype = RAD_BF16;
        df_g.kv_dtype   = "bf16";
    } else {
        df_ctx.kv_dtype = RAD_I8;
        df_g.kv_dtype   = "i8";
    }
    RAD_ARCH_TRY(declare_dflash2_from_meta(b, m.nm, meta, &df_ctx, df_g, o, &m.df, &m.dfw, &m.kv_draft));
    m.have_df = true;
    return RAD_OK;
}

static void df_step(RadCtx* c, Model& m, const RadBatch* batch) {
    if (!m.have_df) {
        rad_step_fail(c, "glmloop: the batch asks for a drafter pass and no DFlash2 drafter is "
                         "declared (container without `draft.`, or declared at max_spec 0)");
        return;
    }
    if (batch->draft_pass > 0) m.df.step(c, batch);
    else                       m.df.context(c, batch);
}

/* The stream entering visit `aux` (after visit aux - 1), into its column slice. */
static void df_tap(RadCtx* c, const Model& m, int aux, int64_t T) {
    for (int t = 0; t < m.n_taps; ++t)
        if (m.tap_visit[t] == aux)
            RAD_ISSUE_N(c, m.op_tap, T, brows(m.x, T),
                        bcol(m.tap_src, (int64_t)t * kEmbd, kEmbd, T));
}

static void df_probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (dflash_kind(meta) != 2) return;
    const long long bs = dflash_block(meta);
    if (bs > 1) {
        out->draft_depth = (int)(bs - 1);
        out->draft_depth_fixed = 1;
    }
}
