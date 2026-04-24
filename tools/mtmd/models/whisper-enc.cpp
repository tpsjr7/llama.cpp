#include "models.h"

ggml_cgraph * clip_graph_whisper_enc::build() {
    const int n_frames = img.nx;
    const int n_pos    = (n_frames - 1) / 2 + 1;

    ggml_tensor * inp = build_inp_raw(1);

    // sanity check (only check one layer, but it should be the same for all)
    GGML_ASSERT(model.layers[0].ln_1_w && model.layers[0].ln_1_b);
    GGML_ASSERT(model.layers[0].ln_2_w && model.layers[0].ln_2_b);
    GGML_ASSERT(model.layers[0].q_b);
    GGML_ASSERT(model.layers[0].v_b);
    GGML_ASSERT(!model.layers[0].k_b); // no bias for k

    ggml_tensor * cur = nullptr;
    if (proj_type == PROJECTOR_TYPE_QWEN2A) {
        const int chunk_n_pos = hparams.attn_window_size > 0 ? hparams.attn_window_size : 100;
        const int chunk_n_frames = chunk_n_pos * 2;
        GGML_ASSERT(chunk_n_pos > 0);
        GGML_ASSERT(model.position_embeddings->ne[1] >= chunk_n_pos);

        for (int frame0 = 0; frame0 < n_frames; frame0 += chunk_n_frames) {
            const int cur_n_frames = std::min(chunk_n_frames, n_frames - frame0);

            ggml_tensor * inp_chunk = ggml_view_2d(
                ctx0,
                inp,
                cur_n_frames,
                inp->ne[1],
                inp->nb[1],
                frame0 * inp->nb[0]
            );
            inp_chunk = ggml_cont(ctx0, inp_chunk);
            ggml_tensor * conv1 = ggml_conv_1d_ph(ctx0, model.conv1d_1_w, inp_chunk, 1, 1);
            conv1 = ggml_add(ctx0, conv1, model.conv1d_1_b);
            conv1 = ggml_gelu_erf(ctx0, conv1);

            ggml_tensor * conv2 = ggml_conv_1d_ph(ctx0, model.conv1d_2_w, conv1, 2, 1);
            conv2 = ggml_add(ctx0, conv2, model.conv1d_2_b);
            conv2 = ggml_gelu_erf(ctx0, conv2);

            ggml_tensor * inp_chunk_pos = ggml_cont(ctx0, ggml_transpose(ctx0, conv2));
            cb(inp_chunk_pos, "after_conv1d", -1);

            const int cur_n_pos = inp_chunk_pos->ne[1];
            ggml_tensor * pos_embd_selected = ggml_view_2d(
                ctx0,
                model.position_embeddings,
                model.position_embeddings->ne[0],
                cur_n_pos,
                model.position_embeddings->nb[1],
                0
            );
            ggml_tensor * cur_chunk = build_vit(
                inp_chunk_pos, cur_n_pos,
                NORM_TYPE_NORMAL,
                hparams.ffn_op,
                pos_embd_selected,
                nullptr);
            cur = cur == nullptr ? cur_chunk : ggml_concat(ctx0, cur, cur_chunk, 1);
        }
        GGML_ASSERT(cur != nullptr);
    } else {
        GGML_ASSERT(model.position_embeddings->ne[1] >= n_pos);

        // conv1d block
        {
            // convolution + gelu
            ggml_tensor * conv = ggml_conv_1d_ph(ctx0, model.conv1d_1_w, inp, 1, 1);
            conv = ggml_add(ctx0, conv, model.conv1d_1_b);

            conv = ggml_gelu_erf(ctx0, conv);

            conv = ggml_conv_1d_ph(ctx0, model.conv1d_2_w, conv, 2, 1);
            conv = ggml_add(ctx0, conv, model.conv1d_2_b);

            conv = ggml_gelu_erf(ctx0, conv);

            inp = ggml_cont(ctx0, ggml_transpose(ctx0, conv));
            cb(inp, "after_conv1d", -1);
        }

        ggml_tensor * pos_embd_selected = ggml_view_2d(
            ctx0, model.position_embeddings,
            model.position_embeddings->ne[0], n_pos,
            model.position_embeddings->nb[1], 0
        );
        cur = build_vit(
            inp, n_pos,
            NORM_TYPE_NORMAL,
            hparams.ffn_op,
            pos_embd_selected,
            nullptr);
    }
    cb(cur, "after_transformer", -1);

    if (model.audio_has_stack_frames()) {
        // StackAudioFrames
        // https://huggingface.co/fixie-ai/ultravox-v0_5-llama-3_2-1b/blob/main/ultravox_model.py
        cur = build_stack(cur, hparams.proj_stack_factor, n_embd);
        cb(cur, "after_stacked", -1);
    }

    if (proj_type == PROJECTOR_TYPE_ULTRAVOX) {
        // UltravoxProjector
        // pre-norm
        cur = ggml_rms_norm(ctx0, cur, 1e-6);
        cur = ggml_mul(ctx0, cur, model.mm_norm_pre_w);

        // ffn in
        cur = build_mm(model.mm_1_w, cur);

        // swiglu
        // see SwiGLU in ultravox_model.py, the second half passed through is silu, not the first half
        cur = ggml_swiglu_swapped(ctx0, cur);

        // mid-norm
        cur = ggml_rms_norm(ctx0, cur, 1e-6);
        cur = ggml_mul(ctx0, cur, model.mm_norm_mid_w);

        // ffn out
        cur = build_mm(model.mm_2_w, cur);

    } else if (proj_type == PROJECTOR_TYPE_QWEN2A) {
        // projector
        cur = build_mm(model.mm_fc_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_fc_b);

    } else if (proj_type == PROJECTOR_TYPE_VOXTRAL) {
        // projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF,
            -1);

    } else if (proj_type == PROJECTOR_TYPE_MUSIC_FLAMINGO) {
        // projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF,
            -1);

    } else if (proj_type == PROJECTOR_TYPE_MERALION) {
        // stack (above) -> ln -> linear0+silu -> GLU -> out
        cur = ggml_norm(ctx0, cur, hparams.eps);
        cur = ggml_mul(ctx0, cur, model.mm_norm_pre_w);
        cur = ggml_add(ctx0, cur, model.mm_norm_pre_b);

        cur = ggml_mul_mat(ctx0, model.mm_0_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_0_b);
        cur = ggml_silu(ctx0, cur);

        ggml_tensor * gate = ggml_mul_mat(ctx0, model.mm_1_w, cur);
        gate = ggml_add(ctx0, gate, model.mm_1_b);
        gate = ggml_silu(ctx0, gate);

        ggml_tensor * pool = ggml_mul_mat(ctx0, model.mm_2_w, cur);
        pool = ggml_add(ctx0, pool, model.mm_2_b);

        cur = ggml_mul(ctx0, gate, pool);

        cur = ggml_mul_mat(ctx0, model.mm_3_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_3_b);

    } else if (proj_type == PROJECTOR_TYPE_GLMA) {
            cur = ggml_norm(ctx0, cur, hparams.eps);
            cur = ggml_mul(ctx0, cur, model.mm_norm_pre_w);
            cur = ggml_add(ctx0, cur, model.mm_norm_pre_b);
            cur = build_stack(cur, hparams.proj_stack_factor, n_embd);
            cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, hparams.ffn_op, 0);
            cur = ggml_concat(ctx0, model.mm_boi, cur, 1);
            cur = ggml_concat(ctx0, cur, model.mm_eoi, 1);
    } else {
        GGML_ABORT("%s: unknown projector type", __func__);
    }

    cb(cur, "projected", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
