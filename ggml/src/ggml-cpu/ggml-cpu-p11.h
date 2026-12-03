// Included by ggml-cpu.c after the existing timing helpers.
#ifndef GGML_CPU_P11_H
#define GGML_CPU_P11_H

uint64_t ggml_cpu_p11_now_ns(void) {
    return ggml_cpu_attn_timing_now_ns();
}

static void ggml_cpu_p11_prepare(struct ggml_threadpool * tp, const struct ggml_cgraph * graph, int nth) {
    tp->p11_active = false;
    if (!ggml_cpu_p11_detail || (!tp->vision_timing_active && !tp->prefill_active) || graph->n_nodes <= 0 || nth <= 0) { return; }
    const size_t nodes = (size_t) graph->n_nodes;
    if (nodes > SIZE_MAX / (size_t) nth || nodes * (size_t) nth > SIZE_MAX / sizeof(*tp->p11_workers)) { goto fail; }
    const size_t count = nodes * (size_t) nth;
    if (count > tp->p11_capacity) {
        void * buffer = realloc(tp->p11_workers, count * sizeof(*tp->p11_workers));
        if (!buffer) { goto fail; }
        tp->p11_workers = buffer;
        tp->p11_capacity = count;
    }
    memset(tp->p11_workers, 0, count * sizeof(*tp->p11_workers));
    tp->p11_graph_id = atomic_fetch_add_explicit(&ggml_cpu_p11_next_graph_id, 1, memory_order_relaxed) + 1;
    tp->p11_active = true;
    return;
fail:
    fprintf(stderr, "P11_TIMING event=ERROR valid=0 reason=ALLOCATION_FAILED\n");
}

static void ggml_cpu_p11_window(const struct ggml_threadpool * tp, int node_n, int ith, int nth,
        uint64_t * start, uint64_t * end, const char ** source) {
    const struct ggml_tensor * node = tp->cgraph->nodes[node_n];
    const size_t index = (size_t) node_n * nth + ith;
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        *source = "P4";
        *start = tp->attn_timing_active ? tp->attn_timing_workers[index].start_ns : 0;
        *end = tp->attn_timing_active ? tp->attn_timing_workers[index].end_ns : 0;
    } else if (tp->prefill_active) {
        *source = "PREFILL";
        *start = tp->prefill_workers[index].start_ns;
        *end = tp->prefill_workers[index].end_ns;
    } else if (tp->vision_op_active && tp->vision_op_categories[node_n] != GGML_CPU_VISION_OP_NONE) {
        *source = "P6";
        *start = tp->vision_op_workers[index].start_ns;
        *end = tp->vision_op_workers[index].end_ns;
    } else {
        *source = "P11";
        *start = tp->p11_workers[index].start_ns;
        *end = tp->p11_workers[index].end_ns;
    }
}

static void ggml_cpu_p11_emit(const struct ggml_threadpool * tp) {
    const struct ggml_cgraph * graph = tp->cgraph;
    const int nth = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    const char * scope = tp->prefill_active ? "LLM" : "VISION";
    const char * kind = tp->prefill_active ? tp->prefill_infos[0].link.input_kind : "IMAGE";
    const uint64_t execution = tp->prefill_active ? tp->prefill_infos[0].link.execution_id : tp->vision_timing_execution_id;
    const uint64_t phase = tp->prefill_active ? 0 : tp->vision_timing_phase_span_id;
    bool graph_valid = tp->ec == GGML_STATUS_SUCCESS;
    int owner_end = -1;
    flockfile(stderr);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const struct ggml_tensor * node = graph->nodes[i];
        const bool embedding = node->op == GGML_OP_GET_ROWS && node->src[0] && strcmp(node->src[0]->name, "token_embd.weight") == 0;
        const struct ggml_tensor * weight = node->op == GGML_OP_MUL_MAT || embedding ? node->src[0] : NULL;
        const struct ggml_tensor * origin = weight;
        while (origin && origin->view_src) { origin = origin->view_src; }
        const struct ggml_tensor * input = node->src[1];
        const char * group = "UNMAPPED";
        int layer = -1;
        int parent = -1;
        if (tp->prefill_active) {
            group = tp->prefill_infos[i].group;
            layer = tp->prefill_infos[i].layer;
        } else {
            parent = tp->vision_timing_node_segments[i];
            if (parent >= 0) {
                group = ggml_cpu_vision_group_name(tp->vision_timing_segments[parent].group);
                layer = tp->vision_timing_segments[parent].layer;
            }
        }
        const bool fused = i <= owner_end;
        const bool skipped = ggml_op_is_empty(node->op) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE);
        const char * status = fused ? "FUSED" : skipped ? "SKIP" : "EXECUTED";
        uint64_t start = UINT64_MAX, end = 0;
        int workers = 0;
        bool valid = skipped || strcmp(group, "UNMAPPED") != 0;
        int fused_following = -1;
        const char * source = "NONE";
        for (int ith = 0; ith < nth; ++ith) {
            const struct ggml_cpu_p11_worker * w = &tp->p11_workers[(size_t) i * nth + ith];
            uint64_t a, b;
            ggml_cpu_p11_window(tp, i, ith, nth, &a, &b, &source);
            if (!fused && !skipped) {
                valid &= !w->clock_failed && a > 0 && b >= a;
                if (a && b >= a) { start = MIN(start, a); end = MAX(end, b); ++workers; }
                if (fused_following >= 0 && fused_following != w->fused) { valid = false; }
                fused_following = w->fused;
                uint64_t subtotal = 0;
                for (int stage = 0; stage < GGML_CPU_P11_COUNT; ++stage) { subtotal += w->elapsed_ns[stage]; }
                valid &= b >= a && subtotal <= b - a;
            } else {
                valid &= a == 0 && b == 0;
            }
        }
        if (start == UINT64_MAX) { start = 0; }
        if (!fused && !skipped) { owner_end = i + MAX(0, fused_following); }
        valid &= fused || skipped || workers == nth;
        graph_valid &= valid;
        fprintf(stderr, "P11_TIMING event=OP schema_version=1 valid=%d graph_id=%" PRIu64 " scope=%s input_kind=%s execution_id=%" PRIu64 " phase_span_id=%" PRIu64
            " node_index=%d node=%p group=%s layer=%d parent_segment=%d status=%s fused_following=%d ggml_op=%s unary_op=%s tensor_name=%s weight_name=%s weight_type=%s"
            " shape=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 " type=%s weight_shape=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 " weight_origin_name=%s weight_origin_shape=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 " input_shape=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64
            " start_ns=%" PRIu64 " end_ns=%" PRIu64 " elapsed_ns=%" PRIu64 " workers=%d valid_workers=%d time_source=%s clock_domain=monotonic_raw\n",
            (int) valid, tp->p11_graph_id, scope, kind, execution, phase, i, (const void *) node, group, layer, parent, status, MAX(0, fused_following),
            ggml_op_name(node->op), node->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(node)) : "-",
            node->name[0] ? node->name : "-", weight ? weight->name : "-", weight ? ggml_type_name(weight->type) : "-",
            node->ne[0], node->ne[1], node->ne[2], node->ne[3], ggml_type_name(node->type),
            weight ? weight->ne[0] : 0, weight ? weight->ne[1] : 0, weight ? weight->ne[2] : 0, weight ? weight->ne[3] : 0,
            origin && origin->name[0] ? origin->name : "-", origin ? origin->ne[0] : 0, origin ? origin->ne[1] : 0, origin ? origin->ne[2] : 0, origin ? origin->ne[3] : 0,
            input ? input->ne[0] : 0, input ? input->ne[1] : 0, input ? input->ne[2] : 0, input ? input->ne[3] : 0,
            start, end, end - start, nth, workers, source);
        if (!fused && !skipped && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT)) {
            for (int ith = 0; ith < nth; ++ith) {
                const struct ggml_cpu_p11_worker * w = &tp->p11_workers[(size_t) i * nth + ith];
                uint64_t a, b;
                ggml_cpu_p11_window(tp, i, ith, nth, &a, &b, &source);
                const int path = node->op == GGML_OP_FLASH_ATTN_EXT && tp->attn_timing_active ? tp->attn_timing_workers[(size_t) i * nth + ith].path : 0;
                fprintf(stderr, "P11_TIMING event=DETAIL schema_version=1 valid=%d graph_id=%" PRIu64 " scope=%s input_kind=%s execution_id=%" PRIu64 " phase_span_id=%" PRIu64
                    " node_index=%d ith=%d workers=%d start_ns=%" PRIu64 " end_ns=%" PRIu64 " elapsed_ns=%" PRIu64 " matmul_path=%d kernel_path=%s clock_domain=monotonic_raw aggregation=thread_elapsed_sum",
                    (int) valid, tp->p11_graph_id, scope, kind, execution, phase, i, ith, nth, a, b, b - a, w->matmul_path, ggml_cpu_attn_timing_path_name((enum ggml_cpu_attn_kernel_path) path));
                static const char * names[] = {"act_quant", "k_pack", "qk", "softmax", "v_pack", "pv"};
                for (int stage = 0; stage < GGML_CPU_P11_COUNT; ++stage) {
                    fprintf(stderr, " %s_ns=%" PRIu64 " %s_calls=%" PRIu64, names[stage], w->elapsed_ns[stage], names[stage], w->calls[stage]);
                }
                fprintf(stderr, "\n");
            }
        }
    }
    fprintf(stderr, "P11_TIMING event=GRAPH schema_version=1 valid=%d graph_id=%" PRIu64 " scope=%s input_kind=%s execution_id=%" PRIu64 " phase_span_id=%" PRIu64 " nodes=%d workers=%d clock_domain=monotonic_raw\n",
        (int) graph_valid, tp->p11_graph_id, scope, kind, execution, phase, graph->n_nodes, nth);
    funlockfile(stderr);
}
#endif
