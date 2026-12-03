// Included by ggml-cpu.c after the P4 timer helpers.
#ifndef GGML_CPU_PREFILL_H
#define GGML_CPU_PREFILL_H

static void ggml_cpu_prefill_ids(const struct ggml_threadpool * tp, const struct ggml_cpu_prefill_node_info * info) {
    const struct ggml_cpu_attn_diag_link * link = &info->link;
    fprintf(stderr, " schema_version=1 graph_generation=%" PRIu64 " execution_id=%" PRIu64 " part_id=%" PRIu64
        " call_id=%" PRIu64 " ubatch_idx=%" PRId64 " request_id=%" PRId64 " task_id=%" PRId64 " slot_id=%" PRId64
        " stage=%s input_kind=%s clock_domain=monotonic_raw",
        link->graph_generation, link->execution_id, tp->prefill_part_id, link->call_id, link->ubatch_idx,
        link->request_id, link->task_id, link->slot_id, link->stage, link->input_kind);
}

static void ggml_cpu_prefill_prepare(struct ggml_threadpool * tp, const struct ggml_cgraph * graph, int nth) {
    tp->prefill_active = false;
    if (!ggml_cpu_prefill_timing || graph->n_nodes <= 0 || nth <= 0) { return; }
    struct ggml_cpu_prefill_node_info first = {0};
    bool found = false;
    for (int i = 0; i < graph->n_nodes && !found; ++i) {
        found = ggml_cpu_prefill_get_info(graph->nodes[i], &first);
    }
    if (!found) { return; }
    tp->prefill_part_id = atomic_fetch_add_explicit(&ggml_cpu_prefill_next_part_id, 1, memory_order_relaxed) + 1;
    const size_t nodes = (size_t) graph->n_nodes;
    if (nodes > SIZE_MAX / (size_t) nth || nodes * (size_t) nth > SIZE_MAX / sizeof(*tp->prefill_workers) ||
            nodes > SIZE_MAX / sizeof(*tp->prefill_infos)) {
        goto fail;
    }
    if (nodes * (size_t) nth > tp->prefill_worker_capacity) {
        void * workers = realloc(tp->prefill_workers, nodes * (size_t) nth * sizeof(*tp->prefill_workers));
        if (!workers) { goto fail; }
        tp->prefill_workers = workers;
        tp->prefill_worker_capacity = nodes * (size_t) nth;
    }
    if (nodes > tp->prefill_node_capacity) {
        void * infos = realloc(tp->prefill_infos, nodes * sizeof(*tp->prefill_infos));
        if (!infos) { goto fail; }
        tp->prefill_infos = infos;
        tp->prefill_node_capacity = nodes;
    }
    memset(tp->prefill_workers, 0, nodes * (size_t) nth * sizeof(*tp->prefill_workers));
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (!ggml_cpu_prefill_get_info(graph->nodes[i], &tp->prefill_infos[i])) {
            tp->prefill_infos[i] = first;
            tp->prefill_infos[i].mapping_valid = false;
            tp->prefill_infos[i].global_index = -1;
        }
    }
    tp->prefill_active = true;
    return;
fail:
    flockfile(stderr);
    fprintf(stderr, "LLM_PREFILL_TIMING event=ERROR valid=0 reason=ALLOCATION_FAILED");
    ggml_cpu_prefill_ids(tp, &first);
    fprintf(stderr, "\n");
    funlockfile(stderr);
}

static const char * ggml_cpu_prefill_category(const struct ggml_tensor * node) {
    if (node->op == GGML_OP_FLASH_ATTN_EXT) { return "FLASH"; }
    if (node->op == GGML_OP_GET_ROWS && node->src[0] && strcmp(node->src[0]->name, "token_embd.weight") == 0) {
        return "EMBEDDING_LOOKUP";
    }
    if (node->op != GGML_OP_MUL_MAT || !node->src[0]) { return "OTHER"; }
    const char * name = node->src[0]->name;
    const char * role = strchr(name, '.');
    if (role && strncmp(name, "blk.", 4) == 0) { role = strchr(name + 4, '.'); }
    if (role) {
        ++role;
        if (strcmp(role, "attn_q.weight") == 0)   { return "Q"; }
        if (strcmp(role, "attn_k.weight") == 0)   { return "K"; }
        if (strcmp(role, "attn_v.weight") == 0)   { return "V"; }
        if (strcmp(role, "attn_qkv.weight") == 0) { return "QKV"; }
        if (strcmp(role, "attn_output.weight") == 0) { return "OUTPUT"; }
        if (strcmp(role, "ffn_up.weight") == 0)   { return "UP"; }
        if (strcmp(role, "ffn_gate.weight") == 0) { return "GATE"; }
        if (strcmp(role, "ffn_down.weight") == 0) { return "DOWN"; }
    }
    if (strcmp(name, "output.weight") == 0 || strcmp(name, "token_embd.weight") == 0) { return "LM_HEAD"; }
    return "OTHER_MATMUL";
}

static bool ggml_cpu_prefill_envelope(const struct ggml_threadpool * tp, int index,
        uint64_t * start, uint64_t * end, int * fused, int * valid_workers) {
    const int nth = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    const bool flash = tp->cgraph->nodes[index]->op == GGML_OP_FLASH_ATTN_EXT;
    *start = UINT64_MAX;
    *end = 0;
    *fused = 0;
    *valid_workers = 0;
    bool consistent = true;
    for (int ith = 0; ith < nth; ++ith) {
        uint64_t a, b;
        int skip = 0;
        if (flash) {
            if (!tp->attn_timing_active) { continue; }
            const struct ggml_cpu_attn_timing_worker * w = &tp->attn_timing_workers[(size_t) index * nth + ith];
            if (!w->attempted || w->path == GGML_CPU_ATTN_KERNEL_NONE) { continue; }
            a = w->start_ns; b = w->end_ns;
        } else {
            const struct ggml_cpu_prefill_worker * w = &tp->prefill_workers[(size_t) index * nth + ith];
            a = w->start_ns; b = w->end_ns; skip = w->fused;
        }
        if (!a || b < a) { continue; }
        if (*valid_workers && skip != *fused) { consistent = false; }
        *fused = skip;
        *start = MIN(*start, a);
        *end = MAX(*end, b);
        ++*valid_workers;
    }
    if (*start == UINT64_MAX) { *start = 0; }
    return consistent && *valid_workers == nth && *start != 0;
}

static void ggml_cpu_prefill_emit(const struct ggml_threadpool * tp) {
    const struct ggml_cgraph * graph = tp->cgraph;
    const int nth = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    const struct ggml_cpu_prefill_node_info * first = &tp->prefill_infos[0];
    bool execution_valid = tp->ec == GGML_STATUS_SUCCESS && tp->attn_timing_active;
    int executed = 0, absorbed = 0, skipped = 0;
    int owner = -1, owner_end = -1;
    uint64_t graph_start = UINT64_MAX, graph_end = 0, compute_sum = 0, group_sum = 0;
    flockfile(stderr);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const struct ggml_tensor * node = graph->nodes[i];
        const struct ggml_cpu_prefill_node_info * info = &tp->prefill_infos[i];
        uint64_t start, end;
        int fused, workers;
        const bool measured = ggml_cpu_prefill_envelope(tp, i, &start, &end, &fused, &workers);
        const bool empty = ggml_op_is_empty(node->op);
        const bool flag_skip = (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
        const char * status = "EXECUTED";
        bool valid = info->mapping_valid && info->link.execution_id == first->link.execution_id;
        int calls = 0;
        if (i <= owner_end) {
            status = "FUSED";
            valid &= workers == 0 && strcmp(info->group, tp->prefill_infos[owner].group) == 0 &&
                info->layer == tp->prefill_infos[owner].layer;
            ++absorbed;
        } else if (empty || flag_skip) {
            status = empty ? "SKIP_EMPTY" : "SKIP_FLAG";
            valid &= workers == 0;
            ++skipped;
        } else {
            valid &= measured && fused >= 0 && i + fused < graph->n_nodes;
            if (workers == 0) { status = "NOT_RUN"; }
            calls = workers > 0 ? 1 : 0;
            owner = i; owner_end = i + fused;
            ++executed;
            if (start) { graph_start = MIN(graph_start, start); graph_end = MAX(graph_end, end); }
            compute_sum += end - start;
        }
        execution_valid &= valid;
        const bool embedding = node->op == GGML_OP_GET_ROWS && node->src[0] && strcmp(node->src[0]->name, "token_embd.weight") == 0;
        const struct ggml_tensor * weight = (node->op == GGML_OP_MUL_MAT || embedding) ? node->src[0] : NULL;
        const struct ggml_tensor * input = node->src[1];
        fprintf(stderr, "LLM_PREFILL_TIMING event=NODE valid=%d", (int) valid);
        ggml_cpu_prefill_ids(tp, info);
        fprintf(stderr, " node_index=%d global_index=%d node=%p group=%s layer=%d category=%s status=%s calls=%d fusion_owner=%d fused_following=%d compute_flag=%d empty_op=%d ggml_op=%s tensor_name=%s shape=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64
            " type=%s weight_name=%s weight_type=%s weight_shape=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64
            " input_shape=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 " start_ns=%" PRIu64 " end_ns=%" PRIu64 " elapsed_ns=%" PRIu64 " time_source=%s workers=%d valid_workers=%d\n",
            i, info->global_index, (const void *) node, info->group, info->layer, ggml_cpu_prefill_category(node), status,
            calls, strcmp(status, "FUSED") == 0 ? owner : -1, fused, (int) !flag_skip, (int) empty,
            ggml_op_name(node->op), node->name[0] ? node->name : "-",
            node->ne[0], node->ne[1], node->ne[2], node->ne[3], ggml_type_name(node->type),
            weight ? weight->name : "-", weight ? ggml_type_name(weight->type) : "-",
            weight ? weight->ne[0] : 0, weight ? weight->ne[1] : 0, weight ? weight->ne[2] : 0, weight ? weight->ne[3] : 0,
            input ? input->ne[0] : 0, input ? input->ne[1] : 0, input ? input->ne[2] : 0, input ? input->ne[3] : 0,
            start, end, end - start, node->op == GGML_OP_FLASH_ATTN_EXT ? "P4" : "PREFILL", nth, workers);
        if (ggml_cpu_prefill_raw && calls && node->op != GGML_OP_FLASH_ATTN_EXT) {
            for (int ith = 0; ith < nth; ++ith) {
                const struct ggml_cpu_prefill_worker * w = &tp->prefill_workers[(size_t) i * nth + ith];
                fprintf(stderr, "LLM_PREFILL_TIMING event=WORKER valid=%d", (int) (w->start_ns != 0 && w->end_ns >= w->start_ns));
                ggml_cpu_prefill_ids(tp, info);
                fprintf(stderr, " node_index=%d ith=%d start_ns=%" PRIu64 " end_ns=%" PRIu64 " fused_following=%d\n",
                    i, ith, w->start_ns, w->end_ns, w->fused);
            }
        }
    }

    for (int begin = 0; begin < graph->n_nodes;) {
        const struct ggml_cpu_prefill_node_info * info = &tp->prefill_infos[begin];
        int limit = begin + 1;
        while (limit < graph->n_nodes && tp->prefill_infos[limit].layer == info->layer &&
                strcmp(tp->prefill_infos[limit].group, info->group) == 0) { ++limit; }
        uint64_t start = UINT64_MAX, end = 0, children = 0;
        for (int i = begin; i < limit; ++i) {
            uint64_t a, b;
            int fused, workers;
            ggml_cpu_prefill_envelope(tp, i, &a, &b, &fused, &workers);
            if (a) { start = MIN(start, a); end = MAX(end, b); children += b - a; }
        }
        if (start == UINT64_MAX) { start = 0; }
        const uint64_t elapsed = end - start;
        const bool valid = execution_valid && elapsed >= children;
        execution_valid &= valid;
        group_sum += elapsed;
        fprintf(stderr, "LLM_PREFILL_TIMING event=GROUP valid=%d", (int) valid);
        ggml_cpu_prefill_ids(tp, info);
        fprintf(stderr, " group=%s layer=%d node_start=%d node_end=%d start_ns=%" PRIu64 " end_ns=%" PRIu64
            " elapsed_ns=%" PRIu64 " children_compute_ns=%" PRIu64 " boundary_residual_ns=%" PRIu64 "\n",
            info->group, info->layer, begin, limit - 1, start, end, elapsed, children, elapsed >= children ? elapsed - children : 0);
        begin = limit;
    }
    if (graph_start == UINT64_MAX) { graph_start = 0; }
    const uint64_t elapsed = graph_end - graph_start;
    execution_valid &= elapsed >= group_sum && group_sum >= compute_sum;
    fprintf(stderr, "LLM_PREFILL_TIMING event=EXECUTION valid=%d", (int) execution_valid);
    ggml_cpu_prefill_ids(tp, first);
    fprintf(stderr, " nodes=%d executed=%d absorbed=%d skipped=%d workers=%d raw=%d p4_raw=%d start_ns=%" PRIu64 " end_ns=%" PRIu64
        " elapsed_ns=%" PRIu64 " group_sum_ns=%" PRIu64 " compute_sum_ns=%" PRIu64 " boundary_residual_ns=%" PRIu64 "\n",
        graph->n_nodes, executed, absorbed, skipped, nth, (int) ggml_cpu_prefill_raw, (int) ggml_cpu_attn_timing_raw,
        graph_start, graph_end, elapsed, group_sum, compute_sum,
        elapsed >= group_sum ? elapsed - group_sum : 0);
    funlockfile(stderr);
}

#endif
