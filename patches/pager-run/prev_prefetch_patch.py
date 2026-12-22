import pathlib, sys
p = pathlib.Path("/home/user/src/llama.cpp/ggml/src/ggml-cpu/expert-pager.c")
s = p.read_text()

def rep(old, new):
    global s
    if s.count(old) != 1:
        print("MISS", s.count(old), old[:80]); sys.exit(1)
    s = s.replace(old, new)

rep("#define PAGER_ALIGN 4096\n",
    "#define PAGER_ALIGN 4096\n#define PAGER_PREV_IDS_MAX 32\n")

rep("""    int          policy;       // 0 = lru, 1 = lfu
    int          prefetch;
    int          n_workers;""",
"""    int          policy;       // 0 = lru, 1 = lfu
    int          prefetch;
    int          prefetch_prev; // prefetch prev-token routed ids of next layer
    int          n_layers;
    int          prev_ids[PAGER_MAX_TENSORS][PAGER_PREV_IDS_MAX];
    int          prev_n_ids[PAGER_MAX_TENSORS];
    int          n_workers;""")

rep("""    unsigned long long dbg_prepare_ns;
    unsigned long long dbg_prepare_cnt;
} g;""",
"""    unsigned long long dbg_prepare_ns;
    unsigned long long dbg_prepare_cnt;
    unsigned long long dbg_prev_calls;
    unsigned long long dbg_prev_miss;
} g;""")

rep("""                g.dbg_prepare_cnt ? (double) g.dbg_prepare_ns / 1e6 / (double) g.dbg_prepare_cnt : 0.0,
                (double) g.dbg_getwait_ns / 1e6);""",
"""                g.dbg_prepare_cnt ? (double) g.dbg_prepare_ns / 1e6 / (double) g.dbg_prepare_cnt : 0.0,
                (double) g.dbg_getwait_ns / 1e6);
        if (g.prefetch_prev) {
            fprintf(stderr, "[pager-dbg] prev_prefetch calls=%llu misses=%llu\\n",
                    g.dbg_prev_calls, g.dbg_prev_miss);
        }""")

rep("""            const char * pf = getenv("LLAMA_EXPERT_PAGER_PREFETCH");
            g.prefetch = (pf == NULL || atoi(pf) != 0) ? 1 : 0;""",
"""            const char * pf = getenv("LLAMA_EXPERT_PAGER_PREFETCH");
            g.prefetch = (pf == NULL || atoi(pf) != 0) ? 1 : 0;
            const char * pp = getenv("LLAMA_EXPERT_PAGER_PREFETCH_PREV");
            g.prefetch_prev = (pp != NULL && atoi(pp) != 0) ? 1 : 0;""")

rep("""            g.max_slice = 0;
    for (int i = 0; i < g.n_tensors; i++) {
        if (g.tensors[i].slice_bytes > g.max_slice) {
            g.max_slice = g.tensors[i].slice_bytes;
        }
    }""".replace("            g.max_slice = 0;", "    g.max_slice = 0;"),
"""    g.max_slice = 0;
    g.n_layers = 0;
    for (int i = 0; i < g.n_tensors; i++) {
        if (g.tensors[i].slice_bytes > g.max_slice) {
            g.max_slice = g.tensors[i].slice_bytes;
        }
        if (g.tensors[i].layer >= 0 && g.tensors[i].layer + 1 > g.n_layers) {
            g.n_layers = g.tensors[i].layer + 1;
        }
    }""")

rep("""            \"[expert-pager] enabled cache=%zuMiB slots=%d stride=%zu max_slice=%zu \"
            \"policy=%s workers=%d direct=%d prefetch=%d tensors=%d\\n\",
            g.cache_mb, g.n_slots, g.slot_stride, g.max_slice,
            pager_policy_name(), g.n_workers, g.use_direct, g.prefetch,
            g.n_tensors);""",
"""            \"[expert-pager] enabled cache=%zuMiB slots=%d stride=%zu max_slice=%zu \"
            \"policy=%s workers=%d direct=%d prefetch=%d prev_prefetch=%d tensors=%d\\n\",
            g.cache_mb, g.n_slots, g.slot_stride, g.max_slice,
            pager_policy_name(), g.n_workers, g.use_direct, g.prefetch,
            g.prefetch_prev, g.n_tensors);""")

old_block = """    // Prefetch siblings of the same layer with the same routing (gate/up/down).
    if (!g.noread && g.prefetch && ids_data != NULL && g.n_tensors > 1) {
        const int layer = g.tensors[ti].layer;
        int * ids = NULL;
        int n_unique = 0;
        if (n_as > 0 && n_as <= PAGER_MAX_EXPERTS) {
            ids = (int *) malloc((size_t) n_as * sizeof(int));
            if (ids != NULL) {
                unsigned char * seen = (unsigned char *) calloc((size_t) n_as, 1);
                if (seen != NULL) {
                    for (int64_t tok = 0; tok < n_tokens; tok++) {
                        const char * base = (const char *) ids_data + tok * ids_nb1;
                        for (int64_t k = 0; k < n_ids; k++) {
                            const int32_t id = *(const int32_t *) (base + k * ids_nb0);
                            if (id >= 0 && id < n_as && !seen[id]) {
                                seen[id] = 1;
                                ids[n_unique++] = id;
                            }
                        }
                    }
                    free(seen);
                }
                if (n_unique == 0) {
                    free(ids);
                    ids = NULL;
                }
            }
        }
        if (ids != NULL) {
            for (int si = 0; si < g.n_tensors; si++) {
                if (si == ti) {
                    continue;
                }
                pager_tensor * s = &g.tensors[si];
                if (s->layer != layer || s->n_expert < n_as) {
                    continue;
                }
                for (int k = 0; k < n_unique; k++) {
                    const int id = ids[k];
                    if (g.policy == 2 && s->hot && s->hot[id]) {
                        if (s->slot_of[id] < 0) {
                            pager_ensure_hot_locked(si, id, 0);
                        }
                    } else if (s->slot_of[id] < 0) {
                        pager_ensure_locked(si, id, 0);
                    }
                }
            }
            free(ids);
        }
    }
"""
new_block = """    // Prefetch routed experts only:
    // 1. siblings gate/up/down of this layer with the current routing ids;
    // 2. next layer's routed ids from the previous token (trace reuse), queued
    //    after the current layer so workers load them while this layer computes
    //    and while the next layer's dense/router ops run.
    if (!g.noread && ids_data != NULL && g.n_tensors > 1 && (g.prefetch || g.prefetch_prev)) {
        const int layer = g.tensors[ti].layer;
        int * ids = NULL;
        int n_unique = 0;
        if (n_as > 0 && n_as <= PAGER_MAX_EXPERTS) {
            ids = (int *) malloc((size_t) n_as * sizeof(int));
            if (ids != NULL) {
                unsigned char * seen = (unsigned char *) calloc((size_t) n_as, 1);
                if (seen != NULL) {
                    for (int64_t tok = 0; tok < n_tokens; tok++) {
                        const char * base = (const char *) ids_data + tok * ids_nb1;
                        for (int64_t k = 0; k < n_ids; k++) {
                            const int32_t id = *(const int32_t *) (base + k * ids_nb0);
                            if (id >= 0 && id < n_as && !seen[id]) {
                                seen[id] = 1;
                                ids[n_unique++] = id;
                            }
                        }
                    }
                    free(seen);
                }
                if (n_unique == 0) {
                    free(ids);
                    ids = NULL;
                }
            }
        }
        if (ids != NULL) {
            if (g.prefetch) {
                for (int si = 0; si < g.n_tensors; si++) {
                    if (si == ti) {
                        continue;
                    }
                    pager_tensor * s = &g.tensors[si];
                    if (s->layer != layer || s->n_expert < n_as) {
                        continue;
                    }
                    for (int k = 0; k < n_unique; k++) {
                        const int id = ids[k];
                        if (g.policy == 2 && s->hot && s->hot[id]) {
                            if (s->slot_of[id] < 0) {
                                pager_ensure_hot_locked(si, id, 0);
                            }
                        } else if (s->slot_of[id] < 0) {
                            pager_ensure_locked(si, id, 0);
                        }
                    }
                }
            }
            if (g.prefetch_prev) {
                if (n_tokens == 1 && layer >= 0) {
                    // Store this token's real routed ids for this layer's tensors.
                    const int ncopy = n_unique < PAGER_PREV_IDS_MAX ? n_unique : PAGER_PREV_IDS_MAX;
                    for (int si = 0; si < g.n_tensors; si++) {
                        pager_tensor * s = &g.tensors[si];
                        if (s->layer == layer && s->n_expert >= n_as) {
                            for (int k = 0; k < ncopy; k++) {
                                g.prev_ids[si][k] = ids[k];
                            }
                            g.prev_n_ids[si] = ncopy;
                        }
                    }
                }
                if (g.n_layers > 0 && layer >= 0) {
                    int next_layer = layer + 1;
                    if (next_layer >= g.n_layers) {
                        next_layer = 0;
                    }
                    // Prefetch next layer's previous-token routed ids only.
                    for (int si = 0; si < g.n_tensors; si++) {
                        pager_tensor * s = &g.tensors[si];
                        if (s->layer != next_layer || g.prev_n_ids[si] <= 0) {
                            continue;
                        }
                        for (int k = 0; k < g.prev_n_ids[si]; k++) {
                            const int id = g.prev_ids[si][k];
                            if (id < 0 || id >= s->n_expert) {
                                continue;
                            }
                            if (g.policy == 2 && s->hot && s->hot[id]) {
                                if (s->slot_of[id] < 0) {
                                    g.dbg_prev_miss++;
                                    pager_ensure_hot_locked(si, id, 0);
                                }
                            } else if (s->slot_of[id] < 0) {
                                g.dbg_prev_miss++;
                                pager_ensure_locked(si, id, 0);
                            }
                        }
                    }
                    g.dbg_prev_calls++;
                }
            }
            free(ids);
        }
    }
"""
rep(old_block, new_block)
p.write_text(s)
print("OK")
