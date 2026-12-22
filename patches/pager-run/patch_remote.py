import pathlib, sys

root = pathlib.Path("/home/user/src/llama.cpp")

def patch_file(rel, pairs):
    p = root / rel
    s = p.read_text()
    for old, new in pairs:
        n = s.count(old)
        if n != 1:
            print(f"ERROR {rel}: pattern count={n}: {old[:80]!r}")
            sys.exit(1)
        s = s.replace(old, new)
    p.write_text(s)
    print("patched", rel)

patch_file("ggml/src/ggml-cpu/ggml-cpu.c", [
    ('#include "tiled/tiled.h"\n', '#include "tiled/tiled.h"\n#include "expert-pager.h"\n'),
    (
'''    }
#endif

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];
''',
'''    }
#endif

    bool is_paged = false;
    is_paged = ggml_expert_pager_is_paged(src0) != 0;
    if (is_paged) {
        if (ith == 0) {
            GGML_ASSERT(n_as <= 4096);
            int32_t active_ids[4096];
            int n_active = 0;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                if (matrix_row_counts[cur_a] > 0) {
                    active_ids[n_active++] = cur_a;
                }
            }
            ggml_expert_pager_prepare(src0, active_ids, n_active,
                (const void *) ids->data, ids->nb[0], ids->nb[1],
                ids->ne[1], ids->ne[0], n_as);
        }
        ggml_barrier(params->threadpool);
    }

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];
'''),
    (
'''        // tiled takes over if profitable for this expert (see tiled.h)
        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
''',
'''        // tiled takes over if profitable for this expert (see tiled.h)
        if (!is_paged && ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            continue;
        }

        const char * src0_cur = is_paged
            ? (const char *) ggml_expert_pager_get(src0, (int) cur_a)
            : (const char *) src0->data + cur_a * nb02;
'''),
    (
'''            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    ggml_compute_forward_mul_mat_id_scale(params, dst);
''',
'''            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    if (is_paged) {
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            ggml_expert_pager_release(src0);
        }
    }

    ggml_compute_forward_mul_mat_id_scale(params, dst);
'''),
])

patch_file("src/llama-model-loader.cpp", [
    ('#include "llama.h"\n', '#include "llama.h"\n#include "../ggml/src/ggml-cpu/expert-pager.h"\n'),
    (
'''        size_t n_size = ggml_nbytes(cur);

        const bool from_mapping = (use_mmap && cur->data == nullptr) || lazy.has(cur);
''',
'''        size_t n_size = ggml_nbytes(cur);

#if defined(__linux__) || defined(__ANDROID__)
        if (ggml_expert_pager_enabled()) {
            const char * nm = ggml_get_name(cur);
            int il = -1;
            if (sscanf(nm, "blk.%d.", &il) == 1 && il >= 0 &&
                strstr(nm, "_exps.weight") != nullptr && strstr(nm, "shexp") == nullptr &&
                !llama_tensor_is_ram_expert(nm) && cur->ne[2] > 1 &&
                (size_t) weight->idx < files.size()) {
                ggml_expert_pager_register(cur, nm, files[weight->idx]->path(),
                    (uint64_t) weight->offs, (size_t) cur->nb[2], cur->ne[2]);
            }
        }
#endif

        const bool from_mapping = (use_mmap && cur->data == nullptr) || lazy.has(cur);
'''),
])

patch_file("ggml/src/ggml-cpu/CMakeLists.txt", [
    (
'''        ggml-cpu/ggml-cpu.c
        ggml-cpu/ggml-cpu.cpp
''',
'''        ggml-cpu/ggml-cpu.c
        ggml-cpu/ggml-cpu.cpp
        ggml-cpu/expert-pager.c
        ggml-cpu/expert-pager.h
'''),
])
print("OK")
