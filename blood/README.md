# Blood validation programs

**Current host build (Windows, Blood 0.0.28).** The repo pin is now
`toolchain: "0.0.28"` in `workspace.blood`. PC builds run natively on Windows
with the Blood v0.0.28 Windows x86-64 archive (SHA-256
`096ab95093b94792736121437f43f5eed7a240d14030196c126db79dd1f6aa0b`), VS 2022
`vcvars64.bat`, and clang/lld-link (ROCm 6.4 clang 20). From `blood/` in Git
Bash:

```sh
cmd //c "C:\Users\Yoav\temp\blood\env.cmd blood check"
cmd //c "C:\Users\Yoav\temp\blood\env.cmd blood build bl.qwen4stack.main --release -o C:/Users/Yoav/Documents/github/moto-qwen/bin/qwen4_stack_win.exe"
```

`env.cmd` calls `vcvars64.bat`, prepends ROCm `bin` and Blood `bin` to `PATH`,
and runs its arguments. Migration notes (0.0.28 `maddubs` shim in
`src/compat.blood`, Windows shims in `src/qwen4_win_compat.h`, C target
attributes) and host gate results are in `docs/blood-engine.md`, section
"Windows host build: Blood 0.0.28". Fedora is still needed for Android arm64
binaries (NDK r27c in Podman), llama.cpp reference builds, and the old
0.0.19-dev compiler if needed.

The sections below describe the older validation programs and the Fedora
Podman toolchain that built them; they are kept as historical reference.

Small programs that test the safe Blood API on the Fedora box
(`192.168.1.144`, user `yoav`). They cover four jobs:

1. `ggufread`: read a GGUF v2/v3 header and tensor table.
2. `iq1s_matvec`: optimized IQ1_S x q8_K matvec with `std.simd`.
3. `iq1s_bench`: IQ1_S kernel variants and cost breakdown.
4. `quant_matvec`: Q4_K and Q6_K x q8_K matvec with `std.simd`.
5. `pread_test`: parallel `pread` with the safe API (`Fs.read_at`, `std.tasks`).
6. `pread_direct`: parallel `pread` with `O_DIRECT`, aligned buffers, FFI and
   `std.Unsafe`.
7. `engine`: full GGUF forward pass (dense Qwen3 with batched dense prompt
   GEMM, Granite MoE with expert-per-task split), greedy decode of 32 tokens,
   timing, optional expert trace. `BLOOD_THREADS` sets the pool width (1..8).
8. `kcheck` + `ref/kern_ref.c`: Blood quant matvec kernels checked against
   llama.cpp on the same input bytes and weight slice.
9. `pager`: replay the Granite expert trace through FFI `O_DIRECT` with an
   LFU cache (2.5 GiB budget in the measured run).

The reference programs under `ref/` use llama.cpp's own code for comparison.

## Toolchain used

- Fedora host: Intel i5-10210U (8 threads), 15 GiB RAM, btrfs on `/home`.
- Host has no `clang`, `gcc`, `make` or `ninja`.
- Builds run in rootless Podman with Debian 13 image `d4f828389f8a`
  (clang 21.1.8, cmake 3.31.6, ninja, git, python3). There is no Docker.

Run a build command inside the container from `/home/yoav`:

```sh
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav d4f828389f8a \
  sh /home/yoav/blood/build-progs.sh
```

## 1. Blood compiler build (dev branch)

- Source commit: `cb80720623cdddd17f3681102982d8a5ba7c3696`
  (`/home/yoav/blood/src`).
- Seed: `blood-0.0.19-linux-x86_64.tar.gz`, SHA-256
  `1ed9c1a22f26a5de04901a0cd2ac4e5dc86fc74dc1151231d30cc01f88a1b9c8`
  (matches `.github/release/seed.json`).
- No patch was applied.
- Commands:

```sh
# 1. Stage the bootstrap workspace (from the dev checkout).
sh tools/stage-bootstrap-ws.sh /home/yoav/blood/bootstrap-ws

# 2. Build stage-1 with the seed compiler (inside the container).
cd /home/yoav/blood/bootstrap-ws
SOURCE_DATE_EPOCH=0 /home/yoav/blood/seed/blood \
  build --db /home/yoav/blood/stage1-db blood.drive.main \
  -o /home/yoav/blood/blood-stage1

# 3. Seal a std-store for this new binary (inside the container).
cd /home/yoav/blood/src
/home/yoav/blood/blood-stage1 build --db /home/yoav/blood/stage1-db \
  --std-store /home/yoav/blood/dev-std-store
```

Result: stage-1 built clean with 0 warnings in 407 s (6 min 47 s), binary
size 51,353,760 bytes. Version output:
`blood 0.0.19 (#a9d441c2, store vintage #1a6fb9cf)`. The std-store sealed
369 source files in 31 s.

Set `BLOOD_STD_STORE=/home/yoav/blood/dev-std-store` when you run the new
binary. It needs its own std-store; the v0.0.19 seed store is refused.

## 2. Programs in this folder

```
blood/
  package.blood              package "bl", namespace bl
  workspace.blood            workspace members: ".", "direct"
  src/gguf_read.blood        bl.ggufread.main
  src/iq1s_grid.blood        IQ1_S 2048-entry grid table (from llama.cpp)
  src/iq1s_matvec.blood      bl.iq1s.main
  src/iq1s_bench.blood       bl.iq1sbench.main (variants + breakdown)
  src/quant_matvec.blood     bl.quant.main (q4k / q6k)
  src/ptest.blood            bl.ptest.main  (safe parallel pread)
  src/model.blood            GGUF loader, metadata, tokenizer, tensor table
  src/kern.blood             quantizers and Q4_0/Q4_1/Q2_K/Q3_K/Q6_K/F32 kernels
  src/engine.blood           bl.engine.main (dense + MoE forward, greedy decode)
  src/kcheck.blood           kernel comparison runner
  direct/package.blood       package "bld", entry bld.direct.main, ffi symbols
  direct/src/pread_direct.blood  bld.direct.main (O_DIRECT + std.Unsafe)
  pager/package.blood        package "blp", entry blp.pager.main, ffi symbols
  pager/src/pager.blood      blp.pager.main (O_DIRECT + LFU expert cache)
  ref/iq1s_ref.c             llama.cpp IQ1_S kernel harness
  ref/quant_ref.c            llama.cpp Q4_K / Q6_K kernel harness
  ref/kern_ref.c             llama.cpp Q4_0/Q4_1/Q2_K/Q3_K kernel harness
  ref/llama_run.cpp          llama.cpp reference decode/timing harness
  ref/llama_gguf_info.cpp    llama.cpp GGUF dump harness
```

`direct/` is a separate package because a local package with `ffi` may use
`std.Unsafe` only in its declared program `entry` root. `workspace.blood`
makes it a workspace member so the checker sees it as a program root.

### Build the Blood programs

```sh
export BLOOD_STD_STORE=/home/yoav/blood/dev-std-store
B=/home/yoav/blood/blood-stage1
cd /home/yoav/blood/proj        # copy of blood/
$B check
$B build bl.ggufread.main -o bin/ggufread
$B build bl.ptest.main -o bin/pread_test
$B build bl.iq1s.main -o bin/iq1s_matvec
$B build bl.iq1sbench.main --release -o bin/iq1s_bench
$B build bl.quant.main --release -o bin/quant_matvec
$B build bl.engine.main --release -o bin/engine
$B build bl.kcheck.main --release -o bin/kcheck
(cd direct && $B build -o ../bin/pread_direct)
(cd pager && $B build --release -o ../bin/pager)
```

The checker prints `ok: check` for the workspace. Builds print `ok: built`.

### Build the llama.cpp reference programs

llama.cpp is cloned at `/home/yoav/blood/llama.cpp`, commit
`b580dc116e822c85138c7dfcfc396ec60645cb23`. Static/shared libs were built
with CMake + Ninja + clang (`-DGGML_NATIVE=ON`, `-DLLAMA_CURL=OFF`), targets
`ggml-base` and `ggml-cpu`.

```sh
clang -O2 -I /home/yoav/blood/llama.cpp/ggml/include ref/iq1s_ref.c \
  -L /home/yoav/blood/llama-build/bin -lggml-cpu -lggml-base \
  -lm -lpthread -ldl \
  -Wl,-rpath,/home/yoav/blood/llama-build/bin -o bin/iq1s_ref
clang -O2 -I /home/yoav/blood/llama.cpp/ggml/include ref/quant_ref.c \
  -L /home/yoav/blood/llama-build/bin -lggml-cpu -lggml-base \
  -lm -lpthread -ldl \
  -Wl,-rpath,/home/yoav/blood/llama-build/bin -o bin/quant_ref
clang++ -O2 -I /home/yoav/blood/llama.cpp/ggml/include \
  ref/llama_gguf_info.cpp \
  -L /home/yoav/blood/llama-build/bin -lggml-base -lggml-cpu \
  -lm -lpthread -ldl \
  -Wl,-rpath,/home/yoav/blood/llama-build/bin -o bin/llama_gguf_info
clang -O2 -I /home/yoav/blood/llama.cpp/ggml/include ref/kern_ref.c \
  -L /home/yoav/blood/llama-build/bin -lggml-cpu -lggml-base \
  -lm -lpthread -ldl \
  -Wl,-rpath,/home/yoav/blood/llama-build/bin -o bin/kern_ref
clang++ -O2 -std=c++17 -I /home/yoav/blood/llama.cpp/include \
  -I /home/yoav/blood/llama.cpp/ggml/include ref/llama_run.cpp \
  -L /home/yoav/blood/llama-cli-build/bin -lllama -lggml -lggml-base -lggml-cpu \
  -lm -lpthread -ldl \
  -Wl,-rpath,/home/yoav/blood/llama-cli-build/bin -o bin/llama_run
```

`iq1s_ref` calls `ggml_cpu_init()` before the kernels. Without it the FP16
lookup table is empty and every dot product is 0.

## 3. Run

### GGUF reader

```sh
./bin/ggufread MODEL.gguf > /tmp/blood.txt
./bin/llama_gguf_info MODEL.gguf > /tmp/llama.txt
diff /tmp/blood.txt /tmp/llama.txt
```

Tested files:

- `/home/yoav/models/Qwen3-1.7B-Q4_0.gguf`
- `/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`

### IQ1_S matvec

The test slice is 512 rows x 2048 columns of `blk.0.ffn_gate_exps.weight`
(IQ1_S, tensor 459) from shard 1. Absolute offset is
`data_offset (11006560) + tensor offset (348852736) = 359859296`. Size is
512 * 8 * 50 = 204,800 bytes.

```sh
M=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
ABS=359859296
./bin/iq1s_ref $M $ABS 512 8 data/q8.bin data/y_ref.bin 50
./bin/iq1s_matvec $M $ABS 512 8 data/q8.bin data/y_ref.bin
```

`iq1s_ref` makes one q8_K vector (8 blocks = 2336 bytes) with llama.cpp's
`quantize_row_q8_K_ref` into `data/q8.bin`, then dots all 512 rows with
`ggml_vec_dot_iq1_s_q8_K`. `iq1s_matvec` reads the same q8_K bytes, runs its
`std.simd` kernel, compares against `data/y_ref.bin` and prints timing.

### Q4_K and Q6_K matvec

Q4_K slice: tensor 699 `blk.0.attn_qkv_gate.weight` (type 12) in shard 1,
absolute offset `11006560 + 7834112512 = 7845119072`, rows=512, blocks=8
(2048 columns, 8 x 256), 144 bytes per block (589,824 bytes).

Q6_K slice: tensor 1 `token_embd.weight` (type 14) in Qwen3-1.7B-Q4_0.gguf,
absolute offset `5952064 + 8192 = 5960256`, rows=512, blocks=8, 210 bytes per
block (860,160 bytes).

```sh
M4=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
M6=/home/yoav/models/Qwen3-1.7B-Q4_0.gguf
./bin/quant_ref q4k $M4 7845119072 512 8 data/q8_q4k.bin data/y_q4k.bin 50
./bin/quant_matvec q4k $M4 7845119072 512 8 data/q8_q4k.bin data/y_q4k.bin
./bin/quant_ref q6k $M6 5960256 512 8 data/q8_q6k.bin data/y_q6k.bin 50
./bin/quant_matvec q6k $M6 5960256 512 8 data/q8_q6k.bin data/y_q6k.bin
```

`iq1s_bench` runs the IQ1_S variants and isolated breakdown on the same slice:

```sh
./bin/iq1s_bench $M $ABS 512 8 data/q8.bin data/y_ref.bin
```

### Parallel pread

Use shard 2 (`Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf`, 11.5 GB):

```sh
M=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
# safe API: model blocksize workers nblocks passes
./bin/pread_test   $M 1048576 8 256 2
./bin/pread_direct $M 1048576 8 256 2   # same arguments
```

Blocks are 4 KiB-aligned pseudo-random offsets in the file. Each worker
reads its share of blocks with `pread`. `pread_test` uses
`std.sys.Fs.read_at(fd, at, len, mut Bytes)`; `pread_direct` uses libc `open`,
`posix_memalign`, `pread` and `free` through FFI.

### Engine (dense Qwen3 and Granite MoE)

Prompt ids are passed directly so the engine tests the forward path without a
BPE tokenizer. `N_GEN` is the total number of generated tokens; the first
comes from the prompt prefill logits.

```sh
M3=/home/yoav/models/Qwen3-1.7B-Q4_0.gguf
MG=/home/yoav/models/granite-moe-q2k.gguf
./bin/engine $M3 785,6722,315,9625,374 32
./bin/engine $MG 1318,18926,432,45600,438 32
```

Reference llama.cpp runs on the same prompt, model and 1 thread:

```sh
./bin/llama_run $M3 "The capital of France is" 32 1
./bin/llama_run $MG "The capital of France is" 32 1
```

Both engine runs match llama.cpp for all 32 greedy token ids. The measured
speeds (1 thread) are in `docs/blood-engine.md` section 10.

Kernel check example (arguments: kind MODEL ABS_OFFSET ROWS COLS XFILE YFILE):

```sh
./bin/kern_ref q4_0 $M3 261212736 64 2048 data/x.bin data/y.bin
./bin/kcheck q4_0 $M3 261212736 64 2048 data/x.bin data/y.bin
```

### Pager trace replay

Generate the Granite expert trace (4 numbers per access: key and gate/up/down
absolute file offsets) and replay it through the O_DIRECT + LFU pager. The
requested cache is 2.5 GiB; the slot layout uses 3091 slots.

```sh
./bin/engine $MG 1318,18926,432,45600,438 32 TRACE >/dev/null 2>data/trace_granite_32.txt
./bin/pager $MG data/trace_granite_32.txt 2684354560
# cold run: drop the file from page cache first
python3 -c 'import os; fd=os.open("/home/yoav/models/granite-moe-q2k.gguf", os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)'
./bin/pager $MG data/trace_granite_32.txt 2684354560
```

The measured hit rate and cold/warm read throughput are in
`docs/blood-engine.md` section 10.

### Measurements

All numbers are from the Fedora box above. See `docs/blood-engine.md`,
section "9. Measured results (Blood v0.0.19-dev, Fedora)", for the full
tables and the safe-API gap list, and section 10 for the Step 2 engine and
pager results.

### IQ1_S dequant + host bench + tiny MoE demo

```sh
$B build bl.iq1shost.main --release -o bin/iq1s_hostbench
clang -O2 -I /home/yoav/blood/llama.cpp/ggml/include ref/iq1s_dequant_ref.c   -L /home/yoav/blood/llama-build/bin -lggml-cpu -lggml-base -lm -lpthread -ldl   -Wl,-rpath,/home/yoav/blood/llama-build/bin -o bin/iq1s_dequant_ref
./bin/iq1s_dequant_ref $M 359859296 8 data/deq_ref.bin
./bin/iq1s_hostbench $M 359859296 512 8 data/q8.bin data/y_ref.bin data/deq_ref.bin
python3 ref/tiny_moe_iq1s.py 12345
```

`iq1s_hostbench` reports dequant max abs error and times the small matvec
(`matvec_iq1s_q8_mt`) and the chunk16 matvec (`gemm_iq1s_16_mt`).
