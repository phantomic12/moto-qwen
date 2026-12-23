# Blood validation programs

Small programs that test the safe Blood API on the Fedora box
(`192.168.1.144`, user `yoav`). They cover four jobs:

1. `ggufread`: read a GGUF v2/v3 header and tensor table.
2. `iq1s_matvec`: optimized IQ1_S x q8_K matvec with `std.simd`.
3. `iq1s_bench`: IQ1_S kernel variants and cost breakdown.
4. `quant_matvec`: Q4_K and Q6_K x q8_K matvec with `std.simd`.
5. `pread_test`: parallel `pread` with the safe API (`Fs.read_at`, `std.tasks`).
6. `pread_direct`: parallel `pread` with `O_DIRECT`, aligned buffers, FFI and
   `std.Unsafe`.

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
  direct/package.blood       package "bld", entry bld.direct.main, ffi symbols
  direct/src/pread_direct.blood  bld.direct.main (O_DIRECT + std.Unsafe)
  ref/iq1s_ref.c             llama.cpp IQ1_S kernel harness
  ref/quant_ref.c            llama.cpp Q4_K / Q6_K kernel harness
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
(cd direct && $B build -o ../bin/pread_direct)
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

### Measurements

All numbers are from the Fedora box above. See `docs/blood-engine.md`,
section "9. Measured results (Blood v0.0.19-dev, Fedora)", for the full
tables and the safe-API gap list.
