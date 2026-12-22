# Pager active-expert log patch (`qwen4-pager-ids.patch`)

Applies on top of llama.cpp after `patches/qwen4-expert-pager-cache.patch` is
applied (it patches `ggml/src/ggml-cpu/expert-pager.c`).

## What it does

- Adds env `LLAMA_PAGER_IDS=1` (off by default).
- When set, `ggml_expert_pager_prepare` prints one line per layer per generated
  token to stderr:

  ```
  [pager-ids] layer=%d n=%d ids=%d,%d,...
  ```

  `layer` is the 0-based layer index. `n` and `ids` are the distinct routed
  expert ids for that token in that layer.
- It uses the routed ids already read in prepare and logs only the gate tensor
  (`ffn_gate_exps`) so each layer prints once per token, not three times.
- Cost when the flag is unset: the env value is cached once in a static int and
  a normal run only checks that cached integer once per prepare call. No
  malloc, no formatting, no file I/O.
- When the flag is set, it prints only for generation (`n_tokens == 1`), not
  for prompt processing, so prompt speed is not affected by log volume.

## Build on Fedora

Same Podman image and flags as `docs/qwen4-35b-phone.md` section 11.6:

```sh
ssh user@fedora-host
cd /home/user/src/llama.cpp
git apply /home/user/rtwo-kit/patches/qwen4-pager-ids.patch
podman run --rm --security-opt label=disable \
  -v /home/user/src/llama.cpp:/src -w /src d4f828389f8a bash -lc \
  "cmake --build build-android-cpu-qwen4 --target llama-cli llama-server -j 8"
```

Push the new binary as `/data/local/tmp/qwen4/bin/llama-server-pager`
(the server binary must include the pager patch too), and start the server with
`LLAMA_PAGER_IDS=1` in the environment. The app parses `[pager-ids]` lines from
the server log and shows them on the Stats screen.

## Stats when the patch is off

Without the patch or with `LLAMA_PAGER_IDS` unset, the pager reports only the
end-of-run summary line:

```
[expert-pager] cache=2500MiB slots=8648 policy=lru hits=... misses=... hit_rate=... evictions=... read_bytes=...
```

The Stats screen then shows live tokens/s, context, memory, swap and temperature
from the server and `/proc/meminfo`, marks live pager hit rate and read MB/token
as `n/a until the run ends with the current pager`, states that active experts
are not reported, and after the server stops shows the last end-of-run totals
(cache MB, slots, policy, hit rate, total pager read bytes). It never replaces
missing values with estimates.
