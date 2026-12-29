#!/usr/bin/env python3
"""Download the original HF Qwen4 dense tensors (not experts, not PLE table)."""
import concurrent.futures
import json
import os
import struct
import sys
import time
import urllib.request

BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/yoav/npu-work/step57_hf_dense"
INDEX = "/tmp/qwen4_index.json"
HEADERS = "/tmp/qwen4_headers.json"


def rng(url, start, end, retries=4):
    err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end)})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise RuntimeError("short read %d != %d" % (len(data), end - start + 1))
            return data
        except Exception as exc:
            err = exc
            time.sleep(2 + attempt * 3)
    raise err


def load_json(url, path, fetch):
    if os.path.exists(path):
        return json.load(open(path))
    data = fetch()
    open(path, "w").write(data.decode("utf-8"))
    return json.loads(data)


def main():
    os.makedirs(OUT, exist_ok=True)
    # Index and safetensors headers are cached in /tmp by earlier range probes.
    idx = json.load(open(INDEX))["weight_map"]
    headers = json.load(open(HEADERS)) if os.path.exists(HEADERS) else {}

    def fetch_header(shard):
        url = BASE + shard
        head = rng(url, 0, 7)
        n = struct.unpack("<Q", head)[0]
        return json.loads(rng(url, 8, 8 + n - 1))

    shards = sorted(set(idx.values()))
    missing = [s for s in shards if s not in headers]
    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for shard, had in zip(missing, ex.map(fetch_header, missing)):
                headers[shard] = had
        json.dump(headers, open(HEADERS, "w"))

    want = []
    for name, shard in sorted(idx.items()):
        if not (name.startswith("model.language_model.layers.")
                or name.startswith("model.language_model.hyper_connection_mixer.")
                or name == "lm_head.weight"):
            continue
        if ".mlp.experts." in name or "ngram_embedding.shard_" in name or name.endswith("embed_tokens.weight"):
            continue
        want.append((name, shard, headers[shard][name]))

    def target(name):
        return os.path.join(OUT, name.replace(".", "_") + ".bin")

    todo = []
    total = 0
    for name, shard, info in want:
        nbytes = info["data_offsets"][1] - info["data_offsets"][0]
        total += nbytes
        fn = target(name)
        if os.path.exists(fn) and os.path.getsize(fn) == nbytes:
            continue
        todo.append((name, shard, info, nbytes, fn))
    print("tensors", len(want), "missing", len(todo), "bytes", total, flush=True)

    def get_one(item):
        name, shard, info, nbytes, fn = item
        url = BASE + shard
        head = rng(url, 0, 7)
        n = struct.unpack("<Q", head)[0]
        off = info["data_offsets"][0]
        end = info["data_offsets"][1] - 1
        data = rng(url, 8 + n + off, 8 + n + end)
        tmp = fn + ".part"
        open(tmp, "wb").write(data)
        os.replace(tmp, fn)
        json.dump({"name": name, "dtype": info["dtype"], "shape": info["shape"], "file": fn},
                  open(fn + ".json", "w"))
        return name, nbytes

    done_bytes = 0
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for name, nbytes in ex.map(get_one, todo):
            done_bytes += nbytes
            if done_bytes % (200 * 1024 * 1024) < nbytes or done_bytes == sum(x[3] for x in todo):
                dt = time.time() - start
                print("done %.1f/%.1f GB %.1f MB/s %s" % (
                    done_bytes / 1e9, sum(x[3] for x in todo) / 1e9,
                    done_bytes / 1e6 / max(dt, 0.1), name), flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
