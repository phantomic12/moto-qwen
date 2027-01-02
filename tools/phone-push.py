#!/usr/bin/env python3
"""Parallel transfer of a large file from the PC to the phone over adb.

Two transports:
  http  - the PC serves byte ranges on a local port; the phone pulls chunks
          with parallel `curl -r` jobs. Good for Wi-Fi adb and the 18099 server.
  adb   - the PC slices the file into chunk files and pushes them with parallel
          `adb push` workers, then joins them on the phone.

Both transports keep a manifest with a sha256 for every chunk and the whole
file, skip chunks already complete on the phone (resume), verify every chunk on
the phone, join the parts in order on the phone, verify the whole-file sha256 on
the phone, and delete the chunk files after a good join.

Examples:
  python3 tools/phone-push.py FILE /data/local/tmp/dir/file --workers 8
  python3 tools/phone-push.py FILE DEST --transport adb --workers 8
  python3 tools/phone-push.py FILE DEST --http-host 192.168.1.130 --port 18099
"""
import argparse
import hashlib
import json
import os
import posixpath
import shutil
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_SERIAL = os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")
DEFAULT_HTTP_PORT = 18099
DEFAULT_WORKERS = 8
DEFAULT_CHUNK_MB = 64


def find_adb():
    env = os.environ.get("ADB")
    cands = [env, shutil.which("adb")]
    home = os.path.expanduser("~")
    cands += [
        os.path.join(home, "android-toolchain", "sdk", "platform-tools", "adb.exe"),
        r"C:\Users\Yoav\android-toolchain\sdk\platform-tools\adb.exe",
        "/home/yoav/platform-tools/adb",
    ]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
         # On Windows os.access(X_OK) can be false for .exe in some shells.
        if c and os.path.isfile(c) and c.lower().endswith(".exe"):
            return c
    raise SystemExit("adb not found; set ADB=/path/to/adb")


def adb_base(args):
    adb = args.adb or find_adb()
    cmd = [adb]
    if args.serial:
        cmd += ["-s", args.serial]
    return cmd


def run_adb(args, sub, timeout=3600, check=True):
    cmd = adb_base(args) + sub
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"adb failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-2000:]}")
    return p


def adb_shell(args, cmd, timeout=3600, check=True):
    return run_adb(args, ["shell", cmd], timeout=timeout, check=check)


def is_windows():
    return os.name == "nt"


def local_ip_for(remote_ip):
    """Return the local IPv4 address used to reach remote_ip."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((remote_ip, 5555))
        return s.getsockname()[0]
    finally:
        s.close()


def sha256_file(path, limit=None):
    h = hashlib.sha256()
    left = limit
    with open(path, "rb") as f:
        while True:
            n = 1024 * 1024 if left is None else min(1024 * 1024, left)
            if n <= 0:
                break
            b = f.read(n)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def load_or_make_manifest(path, args):
    size = os.path.getsize(path)
    chunk_size = args.chunk_mb * 1024 * 1024
    mpath = args.manifest or (path + ".manifest.json")
    if os.path.isfile(mpath):
        try:
            m = json.load(open(mpath))
            if (m.get("size") == size and m.get("chunk_size") == chunk_size
                    and [c["offset"] for c in m.get("chunks", [])] ==
                    list(range(0, size, chunk_size))
                    and m.get("sha256")):
                return m, mpath
        except Exception:
            pass
    print(f"[manifest] hashing {size} bytes ({path}) ...", flush=True)
    t0 = time.time()
    chunks = []
    whole = hashlib.sha256()
    with open(path, "rb") as f:
        idx = 0
        off = 0
        while off < size or (size == 0 and idx == 0):
            want = min(chunk_size, size - off)
            ch = hashlib.sha256()
            got = 0
            while got < want:
                b = f.read(min(1024 * 1024, want - got))
                if not b:
                    raise RuntimeError(f"short read at {off + got}")
                ch.update(b)
                whole.update(b)
                got += len(b)
            chunks.append({"index": idx, "offset": off, "size": want,
                           "sha256": ch.hexdigest()})
            off += want
            idx += 1
            if size == 0:
                break
    m = {"file": os.path.basename(path), "size": size, "sha256": whole.hexdigest(),
         "chunk_size": chunk_size, "chunks": chunks, "created": int(time.time())}
    with open(mpath, "w") as f:
        json.dump(m, f, indent=2)
    print(f"[manifest] {len(chunks)} chunks in {time.time()-t0:.1f}s, sha256={m['sha256']}", flush=True)
    return m, mpath


def part_name(file_name, idx, nchunks):
    width = max(5, len(str(max(0, nchunks - 1))))
    return f"{file_name}.part{idx:0{width}d}"


class RangeHandler(BaseHTTPRequestHandler):
    file_path = None
    file_size = 0
    file_name = None

    def log_message(self, fmt, *a):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(self.file_size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path not in ("/" + urllib.parse.quote(self.file_name), "/" + self.file_name):
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        start, end = 0, self.file_size - 1
        status = 200
        if rng and rng.startswith("bytes="):
            spec = rng[6:].split(",")[0].strip()
            a, b = spec.split("-", 1)
            try:
                if a == "":
                    start = max(0, self.file_size - int(b))
                    end = self.file_size - 1
                else:
                    start = int(a)
                    end = int(b) if b else self.file_size - 1
            except Exception:
                self.send_response(416)
                self.end_headers()
                return
            if start < 0 or end >= self.file_size or start > end:
                self.send_response(416)
                self.end_headers()
                return
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{self.file_size}")
        self.end_headers()
        try:
            with open(self.file_path, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    b = f.read(min(1024 * 1024, left))
                    if not b:
                        break
                    self.wfile.write(b)
                    left -= len(b)
        except (BrokenPipeError, ConnectionResetError):
            pass


class RangeServer:
    def __init__(self, path, port):
        self.path = path
        self.port = port
        self.httpd = None
        self.thread = None

    def __enter__(self):
        size = os.path.getsize(self.path)
        name = os.path.basename(self.path)
        handler = type("BoundRangeHandler", (RangeHandler,), {
            "file_path": self.path, "file_size": size, "file_name": name,
        })

        class ReuseThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True
            request_queue_size = 64

        self.httpd = ReuseThreadingHTTPServer(("0.0.0.0", self.port), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *a):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


def remote_parts_status(args, parts_dir, manifest):
    """Return dict index -> 'ok' for part files on phone whose sha matches."""
    name = manifest["file"]
    n = len(manifest["chunks"])
    width = max(5, len(str(max(0, n - 1))))
    cmd = (f"if [ -d {shlex.quote(parts_dir)} ]; then cd {shlex.quote(parts_dir)} && "
           f"sha256sum {shlex.quote(name)}.part* 2>/dev/null; fi")
    p = adb_shell(args, cmd, timeout=max(300, manifest["size"] // 10_000_000), check=False)
    have = {}
    prefix = name + ".part"
    for line in p.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts
        fname = fname.lstrip("*")
        if not fname.startswith(prefix):
            continue
        tail = fname[len(prefix):]
        try:
            idx = int(tail)
        except ValueError:
            continue
        if 0 <= idx < n and manifest["chunks"][idx]["sha256"] == digest:
            have[idx] = True
    return have


def verify_remote_chunk(args, remote_part, expected_sha):
    p = adb_shell(args, f"sha256sum {shlex.quote(remote_part)} 2>/dev/null", timeout=600, check=False)
    out = p.stdout.strip().split()
    return bool(out) and out[0] == expected_sha


def join_and_verify(args, dest, parts_dir, manifest):
    name = manifest["file"]
    tmp = dest + ".tmp"
    cmd = (f"cd {shlex.quote(parts_dir)} && cat {shlex.quote(name)}.part* > {shlex.quote(tmp)} "
           f"&& mv -f {shlex.quote(tmp)} {shlex.quote(dest)} && "
           f"stat -c %s {shlex.quote(dest)}")
    t0 = time.time()
    p = adb_shell(args, cmd, timeout=max(3600, manifest["size"] // 2_000_000))
    print(f"[join] {len(manifest['chunks'])} parts in {time.time()-t0:.1f}s, size={p.stdout.strip()}", flush=True)
    if p.stdout.strip() != str(manifest["size"]):
        raise RuntimeError(f"joined size mismatch: got {p.stdout.strip()} want {manifest['size']}")
    t0 = time.time()
    print(f"[verify] sha256 on phone for {manifest['size']} bytes ...", flush=True)
    p = adb_shell(args, f"sha256sum {shlex.quote(dest)}", timeout=max(3600, manifest["size"] // 1_000_000))
    got = p.stdout.strip().split()[0] if p.stdout.strip() else ""
    print(f"[verify] phone sha256={got} ({time.time()-t0:.1f}s) expected={manifest['sha256']}", flush=True)
    if got != manifest["sha256"]:
        raise RuntimeError("whole-file sha256 mismatch on phone")
    return True


def cleanup_remote_parts(args, parts_dir):
    adb_shell(args, f"rm -rf {shlex.quote(parts_dir)}", timeout=300, check=False)


def transfer_http(args, path, dest, manifest, parts_dir, manifest_path):
    name = manifest["file"]
    host = args.http_host or local_ip_for(args.serial.split(":")[0] if args.serial else "192.168.1.130")
    port = args.port
    url = f"http://{host}:{port}/{urllib.parse.quote(name)}"
    adb_shell(args, f"mkdir -p {shlex.quote(parts_dir)}", timeout=60)
    have = remote_parts_status(args, parts_dir, manifest)
    pending = [c for c in manifest["chunks"] if c["index"] not in have]
    print(f"[resume] {len(have)}/{len(manifest['chunks'])} chunks already complete on phone, "
          f"{len(pending)} to transfer", flush=True)
    # copy manifest to the phone parts dir for reference
    try:
        run_adb(args, ["push", manifest_path, posixpath.join(parts_dir, "manifest.json")], timeout=120, check=False)
    except Exception:
        pass
    workers = max(1, args.workers)
    t0 = time.time()
    done_bytes = sum(c["size"] for c in have.values()) if False else sum(manifest["chunks"][i]["size"] for i in have)
    transferred = 0
    chunk_size = manifest["chunk_size"]
    with RangeServer(path, port):
        print(f"[http] serving {path} on {host}:{port}, workers={workers}", flush=True)
        wave_no = 0
        for w0 in range(0, len(pending), workers):
            wave = pending[w0:w0 + workers]
            wave_no += 1
            cmds = []
            for c in wave:
                rp = posixpath.join(parts_dir, part_name(name, c["index"], len(manifest["chunks"])))
                start = c["offset"]
                end = c["offset"] + c["size"] - 1
                cmds.append(
                    f"(curl -sS --fail --retry 3 --connect-timeout 10 --max-time 3600 "
                    f"-r {start}-{end} -o {shlex.quote(rp)} {shlex.quote(url)} "
                    f"&& echo OK {c['index']} || echo FAIL {c['index']}) &")
            cmd = " ".join(cmds) + " wait"
            t1 = time.time()
            p = adb_shell(args, cmd, timeout=7200, check=False)
            # verify each chunk in the wave on phone; retry bad ones once sequentially
            bad = []
            for c in wave:
                rp = posixpath.join(parts_dir, part_name(name, c["index"], len(manifest["chunks"])))
                if not verify_remote_chunk(args, rp, c["sha256"]):
                    bad.append(c)
            for c in bad:
                rp = posixpath.join(parts_dir, part_name(name, c["index"], len(manifest["chunks"])))
                start = c["offset"]
                end = c["offset"] + c["size"] - 1
                print(f"[retry] chunk {c['index']}", flush=True)
                adb_shell(args, f"curl -sS --fail --retry 5 --connect-timeout 10 --max-time 3600 "
                                f"-r {start}-{end} -o {shlex.quote(rp)} {shlex.quote(url)}",
                          timeout=7200, check=False)
                if not verify_remote_chunk(args, rp, c["sha256"]):
                    raise RuntimeError(f"chunk {c['index']} failed sha256 after retry")
            transferred += sum(c["size"] for c in wave)
            elapsed = time.time() - t0
            mbps = transferred / 1_000_000.0 / elapsed if elapsed > 0 else 0
            print(f"[http] wave {wave_no}: {len(wave)} chunks, {sum(c['size'] for c in wave)/1e6:.1f} MB "
                  f"in {time.time()-t1:.1f}s; total {transferred/1e9:.2f} GB "
                  f"at {mbps:.1f} MB/s", flush=True)
    return transferred, time.time() - t0


def transfer_adb(args, path, dest, manifest, parts_dir, manifest_path, tmpdir):
    name = manifest["file"]
    adb_shell(args, f"mkdir -p {shlex.quote(parts_dir)}", timeout=60)
    have = remote_parts_status(args, parts_dir, manifest)
    pending = [c for c in manifest["chunks"] if c["index"] not in have]
    print(f"[resume] {len(have)}/{len(manifest['chunks'])} chunks already complete on phone, "
          f"{len(pending)} to transfer", flush=True)
    workers = max(1, args.workers)
    lock = threading.Lock()
    state = {"done_bytes": 0, "t0": time.time(), "wave": 0}

    def make_chunk(c):
        lp = os.path.join(tmpdir, part_name(name, c["index"], len(manifest["chunks"])))
        if not os.path.isfile(lp) or os.path.getsize(lp) != c["size"]:
            with open(path, "rb") as src, open(lp, "wb") as out:
                src.seek(c["offset"])
                left = c["size"]
                while left > 0:
                    b = src.read(min(1024 * 1024, left))
                    if not b:
                        raise RuntimeError("short read")
                    out.write(b)
                    left -= len(b)
        return lp

    def push_one(c):
        lp = make_chunk(c)
        rp = posixpath.join(parts_dir, part_name(name, c["index"], len(manifest["chunks"])))
        p = run_adb(args, ["push", lp, rp], timeout=7200, check=False)
        ok = (p.returncode == 0 and verify_remote_chunk(args, rp, c["sha256"]))
        if not ok:
            p = run_adb(args, ["push", lp, rp], timeout=7200, check=False)
            ok = (p.returncode == 0 and verify_remote_chunk(args, rp, c["sha256"]))
        if not ok:
            raise RuntimeError(f"adb push failed for chunk {c['index']}: {p.stderr[-500:]}")
        with lock:
            state["done_bytes"] += c["size"]
            if state["done_bytes"] % (10 * 1024 * 1024) < c["size"] or True:
                pass
        return c

    t0 = time.time()
    done_bytes = sum(manifest["chunks"][i]["size"] for i in have)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(push_one, c): c for c in pending}
        finished = 0
        for fut in as_completed(futs):
            c = fut.result()
            finished += 1
            done_bytes += c["size"]
            if finished % max(1, workers) == 0 or finished == len(pending):
                el = time.time() - t0
                print(f"[adb] {finished}/{len(pending)} chunks, {done_bytes/1e9:.2f} GB, "
                      f"{done_bytes/1e6/el:.1f} MB/s", flush=True)
    return done_bytes, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="local source file")
    ap.add_argument("dest", help="destination path on the phone")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--transport", choices=["auto", "http", "adb"], default="auto")
    ap.add_argument("--adb", default="")
    ap.add_argument("--serial", default=DEFAULT_SERIAL)
    ap.add_argument("--http-host", default="", help="PC IP reachable from the phone (default: auto)")
    ap.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT)
    ap.add_argument("--chunk-mb", type=int, default=DEFAULT_CHUNK_MB)
    ap.add_argument("--manifest", default="", help="manifest path (default: FILE.manifest.json)")
    ap.add_argument("--skip-verify", action="store_true", help="skip the final whole-file sha256 check")
    ap.add_argument("--verify-only", action="store_true", help="verify existing dest on phone and exit")
    a = ap.parse_args()
    if not os.path.isfile(a.file):
        raise SystemExit(f"missing source file: {a.file}")
    manifest, manifest_path = load_or_make_manifest(a.file, a)
    if a.verify_only:
        p = adb_shell(a, f"stat -c %s {shlex.quote(a.dest)} && sha256sum {shlex.quote(a.dest)}")
        print(p.stdout)
        return
    dest = a.dest.rstrip("/")
    parts_dir = dest + ".parts"
    # If the final file already exists with the right size and hash, skip join.
    p = adb_shell(a, f"if [ -f {shlex.quote(dest)} ]; then stat -c %s {shlex.quote(dest)}; fi", check=False)
    existing = p.stdout.strip()
    if existing == str(manifest["size"]):
        print(f"[resume] final file exists with expected size; verifying sha256 on phone ...", flush=True)
        p = adb_shell(a, f"sha256sum {shlex.quote(dest)}", timeout=max(3600, manifest["size"] // 1_000_000))
        got = p.stdout.strip().split()[0] if p.stdout.strip() else ""
        if got == manifest["sha256"]:
            print("[resume] final file already complete and verified", flush=True)
            cleanup_remote_parts(a, parts_dir)
            return
        print(f"[resume] final file hash mismatch ({got}), will rebuild from parts", flush=True)
    transport = a.transport
    if transport == "auto":
        transport = "http" if a.http_host or a.port == DEFAULT_HTTP_PORT else "adb"
    tmpdir = None
    try:
        if transport == "http":
            transferred, elapsed = transfer_http(a, a.file, dest, manifest, parts_dir, manifest_path)
        else:
            tmpdir = tempfile.mkdtemp(prefix="phone-push-")
            transferred, elapsed = transfer_adb(a, a.file, dest, manifest, parts_dir, manifest_path, tmpdir)
        if not a.skip_verify:
            join_and_verify(a, dest, parts_dir, manifest)
        cleanup_remote_parts(a, parts_dir)
        print(f"[done] {a.file} -> {dest} ({manifest['size']/1e9:.2f} GB) "
              f"in {elapsed:.1f}s = {manifest['size']/1e6/elapsed:.1f} MB/s ({transport}, workers={a.workers})", flush=True)
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
