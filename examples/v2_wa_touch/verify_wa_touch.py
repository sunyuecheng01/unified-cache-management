"""Black-box vLLM V2 check. Use only a dedicated, idle test server and fresh POSIX root."""

import argparse
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# FULL_DECODE_ONLY without speculation reserves two tokens for recomputation.
SUFFIX_LEN = 2


def check(condition, message):
    if not condition:
        raise SystemExit("CHECK FAILED - " + message)


def post(args, path, payload):
    headers = {"Content-Type": "application/json"}
    if os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = Request(args.url.rstrip("/") + path, json.dumps(payload).encode(), headers)
    try:
        with urlopen(req, timeout=300) as response:
            return response.read()
    except HTTPError as exc:
        raise SystemExit(f"{path} HTTP {exc.code} {exc.read()[:512]!r}") from exc


def send(args, n, seed=False):
    # Deliberately diverge from the seed immediately after the matched boundary.
    ids = [1000 + (i * 37 + i // 31) % 9000 for i in range(n * args.chunk)]
    ids.extend([111 if seed else 222] * SUFFIX_LEN)
    result = json.loads(
        post(
            args,
            "/v1/completions",
            dict(
                model=args.model,
                prompt=ids,
                add_special_tokens=False,
                temperature=0,
                max_tokens=8,
                seed=42,
                return_token_ids=True,
            ),
        )
    )
    count = result["usage"]["prompt_tokens"]
    check(count == len(ids), f"unexpected prompt length {count}, wanted {len(ids)}")
    choice = result["choices"][0]
    tokens = choice.get("token_ids")
    check(tokens, "missing completion token IDs. Check vLLM return_token_ids support")
    print(f"prompt={count} completion={tokens}", flush=True)
    return tokens


def snapshot(root):
    files = {}
    for p in root.glob("*/*"):
        if p.parent.name == ".active" or not re.fullmatch("[0-9a-f]{32}", p.name):
            continue
        st = p.stat()
        files[bytes.fromhex(p.name)] = (st.st_ino, st.st_size, st.st_mtime_ns)
    return files


def wait_for_dump(args):
    deadline = time.monotonic() + args.timeout
    while True:
        files = snapshot(args.root)
        hashes = {k[:13] for k in files}
        suffixes = {k[13:] for k in files}
        groups = {s[0] for s in suffixes}
        if (
            len(hashes) == 4
            and groups == args.fa | args.wa
            and len(files) == 4 * len(suffixes)
        ):
            time.sleep(2)
            if snapshot(args.root) == files:
                print(
                    "DUMP OK - four complete boundaries, shard suffixes",
                    sorted(s.hex() for s in suffixes),
                    flush=True,
                )
                return files
        if time.monotonic() >= deadline:
            counts = {g: len({k[:13] for k in files if k[13] == g}) for g in groups}
            raise SystemExit(
                f"Dump incomplete or unexpected groups. Boundaries per group {counts}. "
                "Check WA policy, chunk size, offload and the isolated root."
            )
        time.sleep(0.5)


def verify_mtime(args, original, previous, n, repeat):
    deadline = time.monotonic() + args.timeout
    while True:
        now = snapshot(args.root)
        check(now.keys() == original.keys(), "files added or removed during probe")
        check(
            all(now[k][:2] == v[:2] for k, v in original.items()),
            "file replaced or resized",
        )
        changed = {k for k, v in original.items() if now[k][2] > v[2]}
        seen = {k[:13] for k in changed if k[13] in args.fa}
        new = seen - set(previous)
        end = previous[-1] if repeat else next(iter(new), None)
        want = {
            k
            for k in original
            if (k[13] in args.fa and k[:13] in seen)
            or (k[13] in args.wa and k[:13] == end)
        }
        if len(seen) == n and set(previous) <= seen and changed == want:
            time.sleep(1)
            if snapshot(args.root) == now:
                print(f"MTIME OK - FA 1..{n}, WA {n} only, {len(changed)} files")
                return previous if repeat else previous + [end]
        if time.monotonic() >= deadline:
            raise SystemExit(
                f"Unexpected mtime changes at boundary {n}. "
                f"FA boundaries={len(seen)}, changed={[k.hex() for k in changed]}"
            )
        time.sleep(0.25)


def verify_log(args, offset, n, repeat):
    deadline = time.monotonic() + 8
    while True:
        with args.log.open("rb") as f:
            f.seek(offset)
            rows = re.findall(
                rb"matched: total_tokens=(\d+), hbm_hit_tokens=(\d+), external_hit_tokens=(\d+)",
                f.read(),
            )
        if rows or time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    expected = (
        n * args.chunk + SUFFIX_LEN,
        n * args.chunk if repeat else 0,
        0 if repeat else n * args.chunk,
    )
    actual = [tuple(map(int, r)) for r in rows]
    check(actual == [expected], f"expected total/HBM/external {expected}, got {actual}")
    print("MATCH OK - total/HBM/external", expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="dsv4")
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("/workspace/wa-touch-cache"),
        help="fresh single storage_backends directory",
    )
    p.add_argument("--fa", type=int, nargs="+", help="all persistent FA group IDs")
    p.add_argument("--wa", type=int, nargs="+", help="all persistent WA group IDs")
    p.add_argument(
        "--log", type=Path, help="live scheduler INFO log, one line per match"
    )
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument(
        "--reset-hbm",
        action="store_true",
        help="allow reset_prefix_cache on the test service",
    )
    p.add_argument(
        "--repeat-hbm",
        action="store_true",
        help="also check an immediate HBM-only repeat",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--baseline-out", type=Path, help="reference run on a server without UCM"
    )
    g.add_argument(
        "--baseline",
        type=Path,
        help="compare all four completions with a reference run",
    )
    args = p.parse_args()
    check(
        args.chunk > SUFFIX_LEN + 8,
        "chunk size must exceed the suffix and completion length",
    )
    if args.baseline_out:
        check(not args.baseline_out.exists(), "choose a new baseline output file")
        results = [send(args, n) for n in range(1, 5)]
        with args.baseline_out.open("x") as f:
            json.dump(dict(model=args.model, chunk=args.chunk, results=results), f)
        return
    check(
        args.reset_hbm and args.fa and args.wa and args.root and args.root.is_dir(),
        "test needs --reset-hbm --root DIR --fa IDs --wa IDs",
    )
    check(not args.log or args.log.is_file(), "scheduler log missing")
    check(not args.repeat_hbm or args.log, "HBM validation needs --log")
    args.fa, args.wa = set(args.fa), set(args.wa)
    check(args.fa.isdisjoint(args.wa), "group IDs overlap")
    check(not snapshot(args.root), "choose a fresh, isolated POSIX test directory")
    baseline = None
    if args.baseline:
        ref = json.loads(args.baseline.read_text())
        check(
            ref["model"] == args.model and ref["chunk"] == args.chunk,
            "model or chunk size differs from the reference run",
        )
        baseline = ref["results"]
        check(len(baseline) == 4, "incomplete reference")
    print("Seeding four chunks. Check that the prefill budget covers the full request.")
    send(args, 4, seed=True)
    wait_for_dump(args)
    previous = []
    for n, repeat in [(1, False), (2, False), (3, False), (4, False)] + (
        [(4, True)] if args.repeat_hbm else []
    ):
        if not repeat:
            post(args, "/reset_prefix_cache", {})
        time.sleep(2)
        original = snapshot(args.root)
        offset = args.log.stat().st_size if args.log else None
        tokens = send(args, n)
        if args.log:
            verify_log(args, offset, n, repeat)
        previous = verify_mtime(args, original, previous, n, repeat)
        if baseline is not None:
            check(
                tokens == baseline[n - 1],
                f"output differs at {n} chunks. Inspect numerical drift and WA restoration.",
            )
    print(
        "Finished. Log checked:",
        bool(args.log),
        "baseline compared:",
        baseline is not None,
        "HBM-only checked:",
        args.repeat_hbm,
    )


if __name__ == "__main__":
    main()
