import json, sys, glob, os
def stats(run_dir):
    ttfs, err, capped, n = [], 0, 0, 0
    for line in open(os.path.join(run_dir, "results.jsonl")):
        r = json.loads(line); n += 1
        got = None
        for t in r.get("turns", []):
            for e in t.get("expectations", []):
                if e.get("matched") and "stt-benchmark-result" in e["matched"]:
                    got = json.loads(e["matched"])
        if got is None or got.get("error") or got.get("ttfb_seconds") is None: err += 1; continue
        if got.get("capped"): capped += 1
        ttfs.append(got["ttfb_seconds"] * 1000)
    ttfs.sort()
    q = lambda p: ttfs[min(len(ttfs) - 1, int(p * len(ttfs)))] if ttfs else float("nan")
    return n, err, capped, q(.5), q(.9), q(.95), q(.99), (sum(ttfs) / len(ttfs) if ttfs else float("nan"))
if __name__ == "__main__":
    n, err, capped, p50, p90, p95, p99, mean = stats(sys.argv[1])
    print(f"samples {n}  errors {err}  capped {capped} | TTFS ms  median {p50:.0f}  p90 {p90:.0f}  p95 {p95:.0f}  p99 {p99:.0f}  mean {mean:.0f}")
