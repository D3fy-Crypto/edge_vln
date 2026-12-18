#!/usr/bin/env python3
"""Replay the on-board measurement set (manifest.json) against a /eval_vln server.

One server process, all episodes in sequence; step 0 of each episode sends reset=true
plus that episode's instruction, taken verbatim from manifest.json (same bytes for every arm).
Standard library only (runs on the robot's python3.8).

The "json" payload is sent twice on purpose, as a form field and as a file part: the PyTorch server reads the
first and the llama.cpp driver reads the second.

CSV: episode,step,t_send,t_recv,seconds,response   (t_* = time.time(), wall clock,
same clock as tegrastats/power_logger, so power traces can be aligned to steps).
"""
import argparse, json, os, time, uuid, urllib.request


def multipart(parts):
    b = uuid.uuid4().hex
    body = bytearray()
    for name, filename, ctype, data in parts:
        disp = 'form-data; name="%s"' % name
        if filename:
            disp += '; filename="%s"' % filename
        body += ("--%s\r\nContent-Disposition: %s\r\n" % (b, disp)).encode()
        if ctype:
            body += ("Content-Type: %s\r\n" % ctype).encode()
        body += b"\r\n" + data + b"\r\n"
    body += ("--%s--\r\n" % b).encode()
    return bytes(body), "multipart/form-data; boundary=" + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out_csv")
    ap.add_argument("url")
    ap.add_argument("--episodes", default="", help="comma list of episode dirs (default: all, manifest order)")
    ap.add_argument("--depth", action="store_true", help="also send NNNN.depth sidecar (llama.cpp driver arms)")
    ap.add_argument("--gap", type=float, default=10.0, help="idle seconds between episodes")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: cut every episode to N steps")
    a = ap.parse_args()

    man = json.load(open(os.path.join(a.dataset, "manifest.json")))
    eps = man["episodes"]
    if a.episodes:
        want = a.episodes.split(",")
        eps = [e for w in want for e in eps if e["dir"] == w]
        assert len(eps) == len(want), "unknown episode in --episodes"
    for ep in eps:
        # the driver's JSON reader is a plain string scan: keep instructions free of
        # anything that would need escaping, so both runtimes receive identical text
        t = ep["instruction"]
        assert t and t.isascii() and '"' not in t and "\\" not in t and "\n" not in t, ep["dir"]

    out = open(a.out_csv, "w", buffering=1)
    out.write("episode,step,t_send,t_recv,seconds,response\n")
    for k, ep in enumerate(eps):
        d = os.path.join(a.dataset, ep["dir"])
        n = ep["steps"] if not a.max_steps else min(ep["steps"], a.max_steps)
        instr = ep["instruction"]
        for s in range(n):
            png = open(os.path.join(d, "%04d.png" % s), "rb").read()
            js = json.dumps({"reset": s == 0, "instruction": instr}).encode()
            parts = [("image", "%04d.png" % s, "image/png", png),
                     ("json", None, None, js),
                     ("json", "payload.json", "application/json", js)]
            if a.depth:
                parts.append(("depth", "%04d.depth" % s, "application/octet-stream",
                              open(os.path.join(d, "%04d.depth" % s), "rb").read()))
            body, ctype = multipart(parts)
            req = urllib.request.Request(a.url, data=body, headers={"Content-Type": ctype})
            t0 = time.time()
            resp = urllib.request.urlopen(req, timeout=a.timeout).read().decode().strip()
            t1 = time.time()
            out.write("%s,%d,%.4f,%.4f,%.4f,%s\n" % (ep["dir"], s, t0, t1, t1 - t0, resp.replace(",", " ")))
        print("[replay] %s done: %d steps" % (ep["dir"], n), flush=True)
        if k + 1 < len(eps):
            time.sleep(a.gap)
    print("[replay] all done -> %s" % a.out_csv, flush=True)


if __name__ == "__main__":
    main()
