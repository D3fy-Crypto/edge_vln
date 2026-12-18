#!/usr/bin/env python3
"""Per-arm summary for the on-board re-measurement.

usage: summarize.py <arm_dir> [--idle <idle_dir>] [--manifest <manifest.json>]

Reads, from <arm_dir>:
  latency.csv     episode,step,t_send,t_recv,seconds,response   (replay.py)
  volt.csv        t,mV,mA,mW      10 Hz, wall clock             (power_logger.py)   [power source]
  tegrastats.log  10 Hz, second-resolution timestamps           [RAM, tj; power fallback]
  rss.csv         driver RSS                                    (rss_logger.py)
  driver.err      [serve] reset / [prune] / [prune-rand] / [timing] / [istep N] gen=   (llama.cpp arms)
  rank.csv        head calls (head arms)
Writes <arm_dir>/summary.json and prints markdown rows for F1, F2, F3, F4.

Definitions:
  P_active = mean of power samples > 8 W inside the episode interval
  P_all    = mean of all power samples inside the episode interval
  dP       = P_active - P_idle           (idle = mean VDD_IN of --idle dir)
  E/step   = P_active * t/step           (table value)
  E_int    = integral of P dt over the episode / steps   (cross-check only)
"""
import argparse, csv, json, os, re, sys, time
from statistics import mean, median

NUM_FRAMES = 32
ACTIVE_W = 8.0


def read_latency(p):
    eps = {}
    for r in csv.DictReader(open(p)):
        eps.setdefault(r["episode"], []).append(
            dict(step=int(r["step"]), t0=float(r["t_send"]), t1=float(r["t_recv"]), s=float(r["seconds"])))
    return eps


def read_volt(p):
    out = []
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            try:
                t, mw = float(r["t"]), float(r["mW"])
            except ValueError:
                continue
            if mw > 0:
                out.append((t, mw / 1000.0))
    return out


TEG = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d) RAM (\d+)/\d+MB.*?tj@([\d.]+)C.*?VDD_IN (\d+)mW")


def read_teg(p):
    """-> [(t, ram_mb, tj, W)]; lines sharing one second are spread evenly inside it."""
    rows = []
    if not os.path.exists(p):
        return rows
    for line in open(p, errors="replace"):
        m = TEG.match(line)
        if m:
            t = time.mktime(time.strptime(m.group(1), "%m-%d-%Y %H:%M:%S"))
            rows.append([t, int(m.group(2)), float(m.group(3)), int(m.group(4)) / 1000.0])
    i = 0
    while i < len(rows):
        j = i
        while j < len(rows) and rows[j][0] == rows[i][0]:
            j += 1
        for k in range(i, j):
            rows[k][0] += (k - i) / float(j - i)
        i = j
    return rows


def window(samples, a, b):
    return [x for x in samples if a <= x[0] <= b]


def integral(pts):
    return sum((pts[i + 1][0] - pts[i][0]) * (pts[i + 1][1] + pts[i][1]) / 2 for i in range(len(pts) - 1))


def server_instr_ok(p, man):
    """PyTorch Flask server: the prompt line carries the episode instruction.
    Returns {episode dir: True/False} -- the driver.err check has no counterpart there."""
    if not os.path.exists(p):
        return {}
    seen = re.findall(r"Your task is to (.*?)\n", open(p, errors="replace").read())
    return {k: any(x.startswith(v["instruction"]) for x in seen) for k, v in man.items()}


def split_driver(p):
    """driver.err -> one block of lines per episode (split at '[serve] reset')."""
    blocks, cur = [], None
    if not os.path.exists(p):
        return blocks
    for line in open(p, errors="replace"):
        if line.startswith("[serve] reset"):
            cur = dict(instr=re.search(r'instruction="(.*)"\s*$', line).group(1), prune=[], timing=[], gens=0)
            blocks.append(cur)
        elif cur is None:
            continue
        elif line.startswith("[prune]") or line.startswith("[prune-rand]"):
            m = re.search(r"step=(\d+) frames=(\d+) tokens (\d+)->(\d+)", line)
            if m:
                cur["prune"].append(dict(kind=line.split("]")[0][1:], step=int(m.group(1)),
                                         before=int(m.group(3)), after=int(m.group(4))))
        elif line.startswith("[timing]"):
            m = re.search(r"step=(\d+) frames_encoded=(\d+) tokens=(\d+) encode=([\d.]+)s prefill=([\d.]+)s", line)
            if m:
                cur["timing"].append(dict(step=int(m.group(1)), frames_encoded=int(m.group(2)),
                                          tokens=int(m.group(3)), encode=float(m.group(4)), prefill=float(m.group(5))))
        elif line.startswith("[istep "):
            cur["gens"] += 1
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm_dir")
    ap.add_argument("--idle", default="")
    ap.add_argument("--manifest", default="")
    a = ap.parse_args()
    d = a.arm_dir.rstrip("/")
    arm = os.path.basename(d)
    eps = read_latency(os.path.join(d, "latency.csv"))
    volt = read_volt(os.path.join(d, "volt.csv"))
    teg = read_teg(os.path.join(d, "tegrastats.log"))
    power = volt if volt else [(r[0], r[3]) for r in teg]
    psrc = "volt.csv" if volt else ("tegrastats" if teg else "none")
    blocks = split_driver(os.path.join(d, "driver.err"))
    man = {e["dir"]: e for e in json.load(open(a.manifest))["episodes"]} if a.manifest else {}
    srv = server_instr_ok(os.path.join(d, "server.log"), man) if not blocks else {}
    p_idle = None
    if a.idle:
        it = read_teg(os.path.join(a.idle, "tegrastats.log"))
        p_idle = mean(r[3] for r in it) if it else None
    rss = []
    rp = os.path.join(d, "rss.csv")
    if os.path.exists(rp):
        for r in csv.DictReader(open(rp)):
            try:
                rss.append(float(r["driver_rss_mb"]))
            except (ValueError, KeyError):
                pass
    rank_calls = max(0, sum(1 for _ in open(os.path.join(d, "rank.csv"))) - 1) if os.path.exists(os.path.join(d, "rank.csv")) else None

    warn, out = [], dict(arm=arm, power_source=psrc, p_idle=p_idle, rank_calls=rank_calls,
                         driver_rss_peak_mb=max(rss) if rss else None, episodes=[])
    if blocks and len(blocks) != len(eps):
        warn.append("resets in driver.err (%d) != episodes in latency.csv (%d)" % (len(blocks), len(eps)))
    for k, (name, rows) in enumerate(eps.items()):
        n = len(rows)
        lat = [r["s"] for r in rows]
        t0, t1 = rows[0]["t0"], rows[-1]["t1"]
        b = blocks[k] if k < len(blocks) else None
        med = median(lat)
        # a generation step is one that is not a queued-action pop
        gens = b["gens"] if b and b["gens"] else sum(1 for x in lat if x > max(0.2, 5 * med))
        # The context is cleared at step 32k, but the stall (memory re-injection + generation)
        # lands on the next generation step, which is 32k..32k+3 depending on the action-queue
        # phase. Take the slowest step of that window.
        bsteps = []
        for k in range(1, n // NUM_FRAMES + 1):
            w = [r for r in rows if NUM_FRAMES * k <= r["step"] < NUM_FRAMES * k + 4]
            if w:
                bsteps.append(max(w, key=lambda r: r["s"]))
        e = dict(ep=name, steps=n, gens=gens, n_boundaries=len(bsteps), t_total=sum(lat), t_step=sum(lat) / n,
                 t_gen=sum(lat) / gens if gens else None, lat_median=med, first_step=lat[0],
                 boundaries=[dict(step=r["step"], t_start=r["t0"], stall=r["s"]) for r in bsteps])
        if man and name in man and n != man[name]["steps"]:
            warn.append("%s: %d steps, manifest says %d" % (name, n, man[name]["steps"]))
        if n >= 16 and (gens > 0.6 * n or med > 0.5 * e["t_step"]):
            warn.append("%s: gens=%d of %d steps, median %.3f vs mean %.3f -> looks like generate-every-step"
                        % (name, gens, n, med, e["t_step"]))
        if not b and name in srv:
            e["instruction_seen"] = srv[name]
            if not srv[name]:
                warn.append("%s: the PyTorch server never printed the manifest instruction" % name)
        if b:
            e["instruction_seen"] = b["instr"]
            if man and name in man and b["instr"] != man[name]["instruction"]:
                warn.append("%s: instruction seen by the driver differs from manifest" % name)
            e["prune"] = b["prune"]
            for x in e["boundaries"]:
                k = x["step"] // NUM_FRAMES
                tm = [t for t in b["timing"] if NUM_FRAMES * k <= t["step"] < NUM_FRAMES * k + 4]
                if tm:
                    x.update(encode=tm[0]["encode"], prefill=tm[0]["prefill"],
                             frames_encoded=tm[0]["frames_encoded"], tokens=tm[0]["tokens"])
            tb = sum(p["before"] for p in b["prune"] if p["kind"] == "prune")
            ta = sum(p["after"] for p in b["prune"] if p["kind"] == "prune")
            tr = [p["after"] for p in b["prune"] if p["kind"] == "prune-rand"]
            e["mem_tokens_before"] = tb or None
            e["mem_tokens_after"] = (sum(tr) if tr else ta) if tb else None
            e["boundary_frames_encoded"] = sum(t["frames_encoded"] for t in b["timing"]) if b["timing"] else None
        pw = window(power, t0, t1)
        if pw:
            act = [w for _, w in pw if w > ACTIVE_W]
            e["p_all"] = mean(w for _, w in pw)
            e["p_active"] = mean(act) if act else None
            e["e_int_per_step"] = integral(pw) / n
            if e["p_active"] is not None:
                e["e_step"] = e["p_active"] * e["t_step"]
                e["e_total"] = e["p_active"] * e["t_total"]
                e["dP"] = e["p_active"] - p_idle if p_idle is not None else None
            for x in e["boundaries"]:
                bw = window(power, x["t_start"], x["t_start"] + x["stall"])
                if bw:
                    x["p_mean"] = mean(w for _, w in bw)
                    x["energy"] = integral(bw)
        else:
            warn.append("%s: no power samples inside the episode interval" % name)
        tw = window(teg, t0, t1)
        if tw:
            e["ram_peak_mb"] = max(r[1] for r in tw)
            e["tj_mean"] = mean(r[2] for r in tw)
            e["tj_max"] = max(r[2] for r in tw)
        out["episodes"].append(e)
    if rank_calls == 0:
        warn.append("rank.csv has 0 calls -> head arm invalid (check --goalrank-layer / --goalrank-instr)")
    out["warnings"] = warn
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)

    def f(v, nd=3):
        return "" if v is None else (("%." + str(nd) + "f") % v if isinstance(v, float) else str(v))

    E = out["episodes"]
    print("### %s   (power: %s, idle: %s W)" % (arm, psrc, f(p_idle)))
    print("\nF1 | arm | ep | steps | gen | boundaries | t_total | t/step | t/gen | median | mem tok before->after | cut % | boundary enc frames | rank calls |")
    for e in E:
        tb, ta = e.get("mem_tokens_before"), e.get("mem_tokens_after")
        cut = 100.0 * (tb - ta) / tb if tb else None
        print("| %s | %s | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            arm, e["ep"], e["steps"], e["gens"], e["n_boundaries"], f(e["t_total"], 2), f(e["t_step"], 4),
            f(e["t_gen"]), f(e["lat_median"], 4), ("%d->%d" % (tb, ta)) if tb else "", f(cut, 1),
            f(e.get("boundary_frames_encoded")), f(rank_calls)))
    print("\nF2 | arm | ep | P_active | P_all | dP | E/step | E_total | E_int/step (check) | peak RAM MB | tj mean/max |")
    for e in E:
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s |" % (
            arm, e["ep"], f(e.get("p_active")), f(e.get("p_all")), f(e.get("dP")), f(e.get("e_step")),
            f(e.get("e_total"), 1), f(e.get("e_int_per_step")), f(e.get("ram_peak_mb")),
            f(e.get("tj_mean"), 1), f(e.get("tj_max"), 1)))
    print("\nF3 | arm | ep | step | t_start (wall) | stall s | encode s | prefill s | frames encoded | P mean W | energy J |")
    for e in E:
        for x in e["boundaries"]:
            print("| %s | %s | %d | %.3f | %s | %s | %s | %s | %s | %s |" % (
                arm, e["ep"], x["step"], x["t_start"], f(x["stall"]), f(x.get("encode")), f(x.get("prefill")),
                f(x.get("frames_encoded")), f(x.get("p_mean")), f(x.get("energy"), 1)))
    if E:
        tot = sum(e["steps"] for e in E)
        ts = [e["t_step"] for e in E]
        print("\nARM  steps=%d  boundaries=%d  t/step mean %.4f (min %.4f - max %.4f)" % (
            tot, sum(e["n_boundaries"] for e in E), mean(ts), min(ts), max(ts)))
        for key, lab in (("p_active", "P_active W"), ("e_step", "E/step J"), ("ram_peak_mb", "peak RAM MB")):
            v = [e[key] for e in E if e.get(key) is not None]
            if v:
                print("ARM  %s mean %.3f (min %.3f - max %.3f)" % (lab, mean(v), min(v), max(v)))
        st = [x["stall"] for e in E for x in e["boundaries"]]
        if st:
            print("ARM  boundary stall mean %.3f (min %.3f - max %.3f), n=%d" % (mean(st), min(st), max(st), len(st)))
    for w in warn:
        print("[!!] " + w)
    return 1 if warn else 0


if __name__ == "__main__":
    sys.exit(main())
