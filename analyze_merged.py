#!/usr/bin/env python3
"""Analyze merged depth scan raw data with correct per-data-source build chains."""
import json, sys
import numpy as np

SD, KB = 42, 4

def tv(p, q):
    return 0.5 * np.sum(np.abs(np.asarray(p) - np.asarray(q)))

def train_m(noisy, ideal):
    M = np.empty((KB, KB))
    for j in range(KB):
        M[j], _, _, _ = np.linalg.lstsq(noisy, ideal[:, j], rcond=None)
    return M

def pars_for(depth):
    rng = np.random.default_rng(SD + depth * 1000)
    return rng.uniform(-np.pi, np.pi, 4 * ((depth - 7) // 6 + 1)).tolist()

def exact(feats, pars):
    f = np.asarray(feats, float); p = np.asarray(pars, float)
    sv = np.zeros(4, complex); sv[0] = 1
    def h(s, q):
        m = np.array([[1,1],[1,-1]], complex)/np.sqrt(2)
        s2 = s.reshape(2,2)
        return (m@s2).reshape(-1) if q==0 else (s2@m.T).reshape(-1)
    def rz(s, q, t):
        t/=2; d=np.diag([np.exp(-1j*t), np.exp(1j*t)])
        s2=s.reshape(2,2)
        return (d@s2).reshape(-1) if q==0 else (s2@d.T).reshape(-1)
    def ry(s, q, t):
        t/=2; c=np.cos(t); sn=np.sin(t); m=np.array([[c,-sn],[sn,c]],complex)
        s2=s.reshape(2,2)
        return (m@s2).reshape(-1) if q==0 else (s2@m.T).reshape(-1)
    sv=h(sv,0); sv=h(sv,1); sv=rz(sv,0,f[0]); sv=rz(sv,1,f[1])
    for k in range(len(p)//4):
        sv=ry(sv,0,p[4*k]); sv=ry(sv,1,p[4*k+1])
        sv=sv.reshape(2,2); sv[1]=np.roll(sv[1],1); sv=sv.reshape(-1)
        sv=ry(sv,0,p[4*k+2]); sv=ry(sv,1,p[4*k+3])
    return np.abs(sv)**2

def build_one_depth(rng, depth):
    """Build circuits for one depth, using the given rng (advances its state)."""
    C_NS, S_NS = 8, 8
    pars = pars_for(depth)
    fc = rng.uniform(-np.pi, np.pi, (C_NS, 2))
    fs = rng.uniform(-np.pi, np.pi, (S_NS, 2))
    ic = np.array([exact(f, pars) for f in fc])
    iss = np.array([exact(f, pars) for f in fs])
    return {"calib": ic, "science": iss, "pars": pars}

def build_circuits(depth_info):
    """Build circuits for all depths, respecting the exact build chains used during data collection.
    
    depth_info: list of (depth, source_tag) tuples.
    source_tag determines the build chain:
      - "backup" means collected as part of [7,13] run (shared RNG)
      - "solo19" means collected as solo [19] run (fresh RNG)
      - "batch25" means collected as part of [25,31,37] run (shared RNG)
    """
    all_circs = {}

    # Backup chain: depths 7 and 13 share one RNG (7 first, then 13)
    if any(t == "backup" for _, t in depth_info):
        rng = np.random.default_rng(SD)
        backup_depths = sorted([d for d, t in depth_info if t == "backup"])
        for d in backup_depths:
            all_circs[d] = build_one_depth(rng, d)

    # Solo depth 19: fresh RNG
    if any(t == "solo19" for _, t in depth_info):
        rng = np.random.default_rng(SD)
        for d, t in depth_info:
            if t == "solo19":
                all_circs[d] = build_one_depth(rng, d)

    # batch25: depth 25 collected as 1st in a [25,31,37] run (killed after d25)
    if any(t == "batch25" for _, t in depth_info):
        rng = np.random.default_rng(SD)
        for d, t in depth_info:
            if t == "batch25":
                all_circs[d] = build_one_depth(rng, d)

    # batch3137: depths 31,37 collected in a separate [31,37] run (31 first, then 37)
    if any(t == "batch3137" for _, t in depth_info):
        rng = np.random.default_rng(SD)
        batch3137_depths = sorted([d for d, t in depth_info if t == "batch3137"])
        for d in batch3137_depths:
            all_circs[d] = build_one_depth(rng, d)

    return all_circs

def keymap_decoder(raw_km):
    pos = {}
    for r in raw_km:
        if r.get("counts"):
            key = max(r["counts"].items(), key=lambda x: x[1])[0]
            if r["label"] == "01":
                pos["c1"] = key.index("1")
            elif r["label"] == "10":
                pos["c0"] = key.index("1")
    if "c0" not in pos and "c1" in pos:
        for r in raw_km:
            if r.get("label")=="11" and r.get("counts"):
                key = max(r["counts"].items(), key=lambda x: x[1])[0]
                others = [i for i, ch in enumerate(key) if i != pos["c1"] and ch == "1"]
                if others: pos["c0"] = others[0]
                elif len(key)==2: pos["c0"] = 1 - pos["c1"]
    assert len(pos)==2, f"keymap fail: {pos}"
    print(f"decoder: c0@{pos['c0']} c1@{pos['c1']}")
    return lambda key: int(key[pos["c0"]]) + 2*int(key[pos["c1"]])

def dist(counts, dec, shots):
    d = np.zeros(KB)
    for k, v in counts.items():
        d[dec(k)] += v
    return d / max(1, sum(d))

# ---- main -------------------------------------------------------------
if __name__ == "__main__":
    raw_path = sys.argv[1] if len(sys.argv)>1 else "results/depth_scan_raw.json"
    out_path = sys.argv[2] if len(sys.argv)>2 else "results/depth_scan_ana.json"

    raw = json.load(open(raw_path))
    if "depths" in raw:
        depth_keys = sorted(raw["depths"].keys(), key=int)
        depths = [int(d) for d in depth_keys]
    else:
        depths = raw.get("meta",{}).get("depths", [])
    print(f"depths in raw: {depths}")

    km_rs = raw.get("keymap", [])
    dec = keymap_decoder(km_rs)

    # Determine source tags for each depth based on merge metadata
    merge_note = raw.get("meta",{}).get("merge_note", "")
    # Tag each depth by source:
    depth_tags = {}
    for d in depths:
        if d in [7, 13]:
            depth_tags[d] = "backup"     # collected in [7,13] run (sequential)
        elif d == 19:
            depth_tags[d] = "solo19"     # collected in solo [19] run (fresh RNG)
        elif d == 25:
            depth_tags[d] = "batch25"    # collected as 1st in [25,31,37] run (killed after d25)
        elif d in [31, 37]:
            depth_tags[d] = "batch3137"  # collected in [31,37] run (sequential, fresh RNG)
    print(f"depth tags: {depth_tags}")

    depth_info = [(d, depth_tags[d]) for d in depths]
    all_circs = build_circuits(depth_info)

    summary = []

    for d in depths:
        rs_list = raw["depths"][str(d)]
        data_rs = [r for r in rs_list if r.get("purpose") != "keymap"]
        print(f"depth {d}: {len(data_rs)} data results")

        cn, ci, sn, si = [], [], [], []
        for r in data_rs:
            if r["purpose"] == "calib":
                idx = r["row"]
                cn.append(dist(r["counts"], dec, r["shots"]))
                ci.append(all_circs[d]["calib"][idx])
            elif r["purpose"] == "science":
                idx = r["row"]
                sn.append(dist(r["counts"], dec, r["shots"]))
                si.append(all_circs[d]["science"][idx])

        cn, ci = np.array(cn), np.array(ci)
        sn, si = np.array(sn), np.array(si)
        tv_r = float(np.mean([tv(sn[i], si[i]) for i in range(len(sn))]))
        tv_rs = float(np.std([tv(sn[i], si[i]) for i in range(len(sn))]))

        M = train_m(cn, ci)
        sm = np.clip(sn @ M.T, 0, None)
        for i in range(len(sm)):
            s = sm[i].sum()
            if s > 0: sm[i] /= s

        tv_m = float(np.mean([tv(sm[i], si[i]) for i in range(len(sm))]))
        tv_ms = float(np.std([tv(sm[i], si[i]) for i in range(len(sm))]))
        gain = tv_r / tv_m if tv_m > 1e-12 else float("inf")

        L = len(all_circs[d]["pars"]) // 4
        summary.append({"depth": d, "L": L,
                        "tv_raw": tv_r, "tv_raw_std": tv_rs,
                        "tv_mit": tv_m, "tv_mit_std": tv_ms,
                        "tv_gain": gain,
                        "result": "PASS" if gain > 1 else "NULL"})
        print(f"depth {d:3d} (L={L}): raw={tv_r:.4f} mit={tv_m:.4f} gain={gain:.4f} "
              f"[{'PASS' if gain>1 else 'NULL'}]")

    print("\nDepth  L  TV_raw    TV_mit    Gain")
    print("-" * 45)
    for s in summary:
        print(f"{s['depth']:5d}  {s['L']:1d}  {s['tv_raw']:.4f}     "
              f"{s['tv_mit']:.4f}     {s['tv_gain']:.4f}")

    meta = {"mode": "analyze_merged", "backend": "WK_C180_3",
            "depths": depths, "raw_source": raw_path}
    def jdump(p, o):
        with open(p, "w") as f:
            json.dump(o, f, indent=2, default=str)
    jdump(out_path, {"meta": meta, "depths": depths, "summary": summary})
    print(f"\nsaved {out_path}")
