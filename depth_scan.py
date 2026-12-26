#!/home/yqc/github/QEC/qenv/bin/python
"""depth_scan.py -- multi-depth D-VAQEM scan on WK_C180_3."""

import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.join(HERE, "results")
QEC = "/home/yqc/github/QEC"
if QEC not in sys.path:
    sys.path.insert(0, QEC)
RAW = os.path.join(_RES, "depth_scan_raw.json")
ANA = os.path.join(_RES, "depth_scan_ana.json")

CHIP, C_NS, S_NS, KS, DS, KB, SD = "WK_C180_3", 8, 8, 200, 200, 4, 42


def msg(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def jdump(p, o):
    with open(p + ".tmp", "w") as f:
        json.dump(o, f, indent=1, default=str)
    os.replace(p + ".tmp", p)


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


def gates(feats, pars):
    L=len(pars)//4
    g=[
       {"g":"h","q":[0]},{"g":"h","q":[1]},
       {"g":"rz","q":[0],"p":[float(feats[0])]},
       {"g":"rz","q":[1],"p":[float(feats[1])]}]
    for k in range(L):
        g.extend([
            {"g":"ry","q":[0],"p":[float(pars[4*k])]},
            {"g":"ry","q":[1],"p":[float(pars[4*k+1])]},
            {"g":"cx","q":[0,1]},
            {"g":"ry","q":[0],"p":[float(pars[4*k+2])]},
            {"g":"ry","q":[1],"p":[float(pars[4*k+3])]}])
    return g


def pars_for(depth):
    rng = np.random.default_rng(SD + depth * 1000)
    return rng.uniform(-np.pi, np.pi, 4 * ((depth - 7) // 6 + 1)).tolist()


# ---- pyqpanda3 / cloud --------------------------------------------------
def to_q(gates, meas):
    from pyqpanda3.core import QProg, H, X, RX, RY, RZ, CNOT
    try:    from pyqpanda3.core import measure as QM
    except: from pyqpanda3.core import Measure as QM
    p = QProg()
    for g in gates:
        n, q, ps = g["g"], g["q"], g.get("p", [])
        if n=="h": p << H(q[0])
        elif n=="x": p << X(q[0])
        elif n=="rx": p << RX(q[0], ps[0])
        elif n=="ry": p << RY(q[0], ps[0])
        elif n=="rz": p << RZ(q[0], ps[0])
        elif n=="cx": p << CNOT(q[0], q[1])
    for i, qb in enumerate(meas): p << QM(qb, i)
    return p


def sim(p, s):
    from pyqpanda3.core import CPUQVM
    q = CPUQVM()
    try: q.run(p, shots=s)
    except: q.run(p, shot=s)
    out = {}
    res = q.result().get_counts() if hasattr(q.result(),"get_counts") else q.result()
    for k, v in dict(res).items():
        k = str(k).replace(" ", ""); out[k] = out.get(k,0) + int(v)
    return out


def submit(token, chip, ents, shots, meas, tag="", ck=16, to=7200, block=None):
    import qcloud_vscr_new as q
    svc = q._make_qcloud_service(token)
    try: be = svc.backend(chip)
    except: be = svc.backend(chip_id=chip)
    opts = q._build_options(None, mapping=True)
    if opts:
        if block is not None:
            opts.set_specified_block(block)
            msg(f"block {block} (explicit)")
        else:
            try:
                bb = be.best_qubit_blocks(2)
                blks = list(bb.qubit_blocks) if bb.qubit_blocks else []
                if blks:
                    opts.set_specified_block([int(x) for x in blks[0]])
                    msg(f"block {blks[0]}")
            except:
                msg("block-auto; server chooses")
    cnts = []
    for off in range(0, len(ents), ck):
        pt = ents[off:off+ck]
        pr = [to_q(c["gates"], meas) for c in pt]
        msg(f"{tag} batch {off//ck+1}: {len(pt)}x{shots}")
        job = q._run_job(be, pr, shots, options=opts)
        q._wait_job(job, timeout=to)
        cnts.extend(q._extract_counts_list(job.result(), len(pt), shots))
    return cnts


def train_m(noisy, ideal):
    M = np.empty((KB, KB))
    for j in range(KB): M[j], _, _, _ = np.linalg.lstsq(noisy, ideal[:, j], rcond=None)
    return M


def tv(p, q):
    return 0.5 * np.sum(np.abs(np.asarray(p) - np.asarray(q)))


def keymap(raw):
    pos = {}
    for r in raw:
        if r.get("purpose")!="keymap" or not r.get("counts"): continue
        lab, key = r["label"], max(r["counts"].items(), key=lambda x: x[1])[0]
        ones = [i for i, ch in enumerate(key) if ch == "1"]
        if lab=="01" and len(ones)==1: pos["c0"]=ones[0]
        elif lab=="10" and len(ones)==1: pos["c1"]=ones[0]
    # fallback: if "01" didn't work (q0 stuck at 0), derive c0 from
    # "11" circuit: both X gates applied, so the non-c1 position is c0
    if "c0" not in pos and "c1" in pos:
        for r in raw:
            if r.get("label")=="11" and r.get("counts"):
                key = max(r["counts"].items(), key=lambda x: x[1])[0]
                others = [i for i, ch in enumerate(key)
                          if i != pos["c1"] and ch == "1"]
                if others: pos["c0"] = others[0]
                elif len(key)==2:
                    pos["c0"] = 1 - pos["c1"]  # assume standard ordering
    assert len(pos)==2, f"keymap fail: {pos}  (try --block to select working qubits)"
    msg(f"keys: c0@{pos['c0']} c1@{pos['c1']}")
    return lambda key: int(key[pos["c0"]]) + 2*int(key[pos["c1"]])


def dist(counts, dec, shots):
    d = np.zeros(KB)
    for k, v in counts.items(): d[dec(k)] += v
    return d / max(1, sum(d))


def build(depth, rng):
    pars = pars_for(depth)
    fc = rng.uniform(-np.pi, np.pi, (C_NS, 2))
    fs = rng.uniform(-np.pi, np.pi, (S_NS, 2))
    ic = np.array([exact(f, pars) for f in fc])
    iss = np.array([exact(f, pars) for f in fs])
    cs = []
    for b0, b1, lab in [(0,0,"00"),(1,0,"01"),(0,1,"10"),(1,1,"11")]:
        g = [{"g":"x","q":[0]}] if b0 else []
        if b1: g.append({"g":"x","q":[1]})
        cs.append({"depth":depth,"purpose":"keymap","label":lab,"gates":g,"ideal_probs":None})
    for i in range(C_NS):
        cs.append({"depth":depth,"purpose":"calib","row":i,
                   "features":fc[i].tolist(),"gates":gates(fc[i],pars),
                   "ideal_probs":ic[i].tolist()})
    for i in range(S_NS):
        cs.append({"depth":depth,"purpose":"science","row":i,
                   "features":fs[i].tolist(),"gates":gates(fs[i],pars),
                   "ideal_probs":iss[i].tolist()})
    return cs, pars

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sim", choices=("sim","keymap","run"))
    ap.add_argument("--depths", type=str, default="7,13,19,25,31,37")
    ap.add_argument("--shots", type=int, default=DS)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--block", type=str, default=None,
                    help="qubit pair, e.g. 106,107 (default: auto-select)")
    a = ap.parse_args()
    depths = [int(d) for d in a.depths.split(",")]
    block = [int(x) for x in a.block.split(",")] if a.block else None
    msg(f"depths: {depths}"); msg(f"mode: {a.mode}"); msg(f"block: {block}")

    rng = np.random.default_rng(SD)
    meas = [0, 1]

    all_cs, all_ps = {}, {}
    for d in depths:
        cs, ps = build(d, rng)
        all_cs[d], all_ps[d] = cs, ps
        msg(f"depth {d:3d}: {len(cs)} cir (L={len(ps)//4})")

    if a.mode == "sim":
        all_rs = {}
        for d in depths:
            all_rs[d] = []
            for c in all_cs[d]:
                sh = KS if c["purpose"]=="keymap" else a.shots
                all_rs[d].append({"purpose":c["purpose"],"row":c.get("row"),
                                  "label":c.get("label"),"shots":sh,
                                  "counts":sim(to_q(c["gates"],meas),sh)})
            msg(f"depth {d:3d}: sim done")
        meta = {"mode":"sim","backend":"local","depths":depths}

    elif a.mode in ("keymap","run"):
        if not a.confirm:
            raise SystemExit("add --confirm to spend real quota")
        fn = os.environ.get("ORIGINQ_TOKEN")
        if not fn:
            fn = open(os.path.join(QEC,".originq_token")).read().strip()
        msg(f"chip: {CHIP}, total data shots: ~{len(depths)*(C_NS+S_NS)*a.shots}")

        km = [c for c in all_cs[depths[0]] if c["purpose"]=="keymap"]
        msg("submitting keymap...")
        cnts = submit(fn, CHIP, km, KS, meas, "km", block=block)
        km_rs = [{"purpose":"keymap","label":km[i]["label"],
                  "shots":KS,"counts":cnts[i]} for i in range(len(km))]
        all_rs = {"_km": km_rs}
        jdump(RAW, {"meta":{"mode":a.mode,"depths":depths},"keymap":km_rs})
        msg(f"keymap done ({len(cnts)} results)")

        if a.mode == "keymap":
            msg("keymap-only; done")
            return 0

        for d in depths:
            msg(f"=== depth {d} ===")
            de = [c for c in all_cs[d] if c["purpose"]!="keymap"]
            cnts = submit(fn, CHIP, de, a.shots, meas, f"d{d}", block=block)
            all_rs[d] = [{"purpose":de[i]["purpose"],"row":de[i].get("row"),
                          "shots":a.shots,"counts":cnts[i]} for i in range(len(de))]
            msg(f"depth {d:3d}: {len(cnts)} results")
            jdump(RAW, {"meta":{"mode":a.mode,"depths":depths},"keymap":km_rs,
                        "depths":{str(k):v for k,v in all_rs.items() if k!="_km"}})

        meta = {"mode":a.mode,"backend":CHIP,"depths":depths,"shots":a.shots}

    dec = keymap(all_rs.get("_km") or all_rs[depths[0]][:4])
    summary = []

    for d in depths:
        rs = all_rs[d]; cs = all_cs[d]
        cn, ci, sn, si = [], [], [], []
        data_cs = [c for c in cs if c["purpose"]!="keymap"]
        for j, c in enumerate(data_cs):
            ide = np.array(c["ideal_probs"])
            di = dist(rs[j]["counts"], dec, rs[j]["shots"])
            if c["purpose"]=="calib": cn.append(di); ci.append(ide)
            else: sn.append(di); si.append(ide)

        cn, ci = np.array(cn), np.array(ci)
        sn, si = np.array(sn), np.array(si)
        tv_r = float(np.mean([tv(sn[i], si[i]) for i in range(S_NS)]))
        tv_rs = float(np.std([tv(sn[i], si[i]) for i in range(S_NS)]))

        M = train_m(cn, ci)
        sm = np.clip(sn @ M.T, 0, None)
        for i in range(S_NS):
            s = sm[i].sum()
            if s > 0: sm[i] /= s

        tv_m = float(np.mean([tv(sm[i], si[i]) for i in range(S_NS)]))
        tv_ms = float(np.std([tv(sm[i], si[i]) for i in range(S_NS)]))
        gain = tv_r / tv_m if tv_m > 1e-12 else float("inf")

        summary.append({"depth": d, "L": len(all_ps[d])//4,
                        "tv_raw": tv_r, "tv_raw_std": tv_rs,
                        "tv_mit": tv_m, "tv_mit_std": tv_ms,
                        "tv_gain": gain,
                        "result": "PASS" if gain > 1 else "NULL"})
        msg(f"depth {d:3d}: raw={tv_r:.4f} mit={tv_m:.4f} gain={gain:.4f} "
            f"[{'PASS' if gain>1 else 'NULL'}]")

    print("\nDepth  L  TV_raw    TV_mit    Gain")
    print("-" * 45)
    for s in summary:
        print(f"{s['depth']:5d}  {s['L']:1d}  {s['tv_raw']:.4f}     "
              f"{s['tv_mit']:.4f}     {s['tv_gain']:.4f}")

    jdump(ANA, {"meta": meta, "depths": depths, "summary": summary})
    msg(f"saved {ANA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
