"""논문 v2용 통일 집계: 조건 A(10/18/34, 기본 배율) · B(BN) · C(ViT-LN) · D(ViT-LN γβ 제거)
모든 조건에서 같은 기준: 전체 학습률 격자의 모든 런."""
import glob, json, itertools, statistics as st
from collections import defaultdict
import os as _os
MAIN = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "results", "v100")  # V100 결과만 (11-14 기준 집계)

def load(pat):
    seen, rows = set(), []
    for f in sorted(glob.glob(f"{MAIN}/{pat}")):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            if "error" in r or r["key"] in seen: continue
            seen.add(r["key"]); rows.append(r)
    return rows

res, noaff = load("results*.jsonl"), load("noaff_gpu*.jsonl")
dup = sum(1 for f in glob.glob(f"{MAIN}/results*.jsonl") for l in open(f) if l.strip()) - len(res)
print("results dedup removed", dup)

def cond(name):
    if name.startswith("A"):
        blk = {"A10": "1,1,1,1", "A18": "2,2,2,2", "A34": "3,4,6,3"}[name]
        return [r for r in res if r["cfg"]["arch"] == "resnet18" and r["cfg"]["norm"] == "none"
                and r["cfg"]["blocks"] == blk and not (r["cfg"].get("res_scale") or 0)]
    if name == "B": return [r for r in res if r["cfg"]["norm"] == "bn"]
    if name == "C": return [r for r in res if r["cfg"]["arch"] == "vitlite" and not r["cfg"]["strip_norm_affine"]]
    if name == "D": return noaff

def mw_p(on, off):
    """양측 정확 순위 검정. 발산 = -inf (꼴찌, 동점 처리)."""
    allv = on + off; n = len(on)
    order = sorted(allv)
    def rank(v):
        idx = [i for i, x in enumerate(order) if x == v]
        return sum(idx) / len(idx) + 1
    ranks = [rank(v) for v in allv]
    obs = sum(ranks[:n]); mu = n * (len(allv) + 1) / 2
    cnt = tot = 0
    for c in itertools.combinations(range(len(allv)), n):
        s = sum(ranks[i] for i in c); tot += 1
        if abs(s - mu) >= abs(obs - mu) - 1e-9: cnt += 1
    return cnt / tot

for name in ["A10", "A18", "A34", "B", "C", "D"]:
    rows = cond(name)
    g = defaultdict(list)
    for r in rows: g[(r["cfg"]["lr"], r["cfg"]["bias"])].append(r)
    lrs = sorted({k[0] for k in g})
    print(f"\n== {name}  runs {len(rows)}  lrs {lrs}")
    for b in (True, False):
        rr = [r for r in rows if r["cfg"]["bias"] == b]
        surv = sum(not r["diverged"] for r in rr)
        sp_all = st.mean(r["loss_spikes"] for r in rr)
        sp_ok = st.mean(r["loss_spikes"] for r in rr if not r["diverged"])
        print(f"  bias={'on ' if b else 'off'} n={len(rr)} surv={surv} spikes/run all={sp_all:.2f} survivors={sp_ok:.2f}")
    print("  lr | n on/off | div on/off | acc on | acc off | diff | p | sd on | sd off")
    for lr in lrs:
        on, off = g[(lr, True)], g[(lr, False)]
        a_on = [r["test_acc"] for r in on if not r["diverged"]]
        a_off = [r["test_acc"] for r in off if not r["diverged"]]
        v_on = [-1e9 if r["diverged"] else r["test_acc"] for r in on]
        v_off = [-1e9 if r["diverged"] else r["test_acc"] for r in off]
        p = mw_p(v_on, v_off)
        f = lambda xs: f"{st.mean(xs):6.2f}" if xs else "   -  "
        sd = lambda xs: f"{st.stdev(xs):5.2f}" if len(xs) >= 2 else "  -  "
        d = f"{st.mean(a_off)-st.mean(a_on):+6.2f}" if a_on and a_off else "   -  "
        print(f"  {lr:<6g}| {len(on)}/{len(off)} | {len(on)-len(a_on)}/{len(off)-len(a_off)} | {f(a_on)} | {f(a_off)} | {d} | {p:.3f} | {sd(a_on)} | {sd(a_off)}")
