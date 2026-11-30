exec(open("stats.py").read().split("for name in")[0])
import random
diag = load("diag_gpu*.jsonl")
def pick(rows, lr, rs, bias, scope="all", **kw):
    out = []
    for r in rows:
        c = r["cfg"]
        if c["arch"] != "resnet18" or c["norm"] != "none" or c["blocks"] != "2,2,2,2": continue
        if c["lr"] != lr or (c.get("res_scale") or 0) != rs or c["bias"] != bias: continue
        if c.get("bias_scope", "all") != scope: continue
        if c.get("logit_scale", False) or c.get("wd", 5e-4) != 5e-4: continue
        out.append(r)
    return out

print("== (e) residual 배율 상호작용: [효과(배율 s) − 효과(배율 0.25)], 효과 = 없음 − 있음, 수렴한 런, 시드 부트스트랩 95%")
def cell(lr, rs, b):
    rows = pick(res, lr, rs, b)
    return [r["test_acc"] for r in rows if not r["diverged"]], sum(r["diverged"] for r in rows), len(rows)
rnd = random.Random(0)
for lr in (0.4, 0.48):
    cells = {}
    for rs, lab in ((0.25, "0.25"), (0.0, "0.354"), (0.5, "0.5")):
        on, don, non = cell(lr, rs, True); off, doff, noff = cell(lr, rs, False)
        cells[lab] = (on, off)
        print(f"  lr {lr} 배율 {lab}: 있음 {st.mean(on):.2f} (n={non}, 발산 {don}) 없음 {st.mean(off):.2f} (n={noff}, 발산 {doff}) 효과 {st.mean(off)-st.mean(on):+.2f}")
    for a, b in (("0.5", "0.25"), ("0.5", "0.354"), ("0.354", "0.25")):
        eff = lambda c: st.mean(c[1]) - st.mean(c[0])
        obs = eff(cells[a]) - eff(cells[b])
        bs = []
        for _ in range(10000):
            rs_ = lambda c: (rnd.choices(c[0], k=len(c[0])), rnd.choices(c[1], k=len(c[1])))
            bs.append(eff(rs_(cells[a])) - eff(rs_(cells[b])))
        bs.sort()
        print(f"    상호작용 [{a}] − [{b}] = {obs:+.2f} %p, 95% [{bs[250]:+.2f}, {bs[9750]:+.2f}]")

print("\n== (g) 표 7: 위치별 bias, 발산 수 · 수렴 평균 · 발산=0 평균 · 회복률 두 방식")
for cname, lr, rs in (("①", 0.4, 0.5), ("②", 0.48, 0.0)):
    allr, none = pick(res, lr, rs, True), pick(res, lr, rs, False)
    conv = lambda rows: st.mean([r["test_acc"] for r in rows if not r["diverged"]])
    zero = lambda rows: st.mean([0.0 if r["diverged"] else r["test_acc"] for r in rows])
    rows_by = {"all": allr, "none": none}
    for sc in ("late", "fc", "early"):
        rows_by[sc] = pick(diag, lr, rs, True, sc)
    for sc in ("all", "late", "fc", "early", "none"):
        rr = rows_by[sc]; d = sum(r["diverged"] for r in rr)
        rc = 100*(conv(rr)-conv(none))/(conv(allr)-conv(none)); rz = 100*(zero(rr)-zero(none))/(zero(allr)-zero(none))
        accs = sorted(round(r['test_acc'],1) for r in rr)
        print(f"  {cname} {sc:5s} n={len(rr)} 발산 {d} | 수렴평균 {conv(rr):.1f} 회복 {rc:.0f}% | 발산=0 평균 {zero(rr):.1f} 회복 {rz:.0f}% | {accs}")
