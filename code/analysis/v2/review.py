exec(open("stats.py").read().split("for name in")[0])
import math, random, re
from collections import defaultdict, Counter
SPE = 50000 // 128  # drop_last=True -> 390
RL = math.log(100)

def steps_obs(r):
    m = re.match(r"nan_at_step_(\d+)", r["reason"])
    return int(m.group(1)) if m else r["epochs_completed"] * SPE

def cat(r):
    if not r["diverged"]: return "ok"
    if r["reason"].startswith("nan") or r["reason"].startswith("nonfinite"): return "nan"
    return r["reason"].split("(")[0]

def rejudge(r, margin=0.5, bf=0.8, sf=0.95):
    if cat(r) == "nan": return True
    L = [v for v in r["loss_curve"]]
    tail = L[-3:]; end = min(tail); best = min(v for v in L if math.isfinite(v))
    return (end > best + margin and end > bf * RL) or end > sf * RL

def strat_test(rows, key=lambda r: r["diverged"], B=20000, seed=0):
    """학습률 층 안에서 bias 라벨을 섞는 순열 검정. 통계량 = (없음 쪽 사건 수 − 있음 쪽 사건 수)."""
    g = defaultdict(list)
    for r in rows: g[r["cfg"]["lr"]].append((r["cfg"]["bias"], key(r)))
    def stat(assign):
        return sum((-1 if b else 1) * e for strata in assign for b, e in strata)
    obs = stat(g.values())
    rnd = random.Random(seed); cnt = 0
    for _ in range(B):
        perm = []
        for s in g.values():
            labs = [b for b, _ in s]; rnd.shuffle(labs)
            perm.append([(labs[i], s[i][1]) for i in range(len(s))])
        if abs(stat(perm)) >= abs(obs): cnt += 1
    return obs, cnt / B

print("== (a)(b) 발산 범주·층화 순열 검정 · (d) 관측 스텝당 손실 튐")
for name in ["A10","A18","A34","B","C","D"]:
    rows = cond(name)
    for b in (True, False):
        rr = [r for r in rows if r["cfg"]["bias"] == b]
        c = Counter(cat(r) for r in rr)
        sp = sum(r["loss_spikes"] for r in rr); stp = sum(steps_obs(r) for r in rr)
        print(f"  {name} bias={'on ' if b else 'off'} 발산 {len(rr)-c['ok']:2d} (nan {c['nan']}, blowup {c['blowup']}, stuck {c['stuck']}) | 튐/1000스텝 {1000*sp/stp:.3f} (관측 {stp} 스텝)")
    obs, p = strat_test(rows)
    print(f"  {name} 층화 순열 검정(발산 수, 없음−있음={obs:+d}) p = {p:.3f}")

print("\n== (c) 판정 임계값 민감도: 발산하지 않은 런 (있음/없음)")
grid = [("기본 0.5/0.8/0.95", 0.5, .8, .95), ("되돌아감 0.3", 0.3, .8, .95), ("되돌아감 1.0", 1.0, .8, .95),
        ("정체 0.90", 0.5, .8, .90), ("정체 0.98", 0.5, .8, .98), ("되돌아감 0.6배", 0.5, .6, .95)]
for name in ["A10","A18","A34","B","C","D"]:
    rows = cond(name)
    out = []
    for lab, m, bf, sf in grid:
        s = lambda b: sum(not rejudge(r, m, bf, sf) for r in rows if r["cfg"]["bias"] == b)
        out.append(f"{lab}: {s(True)}/{s(False)}")
    print(f"  {name}: " + " | ".join(out))

print("\n== (f) Holm 보정 (조건·깊이별 모든 학습률 검정을 한 묶음)")
for name in ["A10","A18","A34","B","C","D"]:
    rows = cond(name); g = defaultdict(list)
    for r in rows: g[(r["cfg"]["lr"], r["cfg"]["bias"])].append(r)
    ps = []
    for lr in sorted({k[0] for k in g}):
        v = lambda b: [-1e9 if r["diverged"] else r["test_acc"] for r in g[(lr, b)]]
        ps.append((mw_p(v(True), v(False)), lr))
    ps.sort(); m = len(ps); adj = []; run = 0
    for i, (p, lr) in enumerate(ps):
        run = max(run, min(1, (m - i) * p)); adj.append((lr, p, run))
    print(f"  {name} (검정 {m}개): " + ", ".join(f"lr {lr:g} p={p:.4f}→{a:.3f}" for lr, p, a in adj if p < 0.2))
print("  6 대 6 최소 양측 p =", 2/924)
