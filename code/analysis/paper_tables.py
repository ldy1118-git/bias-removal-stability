"""논문 v4(11-16)용 집계 — 11-15 추가 실험까지 넣은 전체 데이터로 논문의 표·숫자를 다시 낸다.
데이터 정의와 비교 방식은 analysis.py(사전 설계 문서 §4·§5)를 그대로 쓴다.

    python code/analysis/paper_tables.py > docs/analysis_outputs/논문_집계_1116.txt
"""
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from math import comb

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as an  # noqa: E402

RL = math.log(100)
SPE = 390
NAMES = ["A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B", "C", "D"]


def cat(r):
    if not r["diverged"]:
        return "ok"
    if r["reason"].startswith("nan") or r["reason"].startswith("nonfinite"):
        return "nan"
    return r["reason"].split("(")[0]


def steps_obs(r):
    m = re.match(r"nan_at_step_(\d+)", r["reason"])
    return int(m.group(1)) if m else r["epochs_completed"] * SPE


def rejudge(r, margin=0.5, bf=0.8, sf=0.95):
    if cat(r) == "nan":
        return True
    L = [v for v in r["loss_curve"] if math.isfinite(v)]
    if not L:
        return True
    tail = L[-3:]
    end, best = min(tail), min(L)
    return (end > best + margin and end > bf * RL) or end > sf * RL


def holm(ps):
    ps = sorted(ps)
    m, run, out = len(ps), 0, []
    for i, (p, lr) in enumerate(ps):
        run = max(run, min(1, (m - i) * p))
        out.append((lr, p, run))
    return out


def sign_p(k, n):
    """양측 부호 검정"""
    if n == 0:
        return None
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


print("== 조건별 안정성 표 (bias 있음 / 없음)")
tot_cat = Counter()
for name in NAMES:
    rows = an.cond_rows(name)
    g = an.grid(rows)
    hw = sorted({r["_hw"] for r in rows})
    line = [name, "+".join(hw)]
    for b in (True, False):
        rr = [r for r in rows if r["cfg"]["bias"] == b]
        c = Counter(cat(r) for r in rr)
        tot_cat.update({k: v for k, v in c.items() if k != "ok"})
        sp = sum(r["loss_spikes"] for r in rr)
        stp = sum(steps_obs(r) for r in rr)
        line.append(f"{'있음' if b else '없음'} n={len(rr)} 발산 {len(rr) - c['ok']}"
                    f"(수치 {c['nan']}·회복실패 {c['blowup']}·정체 {c['stuck']}) 튐/런 {sp / len(rr):.2f} 튐/1천 {1000 * sp / stp:.2f}")
    obs, p = an.strat_test(rows)
    # 시드 간 편차
    sds = []
    for lr in sorted(g):
        a1, a0 = an.acc_ok(g[lr][True]), an.acc_ok(g[lr][False])
        if len(a1) >= 2 and len(a0) >= 2:
            sds.append((lr, st.stdev(a1), st.stdev(a0)))
    med1 = st.median(s[1] for s in sds) if sds else None
    med0 = st.median(s[2] for s in sds) if sds else None
    bigger_off = sum(s[2] > s[1] for s in sds)
    smaller_off = sum(s[2] < s[1] for s in sds)
    sens = None
    if all(g[lr][True] and g[lr][False] for lr in g):
        on, off = an.lr_sens(g, True), an.lr_sens(g, False)
        ci = an.boot(lambda rnd: an.lr_sens(g, False, rnd) - an.lr_sens(g, True, rnd))
        sens = f"{on:.1f}/{off:.1f} 차 {off - on:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]"
    # 처음 발산한 학습률
    first = {b: min([lr for lr in g if any(r["diverged"] for r in g[lr][b])], default=None) for b in (True, False)}
    print(f"  {name} ({'+'.join(hw)}) 학습률 {len(g)}개")
    print("     " + line[2])
    print("     " + line[3])
    print(f"     층화 p = {p if p is None else round(p, 3)} (없음−있음 발산 {obs:+d}) | 첫 발산 lr 있음 {first[True]} · 없음 {first[False]}")
    print(f"     편차 중앙값 {med1 if med1 is None else round(med1, 2)} / {med0 if med0 is None else round(med0, 2)} | "
          f"없음 쪽이 큰 학습률 {bigger_off}/{len(sds)} · 작은 학습률 {smaller_off}/{len(sds)} (부호 검정 p = "
          f"{sign_p(smaller_off, bigger_off + smaller_off)})")
    print(f"     학습률 민감도 {sens}")
print(f"  발산 범주 전체: {dict(tot_cat)}")

print("\n== 판정 임계값 민감도 (발산 판정이 바뀐 런 수)")
grid_t = [("되돌아감 0.3", 0.3, .8, .95), ("되돌아감 1.0", 1.0, .8, .95), ("정체 0.90", 0.5, .8, .90),
          ("정체 0.98", 0.5, .8, .98), ("무작위 60%", 0.5, .6, .95)]
for name in NAMES:
    rows = an.cond_rows(name)
    ch = []
    for lab, m, bf, sf in grid_t:
        n = sum(rejudge(r, m, bf, sf) != r["diverged"] for r in rows)
        ch.append(f"{lab} {n}")
    print(f"  {name}: " + " · ".join(ch))

print("\n== 같은 학습률 정확도 (수렴한 런 평균, 있음 → 없음) · 정확 순위 검정 p · Holm 보정")
for name in NAMES:
    rows = an.cond_rows(name)
    g = an.grid(rows)
    ps = []
    for lr in sorted(g):
        ps.append((an.mw_p(an.vals(g[lr][True]), an.vals(g[lr][False])), lr))
    adj = {lr: a for lr, _, a in holm(ps)}
    print(f"  {name}:")
    for p, lr in sorted(ps, key=lambda t: t[1]):
        a1, a0 = an.acc_ok(g[lr][True]), an.acc_ok(g[lr][False])
        f = lambda x: f"{st.mean(x):.1f}" if x else " - "
        n1, n0 = len(g[lr][True]), len(g[lr][False])
        d1, d0 = n1 - len(a1), n0 - len(a0)
        print(f"     lr {lr:<8g} {f(a1):>5} → {f(a0):>5} (발산 {d1}/{n1} · {d0}/{n0})  p={p:.4f}  Holm={adj[lr]:.3f}")

print("\n== 같은 모델 비교: 각자 최적 · 경계 직전 · 상호작용")
for name in NAMES:
    s = an.summarize(name)
    b = s.get("best")
    ab = s.get("at_boundary")
    print(f"  {name}: 최적 {b[1]:.1f}(lr {b[0]:g}) → {b[3]:.1f}(lr {b[2]:g}) 차 {b[4]:+.1f} [{b[5][0]:+.1f}, {b[5][1]:+.1f}] (n {b[6]}/{b[7]})"
          + (f" | 경계 직전 lr {s['boundary_lr']:g}: {ab[0]:.1f}→{ab[1]:.1f} {ab[2]:+.1f} [{ab[3][0]:+.1f}, {ab[3][1]:+.1f}] p={ab[4]:.3f}" if ab else ""))
for a, n in (("A10", "N10"), ("A18", "N18"), ("A34", "N34"), ("A18", "Nb18"), ("Nb18", "N18")):
    it = an.interaction(a, n)
    print(f"  {a} − {n}: {it['a_eff']:+.1f} − {it['n_eff']:+.1f} = {it['inter']:+.1f} [{it['ci'][0]:+.1f}, {it['ci'][1]:+.1f}]")
it = an.interaction("A18", "N18", rows_a=an.a18_a6000())
print(f"  [A6000 기준] A18 − N18: {it['inter']:+.1f} [{it['ci'][0]:+.1f}, {it['ci'][1]:+.1f}]")
# 각자 최적 기준 상호작용 (보조)
for a, n in (("A10", "N10"), ("A18", "N18"), ("A34", "N34"), ("A18", "Nb18")):
    sa, sn = an.summarize(a), an.summarize(n)
    ga, gn = an.grid(an.cond_rows(a)), an.grid(an.cond_rows(n))
    ba, bn = sa["best"], sn["best"]
    xa1, xa0 = an.acc_ok(ga[ba[0]][True]), an.acc_ok(ga[ba[2]][False])
    xn1, xn0 = an.acc_ok(gn[bn[0]][True]), an.acc_ok(gn[bn[2]][False])
    def f(rnd):
        m = lambda x: st.mean(rnd.choices(x, k=len(x)))
        return (m(xa0) - m(xa1)) - (m(xn0) - m(xn1))
    ci = an.boot(f)
    print(f"  [각자 최적] {a} − {n}: {ba[4]:+.1f} − {bn[4]:+.1f} = {ba[4] - bn[4]:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]")

print("\n== 하드웨어 확인")
for d, lab in ((an.A6K, "A6000"), (an.R3090, "3090")):
    h = an.hw_check(d, lab)
    print(f"  {lab}: {h['n']}런, 발산 수 {'같음' if h['a'] else '다름'}, 칸 평균 차이 {h['pooled']:+.2f}%p, A18 lr0.4 효과 {h['a18_eff']:+.2f} → {'통과' if h['pass'] else '불통'}")

print("\n== 런 수")
tot = 0
for name in NAMES:
    n = len(an.cond_rows(name))
    tot += n
    print(f"  {name}: {n}")
print(f"  합계 {tot} (하드웨어 확인 런·원인 측정·배율 고정 런 제외)")
