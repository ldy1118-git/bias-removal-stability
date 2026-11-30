"""손실 튐(결과를 보고 덧붙인 탐색적 검정) — 같은 학습률끼리 bias 라벨을 섞는 순열 검정(통계량 = 튐 수 차이),
그리고 쓸 만한 학습률(bias 있음 평균 정확도가 최고값에서 10%p 이내)에서의 발산·튐.

    python code/analysis/loss_spike_test.py > docs/analysis_outputs/손실튐_검정_1116.txt
"""
import os
import random
import re
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as an  # noqa: E402

NAMES = ["A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B", "C", "D"]


def strat_spk(rows, B=20000, seed=0):
    g = defaultdict(list)
    for r in rows:
        g[r["cfg"]["lr"]].append((r["cfg"]["bias"], r["loss_spikes"]))
    stat = lambda S: sum((-1 if b else 1) * e for s in S for b, e in s)
    obs = stat(g.values())
    rnd, cnt = random.Random(seed), 0
    for _ in range(B):
        perm = []
        for s in g.values():
            labs = [b for b, _ in s]
            rnd.shuffle(labs)
            perm.append([(labs[i], s[i][1]) for i in range(len(s))])
        cnt += abs(stat(perm)) >= abs(obs)
    return obs, cnt / B


print("손실 튐 층화 순열 검정 (통계량 = 없음 쪽 튐 합 − 있음 쪽 튐 합, 20,000회)")
for n in NAMES:
    rows = an.cond_rows(n)
    obs, p = strat_spk(rows)
    g = an.grid(rows)
    top = sorted(((sum(r["loss_spikes"] for r in g[lr][True]), sum(r["loss_spikes"] for r in g[lr][False]), lr) for lr in g),
                 key=lambda t: -(t[0] + t[1]))[:3]
    print(f"  {n:<5} 합 있음 {sum(r['loss_spikes'] for r in rows if r['cfg']['bias'])} / 없음 {sum(r['loss_spikes'] for r in rows if not r['cfg']['bias'])}"
          f"  차 {obs:+d}  p = {p:.4f}   많은 학습률: " + ", ".join(f"lr {lr:g} {a}/{b}" for a, b, lr in top))
    o2, p2 = strat_spk([r for r in rows if not r["diverged"]])
    print(f"        (발산하지 않은 런만) 차 {o2:+d}  p = {p2:.4f}")


def steps(r):
    m = re.match(r"nan_at_step_(\d+)", r["reason"])
    return int(m.group(1)) if m else r["epochs_completed"] * 390


print("\n쓸 만한 학습률 구간 = bias 있음 평균 정확도가 최고값에서 10%p 이내인 학습률")
for n in ["C", "D", "A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B"]:
    g = an.grid(an.cond_rows(n))
    m = {lr: st.mean(an.acc_ok(g[lr][True])) for lr in g if an.acc_ok(g[lr][True])}
    best = max(m.values())
    use = sorted(lr for lr, v in m.items() if v >= best - 10)
    out = []
    for b in (True, False):
        rs = [r for lr in use for r in g[lr][b]]
        out.append((len(rs), sum(r["diverged"] for r in rs), sum(r["loss_spikes"] for r in rs),
                    1000 * sum(r["loss_spikes"] for r in rs) / sum(steps(r) for r in rs)))
    print(f"  {n:<5} 구간 {use[0]:g}~{use[-1]:g} ({len(use)}개) | 있음 {out[0][0]}런 발산 {out[0][1]} 튐 {out[0][2]} ({out[0][3]:.2f}/1천)"
          f" | 없음 {out[1][0]}런 발산 {out[1][1]} 튐 {out[1][2]} ({out[1][3]:.2f}/1천)")
