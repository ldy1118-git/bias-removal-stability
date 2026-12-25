"""§13.3-1 모의실험 (3) 새 규칙(부트스트랩 구간과 시드별 t 구간을 함께 요구)의 귀무 거짓 양성률과 효과별 검출력.
판정은 analyze_lm의 compare()·category()를 그대로 쓴다. 효과는 bias 없음 쪽 손실을 특정 학습률에서 올리거나 발산시켜 넣는다.
가상 손실 모양은 본 실험 결과 전에 정한 값이다.
처음 쓴 때: 2026-12-25 02:35(같은 계산의 첫 판은 01:39). 저장소에 옮기면서 import 경로와 이 설명만 바꿨다.
실행: python code/lm/sim/mc_power.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # code/lm
import analyze_lm as A  # noqa: E402

G = len(A.GRID)
BASE = np.array([4.30, 3.95, 3.80, 3.78, 4.60, 11.3, 11.3])


def trial(rng, shift_off, sig, div_off=None, B=A.B_BOOT):
    on = BASE[:, None] + rng.normal(0, 1, (G, 3)) * sig[:, None]
    off = BASE[:, None] + shift_off[:, None] + rng.normal(0, 1, (G, 3)) * sig[:, None]
    on[5:], off[5:] = 11.3, 11.3
    if div_off is not None:
        off[div_off] = 11.3
    idx = rng.integers(0, 3, size=(B, G, 3))
    V = {A.TF: on, A.FF: off}
    st = {"L": {k: float(A.lrs_of(v)) for k, v in V.items()}, "Lb": {k: A.lrs_of(A.resample(v, idx)) for k, v in V.items()},
          "Ls": {k: A.seed_lrs(v) for k, v in V.items()}}
    b, t = A.compare(st, A.FF, A.TF, A.LEV3)
    cat = A.category(b["ci"], t["ci"])
    return A.side(b["ci"]) != 0, cat in ("lower", "higher")


def run(name, shift, sig, n=500, **kw):
    rng = np.random.default_rng(1)
    r = np.array([trial(rng, shift, sig, **kw) for _ in range(n)], float).mean(0)
    print(f"{name:<46} 옛 규칙(부트만) {r[0]:.3f} | 새 규칙(부트∧t) {r[1]:.3f}")


homo = np.full(G, 0.01)
z = np.zeros(G)
run("귀무(σ=.01)", z, homo)
run("작은 효과: 없음 쪽이 3e-2에서 +0.05", np.array([0, 0, 0, 0, .05, 0, 0.]), homo)
run("중간 효과: 없음 쪽이 3e-2에서 +0.2", np.array([0, 0, 0, 0, .2, 0, 0.]), homo)
run("고른 효과: 최적 외 학습률에서 +0.02", np.array([.02, .02, .02, 0, .02, 0, 0.]), homo)
run("큰 효과: 없음 쪽이 3e-2에서 시드 3개 모두 발산", z, homo, div_off=(4, slice(None)))
run("큰 효과: 없음 쪽이 3e-2에서 시드 2개만 발산", z, homo, div_off=(4, slice(0, 2)))
