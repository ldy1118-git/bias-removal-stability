"""§13.3-1 모의실험 (2) 옛 규칙과 새 규칙의 귀무 거짓 양성률, 잡음 시나리오 7개.
옛 규칙: Q1의 98.3% 짝 부트스트랩 구간만 본다. 새 규칙(§13.3-1): 그 구간과 시드별 t 구간(자유도 2)이 같은 쪽으로 0을 뺄 때만 방향 결론.
판정은 analyze_lm의 compare()·category()를 그대로 쓴다(폭마다 한 번 뽑은 부트스트랩 표본 번호를 두 칸에 함께 적용, cmd_main과 같음).
잡음 모형: 시드 공통 성분(짝 상관 rho), 같은 시드의 학습률 간 상관, 학습률별 잡음 크기. 가상 손실 모양은 본 실험 결과 전에 정한 값이다.
처음 쓴 때: 2026-12-25 02:34(같은 계산의 첫 판은 01:37). 저장소에 옮기면서 import 경로와 이 설명만 바꿨다.
실행: python code/lm/sim/mc_fpr.py [반복 수, 기본 600]"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # code/lm
import analyze_lm as A  # noqa: E402

G = len(A.GRID)
FF, TF = A.FF, A.TF


def draw(rng, base, sig, rho, lr_corr, n_seeds, div_mask):
    def field():
        z_seed = rng.normal(0, 1, (1, n_seeds))
        z_lr = rng.normal(0, 1, (G, n_seeds))
        return np.sqrt(lr_corr) * z_seed + np.sqrt(1 - lr_corr) * z_lr
    c = field() * sig[:, None] * np.sqrt(rho)
    on = base[:, None] + c + field() * sig[:, None] * np.sqrt(1 - rho)
    off = base[:, None] + c + field() * sig[:, None] * np.sqrt(1 - rho)
    on[div_mask], off[div_mask] = 11.3, 11.3
    return on, off


def stats_of(V, idx):
    """rule_stats와 같은 값(L, Lb, Ls)을 행렬에서 바로 만든다."""
    return {"L": {k: float(A.lrs_of(v)) for k, v in V.items()},
            "Lb": {k: A.lrs_of(A.resample(v, idx)) for k, v in V.items()},
            "Ls": {k: A.seed_lrs(v) for k, v in V.items()}}


def one(rng, base, sig, rho=0.0, lr_corr=0.0, n_seeds=3, B=A.B_BOOT):
    on, off = draw(rng, base, sig, rho, lr_corr, n_seeds, base > 11)
    idx = rng.integers(0, n_seeds, size=(B, G, n_seeds))
    st = stats_of({TF: on, FF: off}, idx)
    b, t = A.compare(st, FF, TF, A.LEV3)
    cat = A.category(b["ci"], t["ci"])
    return A.side(b["ci"]) != 0, cat in ("lower", "higher"), cat.startswith("boot_only")


def rate(name, base, sig, n, seed=0, **kw):
    rng = np.random.default_rng(seed)
    r = np.array([one(rng, base, sig, **kw) for _ in range(n)], float).mean(0)
    se = np.sqrt(0.017 * 0.983 / n)
    print(f"{name:<44} 옛 규칙(부트만) {r[0]:.3f} | 새 규칙(부트∧t) {r[1]:.3f} | 부트만 0 뺌 {r[2]:.3f}"
          f"  (명목 0.017, MC SE≈{se:.3f})")
    return r


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    BASE = np.array([4.30, 3.95, 3.80, 3.78, 4.60, 11.3, 11.3])
    BASE2 = np.array([4.40, 4.10, 3.95, 4.05, 4.90, 11.3, 11.3])
    homo = np.full(G, 0.01)
    het = np.array([0.01, 0.01, 0.01, 0.01, 0.10, 0.0, 0.0])
    rows = [rate("A 고른 잡음 σ=.01", BASE, homo, n),
            rate("B 3e-2만 σ=.10", BASE, het, n),
            rate("C 고른 잡음, 짝 상관 rho .8", BASE, homo, n, rho=0.8),
            rate("D 고른 잡음, 학습률 간 상관 .7", BASE, homo, n, lr_corr=0.7),
            rate("E 최저점 뚜렷, 고른 잡음", BASE2, homo, n),
            rate("F 최저점 뚜렷, 3e-2만 σ=.10", BASE2, het, n),
            rate("H 고른 잡음 σ=.003", BASE, np.full(G, 0.003), n)]
    new = np.array([r[1] for r in rows])
    print(f"새 규칙 거짓 양성률: 평균 {new.mean():.4f}, 범위 {new.min():.3f}~{new.max():.3f} (시나리오 {len(rows)}개 × {n}회)")
