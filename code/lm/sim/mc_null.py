"""§13.3-1 모의실험 (1) 옛 규칙의 귀무 거짓 양성률, 시나리오 3개.
bias 효과가 없도록 만든 가상 자료에서 Q1의 98.3% 짝 부트스트랩 구간(옛 규칙, 부트스트랩만)이 0을 빼는 비율을 센다.
analyze_lm의 lrs_of·ci와 같은 부트스트랩(학습률마다 시드를 짝째로 다시 뽑기, 4,000회)을 쓴다.
가상 손실 모양(BASE)은 본 실험 결과가 나오기 전(2026-12-25 01시)에 정한 값이다. 실험 결과를 읽지 않는다.
처음 쓴 때: 2026-12-25 01:13(재검토 중, 연구 기록 밖의 작업 폴더). 2026-12-25 저장소에 옮기면서 import 경로와 이 설명만 바꿨다.
실행: python code/lm/sim/mc_null.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # code/lm
import analyze_lm as A  # noqa: E402

GRID = A.GRID
BASE = np.array([4.30, 3.95, 3.80, 3.78, 4.60, 11.3, 11.3])   # QK없음 칸 모양(1e-1·3e-1은 수치적 발산 = ℓ0)


def one(rng, sig, shared=0.0, n_seeds=3):
    # 짝: 같은 시드의 bias 있음/없음은 시작 함수·데이터 순서가 같다 → 공통 잡음(shared)은 차이에서 지워진다
    common = rng.normal(0, shared, size=(len(GRID), n_seeds))
    on = BASE[:, None] + common + rng.normal(0, 1, (len(GRID), n_seeds)) * sig[:, None]
    off = BASE[:, None] + common + rng.normal(0, 1, (len(GRID), n_seeds)) * sig[:, None]
    on[5:], off[5:] = 11.3, 11.3          # 발산한 학습률은 둘 다 ℓ0
    idx = rng.integers(0, n_seeds, size=(A.B_BOOT, len(GRID), n_seeds))
    bon = np.take_along_axis(on[None].repeat(A.B_BOOT, 0), idx, axis=2)
    boff = np.take_along_axis(off[None].repeat(A.B_BOOT, 0), idx, axis=2)
    lo, hi = A.ci(A.lrs_of(boff) - A.lrs_of(bon), 1 - 0.05 / 3)
    return lo > 0 or hi < 0


def rate(sig, n=400, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return np.mean([one(rng, sig, **kw) for _ in range(n)])


if __name__ == "__main__":
    homo = np.full(len(GRID), 0.01)
    hetero = np.array([0.01, 0.01, 0.01, 0.01, 0.10, 0.0, 0.0])     # 경계 학습률(3e-2)만 시드 잡음이 큼
    print(f"명목 거짓 양성률 = {0.05 / 3:.3f} (98.3% 구간)")
    print(f"시드 3개, 잡음 고르게(σ=0.01): {rate(homo):.3f}")
    print(f"시드 3개, 3e-2만 잡음 큼(σ=0.10): {rate(hetero):.3f}")
    print(f"시드 6개, 3e-2만 잡음 큼: {rate(hetero, n_seeds=6):.3f}")
