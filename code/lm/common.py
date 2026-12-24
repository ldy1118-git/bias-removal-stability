"""언어 모델 추가 실험 공용 설정: 경로, 학습률 격자, 결과 key. torch를 불러오지 않는다(큐에서도 쓰기 때문).

사전 설계: docs/언어모델_추가실험_사전설계.md
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # 저장소 루트. 서버에서는 ~/bias_lm
DATA = ROOT / "data" / "fineweb10B-gpt2"
RES = ROOT / "results_lm"
LOGS = ROOT / "logs_lm"

GRID = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)   # Wortsman 격자(설계 §3.2)
WIDTHS = (256, 512, 768)
LAYERS = 6
STEPS = 10000
BATCH = 64
SEQ = 512
# 크기별 마이크로 배치(그래디언트 누적). 실효 배치는 항상 64. P0-6 측정(2026-12-24, V100, compile full, fp32 logit):
# 마이크로 배치 64는 eager에서 메모리가 넘치고, compile에서는 32와 속도가 같으면서 메모리를 두 배 써서 32로 정했다.
MICRO = {256: 32, 512: 32, 768: 32}
# 본 실험의 출력층 정밀도와 compile 방식. 모든 본 실험 런이 같은 값을 쓴다(P0 측정 뒤 확정, 설계 §11).
# compile full: 학습 순전파와 loss를 torch.compile. 평가·탐색 기록은 eager. 첫 step의 loss·그래디언트 노름이
# eager와 소수 다섯째 자리까지 같았고, 런당 시간이 폭 256에서 1.24 → 0.59시간, 768에서 3.02 → 1.60시간으로 줄었다.
MAIN_LOGITS = "fp32"
MAIN_COMPILE = "full"


def run_key(d: int, bias: bool, qk: bool, lr: float, seed: int, *, layers: int = LAYERS, steps: int = STEPS,
            batch: int = BATCH, seq: int = SEQ, precision: str = "fp16", pos: str = "rope",
            logits: str = MAIN_LOGITS) -> str:
    """결과 key. 예: gpt|d=256|L=6|bias=off|qk=off|lr=0.01|seed=0|tok=328M|fp16 (설계 §9).
    마이크로 배치와 compile 방식은 key에 넣지 않는다(같은 계산을 나누거나 합치는 방식의 차이)."""
    tok = f"{round(steps * batch * seq / 1e6)}M"
    k = (f"gpt|d={d}|L={layers}|bias={'on' if bias else 'off'}|qk={'on' if qk else 'off'}"
         f"|lr={float(lr)!r}|seed={seed}|tok={tok}|{precision}")
    if pos != "rope":
        k += f"|pos={pos}"
    if precision == "fp16" and logits != MAIN_LOGITS:
        k += f"|logits={logits}"
    return k


def file_name(key: str) -> str:
    """key를 파일 이름으로 쓸 수 있게 바꾼다(곡선 파일용)."""
    return re.sub(r"[^A-Za-z0-9.\-_]", "_", key.replace("|", "__").replace("=", "-"))


def sig3(x: float) -> float:
    return float(f"{x:.3g}")
