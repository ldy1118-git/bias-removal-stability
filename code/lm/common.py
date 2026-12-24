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
# 크기별 마이크로 배치(그래디언트 누적). 실효 배치는 항상 64.
# fp16: P0-6 측정(2026-12-24, V100, compile full, fp32 logit). 마이크로 배치 64는 eager에서 메모리가 넘치고,
#   compile에서는 32와 속도가 같으면서 메모리를 두 배 써서 32로 정했다.
# fp32(2026-12-25, P1 불통 뒤): 폭 256은 32로 약 13GB(P2 런에서 확인). 512·768은 활성값 메모리가 fp16의 약 두 배라
#   넘치지 않게 16으로 둔다(fp32 행렬곱은 계산이 병목이라 속도 차이가 작다).
MICRO = {"fp16": {256: 32, 512: 32, 768: 32}, "fp32": {256: 32, 512: 16, 768: 16}}
# 본 실험 정밀도(설계 §11, 2026-12-25). P1(fp16) 관문이 fp16 범위 넘침으로 불통이어서 fp32 관문을 두었고,
# fp32 관문을 통과해야 본 실험 그룹을 큐 계획에 넣는다(watch_gate.py). 큐 계획 항목에는 정밀도를 늘 적는다.
MAIN_PRECISION = "fp32"
# 출력층 정밀도(fp16 학습일 때만 뜻이 있다)와 compile 방식. P0 측정 뒤 확정(설계 §11).
# compile full: 학습 순전파와 loss를 torch.compile. 평가·탐색 기록은 eager. fp16 학습에서는 출력층 역전파 행렬곱(dW, dh)이
# fp16이 된다(torch 2.1 AOTAutograd가 역전파 그래프를 순전파 때의 바깥 autocast 상태로 추적한다. eager는 fp32).
# 그래서 compile 방식은 계산을 바꿀 수 있고, key에는 넣지 않는 대신 분석(MAIN_CFG)에서 확인한다. fp32 학습에서는 같다.
MAIN_LOGITS = "fp32"
MAIN_COMPILE = "full"
# 본 실험 런이 가져야 하는 나머지 설정(train.py 기본값). key에 없는 값이라 분석과 큐에서 확인한다.
MAIN_CFG = {"warmup": 500, "lr_min": 1e-5, "wd": 1e-4, "zloss": 1e-4, "clip": 1.0, "train_files": 4,
            "eval_seqs": 8192, "curve_seqs": 1024, "compile": MAIN_COMPILE}


def micro_for(d: int, precision: str, batch: int = BATCH) -> int:
    """MICRO 표의 값. 표에 없는 폭이면 batch, 표의 값이 batch보다 크면 batch(그래디언트 누적 없음)."""
    return min(MICRO[precision].get(d, batch), batch)


def code_rev() -> str:
    """학습 계산에 쓰이는 코드(common·data·model·train)의 내용 해시 앞 12자리. 결과마다 남겨 코드가 바뀐 런을 가린다.
    줄바꿈을 LF로 맞춘 뒤 해시(작업 트리의 줄바꿈과 상관없이 git 내용으로 재현된다)."""
    import hashlib
    h = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for n in ("common.py", "data.py", "model.py", "train.py"):
        h.update((here / n).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def run_key(d: int, bias: bool, qk: bool, lr: float, seed: int, *, layers: int = LAYERS, steps: int = STEPS,
            batch: int = BATCH, seq: int = SEQ, precision: str = "fp16", pos: str = "rope",
            logits: str = MAIN_LOGITS) -> str:
    """결과 key. 예: gpt|d=256|L=6|bias=off|qk=off|lr=0.01|seed=0|tok=328M|fp16 (설계 §9).
    precision 기본값 fp16은 정밀도를 적지 않은 옛 계획 항목(P1)과 맞추기 위한 것이다.
    마이크로 배치와 compile 방식은 key에 넣지 않는다(compile은 MAIN_CFG로 분석에서 확인)."""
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
