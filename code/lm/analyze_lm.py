"""언어 모델 추가 실험 분석. 사전 설계 §5(지표와 판정)와 §6(파일럿 관문)을 결과를 보기 전에 코드로 옮긴 것.

    python code/lm/analyze_lm.py noise    # P0-4 재실행 잡음(p0noise_a·b)
    python code/lm/analyze_lm.py gate --precision fp16   # P1 불안정 재현 관문(fp16)
    python code/lm/analyze_lm.py gate --precision fp32   # fp32 관문(설계 §11, 2026-12-25)
    python code/lm/analyze_lm.py gate --precision fp32 --out analysis_gate_fp32_final   # 다른 이름으로 저장
    python code/lm/analyze_lm.py p2       # P2 정밀도 확인(fp16 대 fp32)
    python code/lm/analyze_lm.py main     # 본 실험(common.MAIN_PRECISION): 양성 대조, Q1~Q4, 보조·탐색 지표, 기술 통계
    python code/lm/analyze_lm.py s1       # 선택 실험 S1(학습 위치 임베딩, 설계 §13.1-7): 판정하지 않는 보조 결과
결과는 화면에 쓰고 results_lm/analysis_<명령>.json(gate는 analysis_gate_<정밀도>.json, --out을 주면 <NAME>.json)에도
저장한다. JSON의 NaN·Inf는 null로 쓴다. 본 실험 분석은 큐가 쓴 결과 파일(results_<host>_g*_s*.jsonl)만 읽는다.
2026-12-31(본 실험 결과를 보기 전, 설계 §11) main에 판정에 쓰지 않는 두 가지를 더했다: 손실 튐의 격자 전체 집계,
회복 실패 기준을 더 엄격하게 바꾼 재판정(STRICT, 곡선 파일의 step별 훈련 loss로 다시 판정).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BATCH, GRID, LAYERS, MAIN_CFG, MAIN_LOGITS, MAIN_PRECISION, RES, SEQ, STEPS, WIDTHS  # noqa: E402

B_BOOT = 4000
B_PERM = 20000
SEEDS = (0, 1, 2)
LEV3 = 1 - 0.05 / 3     # Q1·QK 있음 ΔB 구간 수준(크기 3개, Bonferroni)
Q4_MARGIN = 0.02        # 최적 학습률 loss 차이가 이 안이면 "실질적 차이 없음"
USABLE = 0.1            # 칸 최저 loss + 이 값 이내 = 쓸 만한 학습률
H_UNIGRAM = 7.664       # 학습 데이터 유니그램 엔트로피(P0-5). 기록에 값이 없을 때 쓴다
NEAR_H = 0.1            # 마지막 500 step 평균 훈련 loss가 유니그램 엔트로피에서 이만큼 안이면 문턱 근처 런
# 더 엄격한 실패 기준 재판정(민감도 분석, 판정에 쓰지 않음. 2026-12-31 본 실험 결과를 보기 전에 정함, 설계 §11).
# train.py의 회복 실패 판정(이동평균 창 50, 워밍업 뒤 이동평균이 그때까지의 최솟값보다 RECOVER_GAP 이상 높은 상태가
# RECOVER_STEPS step 이어짐)을 곡선 파일에 저장된 step별 훈련 loss(ce)에 기준만 바꿔 다시 적용한다. 회복 실패와
# 수치적 발산은 학습을 그 자리에서 멈추므로 기준을 느슨하게 한 재판정은 할 수 없고, 더 엄격한 쪽만 할 수 있다.
MA_WIN, RECOVER_GAP, RECOVER_STEPS = 50, 2.0, 1000      # train.py와 같아야 한다(주 기준 재현 확인에 쓴다)
STRICT = (("gap1.0", 1.0, 1000, "높이 1.0·1,000 step"),
          ("steps500", 2.0, 500, "높이 2.0·500 step"),
          ("gap1.0_steps500", 1.0, 500, "높이 1.0·500 step"))
GATE_LRS = (1e-2, 3e-2, 1e-1, 3e-1)
RESULT_GLOB = "results_*_g*_s*.jsonl"
OUT: dict = {}

# Q1(ΔB) 판정 범주별 문장(설계 §5.2). 2026-12-25 재검토(본 실험 결과 전, 설계 §13): 방향은 짝 부트스트랩 구간과
# 시드별 t 구간이 같은 쪽으로 0을 뺄 때만 쓴다. 시드 3개 부트스트랩은 구간이 좁아 거짓 검출이 명목보다 잦다.
Q1_TEXT = {"lower": "bias 제거가 학습률 민감도를 낮췄다(H1 지지)",
           "higher": "bias 제거가 학습률 민감도를 높였다",
           "boot_only_lower": "부트스트랩 구간만 0을 뺌(시드 3개라 거짓 검출 가능, 방향 낮춤)",
           "boot_only_higher": "부트스트랩 구간만 0을 뺌(시드 3개라 거짓 검출 가능, 방향 높임)",
           "none": "차이를 관측하지 못했다"}
NOTE_BIAS_ON = ("bias 있음 쪽에서는 QK-norm 효과가 보였다: bias 제거가 QK-norm과 겹치는 안정화를 했을 가능성"
                "(판정은 §5.2대로)")
# 칸 키는 (bias 있음?, QK-norm 있음?). ΔLRS = LRS(첫째) − LRS(둘째)
FF, TF, FT, TT = (False, False), (True, False), (False, True), (True, True)
COMPARE = (("PC_dQ_bias_off", FT, FF, 0.95),     # 양성 대조: bias 없음에서 ΔQ = LRS(QK 있음) − LRS(QK 없음)
           ("dQ_bias_on", TT, TF, 0.95),
           ("Q1_dB_qk_off", FF, TF, LEV3),       # Q1: QK 없음에서 ΔB = LRS(없음) − LRS(있음)
           ("dB_qk_on", FT, TT, LEV3))
SENS = (("dQ_bias_off", FT, FF, 0.95), ("dB_qk_off", FF, TF, LEV3), ("dB_qk_on", FT, TT, LEV3))


def load(pattern=RESULT_GLOB, pred=None):
    """pred를 통과한 기록 사이에서 key마다 가장 늦게 끝난 기록 하나를 쓴다(끝난 시각이 같으면 파일·줄 순서상 뒤).
    같은 key가 여러 번 있으면 key, 각 끝난 시각, 고른 기록을 화면에 찍고 OUT['duplicates']에도 남긴다.
    파일은 errors="replace"로 읽는다(깨진 줄 하나로 분석 전체가 멈추지 않게. 그 줄은 JSON 해석에서 빠진다)."""
    groups = {}
    for f in sorted(RES.glob(pattern)):
        with open(f, encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if not isinstance(r, dict) or "error" in r or "key" not in r:
                    continue
                if pred is not None and not pred(r):
                    continue
                groups.setdefault(r["key"], []).append((r.get("finished") or "", f"{f.name}:{n}", r))
    out = []
    for k, g in groups.items():
        pick = max(range(len(g)), key=lambda i: (g[i][0], i))
        out.append(g[pick][2])
        if len(g) > 1:
            dup = {"n": len(g), "finished": [x[0] for x in g], "where": [x[1] for x in g],
                   "chosen": {"finished": g[pick][0], "where": g[pick][1]}}
            OUT.setdefault("duplicates", {})[k] = dup
            say(f"[중복] {k}: 끝난 시각 {dup['finished']} ({', '.join(dup['where'])}) "
                f"→ 고른 기록 {g[pick][0]} ({g[pick][1]})")
    return out


def is_main(r, precision=MAIN_PRECISION, pos="rope"):
    """본 실험 설정의 런인가. key에 없는 설정(common.MAIN_CFG: 워밍업·weight decay·z-loss·클리핑·compile 등)도
    확인한다. fp16이면 출력층 정밀도도 본 실험 값이어야 한다. pos='learned'는 선택 실험 S1(설계 §10)."""
    c = r["cfg"]
    if not (c["precision"] == precision and c["steps"] == STEPS and c["pos"] == pos and c["batch"] == BATCH
            and c["T"] == SEQ and c["layers"] == LAYERS and (precision == "fp32" or c["logits"] == MAIN_LOGITS)):
        return False
    return all(c.get(k) == v for k, v in MAIN_CFG.items())


def value(r):
    """주 규칙(설계 §4.4): 발산한 런(수치적·회복 실패·정체)은 ℓ0, 아니면 min(ℓ, ℓ0).
    수치적 발산에서는 Wortsman 정의와 같고, 정체·회복 실패에 ℓ0를 주는 것은 이 실험의 더 보수적인 규칙이다."""
    if r["diverged"] or r["val_loss"] is None:
        return r["l0"]
    return min(r["val_loss"], r["l0"])


def value_w(r):
    """보조 분석(설계 §11, 2026-12-25, 본 실험 결과를 보기 전에 정함): Wortsman 정의 그대로의 min(ℓ, ℓ0).
    수치적 발산은 ℓ0, 정체는 기록된 최종 검증 loss, 회복 실패는 중단 시점 검증 loss(없으면 마지막 곡선 값)."""
    k = r["div_kind"]
    if k == "numeric":
        return r["l0"]
    v = r["val_loss"]
    if k == "recovery":
        v = r.get("val_loss_at_stop")
        if v is None and r.get("val_curve"):
            v = r["val_curve"][-1][1]
    return r["l0"] if v is None or not math.isfinite(v) else min(v, r["l0"])


def value_u(r):
    """기술 통계·민감도(설계 §13.1-6): 실패 런(발산 셋, 또는 검증 loss 없음)에 ℓ0 대신 유니그램 엔트로피 H를 준
    min(H, ℓ0). 정체 문턱(H)에서 값이 끊기지 않는다. 그 밖은 min(ℓ, ℓ0)."""
    if r["diverged"] or r["val_loss"] is None:
        return min(r.get("unigram_entropy") or H_UNIGRAM, r["l0"])
    return min(r["val_loss"], r["l0"])


def index(recs):
    """(d, bias, qk, lr, seed) -> 기록"""
    return {(r["cfg"]["d"], r["cfg"]["bias"] == "on", r["cfg"]["qk"] == "on", r["cfg"]["lr"], r["cfg"]["seed"]): r
            for r in recs}


def cell_matrix(ix, d, bias, qk, fn=value):
    """7개 학습률 × 시드 0~2의 min(ℓ, ℓ0)(fn으로 정의를 바꿀 수 있다). 빠진 런은 NaN."""
    V = np.full((len(GRID), len(SEEDS)), np.nan)
    for i, lr in enumerate(GRID):
        for j, s in enumerate(SEEDS):
            r = ix.get((d, bias, qk, lr, s))
            if r is not None:
                V[i, j] = fn(r)
    return V


def lrs_of(V):
    """V: (..., 7, 시드) → 학습률 민감도 (...)."""
    m = V.mean(axis=-1)
    return (m - m.min(axis=-1, keepdims=True)).mean(axis=-1)


def best_of(V):
    return V.mean(axis=-1).min(axis=-1)


def ci(x, level):
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(x, [a, 100 - a])
    return float(lo), float(hi)


def fmt_ci(est, c):
    return f"{est:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]"


def say(*a):
    print(*a, flush=True)


def g4(x):
    return "None" if x is None else f"{x:.4g}"


def g3(x):
    return "None" if x is None else f"{x:.3g}"


def pct(x):
    """상한 비율 표기: 10 이상은 정수, 그 아래는 유효숫자 두 자리(0.14, 3.7)."""
    return f"{x:.0f}" if x >= 10 else f"{x:.2g}"


def cell_name(k):
    return f"bias={'on' if k[0] else 'off'},qk={'on' if k[1] else 'off'}"


def finite(o):
    """JSON에 쓰기 전에 NaN·Inf(float, np.floating)를 None으로 바꾼다(엄격한 파서도 읽게). numpy 값은 파이썬 값으로."""
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    if isinstance(o, np.ndarray):
        return finite(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ----------------------------------------------------------------------------
# 구간과 판정 범주 (2026-12-25 재검토 반영, 본 실험 결과 전)
# ----------------------------------------------------------------------------
def resample(V, idx):
    """학습률마다 시드를 다시 뽑은 표본. V: (7, 시드), idx: (B, 7, 시드) → (B, 7, 시드)."""
    return np.take_along_axis(V[None].repeat(len(idx), 0), idx, axis=2)


def seed_lrs(V):
    """시드마다 따로 계산한 LRS(ℓ*도 그 시드 안에서). V: (7, 시드) → (시드,)."""
    return np.array([float(lrs_of(V[:, j:j + 1])) for j in range(V.shape[1])])


def t_quantile(level, df):
    """t 분포의 양측 level 분위수. 자유도 2는 닫힌 식 L·sqrt(2/(1−L²))(0.95 → 4.303, 0.983 → 7.649).
    그 밖은 scipy가 있으면 scipy, 없으면 NaN."""
    if df == 2:
        return level * math.sqrt(2 / (1 - level ** 2))
    try:
        from scipy.stats import t as tdist
        return float(tdist.ppf((1 + level) / 2, df))
    except Exception:
        return float("nan")


def t_ci(x, level):
    """시드별 값 x(같은 비교를 시드마다 계산한 값)의 t 구간(자유도 n−1). est는 시드별 값의 평균이라
    부트스트랩 쪽 est(시드 평균 곡선으로 계산)와 다를 수 있다."""
    x = np.asarray(x, float)
    n = len(x)
    est = float(x.mean()) if n else float("nan")
    if n < 2:
        return {"est": est, "ci": (float("nan"), float("nan")), "level": level, "n": n}
    h = t_quantile(level, n - 1) * float(x.std(ddof=1)) / math.sqrt(n)
    return {"est": est, "ci": (est - h, est + h), "level": level, "n": n}


def side(c):
    """구간이 0 아래면 −1, 0 위면 +1, 0을 포함하거나 NaN이면 0."""
    return -1 if c[1] < 0 else (1 if c[0] > 0 else 0)


def category(boot_c, t_c):
    """판정 범주: 두 구간이 같은 쪽으로 0을 빼면 lower/higher. 부트스트랩만 0을 빼면(t 구간이 0을 포함하거나
    반대쪽) boot_only_lower/boot_only_higher. 그 밖은 none."""
    sb, st = side(boot_c), side(t_c)
    if sb and sb == st:
        return "lower" if sb < 0 else "higher"
    if sb:
        return "boot_only_lower" if sb < 0 else "boot_only_higher"
    return "none"


def rule_stats(ix, d, keys, idx, fn=value):
    """값 규칙 fn으로 칸마다 행렬, LRS와 최적 loss(점추정·부트스트랩·시드별). 덜 찬 칸은 L 등에 넣지 않는다."""
    st = {"V": {}, "L": {}, "Lb": {}, "Ls": {}, "best": {}, "bestb": {}, "bests": {}}
    for k in keys:
        v = cell_matrix(ix, d, k[0], k[1], fn=fn)
        st["V"][k] = v
        if np.isnan(v).any():
            continue
        vb = resample(v, idx)
        st["L"][k], st["Lb"][k], st["Ls"][k] = float(lrs_of(v)), lrs_of(vb), seed_lrs(v)
        st["best"][k], st["bestb"][k], st["bests"][k] = float(best_of(v)), best_of(vb), v.min(axis=0)
    return st


def compare(st, k1, k0, level):
    """ΔLRS = LRS(k1) − LRS(k0)의 (부트스트랩 결과, 시드별 t 결과). 칸이 덜 찼으면 None."""
    if k1 not in st["L"] or k0 not in st["L"]:
        return None
    b = {"est": st["L"][k1] - st["L"][k0], "ci": ci(st["Lb"][k1] - st["Lb"][k0], level), "level": level}
    return b, t_ci(st["Ls"][k1] - st["Ls"][k0], level)


def q4_of(st, k1, k0):
    """Q4: 각자 최적 학습률의 검증 loss 차이(k1 − k0 = 없음 − 있음). 95% 부트스트랩과 시드별 t 구간(시드마다
    그 시드의 최적). '실질적 차이 없음'은 두 구간이 모두 ±0.02 안, 방향은 두 구간이 같은 쪽으로 0을 뺄 때만 쓴다
    (설계 §5.2 Q4의 두 문장은 함께 적용)."""
    if k1 not in st["best"] or k0 not in st["best"]:
        return None, None
    c = ci(st["bestb"][k1] - st["bestb"][k0], 0.95)
    t = t_ci(st["bests"][k1] - st["bests"][k0], 0.95)

    def within(z):
        return -Q4_MARGIN <= z[0] and z[1] <= Q4_MARGIN
    parts = ["실질적 차이 없음(±0.02 안)"] if within(c) and within(t["ci"]) else []
    cat = category(c, t["ci"])
    if cat in ("lower", "higher"):
        parts.append("bias 없음이 낮음" if cat == "lower" else "bias 없음이 높음")
    elif cat != "none":
        way = "bias 없음이 낮음" if cat == "boot_only_lower" else "bias 없음이 높음"
        parts.append(f"부트스트랩 구간만 0을 뺌(시드 3개라 거짓 검출 가능, 방향 {way})")
    return ({"est": st["best"][k1] - st["best"][k0], "ci": c, "verdict": ", ".join(parts) if parts else "판정 보류",
             "category": cat, "best_on": st["best"][k0], "best_off": st["best"][k1]}, t)


def q1_bound(db, db_t, dq):
    """설계 §5.2·§13.1-2·3·§13.3-3의 상한. x = ΔB 98.3% 부트스트랩 아래 끝 ÷ ΔQ 추정, x′ = 분모를 ΔQ 95% 구간의
    0에 가까운 끝으로, x_t = 분자를 시드별 t 구간 아래 끝으로(그 끝이 0 이상이면 H1 쪽 효과가 구간에 없으므로 0). 단위 %.
    (다)의 상한 문장은 x와 x_t가 모두 100 미만일 때만 쓴다(§13.3-3). 하나라도 100 이상이면 (다′)."""
    x = 100 * abs(db["ci"][0]) / abs(dq["est"])
    xp = 100 * abs(db["ci"][0]) / abs(dq["ci"][1])
    t_lo = db_t["ci"][0] if db_t is not None else float("nan")
    xt = 100 * max(0.0, -t_lo) / abs(dq["est"]) if math.isfinite(t_lo) else None
    nums = f"x = {pct(x)}%, x′ = {pct(xp)}%, x_t = {'계산 불가' if xt is None else pct(xt) + '%'}"
    if x >= 100:
        note = "구간이 넓어 bias 제거의 효과가 QK-norm 효과보다 작다고도 말할 수 없음(§13.1-3)"
        text = f"{note}: {nums}"
    elif xt is not None and xt >= 100:
        note = "시드별 t 구간을 넣으면 구간이 넓어 bias 제거의 효과가 QK-norm 효과보다 작다고도 말할 수 없음(§13.3-3)"
        text = f"{note}: {nums}"
    else:
        note = "ΔQ의 불확실성을 넣으면 QK-norm 효과보다 작다고 말할 수 없음" if xp >= 100 else None
        text = (f"효과가 있더라도 QK-norm 효과의 {pct(x)}% 이하(ΔQ 구간을 반영하면 {pct(xp)}% 이하, 시드별 t 구간 기준 "
                f"{'계산 불가' if xt is None else pct(xt) + '% 이하'})")
        if note:
            text += f"; {note}"
    informative = x < 100 and (xt is None or xt < 100)
    return {"x": x, "x_prime": xp, "x_t": xt, "informative": informative, "note": note}, text


# ----------------------------------------------------------------------------
def cmd_noise(args):
    ta, tb = args.pair.split(",")
    ra, rb = load(f"results_{ta}.jsonl"), load(f"results_{tb}.jsonl")
    if not ra or not rb:
        sys.exit(f"{ta}·{tb} 결과가 둘 다 있어야 한다")
    a, b = ra[-1], rb[-1]
    ca = np.load(RES / a["curves"])["ce"]
    cb = np.load(RES / b["curves"])["ce"]
    n = min(len(ca), len(cb))
    d = np.abs(ca[:n] - cb[:n])
    res = {"val_a": a["val_loss"], "val_b": b["val_loss"], "val_diff": abs(a["val_loss"] - b["val_loss"]),
           "train_ce_absdiff_max": float(d.max()), "train_ce_absdiff_mean_last500": float(d[-500:].mean()),
           "first_step_diff_gt_1e-4": int(np.argmax(d > 1e-4)) if (d > 1e-4).any() else None}
    say(json.dumps(res, ensure_ascii=False, indent=1))
    OUT.update(res)


def cmd_gate(args):
    """관문(설계 §6 P1, §11). 학습률마다 QK-norm 없음이 불안정하고(발산 또는 최대 attention logit > 1e3)
    같은 학습률의 QK-norm 있음이 발산하지 않는지 본다. 해석 세 가지를 모두 출력한다.
      ① 같은 bias 수준의 짝(처음 코드의 해석)
      ② bias 없음 짝(Wortsman 설정이자 본 실험 양성 대조와 같은 칸)
      ③ 문구 그대로: QK-norm 없음 중 하나 이상이 불안정하고 QK-norm 있음 두 런이 모두 발산하지 않음
    판정(2026-12-25, fp32 관문 결과를 보기 전에 정함): ②를 충족한 학습률이 있으면 '통과'(①도 충족).
    아직 빠진 칸이 있고 ②가 없으면 '결과 부족'. 칸이 다 찼는데 ①만 있으면 '사람 확인', ①도 없으면 '불통'.
    보강(2026-12-25 02시, 재검토 반영, fp32 관문 판정 전): 칸이 다 찼는데 ②는 없고 ③이 있으면 단서를 붙여 '통과'.
    ③이 있고 ②가 없으면 그 학습률에서 bias 없음 QK-norm 없음만 불안정하지 않은 모양(bias를 빼면 안정해지는 모양,
    H1을 가장 강하게 지지하는 결과)이다. 이때 본 실험을 열지 않으면 주 질문을 검정할 수 없다. 단서는 OUT['caveat']에
    남기고, 본 실험의 양성 대조(bias 없음 쪽 ΔQ)가 약할 수 있다는 뜻이다."""
    prec = args.precision
    ix = index(load(pred=lambda r: is_main(r, prec)))

    def unstable(r):
        return r["diverged"] or (r["max_att_logit"] or 0) > 1e3

    rows, missing = [], 0
    hit = {"same_bias": [], "bias_off": [], "both_on": []}
    for lr in GATE_LRS:
        c = {(b, q): ix.get((256, b, q, lr, 0)) for b in (True, False) for q in (False, True)}
        missing += sum(v is None for v in c.values())
        for b in (True, False):
            off, on = c[(b, False)], c[(b, True)]
            if off is None or on is None:
                rows.append({"bias": b, "lr": lr, "missing": True})
                say(f"bias={'on ' if b else 'off'} lr={lr:<5}: 칸 빠짐 (QK없음 {off is not None}, QK있음 {on is not None})")
                continue
            ok = unstable(off) and not on["diverged"]
            rows.append({"bias": b, "lr": lr, "pass": ok,
                         "qk_off": {"div": off["div_kind"], "div_step": off["div_step"], "att": off["max_att_logit"],
                                    "resid": off["max_resid"], "val": off["val_loss"]},
                         "qk_on": {"div": on["div_kind"], "div_step": on["div_step"], "att": on["max_att_logit"],
                                   "resid": on["max_resid"], "val": on["val_loss"]}})
            say(f"bias={'on ' if b else 'off'} lr={lr:<5}: QK없음 발산 {off['div_kind']}({off['div_step']}), "
                f"최대 logit {g4(off['max_att_logit'])}, 잔차 {g4(off['max_resid'])}, val {g4(off['val_loss'])} | "
                f"QK있음 발산 {on['div_kind']}({on['div_step']}), 최대 logit {g4(on['max_att_logit'])}, "
                f"잔차 {g4(on['max_resid'])}, val {g4(on['val_loss'])} → {'충족' if ok else '-'}")
            if ok:
                hit["same_bias"].append([b, lr])
                if not b:
                    hit["bias_off"].append(lr)
        if all(v is not None for v in c.values()):
            if (any(unstable(c[(b, False)]) for b in (True, False))
                    and not any(c[(b, True)]["diverged"] for b in (True, False))):
                hit["both_on"].append(lr)
    basis, caveat = None, None
    if hit["bias_off"]:
        verdict, basis = "통과", "②"
    elif missing:
        verdict = "결과 부족"
    elif hit["both_on"]:
        verdict, basis = "통과", "③"
        caveat = ("bias 없음 짝(②)은 충족하지 않고 ③만 충족: 그 학습률에서 bias 없음 QK-norm 없음이 불안정하지 않았다"
                  "(bias를 빼면 안정해지는 모양). 본 실험의 양성 대조(bias 없음 쪽 ΔQ)가 약할 수 있다(설계 §11).")
    elif hit["same_bias"]:
        verdict = "사람 확인"
    else:
        verdict = "불통"
    say(f"\n관문({prec}): {verdict}{f' (근거 {basis})' if basis else ''} | ① 같은 bias 수준 {hit['same_bias']} | "
        f"② bias 없음 짝 {hit['bias_off']} | ③ QK있음 둘 다 {hit['both_on']} | 빠진 칸 {missing}")
    if caveat:
        say(f"단서: {caveat}")
    OUT.update({"precision": prec, "rows": rows, "verdict": verdict, "basis": basis, "caveat": caveat, "hits": hit,
                "missing": missing, "passed": hit["same_bias"]})


def cmd_p2(_):
    """P2 통과: (a) 칸별 발산 여부가 같다 (b) 수렴한 런의 최종 검증 loss 차이 평균 절댓값 ≤ 0.02
    (c) bias 효과(없음 − 있음)의 부호가 같다.
    (c)는 두 정밀도 모두에서 bias 수준 하나 이상이 발산하지 않은 학습률에서만 비교한다(2026-12-25, P2 결과를 보기 전에
    정함). 두 bias 수준이 모두 발산하면 둘 다 ℓ0라 차이는 ℓ0의 수치 잡음뿐이고, 한 정밀도에서만 모두 발산했다면 (a)가 이미
    깨진 것이기 때문이다. 비교하지 않은 학습률은 이유와 함께 남긴다. 런이 빠지면 판정하지 않는다('결과 부족').
    2026-12-25 재검토: (b)에 수렴한 짝이 없으면 b_ok는 None. 판정 순서는 결과 부족 → (a)가 깨지면 '일부 불통' →
    (b)나 (c)에 비교할 런이 없으면 '판정 불가((b)·(c) 비교 대상 없음)' → 나머지는 통과/일부 불통."""
    recs = load(pred=lambda r: is_main(r, "fp16") or is_main(r, "fp32"))
    i16 = index([r for r in recs if is_main(r, "fp16")])
    i32 = index([r for r in recs if is_main(r, "fp32")])
    rows, diffs, signs, missing, agree = [], [], [], 0, True
    for lr in (3e-3, 3e-2, 1e-1):
        pair = {}
        for bias in (True, False):
            k = (256, bias, False, lr, 0)
            a, b = i16.get(k), i32.get(k)
            if a is None or b is None:
                missing += 1
                rows.append({"lr": lr, "bias": bias, "missing": True})
                say(f"lr={lr:<5} bias={'on ' if bias else 'off'}: 런 빠짐 (fp16 {a is not None}, fp32 {b is not None})")
                continue
            agree &= a["diverged"] == b["diverged"]
            if not a["diverged"] and not b["diverged"]:
                diffs.append(abs(a["val_loss"] - b["val_loss"]))
            pair[bias] = (a, b)
            rows.append({"lr": lr, "bias": bias, "fp16": [a["div_kind"], a["val_loss"], a["div_step"]],
                         "fp32": [b["div_kind"], b["val_loss"], b["div_step"]], "skip_frac16": a["skip_frac"],
                         "max_resid16": a["max_resid"], "max_resid32": b["max_resid"]})
            say(f"lr={lr:<5} bias={'on ' if bias else 'off'}: fp16 {a['div_kind']} {g4(a['val_loss'])} | "
                f"fp32 {b['div_kind']} {g4(b['val_loss'])} | fp16 건너뜀 {a['skip_frac']:.3%} | "
                f"잔차 최대 fp16 {g4(a['max_resid'])} fp32 {g4(b['max_resid'])}")
        if len(pair) == 2:
            both16 = pair[True][0]["diverged"] and pair[False][0]["diverged"]
            both32 = pair[True][1]["diverged"] and pair[False][1]["diverged"]
            if both16 or both32:
                signs.append({"lr": lr, "comparable": False,
                              "why": f"두 bias 수준이 모두 발산(fp16 {both16}, fp32 {both32})"})
                continue
            s16 = int(np.sign(value(pair[False][0]) - value(pair[True][0])))
            s32 = int(np.sign(value(pair[False][1]) - value(pair[True][1])))
            signs.append({"lr": lr, "comparable": True, "s16": s16, "s32": s32, "agree": s16 == s32})
    mean_diff = float(np.mean(diffs)) if diffs else None
    comp = [x for x in signs if x["comparable"]]
    c_ok = all(x["agree"] for x in comp) if comp else None
    if missing:
        verdict = "결과 부족"
    elif not agree:
        verdict = "일부 불통"
    elif not diffs or not comp:
        verdict = "판정 불가((b)·(c) 비교 대상 없음)"
    else:
        verdict = "통과" if mean_diff <= 0.02 and c_ok else "일부 불통"
    res = {"missing": missing,
           "a_div_agree": None if missing else agree,
           "b_mean_absdiff": mean_diff, "b_n": len(diffs),
           "b_ok": None if (missing or not diffs) else mean_diff <= 0.02,
           "c_sign_agree": None if (missing or not comp) else c_ok,
           "c_signs": signs, "rows": rows, "verdict": verdict}
    say(f"\nP2: {res['verdict']} | (a) 발산 일치 {res['a_div_agree']} (b) 평균 |차이| {g4(mean_diff)} "
        f"({len(diffs)}쌍) (c) 부호 {signs}")
    OUT.update(res)


# ----------------------------------------------------------------------------
def strat_perm(runs, rng):
    """학습률 층화 순열 검정. runs: [(lr, bias, diverged)]. 통계량 = Σ(없음 발산 − 있음 발산)."""
    g = defaultdict(list)
    for lr, b, e in runs:
        g[lr].append((b, e))
    stat = lambda S: sum((-1 if b else 1) * e for s in S for b, e in s)
    obs = stat(g.values())
    if not any(e for s in g.values() for _, e in s):
        return 0, None
    cnt = 0
    groups = [(np.array([b for b, _ in s]), np.array([e for _, e in s], dtype=int)) for s in g.values()]
    for _ in range(B_PERM):
        tot = 0
        for labs, es in groups:
            p = rng.permutation(labs)
            tot += int(((~p).astype(int) - p.astype(int)) @ es)
        cnt += abs(tot) >= abs(obs)
    return int(obs), cnt / B_PERM


def div_summary(runs, ix_pair, prng):
    """발산 비율(보강 포함): 층화 순열 검정, 범주, 짝 단위(같은 학습률·시드의 bias 있음/없음)."""
    obs, p = strat_perm([(r["cfg"]["lr"], r["cfg"]["bias"] == "on", r["diverged"]) for r in runs], prng)
    kinds = defaultdict(lambda: defaultdict(int))
    for r in runs:
        kinds["on" if r["cfg"]["bias"] == "on" else "off"][r["div_kind"] or "none"] += 1
    pairs = defaultdict(int)
    for r in runs:
        if r["cfg"]["bias"] != "on":
            continue
        o = ix_pair(r)
        if o is not None and r["diverged"] != o["diverged"]:
            pairs["on_only" if r["diverged"] else "off_only"] += 1
    return {"obs_off_minus_on": obs, "p": p, "kinds": {b: dict(v) for b, v in kinds.items()},
            "pairs": dict(pairs), "n": len(runs)}


def curve_e2(r):
    """곡선 파일(npz)의 E2(설계 §5.4): (log Z 평균의 마지막 유한값, log Z 평균의 유한 최댓값,
    출력 logit 최대의 유한 최댓값). 파일이 없거나 읽지 못하면 None."""
    rel = r.get("curves")
    if not rel:
        return None
    p = RES / rel
    if not p.is_file():
        return None
    try:
        with np.load(p) as z:
            lz = np.asarray(z["logz_mean"], float)
            lm = np.asarray(z["logit_max"], float)
    except Exception:
        return None
    fz, fm = lz[np.isfinite(lz)], lm[np.isfinite(lm)]
    return (float(fz[-1]) if fz.size else None, float(fz.max()) if fz.size else None,
            float(fm.max()) if fm.size else None)


def agg(vals, f):
    vals = [v for v in vals if v is not None]
    return float(f(vals)) if vals else None


# ----------------------------------------------------------------------------
# 2026-12-31 추가(본 실험 결과를 보기 전, 설계 §11): 격자 전체 손실 튐, 더 엄격한 실패 기준 재판정. 둘 다 판정에 쓰지 않는다.
# ----------------------------------------------------------------------------
def load_ce(r):
    """곡선 파일의 step별 훈련 loss(ce). 파일이 없거나 ce가 없거나 읽지 못하면 None."""
    rel = r.get("curves")
    if not rel:
        return None
    p = RES / rel
    if not p.is_file():
        return None
    try:
        with np.load(p) as z:
            return np.asarray(z["ce"], np.float64) if "ce" in z.files else None
    except Exception:
        return None


def recovery_step(ce, warmup, gap, steps):
    """train.py의 회복 실패 판정을 gap·steps만 바꿔 다시 한다. 처음 걸린 step, 안 걸리면 None. NaN·Inf step은
    이동평균 창에 넣지 않고 연속 횟수도 바꾸지 않는다(train.py와 같음). 합은 train.py처럼 창 안에서 앞에서부터 더한다."""
    win = deque(maxlen=MA_WIN)
    min_ma, bad = math.inf, 0
    for step, c in enumerate(ce.tolist()):
        if not math.isfinite(c):
            continue
        win.append(c)
        if len(win) == MA_WIN:
            ma = sum(win) / MA_WIN
            min_ma = min(min_ma, ma)
            if step >= warmup and ma >= min_ma + gap:
                bad += 1
                if bad >= steps:
                    return step
            else:
                bad = 0
    return None


def strict_flags(recs):
    """격자 런(7점 × 시드 0~2)마다 STRICT 기준별 실패 여부: 이미 실패한 런은 True, 곡선이 없으면 None, 그 밖은
    재판정 결과. 주 기준(RECOVER_GAP·RECOVER_STEPS)으로 다시 한 판정이 기록(회복 실패면 그 step, 끝까지 학습한
    런이면 None)과 같은지도 센다(재현 확인. 수치적 발산 런은 보지 않는다)."""
    flags = {}
    chk = {"n_grid": 0, "same": 0, "diff": [], "no_curve": []}
    names = [s[0] for s in STRICT]
    for r in recs:
        c = r["cfg"]
        if c["lr"] not in GRID or c["seed"] not in SEEDS:
            continue
        chk["n_grid"] += 1
        kind = r["div_kind"]
        ce = None
        if kind != "numeric":
            ce = load_ce(r)
            if ce is None:
                chk["no_curve"].append(r["key"])
            else:
                got = recovery_step(ce, c["warmup"], RECOVER_GAP, RECOVER_STEPS)
                want = r["div_step"] if kind == "recovery" else None
                if got == want:
                    chk["same"] += 1
                else:
                    chk["diff"].append({"key": r["key"], "recorded": want, "replayed": got})
        if r["diverged"]:
            flags[r["key"]] = dict.fromkeys(names, True)
        elif ce is None:
            flags[r["key"]] = dict.fromkeys(names)
        else:
            flags[r["key"]] = {n: recovery_step(ce, c["warmup"], g, s) is not None for n, g, s, _ in STRICT}
    return flags, chk


def strict_width(ix, d, idx, flags, main_w):
    """한 크기의 엄격한 실패 기준 재판정(판정에 쓰지 않음). 기준마다 새로 실패로 센 격자 런 수(칸별), 양성 대조
    검출(두 구간 모두 0 아래), Q1 ΔB(98.3%)와 범주, QK 있음 ΔB, Q2 상호작용 범주를 낸다. 새로 실패로 센 런의 값은
    주 규칙대로 ℓ0. 곡선이 없는 런은 실패로 세지 않는다(재현 확인의 '곡선 없음' 수로 보고). 부트스트랩 표본은 주 분석과 같다."""
    keys = [TF, TT, FF, FT]
    out = {}
    for name, _, _, label in STRICT:
        def fn(r, name=name):
            if r["diverged"] or r["val_loss"] is None or (flags.get(r["key"]) or {}).get(name):
                return r["l0"]
            return min(r["val_loss"], r["l0"])
        st = rule_stats(ix, d, keys, idx, fn)
        new = {}
        for k in keys:
            rs = [ix.get((d, k[0], k[1], lr, s)) for lr in GRID for s in SEEDS]
            new[cell_name(k)] = sum(1 for r in rs if r is not None and not r["diverged"]
                                    and (flags.get(r["key"]) or {}).get(name))
        o = {"label": label, "new_fail": new}
        x = compare(st, FT, FF, 0.95)
        if x is not None:
            o["PC_dQ_bias_off"], o["PC_dQ_bias_off_t"] = x
            o["power"] = bool(x[0]["ci"][1] < 0 and x[1]["ci"][1] < 0)
        x = compare(st, TT, TF, 0.95)
        if x is not None:
            o["dQ_bias_on"], o["dQ_bias_on_t"] = x
        x = compare(st, FF, TF, LEV3)
        if x is not None:
            o["Q1_dB_qk_off"], o["Q1_dB_qk_off_t"] = x
            o["Q1_category"] = category(x[0]["ci"], x[1]["ci"])
        x = compare(st, FT, TT, LEV3)
        if x is not None:
            o["dB_qk_on"], o["dB_qk_on_t"] = x
        if all(k in st["L"] for k in keys):
            L, Lb, Ls = st["L"], st["Lb"], st["Ls"]
            c = ci((Lb[FF] - Lb[TF]) - (Lb[FT] - Lb[TT]), 0.95)
            t = t_ci((Ls[FF] - Ls[TF]) - (Ls[FT] - Ls[TT]), 0.95)
            o["Q2_interaction"] = {"est": (L[FF] - L[TF]) - (L[FT] - L[TT]), "ci": c, "level": 0.95,
                                   "category": category(c, t["ci"])}
            o["Q2_interaction_t"] = t
        same = {}
        if "power" in o:
            same["power"] = o["power"] == main_w.get("power_main")
        if "Q1_category" in o and "Q1_category" in main_w:
            same["Q1_category"] = o["Q1_category"] == main_w["Q1_category"]
        if "Q2_interaction" in o and "Q2_interaction" in main_w:
            mc = category(main_w["Q2_interaction"]["ci"], main_w["Q2_interaction_t"]["ci"])
            same["Q2_category"] = o["Q2_interaction"]["category"] == mc
        o["same_as_main"] = same
        out[name] = o
    return out


def strict_lines(d, s):
    out = [f"[폭 {d}]"]
    for name, o in s.items():
        parts = [f"새 실패 {o['new_fail']}"]
        if "PC_dQ_bias_off" in o:
            t = o["PC_dQ_bias_off_t"]
            parts.append(f"양성 대조 ΔQ(bias 없음) {fmt_ci(o['PC_dQ_bias_off']['est'], o['PC_dQ_bias_off']['ci'])} | 시드별 t "
                         f"{fmt_ci(t['est'], t['ci'])} → 검출 {o['power']}")
        if "Q1_dB_qk_off" in o:
            t = o["Q1_dB_qk_off_t"]
            parts.append(f"Q1 ΔB {fmt_ci(o['Q1_dB_qk_off']['est'], o['Q1_dB_qk_off']['ci'])} ({LEV3:.1%}) | 시드별 t "
                         f"{fmt_ci(t['est'], t['ci'])} → 범주 {o['Q1_category']}")
        if "dB_qk_on" in o:
            t = o["dB_qk_on_t"]
            parts.append(f"ΔB(QK 있음) {fmt_ci(o['dB_qk_on']['est'], o['dB_qk_on']['ci'])} | 시드별 t {fmt_ci(t['est'], t['ci'])}")
        if "Q2_interaction" in o:
            q2 = o["Q2_interaction"]
            parts.append(f"Q2 상호작용 {fmt_ci(q2['est'], q2['ci'])} → 범주 {q2['category']}")
        parts.append(f"주 기준과 같음 {o['same_as_main']}")
        out.append(f"  {o['label']}: " + "\n     ".join(parts))
    return out


def spikes_grid(rs):
    """격자 전체(7점 × 시드 0~2) 손실 튐: 사전 지정 방식(쓸 만한 학습률)과 같은 모델별 1,000 step당 횟수의 평균
    (관측 step이 없는 모델은 0)과, 횟수 합 ÷ 관측 step 합 × 1,000. 일찍 멈춘 모델은 관측한 step만 센다."""
    ks = (1.25, 1.5, 2.0)
    obs = sum(r["spikes"].get("obs_steps") or 0 for r in rs)
    return {"mean_per1k": {k: float(np.mean([r["spikes"][f"per1k_x{k}"] or 0 for r in rs])) if rs else None for k in ks},
            "pooled_per1k": {k: 1000.0 * sum(r["spikes"].get(f"x{k}") or 0 for r in rs) / obs if obs else None
                             for k in ks},
            "n": len(rs), "n_no_obs": sum(1 for r in rs if not r["spikes"].get("obs_steps"))}


def describe(ix, d, keys, M, W, U):
    """기술 통계(설계 §13.1-6, 판정에 쓰지 않음). 칸별 LRS와 부트스트랩 95% 구간·ℓ*·각자 최적 학습률·실패 런 수,
    ΔB의 학습률별 분해(합이 ΔB), 두 칸 모두 실패 런이 없는 학습률만의 LRS·ΔB, Q4의 학습률별 짝 차이."""
    out = {"cells": {}, "dB_by_lr": {}, "no_fail": {}, "Q4_by_lr": {}}
    fail = {}
    for k in keys:
        if k not in M["L"]:
            continue
        runs = [[ix[(d, k[0], k[1], lr, s)] for s in SEEDS] for lr in GRID]
        fail[k] = np.array([[bool(r["diverged"]) for r in row] for row in runs])
        kinds = defaultdict(int)
        for row in runs:
            for r in row:
                if r["diverged"]:
                    kinds[r["div_kind"]] += 1
        m = M["V"][k].mean(axis=1)
        i = int(np.argmin(m))
        out["cells"][cell_name(k)] = {"LRS": M["L"][k], "ci95": ci(M["Lb"][k], 0.95), "l_star": float(m[i]),
                                      "best_lr": GRID[i], "n_fail": int(fail[k].sum()), "fail_kinds": dict(kinds),
                                      "LRS_wortsman": W["L"][k], "LRS_unigram": U["L"][k]}
    for q in (False, True):
        k1, k0 = (False, q), (True, q)          # k1: bias 없음, k0: bias 있음
        if k1 not in fail or k0 not in fail:
            continue
        qn = f"qk={'on' if q else 'off'}"
        m1, m0 = M["V"][k1].mean(axis=1), M["V"][k0].mean(axis=1)
        out["dB_by_lr"][qn] = {lr: float(c) for lr, c in zip(GRID, ((m1 - m1.min()) - (m0 - m0.min())) / len(GRID))}
        ok = ~(fail[k1].any(axis=1) | fail[k0].any(axis=1))
        nf = {"lrs": [lr for lr, o in zip(GRID, ok) if o], "LRS_off": None, "LRS_on": None, "dB": None}
        if ok.any():
            a1, a0 = m1[ok], m0[ok]
            nf["LRS_off"], nf["LRS_on"] = float((a1 - a1.min()).mean()), float((a0 - a0.min()).mean())
            nf["dB"] = nf["LRS_off"] - nf["LRS_on"]
        out["no_fail"][qn] = nf
        b1, b0 = int(np.argmin(m1)), int(np.argmin(m0))
        out["Q4_by_lr"][qn] = {"diff_off_minus_on": {lr: float(x) for lr, x in zip(GRID, m1 - m0)},
                               "best_lr_off": GRID[b1], "best_lr_on": GRID[b0], "same_best_lr": b1 == b0}
    return out


def width_stats(ix, d, V, complete, idx):
    """한 크기의 계산(출력은 하지 않는다). 부트스트랩 표본 idx는 네 칸과 세 값 규칙이 함께 쓴다."""
    keys = list(V)
    M = rule_stats(ix, d, keys, idx, value)
    W = rule_stats(ix, d, keys, idx, value_w)       # 보조: Wortsman 정의 그대로(설계 §11)
    U = rule_stats(ix, d, keys, idx, value_u)       # 기술 통계·민감도: 실패 런 = 유니그램 엔트로피(§13.1-6)
    w = {"n_complete": sum(complete.values()), "LRS": {cell_name(k): M["L"].get(k) for k in keys}}
    for name, k1, k0, lev in COMPARE:
        x = compare(M, k1, k0, lev)
        if x is not None:
            w[name], w[name + "_t"] = x
    for grp, st in (("sens_wortsman", W), ("sens_unigram", U)):
        w[grp] = {}
        for name, k1, k0, lev in SENS:
            x = compare(st, k1, k0, lev)
            if x is not None:
                w[grp][name] = {**x[0], "t": x[1]}
    # 양성 대조(§5.2)와 Q1 범주를 세 값 규칙으로 구한다. 양성 대조가 규칙에 따라 갈리면 그 크기는 검출력 없음.
    pw, c1, pcm = {}, {}, None
    for rn, st in (("main", M), ("wortsman", W), ("unigram", U)):
        x = compare(st, FT, FF, 0.95)
        if rn == "main":
            pcm = x
        pw[rn] = bool(x is not None and x[0]["ci"][1] < 0 and x[1]["ci"][1] < 0)
        x = compare(st, FF, TF, LEV3)
        c1[rn] = category(x[0]["ci"], x[1]["ci"]) if x is not None else None
    robust = len(set(pw.values())) == 1
    power = pw["main"] and robust
    w.update({"power_confirmed": power, "power_main": pw["main"], "power_robust": robust, "power_by_rule": pw})
    if not robust:
        w["power_note"] = "양성 대조 판정이 실패 런 값 규칙에 민감"
    if not power:       # 검출력이 없는 이유(2026-12-25 최종 검증: 전체 단서 문구가 이유를 틀리게 적던 것을 고침)
        if pcm is None:
            w["power_reason"] = "양성 대조 계산 불가(칸 미완료)"
        elif not pcm[0]["ci"][1] < 0:
            w["power_reason"] = "주 규칙 부트스트랩 구간이 0 아래 아님"
        elif not pcm[1]["ci"][1] < 0:
            w["power_reason"] = "주 규칙 시드별 t 구간이 0 아래 아님(부트스트랩 구간만 0 아래)"
        else:
            w["power_reason"] = "실패 런 값 규칙에 민감(주 규칙은 두 구간 모두 0 아래)"
    if "PC_dQ_bias_off" in w and M["L"].get(FF):
        w["PC_dQ_rel"] = w["PC_dQ_bias_off"]["est"] / M["L"][FF]
    # Q1(98.3%): 범주가 규칙에 따라 갈리면 판정 보류. 검출력이 없는 크기는 §13.1-1.
    if "Q1_dB_qk_off" in w:
        cm = c1["main"]
        w["Q1_category"], w["Q1_category_by_rule"] = cm, c1
        if c1["wortsman"] != cm or c1["unigram"] != cm:
            v = f"판정 보류(실패 런 값 규칙에 민감): 주 {cm}, Wortsman {c1['wortsman']}, 유니그램 {c1['unigram']}"
            if not power:
                v += "; 이 크기에서 양성 대조 미검출"
        elif not power:
            v = ("판정 보류(이 크기에서 양성 대조 미검출)" if cm == "none"
                 else Q1_TEXT[cm] + " (이 크기에서는 양성 대조를 검출하지 못했다)")
        else:
            v = Q1_TEXT[cm]
            dq, db = w["PC_dQ_bias_off"], w["Q1_dB_qk_off"]
            if cm == "none" and dq["est"] < 0 and db["ci"][0] < 0:
                w["Q1_bound"], txt = q1_bound(db, w["Q1_dB_qk_off_t"], dq)
                v += "; " + txt
        w["Q1_verdict"] = v
        w["Q1_dB_seedwise"] = (M["Ls"][FF] - M["Ls"][TF]).tolist()
    if FT in M["Ls"] and TT in M["Ls"]:
        w["dB_qk_on_seedwise"] = (M["Ls"][FT] - M["Ls"][TT]).tolist()
    # Q2: 상호작용 = ΔB(QK 없음) − ΔB(QK 있음). differs는 두 구간이 같은 쪽으로 0을 뺄 때만 True.
    if all(k in M["L"] for k in keys):
        L, Lb, Ls = M["L"], M["Lb"], M["Ls"]
        c = ci((Lb[FF] - Lb[TF]) - (Lb[FT] - Lb[TT]), 0.95)
        t = t_ci((Ls[FF] - Ls[TF]) - (Ls[FT] - Ls[TT]), 0.95)
        cat = category(c, t["ci"])
        w["Q2_interaction"] = {"est": (L[FF] - L[TF]) - (L[FT] - L[TT]), "ci": c, "level": 0.95,
                               "differs": cat in ("lower", "higher"), "boot_only": cat.startswith("boot_only")}
        w["Q2_interaction_t"] = t
    for q in (False, True):
        x, t = q4_of(M, (False, q), (True, q))
        if x is not None:
            name = f"Q4_best_qk_{'on' if q else 'off'}"
            w[name], w[name + "_t"] = x, t
    # 해석 메모: bias 없음 쪽 검출력은 없는데 bias 있음 쪽 ΔQ는 두 구간 모두 0 아래(§13.3-5). bias 없음 쪽 양성 대조를
    # 계산하지 못했으면(칸 미완료) 메모의 전제가 없으므로 사실만 적는다(2026-12-25 최종 검증)
    if not power and "dQ_bias_on" in w and w["dQ_bias_on"]["ci"][1] < 0 and w["dQ_bias_on_t"]["ci"][1] < 0:
        if "PC_dQ_bias_off" in w:
            w["note_bias_on_pc"] = NOTE_BIAS_ON
        else:
            w["note_bias_on_pc_partial"] = "bias 있음 쪽 ΔQ만 계산됨(bias 없음 쪽 칸 미완료), §13.3-5 메모는 남기지 않음"
    # 민감도(2026-12-25 재검토, 설계 §11): 폭 256은 관문 런(시드 0)을 뺀 시드 1·2만의 점추정(구간 없음, 판정에 쓰지 않음)
    if d == 256:
        cols = [SEEDS.index(1), SEEDS.index(2)]
        s12 = {k: float(lrs_of(V[k][:, cols])) for k in keys if complete[k]}

        def dd(k1, k0):
            return s12[k1] - s12[k0] if k1 in s12 and k0 in s12 else None
        w["seeds12"] = {"LRS": {cell_name(k): s12.get(k) for k in keys}, "dQ_bias_off": dd(FT, FF),
                        "dQ_bias_on": dd(TT, TF), "dB_qk_off": dd(FF, TF), "dB_qk_on": dd(FT, TT),
                        "interaction": (s12[FF] - s12[TF]) - (s12[FT] - s12[TT]) if len(s12) == 4 else None}
    w["desc"] = describe(ix, d, keys, M, W, U)
    return w


def width_lines(d, w):
    """한 크기의 출력 줄. 양성 대조 단서를 붙인 뒤에 만든다."""
    tag = " [§5.2 단서]"
    out = [f"\n[폭 {d}] 칸 완성 {w['n_complete']}/4"]
    cells = w["desc"]["cells"]
    for name, x in w["LRS"].items():
        c = cells.get(name)
        if c is None:
            out.append(f"  LRS {name}: 미완료")
            continue
        out.append(f"  LRS {name}: {x:.4f} [95% {c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}] | ℓ* {c['l_star']:.4f} "
                   f"(lr {c['best_lr']:g}) | 실패 런 {c['n_fail']} {c['fail_kinds']} | Wortsman 정의 그대로 "
                   f"{c['LRS_wortsman']:.4f} | 유니그램 대체 {c['LRS_unigram']:.4f}")
    for k in ("PC_dQ_bias_off", "dQ_bias_on", "Q1_dB_qk_off", "dB_qk_on"):
        if k in w:
            t = w[k + "_t"]
            out.append(f"  {k}: {fmt_ci(w[k]['est'], w[k]['ci'])} ({w[k]['level']:.1%}) | 시드별 t "
                       f"{fmt_ci(t['est'], t['ci'])}{tag if w[k].get('caveat') else ''}")
    pw = w["power_by_rule"]
    out.append(f"  검출력 확인: {w['power_confirmed']} (주 규칙 {pw['main']}, Wortsman 정의 그대로 {pw['wortsman']}, "
               f"유니그램 대체 {pw['unigram']}){' | ' + w['power_note'] if w.get('power_note') else ''}"
               f"{' | 검출력 없음 이유: ' + w['power_reason'] if w.get('power_reason') else ''}")
    if "PC_dQ_rel" in w:
        out.append(f"  ΔQ 상대 크기(ΔQ / LRS(bias 없음, QK없음)): {w['PC_dQ_rel']:+.3f}")
    if "Q1_verdict" in w:
        cb = w["Q1_category_by_rule"]
        out.append(f"  Q1: {w['Q1_verdict']} | 시드별 ΔB {['%+.4f' % x for x in w['Q1_dB_seedwise']]}")
        out.append(f"  Q1 범주: 주 규칙 {cb['main']}, Wortsman 정의 그대로 {cb['wortsman']}, 유니그램 대체 {cb['unigram']}")
    if "Q1_bound" in w:
        b = w["Q1_bound"]
        out.append(f"  Q1 상한(%): x {g4(b['x'])}, x′ {g4(b['x_prime'])}, x_t {g4(b['x_t'])} | 정보 있음 "
                   f"{b['informative']}{' | ' + b['note'] if b['note'] else ''}")
    if "dB_qk_on_seedwise" in w:
        out.append(f"  QK 있음 시드별 ΔB {['%+.4f' % x for x in w['dB_qk_on_seedwise']]}")
    for grp, label in (("sens_wortsman", "보조(Wortsman 정의 그대로)"),
                       ("sens_unigram", "기술 통계(실패 런 = 유니그램 엔트로피)")):
        for k, x in w[grp].items():
            out.append(f"  {label} {k}: {fmt_ci(x['est'], x['ci'])} ({x['level']:.1%}) | 시드별 t "
                       f"{fmt_ci(x['t']['est'], x['t']['ci'])}{tag if x.get('caveat') else ''}")
    if "Q2_interaction" in w:
        q2, t = w["Q2_interaction"], w["Q2_interaction_t"]
        out.append(f"  Q2 상호작용: {fmt_ci(q2['est'], q2['ci'])} | 시드별 t {fmt_ci(t['est'], t['ci'])} → "
                   f"differs {q2['differs']}{' (부트스트랩 구간만 0을 뺌)' if q2['boot_only'] else ''}"
                   f"{tag if q2.get('caveat') else ''}")
    for q in ("off", "on"):
        k = f"Q4_best_qk_{q}"
        if k in w:
            t = w[k + "_t"]
            out.append(f"  Q4 (QK {q}) 최적 loss 차이: {fmt_ci(w[k]['est'], w[k]['ci'])} | 시드별 t "
                       f"{fmt_ci(t['est'], t['ci'])} → {w[k]['verdict']}")
    ds = w["desc"]
    for qn, x in ds["dB_by_lr"].items():
        out.append(f"  ΔB 학습률별 분해({qn}, 합 = ΔB): " + " ".join(f"{lr:g}:{v:+.4f}" for lr, v in x.items()))
        nf = ds["no_fail"][qn]
        lrs = ", ".join(f"{lr:g}" for lr in nf["lrs"])
        out.append(f"  실패 없는 학습률만({qn}; {lrs}): LRS 없음 {g4(nf['LRS_off'])}, 있음 {g4(nf['LRS_on'])}, "
                   f"ΔB {g4(nf['dB'])}")
        qd = ds["Q4_by_lr"][qn]
        out.append(f"  Q4 학습률별 짝 차이({qn}, 없음 − 있음): "
                   + " ".join(f"{lr:g}:{v:+.4f}" for lr, v in qd["diff_off_minus_on"].items())
                   + f" | 각자 최적 lr 없음 {qd['best_lr_off']:g}, 있음 {qd['best_lr_on']:g} (같음 {qd['same_best_lr']})")
    if "seeds12" in w:
        s = w["seeds12"]
        lt = ", ".join(f"{n} {g4(v)}" for n, v in s["LRS"].items())
        out.append(f"  시드 1·2만(관문 런 제외, 점추정): {lt} | ΔQ 없음 {g4(s['dQ_bias_off'])}, "
                   f"ΔQ 있음 {g4(s['dQ_bias_on'])}, ΔB QK없음 {g4(s['dB_qk_off'])}, ΔB QK있음 {g4(s['dB_qk_on'])}, "
                   f"상호작용 {g4(s['interaction'])}")
    if "note_bias_on_pc" in w:
        out.append(f"  메모: {w['note_bias_on_pc']}")
    if "note_bias_on_pc_partial" in w:
        out.append(f"  참고: {w['note_bias_on_pc_partial']}")
    return out


def cmd_main(_):
    """본 실험 분석(설계 §5, §13.1). 2026-12-25 재검토 반영(본 실험 결과 전, 사용자가 위임한 결정, 설계 §13):
    - 구간: 사전 등록한 짝 부트스트랩(4,000회)에 더해, 같은 비교를 시드마다 계산한 값 3개로 t 구간(자유도 2)을 낸다.
      양성 대조 검출과 Q1·Q2·Q4의 방향은 두 구간이 같은 쪽으로 0을 뺄 때만 쓴다.
    - 실패 런 값 민감도: 주 규칙, Wortsman 정의 그대로, 유니그램 엔트로피 대체로 양성 대조와 Q1 범주를 구한다.
      양성 대조가 갈리면 그 크기는 검출력 없음, Q1 범주가 갈리면 Q1은 판정 보류.
    - 검출력이 없는 크기의 Q1은 판정 보류나 단서(§13.1-1). 상한 x·x′·x_t(§13.1-2·3). 기술 통계(§13.1-6).
    - 어느 크기에서도 검출력이 없으면 단서를 폭별 출력보다 먼저 찍고 안정성 항목마다 caveat를 단다(§5.2).
    폭별 계산을 먼저 다 하고 출력한다. 부트스트랩 난수는 폭마다 한 번 뽑는 순서 그대로다.
    2026-12-31 추가(본 실험 결과 전, 설계 §11, 판정에 쓰지 않음): 손실 튐을 격자 전체(7점 × 시드 0~2)로도 집계하고,
    회복 실패 기준을 더 엄격하게 바꾼 재판정(STRICT)으로 양성 대조·Q1·QK 있음 ΔB·Q2를 다시 구한다. 재판정은 같은
    부트스트랩 표본을 쓰고 난수를 더 뽑지 않아 주 분석 출력은 바뀌지 않는다."""
    recs = load(pred=is_main)
    ix = index(recs)
    rng = np.random.default_rng(0)
    res = {"widths": {}}
    # 2026-12-31 추가(결과 전, 설계 §11): 엄격한 실패 기준 재판정용 표시. 난수를 쓰지 않아 주 분석의 표본은 그대로다.
    flags, strict_chk = strict_flags(recs)
    strict = {}
    say("== 학습률 민감도 LRS(Wortsman 식, 실패 런 값은 §4.4 주 규칙) · 짝 부트스트랩 4,000회 + 시드별 t 구간 ==")
    for d in WIDTHS:
        V = {(b, q): cell_matrix(ix, d, b, q) for b in (True, False) for q in (False, True)}
        complete = {k: not np.isnan(v).any() for k, v in V.items()}
        if not any(complete.values()):
            continue
        idx = rng.integers(0, len(SEEDS), size=(B_BOOT, len(GRID), len(SEEDS)))
        res["widths"][d] = width_stats(ix, d, V, complete, idx)
        strict[d] = strict_width(ix, d, idx, flags, res["widths"][d])

    # 양성 대조 단서 규칙(설계 §5.2): 어느 크기에서도 양성 대조가 0 아래가 아니면 bias 안정성 결론을 내리지 않는다
    any_power = any(w.get("power_confirmed") for w in res["widths"].values())
    res["any_power"] = any_power
    note = None
    if res["widths"] and not any_power:
        note = "[검출력이 확인된 크기가 없어(설계 §5.2·§13.3-1·§13.3-2) bias 안정성 결론을 내리지 않음] "
        res["stability_caveat"] = note
        res["power_reasons"] = {d: w.get("power_reason") for d, w in res["widths"].items()}
        say("\n" + note)
        say("  크기별 이유: " + ", ".join(f"폭 {d} {r}" for d, r in res["power_reasons"].items()))
        for w in res["widths"].values():
            if "Q1_verdict" in w:
                w["Q1_verdict"] = note + w["Q1_verdict"]
            for k in ("Q2_interaction", "dB_qk_on"):
                if k in w:
                    w[k]["caveat"] = note
            for grp in ("sens_wortsman", "sens_unigram"):
                for x in w[grp].values():
                    x["caveat"] = note
    for d, w in res["widths"].items():
        for line in width_lines(d, w):
            say(line)

    # 실패 런 값 규칙 민감도: 정체 문턱(유니그램 엔트로피) 근처에서 끝난 격자 런
    near = []
    for r in recs:
        c, t5 = r["cfg"], r.get("train_last500")
        if c["lr"] in GRID and c["seed"] in SEEDS and t5 is not None and math.isfinite(t5):
            if abs(t5 - (r.get("unigram_entropy") or H_UNIGRAM)) < NEAR_H:
                near.append({"key": r["key"], "div_kind": r["div_kind"], "train_last500": t5})
    res["near_unigram"] = near
    say(f"\n유니그램 엔트로피 문턱 근처 격자 런(|마지막 500 step 평균 − H| < {NEAR_H}): {len(near)}개")
    for x in near:
        say(f"  {x['key']} | 발산 {x['div_kind']} | 마지막 500 step 평균 {x['train_last500']:.4f}")

    # Q3: 크기 경향. §13.3-1·§13.3-2를 적용한다(2026-12-25 최종 검증, 본 실험 결과를 열기 전): 가장 큰 크기의 ΔB는
    # Q1 범주(두 구간이 같은 쪽으로 0을 뺌)로 보고, 단조성과 범주를 세 실패 런 값 규칙으로 각각 구해 갈리면 판정 보류.
    dbs = [(d, res["widths"][d]["Q1_dB_qk_off"]) for d in WIDTHS if d in res["widths"] and "Q1_dB_qk_off" in res["widths"][d]]
    if len(dbs) == 3:
        e = [x["est"] for _, x in dbs]

        def monotone(es):
            return (es[0] < 0 and es[1] < es[0] and es[2] < es[1]) or (es[0] > 0 and es[1] > es[0] and es[2] > es[1])

        def mono_dir(es):       # 단조 방향: -1 낮춤 쪽, +1 높임 쪽, 0 단조 아님
            return -1 if (es[0] < 0 and es[1] < es[0] and es[2] < es[1]) else (
                1 if (es[0] > 0 and es[1] > es[0] and es[2] > es[1]) else 0)

        def q3_one(es, c):
            return bool(monotone(es) and c in ("lower", "higher") and ((c == "lower") == (es[2] < 0)))
        mono = monotone(e)
        last = dbs[-1][1]["ci"]
        cr = res["widths"][dbs[-1][0]]["Q1_category_by_rule"]
        es_r = {"main": e}
        for rn, grp in (("wortsman", "sens_wortsman"), ("unigram", "sens_unigram")):
            try:
                es_r[rn] = [res["widths"][d][grp]["dB_qk_off"]["est"] for d, _ in dbs]
            except (KeyError, TypeError):
                es_r[rn] = None         # 그 규칙으로 ΔB를 계산하지 못함 → 규칙 일치를 확인할 수 없음(보류)
        by_rule = {rn: None if es_r[rn] is None else q3_one(es_r[rn], cr[rn]) for rn in es_r}
        # 규칙 일치는 참/거짓이 아니라 (단조 방향, 가장 큰 크기의 범주)로 비교한다(§13.3-9 둘째 항목, 2026-12-25 3차 검증:
        # 규칙마다 경향 방향이 반대여도 참/거짓이 같으면 '일치'로 보던 것을 고침)
        sig = {rn: None if es_r[rn] is None else (mono_dir(es_r[rn]), cr[rn]) for rn in es_r}
        robust = len(set(sig.values())) == 1
        trend = bool(by_rule["main"] and robust and any_power)
        nopow = [d for d, _ in dbs if not res["widths"][d].get("power_confirmed")]
        if trend:
            why = None
        elif not robust:        # 규칙에 따라 갈리면 주 규칙의 이유보다 먼저 보류를 쓴다(Q1과 같은 방식)
            why = f"판정 보류(실패 런 값 규칙에 민감): 규칙별 (단조 방향, 범주) {sig}"
        elif not mono:
            why = "주 규칙에서 단조 아님"
        elif cr["main"] in ("boot_only_lower", "boot_only_higher"):
            why = "가장 큰 크기가 부트스트랩 구간만 0을 뺌(시드별 t 구간은 0 포함이나 반대쪽)"
        elif not by_rule["main"]:
            why = f"가장 큰 크기의 Q1 범주가 {cr['main']}(경향 조건 불충족)"
        else:
            why = "검출력이 확인된 크기가 없음(§5.2)"
        res["Q3"] = {"dB": e, "monotone": mono, "largest_excludes_0": not (last[0] <= 0 <= last[1]),
                     "largest_category": cr["main"], "by_rule": by_rule, "sig": sig, "rule_robust": robust,
                     "widths_without_power": nopow, "trend": trend, "why_not": why}
        txt = "있음" if trend else "말하지 않음"
        if nopow and any_power:   # §13.1-1: 검출력이 없는 크기가 섞였으면 경향 여부와 상관없이 단서(모두 없으면 6번 단서만)
            res["Q3"]["caveat_power"] = f"폭 {', '.join(str(d) for d in nopow)}에서는 양성 대조를 검출하지 못했다"
            txt += f" ({res['Q3']['caveat_power']})"
        if note:
            res["Q3"]["caveat"] = note
        say(f"\nQ3: ΔB {['%+.4f' % x for x in e]} 단조 {mono}, 가장 큰 크기 범주 {cr['main']}(부트스트랩 구간만 보면 "
            f"0 제외 {res['Q3']['largest_excludes_0']}), 규칙별 {by_rule} → 경향 {txt}"
            f"{'; ' + why if why else ''}{' [§5.2 단서]' if note else ''}")

    # 보조: 발산 비율(보강 런 포함), 범주, 짝 단위
    say("\n== 같은 학습률 발산 비율(보강 포함) · 층화 순열 검정 20,000회 ==")
    res["divergence"] = {}
    prng = np.random.default_rng(1)
    for d in WIDTHS:
        for q in (False, True):
            runs = [r for r in recs if r["cfg"]["d"] == d and (r["cfg"]["qk"] == "on") == q]
            if not runs:
                continue
            x = div_summary(runs, lambda r: ix.get((d, False, q, r["cfg"]["lr"], r["cfg"]["seed"])), prng)
            if note:
                x["caveat"] = note
            k = f"d={d},qk={'on' if q else 'off'}"
            res["divergence"][k] = x
            p = x["p"]
            say(f"  {k}: {x['n']}런, 없음−있음 발산 {x['obs_off_minus_on']:+d}, p = {p if p is None else round(p, 3)} | "
                f"범주 {x['kinds']} | 짝 {x['pairs']}{' [§5.2 단서]' if note else ''}")

    # 민감도: 더 엄격한 실패 기준 재판정(2026-12-31 결과 전 추가, 설계 §11). 판정에 쓰지 않는다.
    say("\n== 더 엄격한 실패 기준 재판정(회복 실패 기준만 바꿈, 판정에 쓰지 않는 민감도 분석) ==")
    ch = strict_chk
    say(f"주 기준 재현 확인(곡선으로 다시 한 회복 실패 판정이 기록과 같은가, 격자 런 {ch['n_grid']}개 중 수치적 발산 제외): "
        f"같음 {ch['same']}, 다름 {len(ch['diff'])}, 곡선 없음 {len(ch['no_curve'])}")
    for x in ch["diff"][:10]:
        say(f"  다름: {x['key']} 기록 {x['recorded']} / 재판정 {x['replayed']}")
    for d, s in strict.items():
        for line in strict_lines(d, s):
            say(line)
    res["strict_failure"] = {"criteria": [{"name": n, "gap": g, "steps": s, "label": lab} for n, g, s, lab in STRICT],
                             "main_criterion": {"gap": RECOVER_GAP, "steps": RECOVER_STEPS, "ma_win": MA_WIN},
                             "replay_check": ch, "widths": strict}
    if note:
        res["strict_failure"]["caveat"] = note

    # 보조: 손실 튐(쓸 만한 학습률), 탐색 지표
    say("\n== 손실 튐(쓸 만한 학습률: 칸 최저 + 0.1 이내) · 탐색 지표 ==")
    res["cells"] = {}
    for d in WIDTHS:
        for q in (False, True):
            for b in (True, False):
                V = cell_matrix(ix, d, b, q)
                if np.isnan(V).all():
                    continue
                m = np.nanmean(V, axis=1)
                usable = [lr for lr, x in zip(GRID, m) if x <= np.nanmin(m) + USABLE]
                rs = [ix[(d, b, q, lr, s)] for lr in usable for s in SEEDS if (d, b, q, lr, s) in ix]
                sp = {k: float(np.mean([r["spikes"][f"per1k_x{k}"] or 0 for r in rs])) for k in (1.25, 1.5, 2.0)}
                # 격자 전체 집계(2026-12-31 결과 전 추가, 설계 §11): 쓸 만한 학습률 범위는 칸마다 넓이가 달라 세는
                # 모델 수가 달라지므로, 7점 × 시드 0~2 전체도 함께 낸다
                sg = spikes_grid([ix[(d, b, q, lr, s)] for lr in GRID for s in SEEDS if (d, b, q, lr, s) in ix])
                expl = {}
                for lr in GRID:
                    rr = [ix[(d, b, q, lr, s)] for s in SEEDS if (d, b, q, lr, s) in ix]
                    if rr:
                        e2 = [x for x in (curve_e2(r) for r in rr) if x is not None]
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)     # 모두 NaN인 칸
                            expl[lr] = {
                                "att_max": float(np.nanmax([r["max_att_logit"] or np.nan for r in rr])),
                                "resid_max": float(np.nanmax([r["max_resid"] or np.nan for r in rr])),
                                # 수치적 발산 런은 모델이 NaN이라 뺀다
                                "sink_frac_end": float(np.nanmean([np.nanmean(np.asarray(r["final_snapshot"]["sink_frac"],
                                                                                         float))
                                                                   for r in rr if r["div_kind"] != "numeric"])),
                                "logz_absmax": float(np.nanmax([r.get("max_logz_abs") or np.nan for r in rr])),
                                "logit_max_end": float(np.nanmax([r["final_snapshot"].get("logit_max", np.nan)
                                                                  for r in rr])),
                                # E2(설계 §5.4): 곡선 파일의 log Z 평균(마지막 유한값의 시드 평균, 유한 최댓값의
                                # 시드 최대)과 학습 중 최대 출력 logit(시드 최대). 곡선 파일이 없는 런은 뺀다.
                                "E2_logz_mean_last": agg([x[0] for x in e2], np.mean),
                                "E2_logz_mean_max": agg([x[1] for x in e2], max),
                                "E2_logit_max_train": agg([x[2] for x in e2], max),
                                "E2_n_curves": len(e2),
                                "fp16_range": sum(bool(r["fp16_range_flag"]) for r in rr),                         # E3
                                "n_div": sum(r["diverged"] for r in rr), "n": len(rr),
                                "flags": sum(r["precision_flag"] for r in rr)}
                name = f"d={d},qk={'on' if q else 'off'},bias={'on' if b else 'off'}"
                res["cells"][name] = {"usable_lrs": usable, "spikes_per1k": sp, "spikes_grid": sg, "explore": expl,
                                      "seed_mean": m.tolist()}
                say(f"  {name}: 쓸 만한 lr {usable} 손실 튐/1k {({k: round(v, 2) for k, v in sp.items()})}")
                say(f"     격자 전체({sg['n']}개 모델, 관측 step 없는 모델 {sg['n_no_obs']}개) 손실 튐/1k: 모델 평균 "
                    f"{({k: g3(v) for k, v in sg['mean_per1k'].items()})}, 관측 step 합 기준 "
                    f"{({k: g3(v) for k, v in sg['pooled_per1k'].items()})}")
                say("     lr별 최대 att logit " + " ".join(f"{lr:g}:{v['att_max']:.3g}" for lr, v in expl.items()))
                say("     lr별 최대 |log Z| " + " ".join(f"{lr:g}:{v['logz_absmax']:.3g}" for lr, v in expl.items()))
                say("     lr별 E2 log Z 평균(마지막) " + " ".join(f"{lr:g}:{g3(v['E2_logz_mean_last'])}"
                                                       for lr, v in expl.items()))
                say("     lr별 E2 학습 중 최대 logit " + " ".join(f"{lr:g}:{g3(v['E2_logit_max_train'])}"
                                                       for lr, v in expl.items()))
    res["precision_flag_runs"] = [r["key"] for r in recs if r.get("precision_flag")]
    revs = defaultdict(int)
    for r in recs:
        revs[r.get("code_rev", "기록 없음(2026-12-25 수정 전 코드)")] += 1
    res["code_revs"] = dict(revs)
    say(f"\n정밀도 영향 가능(건너뛴 step > 1%) 런 {len(res['precision_flag_runs'])}개: {res['precision_flag_runs']}")
    say(f"코드 버전별 런 수: {res['code_revs']}")
    OUT.update(res)


# ----------------------------------------------------------------------------
def cmd_s1(_):
    """선택 실험 S1(설계 §10, §13.1-7): 학습 위치 임베딩(pos='learned'), 폭 256, QK-norm 없음. 판정하지 않는 보조 결과.
    bias 있음·없음 칸의 LRS(주 규칙, Wortsman 정의 그대로), ΔB(98.3% 부트스트랩 + 시드별 t 구간, 범주는 본 실험 Q1과
    같은 규칙), Q4(95%)를 RoPE 폭 256 QK-norm 없음 칸과 나란히 낸다. ΔB(S1) − ΔB(RoPE)는 점추정만(탐색).
    같은 (bias, 학습률, 시드)에서 step 시간 중앙값(train_ms_per_step_median, 없는 옛 기록은 train_ms_per_step)을
    비교하고, S1 발산 비율은 층화 순열 검정을 한다. 부트스트랩 표본은 cmd_main의 첫 표본(시드 0 생성기의 첫 뽑기)과
    같아서, 본 실험 폭 256 칸이 차 있으면 RoPE 쪽 구간이 main 출력과 같다."""
    recs = load(pred=lambda r: is_main(r, pos="learned") or is_main(r))
    sel = {pos: [r for r in recs if r["cfg"]["pos"] == pos and r["cfg"]["d"] == 256 and r["cfg"]["qk"] == "off"]
           for pos in ("learned", "rope")}
    ix = {"S1": index(sel["learned"]), "RoPE": index(sel["rope"])}
    idx = np.random.default_rng(0).integers(0, len(SEEDS), size=(B_BOOT, len(GRID), len(SEEDS)))
    keys = [TF, FF]
    res = {"note": "판정하지 않는 보조 결과(설계 §13.1-7)", "n_runs": {"S1": len(sel["learned"]), "RoPE": len(sel["rope"])}}
    say("== S1(학습 위치 임베딩, 폭 256, QK-norm 없음) · 판정하지 않는 보조 결과(설계 §13.1-7) ==")
    for side_name, sx in ix.items():
        M = rule_stats(sx, 256, keys, idx, value)
        W = rule_stats(sx, 256, keys, idx, value_w)
        o = {"LRS": {cell_name(k): M["L"].get(k) for k in keys},
             "LRS_wortsman": {cell_name(k): W["L"].get(k) for k in keys}}
        for name, st in (("dB", M), ("dB_wortsman", W)):
            x = compare(st, FF, TF, LEV3)
            if x is not None:
                cat = category(x[0]["ci"], x[1]["ci"])
                o[name] = {**x[0], "category": cat, "verdict": "(판정 아님, 설계 §13.1-7) " + Q1_TEXT[cat]}
                o[name + "_t"] = x[1]
        x, t = q4_of(M, FF, TF)
        if x is not None:
            o["Q4"], o["Q4_t"] = {**x, "verdict": "(판정 아님, 설계 §13.1-7) " + x["verdict"]}, t
        res[side_name] = o
        say(f"\n[{side_name}] {len(sx)}런, 칸 완성 {sum(k in M['L'] for k in keys)}/2")
        for k in keys:
            say(f"  LRS {cell_name(k)}: {g4(M['L'].get(k))} (Wortsman 정의 그대로 {g4(W['L'].get(k))})")
        for name, label in (("dB", "ΔB"), ("dB_wortsman", "ΔB(Wortsman 정의 그대로)")):
            if name in o:
                t = o[name + "_t"]
                say(f"  {label}: {fmt_ci(o[name]['est'], o[name]['ci'])} ({o[name]['level']:.1%}) | 시드별 t "
                    f"{fmt_ci(t['est'], t['ci'])} → {o[name]['verdict']}")
        if "Q4" in o:
            say(f"  Q4 최적 loss 차이: {fmt_ci(o['Q4']['est'], o['Q4']['ci'])} | 시드별 t "
                f"{fmt_ci(o['Q4_t']['est'], o['Q4_t']['ci'])} → {o['Q4']['verdict']}")
    say("")
    for name, label in (("dB", "ΔB"), ("dB_wortsman", "ΔB(Wortsman 정의 그대로)")):
        if name in res["S1"] and name in res["RoPE"]:
            res[name + "_S1_minus_RoPE"] = res["S1"][name]["est"] - res["RoPE"][name]["est"]
            say(f"{label}: S1 − RoPE (점추정, 탐색) {res[name + '_S1_minus_RoPE']:+.4f}")

    # step 시간: 같은 (bias, 학습률, 시드)의 S1과 RoPE
    def ms(r):
        v = r.get("train_ms_per_step_median")
        return (v, False) if v is not None else (r.get("train_ms_per_step"), True)
    pairs = []
    for (d, b, q, lr, s), r1 in sorted(ix["S1"].items()):
        r0 = ix["RoPE"].get((d, b, q, lr, s))
        if r0 is None:
            continue
        (m1, f1), (m0, f0) = ms(r1), ms(r0)
        if not m1 or not m0:
            continue
        pairs.append({"bias": "on" if b else "off", "lr": lr, "seed": s, "S1_ms": m1, "RoPE_ms": m0,
                      "ratio": m1 / m0, "mean_fallback": f1 or f0,
                      "both_converged": not r1["diverged"] and not r0["diverged"]})

    def summ(ps):
        if not ps:
            return None
        return {"n": len(ps), "ratio_median": float(np.median([p["ratio"] for p in ps])),
                "S1_ms_median": float(np.median([p["S1_ms"] for p in ps])),
                "RoPE_ms_median": float(np.median([p["RoPE_ms"] for p in ps]))}
    res["step_time"] = {"all": summ(pairs), "bias_on": summ([p for p in pairs if p["bias"] == "on"]),
                        "bias_off": summ([p for p in pairs if p["bias"] == "off"]),
                        "both_converged": summ([p for p in pairs if p["both_converged"]]),
                        "n_mean_fallback": sum(p["mean_fallback"] for p in pairs), "pairs": pairs}
    say("\n== step 시간(같은 bias·학습률·시드, S1 ÷ RoPE) ==")
    for k in ("all", "bias_on", "bias_off", "both_converged"):
        x = res["step_time"][k]
        say(f"  {k}: " + ("짝 없음" if x is None else
                          f"{x['n']}쌍, 비율 중앙값 {x['ratio_median']:.3f} (S1 {x['S1_ms_median']:.1f} ms, "
                          f"RoPE {x['RoPE_ms_median']:.1f} ms)"))
    say(f"  중앙값이 없어 평균 step 시간으로 대신한 짝: {res['step_time']['n_mean_fallback']}")

    say("\n== S1 같은 학습률 발산 비율(보강 포함) · 층화 순열 검정 20,000회 ==")
    if sel["learned"]:
        x = div_summary(sel["learned"], lambda r: ix["S1"].get((256, False, False, r["cfg"]["lr"], r["cfg"]["seed"])),
                        np.random.default_rng(1))
        res["divergence"] = x
        p = x["p"]
        say(f"  S1: {x['n']}런, 없음−있음 발산 {x['obs_off_minus_on']:+d}, p = {p if p is None else round(p, 3)} | "
            f"범주 {x['kinds']} | 짝 {x['pairs']}")
    else:
        say("  S1 기록 없음")
    OUT.update(res)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    for name, f in (("noise", cmd_noise), ("gate", cmd_gate), ("p2", cmd_p2), ("main", cmd_main), ("s1", cmd_s1)):
        p = sub.add_parser(name)
        p.set_defaults(f=f, name=name)
        if name == "noise":
            p.add_argument("--pair", default="p0noise_c,p0noise_d", help="비교할 두 결과 태그")
        if name == "gate":
            p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
            p.add_argument("--out", default=None, help="결과 파일 이름(results_lm/<NAME>.json). 기본 analysis_gate_<정밀도>")
    a = ap.parse_args()
    a.f(a)
    RES.mkdir(parents=True, exist_ok=True)
    if a.name == "gate":
        out_name = a.out or f"analysis_gate_{a.precision}"
    else:
        out_name = f"analysis_{a.name}"
    if out_name.endswith(".json"):
        out_name = out_name[:-len(".json")]
    (RES / f"{out_name}.json").write_text(json.dumps(finite(OUT), ensure_ascii=False, indent=1, default=str),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
