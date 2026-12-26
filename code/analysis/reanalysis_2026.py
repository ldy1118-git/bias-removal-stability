"""연구 2(CIFAR-100 ResNet) 재분석 — 2026-12-26.

새 논문의 연구 2 숫자를 모두 이 스크립트 한 번 실행으로 낸다. 이후 연구 2의 숫자는 이 출력만 쓴다.

    python code/analysis/reanalysis_2026.py

출력 (results/reanalysis_2026/)
  reanalysis.json  숫자마다 키. paper_numbers(논문에 들어갈 숫자 목록, 출력 키 포함), corrections(이전 판과 다른 곳) 포함
  tables.md        표 9~12, 부록 A·B·D·E용 표(조건별·칸별 seed 수 포함)
  요약.md          논문에 들어갈 숫자 전체(id, 뜻, 값, 출력 키), 이전 보고서와 달라진 숫자와 이유, 남은 문제
  fig4_normalization_lr.png, fig5_cost_training.png

데이터와 재사용한 함수
  analysis.py의 데이터 선택을 그대로 쓴다: load(V100 우선, results_timing 포함), cond_rows(조건 정의, 30에폭만),
  HW_KEYS(하드웨어 확인 런), a18_a6000(사전 지정 보강 기준), hw_check(하드웨어 확인 기준 a·b·c).
  검정은 analysis.py의 mw_p(양측 정확 Mann-Whitney, 실패 = 동률 최하위)를 그대로 쓴다.
  boundary_lr·best_lr·lr_sens는 같은 규칙을 numpy로 다시 구현했다(부트스트랩을 벡터로 돌리려고). 같은 값이 나오는지
  analysis.py 함수와 대조해 checks에 적는다.
  이전 판 값의 재현(old_reproduced)은 analysis.py 함수를 그대로 불러 random.Random(0), B = 4,000으로 낸다.

난수
  SEED = 20261226 (numpy Generator). 부트스트랩 B = 200,000, 백분위 95% 구간(np.quantile, 선형 보간).
  B를 1만에서 20만으로 올린 이유: 값이 덩어리진 칸(예: 표준 ResNet 경계 직전)에서 B 1만의 구간 끝점은 몬테카를로
  표준편차가 0.1 안팎이라 소수 첫째 자리가 흔들렸다(독립 확인). 끝점마다 몬테카를로 표준오차를 20개 묶음
  (묶음당 1만)의 분위수 표준편차/√20으로 재서 checks.mc_se에 적고, 반올림이 ±2 표준오차 안에서 바뀔 수 있는 끝점을 따로 적는다.
  칸(같은 런 집합)마다 난수 흐름을 그 칸의 런 key@하드웨어 목록의 crc32와 SEED로 정한다. 그래서 같은 칸은 어느 표에서
  쓰여도 같은 부트스트랩 표본을 쓰고(이전 판 표 6과 표 8의 같은 칸 구간이 달랐던 문제), 다른 칸끼리는 독립이다.
  (메모리 때문에 표본 색인은 저장하지 않고 쓸 때마다 같은 흐름에서 다시 만든다. 결과는 같다.)
  층화 순열검정(실패 수, loss 급등)은 정확 분포로 p를 계산한다(실패 수: 학습률마다 초기하 분포의 합성곱,
  loss 급등: 학습률마다 라벨 배치를 모두 열거한 분포의 합성곱). 이전 판과 표 3의 '20,000회'와 맞추려고
  20,000회 몬테카를로 값도 함께 낸다(SEED에서 만든 별도 흐름).
  포함률 모의실험(checks.coverage_sim): seed [SEED, 7], 반복 1,000, 반복마다 부트스트랩 2,000.

구간의 지위 (독립 확인의 방법 문제 1·2와 포함률 모의실험을 반영해 12-26 수정)
  ① 조건별 최적: 주 구간은 학습률을 고정한 seed 부트스트랩(이전 판과 같은 정의, B만 20만)이고, 부트스트랩에서 최적 학습률이
     뽑힌 비율을 함께 낸다. 표본마다 최적 학습률을 다시 고른 '선택 포함' 백분위 구간은 민감도 분석으로 병기한다.
     최대값 통계량이라 선택 포함 백분위 구간은 넓어지지 않고 치우친다(점추정이 구간 끝 가까이에 놓이고, 고정 구간보다 좁은 칸도 있다).
     실제 칸 구조를 참값으로 둔 모의실험에서 세 부트스트랩 구간(고정, 선택 포함 백분위, 선택 포함 역백분위)의 포함률은 서로 비슷하고
     모두 명목보다 낮았다(seed 3~6개의 소표본 문제). Welch t 구간은 명목에 가까웠다. 그래서 ①·②·정규화 효과 차이·학습 길이에는
     Welch t 95% 구간을 함께 내고, 0 판정이 부트스트랩과 Welch t에서 다르면 표시한다(checks.ci_judgement_agreement).
  ③ 학습률 민감도: 사전 지정 정의 그대로(부트스트랩, 표본마다 최적 오차 재선택). 오차 상한 99 때문에 양쪽 모두 실패한 학습률에서
     (99 − 최적 오차) 항이 ①의 정확도 차이를 기계적으로 옮겨 온다. 분해(격자 평균 오차 차이 − 최적 오차 차이)와
     '양쪽 모두 모든 런이 실패한 학습률을 뺀 값'을 [결과 뒤 추가] 참고로 낸다.

부호: 차이는 언제나 (bias 없음 − bias 있음). 정규화 효과 차이 = bias 효과(정규화 없음) − bias 효과(BatchNorm).
  정확도에서는 음수가, 학습률 민감도에서는 양수가 'BatchNorm이 bias 제거의 손해를 줄였다'는 방향이다.
조건 이름: A→정규화 없음, N→BatchNorm, Nb(Nβ0)→BatchNorm(β=0), B→표준 ResNet, C→ViT 선형층 bias만 뺀 조건,
  D→ViT 상수 제거 조건. 코드 안의 글자 이름은 analysis.py와 맞추려고 남겼다.
"""
import itertools
import json
import math
import os
import statistics as st
import sys
import zlib
from collections import Counter, defaultdict

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as an  # noqa: E402  (import 때 결과 파일을 읽기만 한다. 파일 쓰기는 analysis.py의 __main__에서만 한다)

SEED = 20261226
B = 200_000
NBATCH = 20          # 몬테카를로 표준오차용 묶음 수(묶음당 B/20 = 10,000)
NMC = 20_000
SIM_R, SIM_B = 1_000, 2_000   # 포함률 모의실험 반복 수와 반복마다 부트스트랩 수
REPO = an._REPO
OUT = os.path.join(REPO, "results", "reanalysis_2026")
MINUS = "\u2212"
RL = math.log(100)
SPE = 390
ERR0 = 99.0

COND = ["A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B", "C", "D"]
LABEL = {"A10": "정규화 없음 10층", "A18": "정규화 없음 18층", "A34": "정규화 없음 34층",
         "N10": "BatchNorm 10층", "N18": "BatchNorm 18층", "N34": "BatchNorm 34층",
         "Nb18": "BatchNorm(β=0) 18층", "B": "표준 ResNet-18(배율 1)",
         "C": "ViT 선형층 bias만 뺀 조건", "D": "ViT 상수 제거 조건"}
SCALE = {"A10": 0.5, "A18": 0.354, "A34": 0.25, "N10": 0.5, "N18": 0.354, "N34": 0.25, "Nb18": 0.354, "B": 1.0}
# 기본 격자 = 2배 간격 점만. 2^¼ 간격으로 채운 점(정규화 없음 0.48·0.57·0.67, BatchNorm 7.61·9.05·10.8,
# BatchNorm(β=0)·표준 ResNet 3.81·4.53·5.38)을 뺀 것이다. '결과 전 격자'와 같은 뜻이 아니다: 표준 ResNet의 1.6·3.2·6.4는
# V100에서 0.05~0.8 결과가 나온 뒤(10-20 14:00~14:39), ViT 선형층 bias만 뺀 조건의 0.064·0.128은 0.0005~0.032 결과 뒤에
# 추가되었는데 둘 다 2배 간격이라 기본 격자에 들어간다(연구2_사실 r2-grid-09). ViT는 11점이 모두 2배 간격이라 두 정의가 같다.
_b2 = lambda lo, k: [round(lo * 2 ** i, 6) for i in range(k)]
BASE = {"A10": _b2(0.1, 5), "A18": _b2(0.1, 5), "A34": _b2(0.1, 5),
        "N10": _b2(0.05, 9), "N18": _b2(0.05, 9), "N34": _b2(0.05, 9), "Nb18": _b2(0.05, 9), "B": _b2(0.05, 9),
        "C": None, "D": None}
# [결과 뒤 추가, 참고] 그 조건의 첫 묶음 점(같은 조건의 결과가 나오기 전에 함께 돈 학습률)만. 정규화 없음은 기본 격자와 같고,
# BatchNorm 계열의 기본 9점은 11-15 사전 설계의 첫 격자라 기본 격자와 같다. 다른 곳만 둔다(r2-grid-08·09).
# 표준 ResNet: 0.05~0.8(1.6·3.2·6.4는 결과 뒤, 12.8·3.81·4.53·5.38은 11-15 고정 계획). ViT 선형층 bias만 뺀 조건: 0.0005~0.032.
# ViT 상수 제거 조건: 0.0005~0.128(시드 0~2가 한 묶음). ViT 0.00025·0.256은 11-15 고정 계획. seed는 모든 seed를 쓴다.
FIRST = {"B": _b2(0.05, 5), "C": _b2(0.0005, 7), "D": _b2(0.0005, 9)}

PAPER_NUMBERS = []   # 논문에 들어갈 숫자: id, what, value, where_used, old_value
CORRECTIONS = []     # 이전 판과 다른 곳
CHECKS = {}          # 재구현 대조와 데이터 점검


# ----------------------------------------------------------------------------
# 서식
# ----------------------------------------------------------------------------
def f(x, d=1, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", MINUS)


def fci(ci, d=1):
    if ci is None:
        return "–"
    return f"[{f(ci[0], d, True)}, {f(ci[1], d, True)}]"


def fp(p):
    if p is None:
        return "–"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def flr(lr):
    return "–" if lr is None else f"{lr:g}"


def num(id_, what, value, where, old=None, key=""):
    """key = reanalysis.json 안에서 값이 있는 곳(출력 키)."""
    d = {"id": id_, "what": what, "value": value, "where_used": where, "key": key}
    if old is not None:
        d["old_value"] = old
    PAPER_NUMBERS.append(d)


def corr(item, old, new, note="", kind="정정"):
    """kind: '정정'(정의·방법이 바뀌었거나 이전 값이 틀림) / '재추출 차이'(같은 정의·같은 자료. 이전 값은 analysis.py로
    그대로 재현되므로 차이는 B 4,000 몬테카를로 잡음뿐이다. 오류가 아니다)."""
    CORRECTIONS.append({"item": item, "old_value": old, "new_value": new, "note": note, "kind": kind})


def clean(o):
    """JSON으로 쓰기 전에 numpy 형을 바꾸고 실수를 소수 넷째 자리로 줄인다."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return None if math.isnan(x) else round(x, 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------
# 데이터 (analysis.py의 선택을 그대로 쓴다)
# ----------------------------------------------------------------------------
def cat(r):
    """paper_tables.cat과 같음: ok / nan(수치적 발산, 유한하지 않은 손실) / blowup / stuck / 그 밖."""
    if not r["diverged"]:
        return "ok"
    if r["reason"].startswith("nan") or r["reason"].startswith("nonfinite"):
        return "nan"
    return r["reason"].split("(")[0]


def steps_obs(r):
    import re
    m = re.match(r"nan_at_step_(\d+)", r["reason"])
    return int(m.group(1)) if m else r["epochs_completed"] * SPE


def mk(r):
    c = r["cfg"]
    return {"key": r["key"], "hw": r.get("_hw"), "lr": c["lr"], "bias": c["bias"], "seed": c["seed"],
            "fail": bool(r["diverged"]), "acc": None if r["diverged"] else r["test_acc"], "cat": cat(r),
            "spikes": r["loss_spikes"], "steps": steps_obs(r), "curve": r["loss_curve"],
            "ftl": r.get("final_train_loss"), "gmed": r.get("grad_norm_median"), "gp99": r.get("grad_norm_p99"),
            "epochs": c.get("epochs", 30), "diag": r.get("diag")}


def grid(runs):
    g = defaultdict(lambda: {True: [], False: []})
    for r in runs:
        g[r["lr"]][r["bias"]].append(r)
    for lr in g:
        for b in (True, False):
            g[lr][b].sort(key=lambda r: r["seed"])
    return dict(sorted(g.items()))


def ok(runs):
    return [r["acc"] for r in runs if not r["fail"]]


def mean(x):
    return st.mean(x) if x else None


def nfail(runs):
    return sum(r["fail"] for r in runs)


def vals(runs):
    return [-1e9 if r["fail"] else r["acc"] for r in runs]


def hw_comp(runs):
    c = Counter(r["hw"] for r in runs)
    return " + ".join(f"{h} {c[h]}" for h in ("V100", "A6000", "3090") if c[h])


ROWS = {n: [mk(r) for r in an.cond_rows(n)] for n in COND}
G = {n: grid(ROWS[n]) for n in COND}
GR = {n: an.grid(an.cond_rows(n)) for n in COND}   # analysis.py 형식(이전 판 재현용)
CHECKS["runs_per_condition"] = {n: len(ROWS[n]) for n in COND}
CHECKS["runs_total_sweep"] = sum(len(ROWS[n]) for n in COND)


# ----------------------------------------------------------------------------
# 부트스트랩 (칸마다 고정 난수 흐름)
# ----------------------------------------------------------------------------
def boot_idx(runs):
    """칸의 런 key@하드웨어 목록으로 정한 고정 흐름. 저장하지 않고 쓸 때마다 다시 만든다(같은 칸 → 같은 표본)."""
    tag = "\n".join(sorted(f"{r['key']}@{r['hw']}" for r in runs))
    rng = np.random.default_rng([SEED, zlib.crc32(tag.encode("utf-8"))])
    return rng.integers(0, len(runs), size=(B, len(runs)))


def boot_acc(runs, mode, fail_value=np.nan):
    """칸 하나의 부트스트랩 표본 (B, n).
    mode='all': 칸의 모든 런을 복원 추출(실패 = fail_value). 선택을 포함한 부트스트랩과 학습률 민감도에 쓴다.
    mode='ok' : 수렴 런만 복원 추출. 이전 판 diff_ci와 같은 방식이며 칸이 정해진 비교(경계 직전, 학습 길이)에 쓴다.
    실패가 없는 칸은 두 방식이 같은 런 집합이라 같은 표본을 쓴다."""
    rs = runs if mode == "all" else [r for r in runs if not r["fail"]]
    if not rs:
        return None
    v = np.array([fail_value if r["fail"] else r["acc"] for r in rs], dtype=float)
    return v[boot_idx(rs)]


def rowmean(M):
    """(B, n)에서 nan을 뺀 평균과 개수."""
    cnt = (~np.isnan(M)).sum(1)
    s = np.nansum(M, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return m, cnt


MCSE = []   # (tag, 끝점, 몬테카를로 표준오차)


def qci(x, tag="기타"):
    """백분위 95% 구간. 끝점마다 몬테카를로 표준오차(20개 묶음의 분위수 표준편차/√20)를 MCSE에 적는다."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    lo, hi = np.quantile(x, [0.025, 0.975])
    m = len(x) // NBATCH
    if m >= 1000:
        qb = np.array([np.quantile(x[i * m:(i + 1) * m], [0.025, 0.975]) for i in range(NBATCH)])
        se = qb.std(0, ddof=1) / math.sqrt(NBATCH)
        MCSE.append((tag, float(lo), float(se[0])))
        MCSE.append((tag, float(hi), float(se[1])))
    return [float(lo), float(hi)]


def basic_ci(est, reps, tag="기타"):
    """역백분위(basic) 95% 구간 [2θ̂ − q97.5, 2θ̂ − q2.5]. 선택 포함 부트스트랩의 치우침을 점추정 기준으로 뒤집은 것(참고)."""
    x = np.asarray(reps, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    lo, hi = np.quantile(x, [0.025, 0.975])   # 선택 포함 백분위와 같은 분위수(몬테카를로 표준오차는 그쪽에 이미 적힘)
    return [2 * est - float(hi), 2 * est - float(lo)]


def welch_ci(groups, signs, level=0.95):
    """독립 집단 평균의 선형결합 Σ sign·평균의 Welch–Satterthwaite t 구간. groups: 수렴 런 정확도 목록들."""
    est = sum(s * st.mean(g) for g, s in zip(groups, signs))
    v = [st.variance(g) / len(g) for g in groups]
    tot = sum(v)
    if tot == 0:
        return None
    df = tot ** 2 / sum(vi ** 2 / (len(g) - 1) for vi, g in zip(v, groups))
    h = sps.t.ppf(0.5 + level / 2, df) * math.sqrt(tot)
    return [est - h, est + h]


def ci_excl(ci):
    if ci is None:
        return None
    if ci[1] < 0:
        return "0 아래"
    if ci[0] > 0:
        return "0 위"
    return "0 포함"


def fixed_cell_rep(on, off):
    """칸이 정해진 bias 효과의 부트스트랩: 수렴 런 평균(없음) − 수렴 런 평균(있음)."""
    a, b_ = boot_acc(on, "ok"), boot_acc(off, "ok")
    if a is None or b_ is None:
        return None
    return b_.mean(1) - a.mean(1)


# ----------------------------------------------------------------------------
# 비교 ① 조건별 최적 학습률
# ----------------------------------------------------------------------------
def best_obs(g, b):
    """analysis.best_lr와 같은 규칙: 수렴 런 2개 이상인 학습률 중 수렴 런 평균이 가장 높은 학습률(동률이면 큰 학습률)."""
    cand = [(mean(ok(g[lr][b])), lr) for lr in g if len(ok(g[lr][b])) >= 2]
    return max(cand)[1] if cand else None


def best_sel_rep(g, b):
    """선택을 포함한 부트스트랩: 표본마다 모든 학습률 칸을 다시 뽑고(실패 포함) 같은 규칙으로 최적 학습률을 다시 고른다.
    이전 판(analysis.diff_ci)은 고른 칸의 수렴 런만 다시 뽑아 학습률 선택의 불확실성이 구간에 들어가지 않았다(구성안 facts-10).
    실패를 포함해 뽑는 이유: 최적 후보 자격(수렴 2개 이상)이 실패 수에 달려 있어서다. 최적 근처 칸에는 실패가 거의 없어
    수렴 런 평균은 이전 방식과 같다."""
    lrs, rows = [], []
    for lr in g:
        if not g[lr][b]:
            continue
        m, cnt = rowmean(boot_acc(g[lr][b], "all"))
        rows.append(np.where(cnt >= 2, m, -np.inf))
        lrs.append(lr)
    A = np.vstack(rows)
    idx = A.argmax(0)
    val = A.max(0)
    val[np.isinf(val)] = np.nan
    return val, np.array(lrs)[idx]


def best_effect(g, tag="best"):
    """주 구간 = ci_fixed(학습률 고정 seed 부트스트랩, 이전 판과 같은 정의). ci_sel(선택 포함 백분위)은 민감도 분석,
    ci_sel_basic(선택 포함 역백분위)과 ci_welch(Welch t, 고른 두 칸의 수렴 런)는 참고. sel_rep_below_est는 선택 포함
    부트스트랩 분포에서 점추정보다 작은 표본의 비율(0.5에서 멀수록 치우침이 크다)."""
    bo, bf = best_obs(g, True), best_obs(g, False)
    on, off = g[bo][True], g[bf][False]
    est = mean(ok(off)) - mean(ok(on))
    v1, l1 = best_sel_rep(g, True)
    v0, l0 = best_sel_rep(g, False)
    sel = v0 - v1
    fixed = fixed_cell_rep(on, off)
    out = {"lr_on": bo, "lr_off": bf, "acc_on": mean(ok(on)), "acc_off": mean(ok(off)), "diff": est,
           "ci_fixed": qci(fixed, f"{tag} 고정"), "ci_welch": welch_ci([ok(off), ok(on)], [1, -1]),
           "ci_sel": qci(sel, f"{tag} 선택 포함"), "ci_sel_basic": basic_ci(est, sel, f"{tag} 선택 포함"),
           "sel_rep_below_est": float(np.mean(sel[~np.isnan(sel)] < est)),
           "n_on": len(on), "n_off": len(off), "fail_on": nfail(on), "fail_off": nfail(off),
           "hw_on": hw_comp(on), "hw_off": hw_comp(off),
           "seeds_per_lr_on": {f"{lr:g}": len(g[lr][True]) for lr in g if g[lr][True]},
           "boot_lr_freq_on": {f"{k:g}": float(np.mean(l1 == k)) for k in sorted(set(l1.tolist()))},
           "boot_lr_freq_off": {f"{k:g}": float(np.mean(l0 == k)) for k in sorted(set(l0.tolist()))}}
    return out, sel, fixed


# ----------------------------------------------------------------------------
# 비교 ② 경계 직전 학습률
# ----------------------------------------------------------------------------
def boundary(g):
    """analysis.boundary_lr와 같은 규칙."""
    out = None
    for lr in g:
        on, off = g[lr][True], g[lr][False]
        if on and off and not any(r["fail"] for r in on + off):
            out = lr
        else:
            break
    return out


def boundary_effect(g, tag="bnd"):
    """경계 학습률은 관측 자료로 정하고 고정한다(analysis.interaction과 같음). 경계는 실패 여부로 정해져
    정확도 최대를 고르는 선택 편향과 성격이 달라 부트스트랩 안에서 다시 고르지 않는다. 경계 칸에는 실패가 없다."""
    lr = boundary(g)
    if lr is None:
        return None, None
    on, off = g[lr][True], g[lr][False]
    rep = fixed_cell_rep(on, off)
    return {"lr": lr, "acc_on": mean(ok(on)), "acc_off": mean(ok(off)), "diff": mean(ok(off)) - mean(ok(on)),
            "ci": qci(rep, tag), "ci_welch": welch_ci([ok(off), ok(on)], [1, -1]),
            "p": an.mw_p(vals(on), vals(off)), "n_on": len(on), "n_off": len(off),
            "hw": hw_comp(on)}, rep


# ----------------------------------------------------------------------------
# 비교 ③ 학습률 민감도 (두 격자 정의)
# ----------------------------------------------------------------------------
def lrs_point(g, b, lrs):
    m = {lr: st.mean([ERR0 if r["fail"] else 100 - r["acc"] for r in g[lr][b]]) for lr in lrs if g[lr][b]}
    best = min(m.values())
    return st.mean(min(x, ERR0) - best for x in m.values())


def lrs_rep(g, b, lrs):
    """analysis.lr_sens와 같은 정의를 표본마다: 각 학습률의 seed 평균 오차(실패 = 99), 표본마다 최적 오차를 다시 고른다."""
    rows = []
    for lr in lrs:
        if not g[lr][b]:
            continue
        M = boot_acc(g[lr][b], "all", fail_value=np.nan)
        E = np.where(np.isnan(M), ERR0, 100 - M)
        rows.append(E.mean(1))
    A = np.vstack(rows)
    best = A.min(0)
    return (np.minimum(A, ERR0) - best).mean(0)


def lrs_effect(g, lrs, tag="lrs"):
    on, off = lrs_point(g, True, lrs), lrs_point(g, False, lrs)
    rep = lrs_rep(g, False, lrs) - lrs_rep(g, True, lrs)
    seeds = sorted({len(g[lr][True]) for lr in lrs})
    return {"lrs_on": on, "lrs_off": off, "diff": off - on, "ci": qci(rep, tag), "n_lr": len(lrs),
            "lrs": [float(x) for x in lrs], "seeds_per_lr": seeds}, rep


def all_fail_both(g, lr):
    return all(r["fail"] for b in (True, False) for r in g[lr][b])


def lrs_decomp(g, lrs):
    """[결과 뒤 추가] 학습률 민감도 차이의 분해. e_b(η) = seed 평균 오차(실패 = 99), 최적 오차 e*_b = min_η e_b(η)일 때
    LRS 차이 = mean_η[e_off(η) − e_on(η)] − (e*_off − e*_on). 양쪽 모두 모든 런이 실패한 학습률에서는 e_off = e_on = 99라
    그 학습률의 몫이 −(e*_off − e*_on)/|격자|로 정해진다(상한 99가 최적 정확도 차이를 기계적으로 옮겨 오는 항)."""
    e = {b: {lr: st.mean([ERR0 if r["fail"] else 100 - r["acc"] for r in g[lr][b]]) for lr in lrs} for b in (True, False)}
    dbest = min(e[False].values()) - min(e[True].values())
    k = len(lrs)
    contrib = {f"{lr:g}": ((e[False][lr] - e[True][lr]) - dbest) / k for lr in lrs}
    af = [lr for lr in lrs if all_fail_both(g, lr)]
    gm = st.mean(e[False][lr] - e[True][lr] for lr in lrs)
    return {"grid_mean_err_diff": gm, "best_err_diff": dbest, "diff": gm - dbest, "per_lr_contrib": contrib,
            "all_fail_both_lrs": [float(x) for x in af], "all_fail_term": -dbest * len(af) / k,
            "rest": gm - dbest + dbest * len(af) / k}


def grid_lrs(name, kind):
    lrs = list(G[name])
    if kind == "base" and BASE[name] is not None:
        base = set(BASE[name])
        lrs = [lr for lr in lrs if round(lr, 6) in base]
    if kind == "first":
        first = set(FIRST[name])
        lrs = [lr for lr in lrs if round(lr, 6) in first]
    return lrs


# ----------------------------------------------------------------------------
# 정확 층화 순열검정
# ----------------------------------------------------------------------------
def strat_fail_exact(g):
    """학습률마다 bias 라벨을 섞는 순열검정(통계량 = 실패 수(없음) − 실패 수(있음), 양측)의 정확 p.
    한 학습률 안에서 없음 쪽 실패 수는 초기하 분포를 따르므로 학습률마다 분포를 합성곱한다. analysis.strat_test와 같은 검정."""
    dist = {0: 1.0}
    obs, anyf = 0, False
    for lr in g:
        on, off = g[lr][True], g[lr][False]
        n1, n0 = len(on), len(off)
        K = nfail(on) + nfail(off)
        obs += nfail(off) - nfail(on)
        anyf |= K > 0
        pm = {2 * x - K: sps.hypergeom.pmf(x, n1 + n0, K, n0) for x in range(max(0, K - n1), min(K, n0) + 1)}
        new = defaultdict(float)
        for t, p in dist.items():
            for u, q in pm.items():
                new[t + u] += p * q
        dist = new
    if not anyf:
        return obs, None
    return obs, min(1.0, sum(p for t, p in dist.items() if abs(t) >= abs(obs) - 1e-9))


def strat_fail_mc(g, tag):
    rng = np.random.default_rng([SEED, zlib.crc32(("failmc|" + tag).encode())])
    T = np.zeros(NMC)
    obs = 0
    for lr in g:
        on, off = g[lr][True], g[lr][False]
        n1, n0 = len(on), len(off)
        K = nfail(on) + nfail(off)
        obs += nfail(off) - nfail(on)
        if K:
            X = rng.hypergeometric(K, n1 + n0 - K, n0, size=NMC)
            T += 2 * X - K
    if obs == 0 and not any(r["fail"] for lr in g for b in (True, False) for r in g[lr][b]):
        return None
    return float(np.mean(np.abs(T) >= abs(obs)))


def strat_sum_exact(g, val, keep=lambda r: True):
    """학습률마다 라벨을 섞는 순열검정(통계량 = Σ값(없음) − Σ값(있음), 양측)의 정확 p.
    학습률마다 없음 쪽에 들어갈 런 조합을 모두 열거한 합의 분포를 합성곱한다. loss_spike_test.strat_spk와 같은 검정."""
    pmf = np.array([1.0])
    tot, const, obs = 0, 0, 0
    for lr in g:
        on = [r for r in g[lr][True] if keep(r)]
        off = [r for r in g[lr][False] if keep(r)]
        o = sum(val(r) for r in off) - sum(val(r) for r in on)
        obs += o
        if not on or not off:      # 한쪽만 남은 학습률은 라벨을 섞어도 값이 바뀌지 않는다(이전 코드와 같음)
            const += o
            continue
        v = [int(val(r)) for r in on + off]
        T_s = sum(v)
        cnt = np.zeros(T_s + 1)
        for comb in itertools.combinations(range(len(v)), len(off)):
            cnt[sum(v[i] for i in comb)] += 1
        pmf = np.convolve(pmf, cnt / cnt.sum())
        tot += T_s
    s = np.arange(len(pmf))
    T = 2 * s - tot + const
    return obs, float(min(1.0, pmf[np.abs(T) >= abs(obs) - 1e-9].sum()))


def strat_sum_mc(g, val, tag, keep=lambda r: True):
    rng = np.random.default_rng([SEED, zlib.crc32(("summc|" + tag).encode())])
    T = np.zeros(NMC)
    obs = 0
    for lr in g:
        on = [r for r in g[lr][True] if keep(r)]
        off = [r for r in g[lr][False] if keep(r)]
        o = sum(val(r) for r in off) - sum(val(r) for r in on)
        obs += o
        if not on or not off:
            T += o
            continue
        v = np.array([val(r) for r in on + off], dtype=float)
        perm = np.argsort(rng.random((NMC, len(v))), axis=1)
        s_off = v[perm[:, :len(off)]].sum(1)
        T += 2 * s_off - v.sum()
    return float(np.mean(np.abs(T) >= abs(obs) - 1e-9))


def STAT(k):
    return f"{k:+d}".replace("-", MINUS)


def DIVLAB(j):
    return "갈림(판단 보류)" if j["definitions_diverge"] else ("결론 같음, 점추정 부호 다름" if j.get("sign_differs") else "같음")


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


def min_p(n1, n0):
    return 2 / math.comb(n1 + n0, n1)


# ============================================================================
# 1. 같은 학습률 정확도 (모든 조건) — 표 9, 부록
# ============================================================================
RES = {"meta": {"seed": SEED, "B_boot": B, "n_mc": NMC, "ci": "백분위 95%(np.quantile 선형 보간)",
                "sign": "차이 = bias 없음 − bias 있음; 정규화 효과 차이 = bias 효과(정규화 없음) − bias 효과(BatchNorm)",
                "data": "analysis.py load/cond_rows (V100 우선, 30에폭 학습률 스윕), 하드웨어 확인·원인 측정·배율 고정·90에폭 런은 따로"},
       "conditions": {}, "interactions": {}, "checks": CHECKS}

for n in COND:
    g = G[n]
    rows = []
    ps = [an.mw_p(vals(g[lr][True]), vals(g[lr][False])) for lr in g]
    adj = holm(ps)
    for (lr, p, pa) in zip(g, ps, adj):
        on, off = g[lr][True], g[lr][False]
        a1, a0 = ok(on), ok(off)
        sep = (not any(r["fail"] for r in on)) and bool(a1) and max(vals(off)) < min(a1)
        rows.append({"lr": lr, "n_on": len(on), "n_off": len(off), "fail_on": nfail(on), "fail_off": nfail(off),
                     "acc_on": mean(a1), "acc_off": mean(a0), "diff": (mean(a0) - mean(a1)) if a1 and a0 else None,
                     "sd_on": st.stdev(a1) if len(a1) >= 2 else None, "sd_off": st.stdev(a0) if len(a0) >= 2 else None,
                     "p": p, "p_holm": pa, "min_p": min_p(len(on), len(off)), "separated": sep, "hw": hw_comp(on),
                     "seeds": [r["seed"] for r in on]})
    RES["conditions"][n] = {"label": LABEL[n], "n_runs": len(ROWS[n]), "hw": sorted({r["hw"] for r in ROWS[n]}),
                            "same_lr": rows}

# ============================================================================
# 2. 비교 ①②③ (조건별)
# ============================================================================
REP = {}
CELLS = {}   # (이름, 종류) → 고른 칸의 수렴 런 정확도 [없음, 있음] (Welch 구간용)
for n in COND:
    g = G[n]
    be, sel, fixed = best_effect(g, f"{n} ①")
    bd, brep = boundary_effect(g, f"{n} ②")
    lp, lprep = lrs_effect(g, grid_lrs(n, "prereg"), f"{n} ③ 사전 지정")
    lb, lbrep = lrs_effect(g, grid_lrs(n, "base"), f"{n} ③ 기본")
    REP[(n, "best_sel")], REP[(n, "best_fixed")], REP[(n, "bnd")] = sel, fixed, brep
    REP[(n, "lrs_prereg")], REP[(n, "lrs_base")] = lprep, lbrep
    CELLS[(n, "best")] = [ok(g[be["lr_off"]][False]), ok(g[be["lr_on"]][True])]
    CELLS[(n, "bnd")] = [ok(g[bd["lr"]][False]), ok(g[bd["lr"]][True])]
    cmp_ = {"prereg": ci_excl(lp["ci"]), "base": ci_excl(lb["ci"])}
    # 결론 강건성 규칙(03a §3.2): 두 격자 정의의 구간 판정(0 아래/0 포함/0 위)이 다르면 '갈림(판단 보류)'.
    # 둘 다 0을 포함하면서 점추정 부호만 다른 경우는 결론이 같으므로 따로 '부호만 다름'으로 표시한다.
    lrs_d = {"prereg": lp, "base": lb, "judgement": cmp_,
             "definitions_diverge": bool(cmp_["prereg"] != cmp_["base"] and BASE[n] is not None),
             "sign_differs": bool(np.sign(round(lp["diff"], 6)) != np.sign(round(lb["diff"], 6)) and BASE[n] is not None)}
    # [결과 뒤 추가, 참고] 분해와 '양쪽 모두 모든 런이 실패한 학습률을 뺀 값'(관측 자료로 뺄 학습률을 정하고 고정)
    for kind in ("prereg", "base"):
        lrs_k = grid_lrs(n, kind)
        dc = lrs_decomp(g, lrs_k)
        keep = [lr for lr in lrs_k if not all_fail_both(g, lr)]
        ex, exrep = lrs_effect(g, keep, f"{n} ③ {kind} 공통 실패 제외")
        REP[(n, f"lrs_{kind}_excl")] = exrep
        dc["excl_all_fail_both"] = ex
        lrs_d[f"decomp_{kind}"] = dc
    if n in FIRST:
        lf, lfrep = lrs_effect(g, grid_lrs(n, "first"), f"{n} ③ 첫 묶음")
        lf["judgement"] = ci_excl(lf["ci"])
        lrs_d["first_batch"] = lf
    RES["conditions"][n].update({"best": be, "boundary": bd, "lrs": lrs_d})

# V100만으로 고른 조건별 최적 (정규화 없음; 칸별 하드웨어 구성이 bias 있음·없음 최적 칸에서 달랐던 문제, facts-12)
# V100 런만으로 하면 lr 0.1·0.2·0.67·0.8은 seed 3개, 0.4·0.48·0.57은 6개다. 최대값을 고르면 seed가 적은 칸이 유리하다
# (seeds_per_lr_on과 boot_lr_freq에 적는다).
RES["v100_only"] = {}
for n in ("A10", "A18", "A34"):
    gv = grid([r for r in ROWS[n] if r["hw"] == "V100"])
    be, sel, fixed = best_effect(gv, f"{n}(V100) ①")
    REP[(n + "v", "best_sel")], REP[(n + "v", "best_fixed")] = sel, fixed
    CELLS[(n + "v", "best")] = [ok(gv[be["lr_off"]][False]), ok(gv[be["lr_on"]][True])]
    RES["v100_only"][n] = be

# 사전 지정 보강: RTX A6000에서 다시 돈 정규화 없는 18층(하드웨어 확인 런, lr 0.4·0.48, seed 0~2).
# A6000에서는 0.4·0.48만 학습했으므로 '경계 직전 0.48'은 A6000 격자에서 정한 것이 아니라 V100 격자의 경계(0.48)를 그대로 쓴 것이다.
A18_A6K = [mk(r) for r in an.a18_a6000()]
g6 = grid(A18_A6K)
bd6, brep6 = boundary_effect(g6, "A18(A6000 seed0-2) ②")
REP[("A18a6k", "bnd")] = brep6
CELLS[("A18a6k", "bnd")] = [ok(g6[bd6["lr"]][False]), ok(g6[bd6["lr"]][True])]
# [결과 뒤 추가] 같은 하드웨어의 seed 3~5(학습 길이 실험의 30에폭 런)까지 넣은 6 seed 기준
LEN_ROWS = [mk(r) for r in an.A6K.values() if r["cfg"]["arch"] == "resnet18" and r["cfg"]["norm"] == "none"
            and r["cfg"]["blocks"] == "2,2,2,2" and not (r["cfg"].get("res_scale") or 0) and r["cfg"]["lr"] in (0.4, 0.48)]
A18_A6K6 = [r for r in LEN_ROWS if r["epochs"] == 30]
g66 = grid(A18_A6K6)
bd66, brep66 = boundary_effect(g66, "A18(A6000 seed0-5) ②")
REP[("A18a6k6", "bnd")] = brep66
CELLS[("A18a6k6", "bnd")] = [ok(g66[bd66["lr"]][False]), ok(g66[bd66["lr"]][True])]
RES["a6000_basis"] = {"prespecified_seed0_2": {"boundary": bd6, "n_runs": len(A18_A6K),
                                               "same_lr": [{"lr": lr, "acc_on": mean(ok(g6[lr][True])), "acc_off": mean(ok(g6[lr][False])),
                                                            "diff": mean(ok(g6[lr][False])) - mean(ok(g6[lr][True])),
                                                            "ci": qci(fixed_cell_rep(g6[lr][True], g6[lr][False]), f"A18(A6000) lr {lr:g}"),
                                                            "n": len(g6[lr][True])} for lr in g6],
                                               "note": "격자가 0.4·0.48뿐이라 조건별 최적(①)과 학습률 민감도(③)는 계산할 수 없다(bias 없음 최적 0.2가 격자에 없음). "
                                                       "경계 직전 0.48은 V100 격자의 경계를 그대로 쓴 것이다(A6000에서는 0.57 이상을 학습하지 않음)."},
                      "post_hoc_seed0_5": {"boundary": bd66, "n_runs": len(A18_A6K6)}}

# ---------------------------------------------------------------------------
# 정규화 효과 차이 (bias 효과 A − bias 효과 N) — 표 10
# ---------------------------------------------------------------------------
PAIRS = [("A10", "N10"), ("A18", "N18"), ("A34", "N34"), ("A18", "Nb18"), ("Nb18", "N18")]


def inter(a, b_, kind, tag="정규화 효과 차이"):
    ra, rb = REP.get((a, kind)), REP.get((b_, kind))
    if ra is None or rb is None:
        return None
    return qci(ra - rb, f"{tag} {a}-{b_} {kind}")


def inter_welch(a, b_, kind):
    """정규화 효과 차이의 Welch t 구간: (없음_a − 있음_a) − (없음_b − 있음_b), 네 칸은 서로 독립."""
    ca, cb = CELLS.get((a, kind)), CELLS.get((b_, kind))
    if ca is None or cb is None:
        return None
    return welch_ci([ca[0], ca[1], cb[0], cb[1]], [1, -1, -1, 1])


for a, n in PAIRS:
    ca, cn = RES["conditions"][a], RES["conditions"][n]
    est_b = ca["best"]["diff"] - cn["best"]["diff"]
    d = {"best": {"est": est_b, "ci_fixed": inter(a, n, "best_fixed"), "ci_welch": inter_welch(a, n, "best"),
                  "ci_sel": inter(a, n, "best_sel")},
         "boundary": {"lr_a": ca["boundary"]["lr"], "lr_n": cn["boundary"]["lr"],
                      "est": ca["boundary"]["diff"] - cn["boundary"]["diff"], "ci": inter(a, n, "bnd"),
                      "ci_welch": inter_welch(a, n, "bnd")},
         "lrs_prereg": {"est": ca["lrs"]["prereg"]["diff"] - cn["lrs"]["prereg"]["diff"], "ci": inter(a, n, "lrs_prereg")},
         "lrs_base": {"est": ca["lrs"]["base"]["diff"] - cn["lrs"]["base"]["diff"], "ci": inter(a, n, "lrs_base")}}
    d["best"]["ci_sel_basic"] = None if d["best"]["ci_sel"] is None else [2 * est_b - d["best"]["ci_sel"][1], 2 * est_b - d["best"]["ci_sel"][0]]
    jp, jb = ci_excl(d["lrs_prereg"]["ci"]), ci_excl(d["lrs_base"]["ci"])
    d["lrs_judgement"] = {"prereg": jp, "base": jb, "definitions_diverge": bool(jp != jb),
                          "sign_differs": bool(np.sign(round(d["lrs_prereg"]["est"], 6)) != np.sign(round(d["lrs_base"]["est"], 6)))}
    # [결과 뒤 추가, 참고] 양쪽 모두 모든 런이 실패한 학습률을 조건마다 뺀 ③
    for kind in ("prereg", "base"):
        xa = ca["lrs"][f"decomp_{kind}"]["excl_all_fail_both"]
        xn = cn["lrs"][f"decomp_{kind}"]["excl_all_fail_both"]
        d[f"lrs_{kind}_excl_all_fail_both"] = {"est": xa["diff"] - xn["diff"], "ci": inter(a, n, f"lrs_{kind}_excl")}
    RES["interactions"][f"{a}-{n}"] = d
# 정규화 없음 쪽만 V100 런으로 ① 다시(BatchNorm 쪽은 그대로 A6000·3090 런)
for a, n in (("A10", "N10"), ("A18", "N18"), ("A34", "N34")):
    va, cn = RES["v100_only"][a], RES["conditions"][n]
    RES["interactions"][f"{a}(V100)-{n}"] = {"best": {"est": va["diff"] - cn["best"]["diff"],
                                                       "ci_fixed": inter(a + "v", n, "best_fixed"),
                                                       "ci_welch": inter_welch(a + "v", n, "best"),
                                                       "ci_sel": inter(a + "v", n, "best_sel")},
                                              "note": "정규화 없음 쪽만 V100 런. BatchNorm 쪽은 A6000(10·18층)·3090(34층) 런 그대로"}
# A6000 기준(사전 지정) ②
RES["interactions"]["A18(A6000 seed0-2)-N18"] = {"boundary": {"lr_a": bd6["lr"], "lr_n": RES["conditions"]["N18"]["boundary"]["lr"],
                                                               "est": bd6["diff"] - RES["conditions"]["N18"]["boundary"]["diff"],
                                                               "ci": inter("A18a6k", "N18", "bnd"), "ci_welch": inter_welch("A18a6k", "N18", "bnd")},
                                                  "status": "사전 지정", "note": "정규화 없음 쪽 lr 0.48은 V100 격자의 경계를 그대로 씀"}
RES["interactions"]["A18(A6000 seed0-5)-N18"] = {"boundary": {"lr_a": bd66["lr"], "lr_n": RES["conditions"]["N18"]["boundary"]["lr"],
                                                               "est": bd66["diff"] - RES["conditions"]["N18"]["boundary"]["diff"],
                                                               "ci": inter("A18a6k6", "N18", "bnd"), "ci_welch": inter_welch("A18a6k6", "N18", "bnd")},
                                                  "status": "결과 뒤 추가"}

# BatchNorm 경계 직전 칸의 정확도 범위(표 10 주석)
bn_bnd_acc = [x for n in ("N10", "N18", "N34") for x in (RES["conditions"][n]["boundary"]["acc_on"], RES["conditions"][n]["boundary"]["acc_off"])]
RES["notes_table10"] = {"bn_boundary_acc_range": [min(bn_bnd_acc), max(bn_bnd_acc)],
                        "bn_3v3_cells": {n: sum(1 for r in RES["conditions"][n]["same_lr"] if r["n_on"] == 3) for n in ("N10", "N18", "N34", "Nb18", "B")},
                        "bn_cells_total": {n: len(RES["conditions"][n]["same_lr"]) for n in ("N10", "N18", "N34", "Nb18", "B")},
                        "min_p_3v3": min_p(3, 3), "min_p_6v6": min_p(6, 6)}

# β 효과(사전 설계 §5 큰 2): bias 있음·없음 각각에서 BatchNorm(β=0) − BatchNorm, 각자 최적(선택 포함)과 학습률별
beta = {}
for b, lab in ((True, "bias_on"), (False, "bias_off")):
    v_nb, _ = best_sel_rep(G["Nb18"], b)
    v_n, _ = best_sel_rep(G["N18"], b)
    lnb, ln_ = best_obs(G["Nb18"], b), best_obs(G["N18"], b)
    x_nb, x_n = G["Nb18"][lnb][b], G["N18"][ln_][b]
    est = mean(ok(x_nb)) - mean(ok(x_n))
    fx = boot_acc(x_nb, "ok").mean(1) - boot_acc(x_n, "ok").mean(1)
    beta[lab] = {"best_lr_nb": lnb, "best_lr_n": ln_, "est": est, "ci_fixed": qci(fx, f"β 효과 {lab} 고정"),
                 "ci_welch": welch_ci([ok(x_nb), ok(x_n)], [1, -1]), "ci_sel": qci(v_nb - v_n, f"β 효과 {lab} 선택 포함"),
                 "n_nb": len(x_nb), "n_n": len(x_n)}
beta["per_lr_bias_on"] = []
for lr in G["N18"]:
    if lr in G["Nb18"]:
        x, y = G["Nb18"][lr][True], G["N18"][lr][True]
        beta["per_lr_bias_on"].append({"lr": lr, "acc_nb": mean(ok(x)), "acc_n": mean(ok(y)),
                                       "diff": (mean(ok(x)) - mean(ok(y))) if ok(x) and ok(y) else None,
                                       "fail_nb": nfail(x), "fail_n": nfail(y), "n": len(x)})
RES["beta_effect"] = beta
nb_diffs = [r["diff"] for r in RES["conditions"]["Nb18"]["same_lr"] if r["diff"] is not None and r["lr"] != 6.4]
RES["notes_table10"]["nb18_diff_range_excl_6.4"] = [min(nb_diffs), max(nb_diffs)]
n_best_diffs = [RES["conditions"][n]["best"]["diff"] for n in ("N10", "N18", "N34")]
RES["notes_table10"]["bn_best_diff_range"] = [min(n_best_diffs), max(n_best_diffs)]

# 정규화 없는 18층 기본 격자 학습률 민감도가 lr 0.8의 수렴 런 하나에 좌우되는지
g18 = G["A18"]
lone = [r for r in g18[0.8][False] if not r["fail"]]
base18 = grid_lrs("A18", "base")
cf = {lr: {b: list(g18[lr][b]) for b in (True, False)} for lr in g18}
if lone:
    cf[0.8][False] = [dict(r, fail=True, acc=None) if r is lone[0] else r for r in g18[0.8][False]]
RES["a18_lrs_influence"] = {"lone_run_acc_lr0.8_off": lone[0]["acc"] if lone else None,
                            "n_conv_lr0.8": {"on": len(ok(g18[0.8][True])), "off": len(ok(g18[0.8][False]))},
                            "base_diff_observed": RES["conditions"]["A18"]["lrs"]["base"]["diff"],
                            "base_diff_if_that_run_failed": lrs_point(cf, False, base18) - lrs_point(cf, True, base18),
                            "prereg_diff_if_that_run_failed": lrs_point(cf, False, list(g18)) - lrs_point(cf, True, list(g18))}

# ============================================================================
# 3. 이전 판 값 재현 (analysis.py 함수, random.Random(0), B = 4,000)
# ============================================================================
old = {"best_ci_fixed": {}, "boundary_inter": {}, "best_inter": {}, "lrs_prereg": {}, "lrs_base": {}}
for n in COND:
    gr = GR[n]
    bo, bf = an.best_lr(gr, True), an.best_lr(gr, False)
    on, off = an.acc_ok(gr[bo][True]), an.acc_ok(gr[bf][False])
    old["best_ci_fixed"][n] = {"diff": mean(off) - mean(on), "ci": list(an.diff_ci(on, off))}
    old["lrs_prereg"][n] = {"diff": an.lr_sens(gr, False) - an.lr_sens(gr, True),
                            "ci": list(an.boot(lambda rnd: an.lr_sens(gr, False, rnd) - an.lr_sens(gr, True, rnd)))}
    if BASE[n] is not None:
        gb = {lr: gr[lr] for lr in gr if round(lr, 6) in set(BASE[n])}
        old["lrs_base"][n] = {"diff": an.lr_sens(gb, False) - an.lr_sens(gb, True),
                              "ci": list(an.boot(lambda rnd: an.lr_sens(gb, False, rnd) - an.lr_sens(gb, True, rnd)))}
for a, n in PAIRS:
    it = an.interaction(a, n)
    old["boundary_inter"][f"{a}-{n}"] = {"est": it["inter"], "ci": list(it["ci"])}
    ga, gn = GR[a], GR[n]
    ba1, ba0, bn1, bn0 = an.best_lr(ga, True), an.best_lr(ga, False), an.best_lr(gn, True), an.best_lr(gn, False)
    xa1, xa0, xn1, xn0 = an.acc_ok(ga[ba1][True]), an.acc_ok(ga[ba0][False]), an.acc_ok(gn[bn1][True]), an.acc_ok(gn[bn0][False])

    def _f(rnd, xa1=xa1, xa0=xa0, xn1=xn1, xn0=xn0):
        m = lambda x: st.mean(rnd.choices(x, k=len(x)))
        return (m(xa0) - m(xa1)) - (m(xn0) - m(xn1))
    old["best_inter"][f"{a}-{n}"] = {"est": (mean(xa0) - mean(xa1)) - (mean(xn0) - mean(xn1)), "ci": list(an.boot(_f))}
it = an.interaction("A18", "N18", rows_a=an.a18_a6000())
old["boundary_inter"]["A18(A6000)-N18"] = {"est": it["inter"], "ci": list(it["ci"])}
RES["old_reproduced"] = old

# 재구현 대조: 같은 규칙이면 같은 학습률과 같은 점추정이 나와야 한다
CHECKS["reimpl_vs_analysis"] = {
    n: {"best_lr_same": (best_obs(G[n], True), best_obs(G[n], False)) == (an.best_lr(GR[n], True), an.best_lr(GR[n], False)),
        "boundary_same": boundary(G[n]) == an.boundary_lr(GR[n]),
        "lrs_point_same": abs(RES["conditions"][n]["lrs"]["prereg"]["diff"] - old["lrs_prereg"][n]["diff"]) < 1e-9}
    for n in COND}

# ============================================================================
# 4. 안정성 지표 (부록 B): 실패 범주·실패 수 검정·loss 급등·seed 간 편차
# ============================================================================
stab = {}
for n in COND:
    g = G[n]
    d = {}
    for b, lab in ((True, "on"), (False, "off")):
        rr = [r for r in ROWS[n] if r["bias"] == b]
        c = Counter(r["cat"] for r in rr)
        sp, stp = sum(r["spikes"] for r in rr), sum(r["steps"] for r in rr)
        rr_ok = [r for r in rr if not r["fail"]]
        d[lab] = {"n": len(rr), "fail": len(rr) - c["ok"], "nan": c["nan"], "blowup": c["blowup"], "stuck": c["stuck"],
                  "other": len(rr) - c["ok"] - c["nan"] - c["blowup"] - c["stuck"],
                  "spikes": sp, "spikes_per_run": sp / len(rr), "spikes_per_1k": 1000 * sp / stp,
                  "spikes_conv": sum(r["spikes"] for r in rr_ok),
                  "spikes_per_1k_conv": 1000 * sum(r["spikes"] for r in rr_ok) / max(1, sum(r["steps"] for r in rr_ok))}
    obs, p = strat_fail_exact(g)
    d["fail_test"] = {"stat_off_minus_on": obs, "p_exact": p, "p_mc20000": strat_fail_mc(g, n)}
    so, sp_ = strat_sum_exact(g, lambda r: r["spikes"])
    so2, sp2 = strat_sum_exact(g, lambda r: r["spikes"], keep=lambda r: not r["fail"])
    d["spike_test"] = {"all": {"stat": so, "p_exact": sp_, "p_mc20000": strat_sum_mc(g, lambda r: r["spikes"], n)},
                       "converged": {"stat": so2, "p_exact": sp2,
                                     "p_mc20000": strat_sum_mc(g, lambda r: r["spikes"], n + "|conv", keep=lambda r: not r["fail"])}}
    # 안정적으로 학습되는 학습률 범위(loss_spike_test.py 정의 [탐색]): bias 있음 평균 정확도가 최고값에서 10%p 이내
    m = {lr: mean(ok(g[lr][True])) for lr in g if ok(g[lr][True])}
    use = sorted(lr for lr, v in m.items() if v >= max(m.values()) - 10)
    ur = {}
    for b, lab in ((True, "on"), (False, "off")):
        rs = [r for lr in use for r in g[lr][b]]
        ur[lab] = {"n": len(rs), "fail": nfail(rs), "spikes": sum(r["spikes"] for r in rs),
                   "per_1k": 1000 * sum(r["spikes"] for r in rs) / sum(r["steps"] for r in rs)}
    d["usable_range"] = {"lrs": use, **ur}
    # seed 간 편차(보조): 양쪽 수렴 런 2개 이상인 학습률
    sds = [(lr, st.stdev(ok(g[lr][True])), st.stdev(ok(g[lr][False]))) for lr in g
           if len(ok(g[lr][True])) >= 2 and len(ok(g[lr][False])) >= 2]
    big, small = sum(s[2] > s[1] for s in sds), sum(s[2] < s[1] for s in sds)
    d["seed_sd"] = {"median_on": st.median(s[1] for s in sds), "median_off": st.median(s[2] for s in sds),
                    "n_lr": len(sds), "off_larger": big, "off_smaller": small,
                    "sign_p": sps.binomtest(small, big + small, 0.5).pvalue if big + small else None}
    stab[n] = d
RES["stability"] = stab
spike_dir = {n: ("없음 쪽 적음" if stab[n]["off"]["spikes_per_1k"] < stab[n]["on"]["spikes_per_1k"] else
                 "없음 쪽 많음" if stab[n]["off"]["spikes_per_1k"] > stab[n]["on"]["spikes_per_1k"] else "같음") for n in COND}
RES["stability_summary"] = {
    "fail_p_exact_min": min(stab[n]["fail_test"]["p_exact"] for n in COND),
    "fail_p_mc_min": min(stab[n]["fail_test"]["p_mc20000"] for n in COND),
    "fail_categories_total": dict(sum((Counter({k: stab[n][a][k] for k in ("nan", "blowup", "stuck", "other")}) for n in COND for a in ("on", "off")), Counter())),
    "spike_direction_per_1k_all_runs": spike_dir,
    "spike_off_fewer_count": sum(v == "없음 쪽 적음" for v in spike_dir.values()),
    "spike_off_more_count": sum(v == "없음 쪽 많음" for v in spike_dir.values()),
    "spike_off_fewer_conv_count": sum(stab[n]["off"]["spikes_per_1k_conv"] < stab[n]["on"]["spikes_per_1k_conv"] for n in COND),
    "spike_off_more_conv_count": sum(stab[n]["off"]["spikes_per_1k_conv"] > stab[n]["on"]["spikes_per_1k_conv"] for n in COND)}


# 판정 임계값 민감도 (부록 A): paper_tables.rejudge와 같은 다시 판정
def rejudge(r, margin=0.5, bf=0.8, sf=0.95):
    if r["cat"] == "nan":
        return True
    L = [v for v in r["curve"] if math.isfinite(v)]
    if not L:
        return True
    end, best = min(L[-3:]), min(L)
    return (end > best + margin and end > bf * RL) or end > sf * RL


THR = [("회복 실패 되돌아감 0.3", 0.3, .8, .95), ("회복 실패 되돌아감 1.0", 1.0, .8, .95), ("정체 0.90", 0.5, .8, .90),
       ("정체 0.98", 0.5, .8, .98), ("무작위 수준 60%", 0.5, .6, .95)]
thr = {}
mismatch_default = 0
for n in COND:
    mismatch_default += sum(rejudge(r) != r["fail"] for r in ROWS[n])
    t = {}
    for lab, m_, bf, sf in THR:
        ch = [r for r in ROWS[n] if rejudge(r, m_, bf, sf) != r["fail"]]
        g2 = grid([dict(r, fail=rejudge(r, m_, bf, sf)) for r in ROWS[n]])
        t[lab] = {"changed": len(ch), "changed_on": sum(r["bias"] for r in ch), "changed_off": sum(not r["bias"] for r in ch),
                  "fail_p_exact": strat_fail_exact(g2)[1]}
    thr[n] = t
CHECKS["rejudge_default_mismatch"] = mismatch_default
RES["threshold_sensitivity"] = thr
RES["threshold_min_p"] = min(v["fail_p_exact"] for n in COND for v in thr[n].values() if v["fail_p_exact"] is not None)

# 정체 기준을 통과해 '수렴'으로 남은 낮은 정확도 런(부록 A)
low = {}
for n in COND:
    rr = [r for r in ROWS[n] if not r["fail"] and r["acc"] < 15]
    low[n] = {"n_conv_below15": len(rr), "lrs": sorted({r["lr"] for r in rr}),
              "acc_min": min((r["acc"] for r in rr), default=None)}
RES["low_acc_converged"] = low

# 학습률 6.4 이상 BatchNorm 칸 평균(이전 판 '6.4 이상 15~33%' 정정)
bn64 = [r for n in ("N10", "N18", "N34") for r in RES["conditions"][n]["same_lr"] if r["lr"] == 6.4]
bnhi = [r for n in ("N10", "N18", "N34") for r in RES["conditions"][n]["same_lr"] if r["lr"] > 6.4]
v64 = [x for r in bn64 for x in (r["acc_on"], r["acc_off"]) if x is not None]
vhi = [x for r in bnhi for x in (r["acc_on"], r["acc_off"]) if x is not None]
runs_hi = [r["acc"] for n in ("N10", "N18", "N34") for r in ROWS[n] if r["lr"] > 6.4 and not r["fail"]]
RES["bn_high_lr_acc"] = {"cellmean_at_6.4": [min(v64), max(v64)], "cellmean_above_6.4": [min(vhi), max(vhi)],
                         "runs_above_6.4": [min(runs_hi), max(runs_hi)],
                         "n10_runs_7.61_9.05": sorted(r["acc"] for r in ROWS["N10"] if r["lr"] in (7.61, 9.05) and not r["fail"])}
RES["lr12.8_failures"] = {n: {"on": f"{nfail(G[n][12.8][True])}/{len(G[n][12.8][True])}",
                              "off": f"{nfail(G[n][12.8][False])}/{len(G[n][12.8][False])}"} for n in ("N10", "N18", "N34", "B") if 12.8 in G[n]}

# ============================================================================
# 5. 하드웨어 확인 (부록 A)
# ============================================================================
hw = {}
for d_, lab in ((an.A6K, "A6000"), (an.R3090, "3090")):
    h = an.hw_check(d_, lab)
    cells = [(cl, mn - mv) for cl, nn, dv, dn, mv, mn in h["rows"] if mv is not None and mn is not None]
    diffs = [x for _, x in cells]
    runlv = [d_[k]["test_acc"] - an.V100[k]["test_acc"] for k in d_ if k in an.V100 and k in an.HW_KEYS
             and not d_[k]["diverged"] and not an.V100[k]["diverged"]]
    TOL = 0.01   # 칸 평균 차이가 0.01%p 미만이면 '사실상 0'(한 런 기준 시험 이미지 1장 = 0.01%p)
    neg, zero, pos = sum(x <= -TOL for x in diffs), sum(abs(x) < TOL for x in diffs), sum(x >= TOL for x in diffs)
    pos_strict = sum(x > 0 for x in diffs)
    # 확인 런은 모든 칸이 3 대 3이고 모두 수렴했는지: 그렇다면 칸 평균 차이의 평균과 런별 차이의 평균은 정확히 같다
    all3 = all(nn == 3 and dv == 0 and dn == 0 for cl, nn, dv, dn, mv, mn in h["rows"])
    hw[lab] = {"n_runs": h["n"], "a_all_cells_same": h["a"], "b_mean_of_cell_diffs": h["pooled"],
               "all_cells_3v3_converged": all3, "cell_mean_equals_run_mean": abs(h["pooled"] - st.mean(runlv)) < 1e-9,
               "b_median_of_cell_diffs": st.median(diffs), "b_mean_of_run_diffs": st.mean(runlv),
               "b_median_of_run_diffs": st.median(runlv), "c_a18_lr0.4_effect": h["a18_eff"], "pass": h["pass"],
               "cells": len(diffs), "cell_diffs": {cl: x for cl, x in cells}, "neg": neg, "zero": zero, "pos": pos,
               "near_zero_cells": {cl: x for cl, x in cells if abs(x) < TOL},
               "sign_p_excl_zero": sps.binomtest(pos, neg + pos, 0.5).pvalue if neg + pos else None,
               "sign_p_all_cells_strict": sps.binomtest(pos_strict, len(diffs), 0.5).pvalue}
v_on = [an.V100[k]["test_acc"] for k in an.V100 if k in an.HW_KEYS and "none|bias=on|blocks=2,2,2,2|lr=0.4|" in k and not an.V100[k]["diverged"]]
v_off = [an.V100[k]["test_acc"] for k in an.V100 if k in an.HW_KEYS and "none|bias=off|blocks=2,2,2,2|lr=0.4|" in k and not an.V100[k]["diverged"]]
a18_04 = next(r for r in RES["conditions"]["A18"]["same_lr"] if r["lr"] == 0.4)
hw["V100_c_seed0_2"] = mean(v_off) - mean(v_on)
hw["V100_c_seed0_5"] = a18_04["diff"]
kk = "resnet18|none|bias=off|blocks=2,2,2,2|lr=0.4|seed=0|ep=30|wdbn=n|affine=on"
hw["a18_off_lr0.4_seed0"] = {"V100": an.V100[kk]["test_acc"], "A6000": an.A6K[kk]["test_acc"], "3090": an.R3090[kk]["test_acc"]}
RES["hardware_check"] = hw

# 칸별 seed 수와 하드웨어 구성(부록 A 런 수 표)
RES["cell_counts"] = {n: [{"lr": lr, "n_per_arm": len(G[n][lr][True]), "hw": hw_comp(G[n][lr][True]),
                           "n_off": len(G[n][lr][False]), "hw_off": hw_comp(G[n][lr][False])} for lr in G[n]] for n in COND}
CHECKS["arms_same_hw_every_cell"] = all(c["hw"] == c["hw_off"] and c["n_per_arm"] == c["n_off"]
                                        for n in COND for c in RES["cell_counts"][n])

# ============================================================================
# 6. 학습 길이 (표 11, 사전 설계 §9)
# ============================================================================
glen = {ep: grid([r for r in LEN_ROWS if r["epochs"] == ep]) for ep in (30, 90)}
lenres = {}
for lr in (0.4, 0.48):
    reps = {}
    for ep in (30, 90):
        on, off = glen[ep][lr][True], glen[ep][lr][False]
        a1, a0 = ok(on), ok(off)
        rep = fixed_cell_rep(on, off)
        reps[ep] = rep
        p_all = an.mw_p(vals(on), vals(off))
        p_conv = an.mw_p(a1, a0)
        lenres[f"lr{lr}_ep{ep}"] = {"acc_on": mean(a1), "acc_off": mean(a0), "diff": mean(a0) - mean(a1),
                                    "ci": qci(rep, f"학습 길이 lr {lr:g} {ep}에폭"), "ci_welch": welch_ci([a0, a1], [1, -1]),
                                    "n_on": len(on), "n_off": len(off), "fail_on": nfail(on), "fail_off": nfail(off),
                                    "rank_p_fail_lowest": p_all, "rank_p_converged_only": p_conv,
                                    "ftl_on": mean([r["ftl"] for r in on if not r["fail"]]),
                                    "ftl_off": mean([r["ftl"] for r in off if not r["fail"]]),
                                    "accs_on": sorted(a1), "accs_off": sorted(a0),
                                    "hw": hw_comp(on), "seeds": [r["seed"] for r in on]}
    ch = reps[90] - reps[30]
    e30, e90 = lenres[f"lr{lr}_ep30"], lenres[f"lr{lr}_ep90"]

    def _judge(ci90):
        # CIFAR 사전 설계 §9의 규칙. 출력 이름은 05a와 같게 '지속'·'지연'·'판정 불가'
        if ci90[1] < 0:
            return "지속(90에폭 구간이 0 아래)"
        if ci90[0] <= 0 <= ci90[1] and abs(e90["diff"]) < abs(e30["diff"]):
            return "지연"
        return "판정 불가"
    g30, g90 = glen[30][lr], glen[90][lr]
    lenres[f"lr{lr}_change"] = {"est": e90["diff"] - e30["diff"], "ci": qci(ch, f"학습 길이 lr {lr:g} 변화량"),
                                "ci_welch": welch_ci([ok(g90[False]), ok(g90[True]), ok(g30[False]), ok(g30[True])], [1, -1, -1, 1]),
                                "rule_judgement": _judge(e90["ci"]), "rule_judgement_welch": _judge(e90["ci_welch"])}
# 30에폭 lr 0.4 bias 없음의 낮은 seed 하나(51.4%)를 뺀 변화량 [탐색]
off30 = [r for r in glen[30][0.4][False] if not r["fail"]]
lowest = min(off30, key=lambda r: r["acc"])
e30_wo = mean([r["acc"] for r in off30 if r is not lowest]) - lenres["lr0.4_ep30"]["acc_on"]
lenres["lr0.4_ep30_low_seed"] = {"seed": lowest["seed"], "acc": lowest["acc"], "diff_without_it": e30_wo,
                                 "change_without_it": lenres["lr0.4_ep90"]["diff"] - e30_wo}
RES["training_length"] = lenres

# ============================================================================
# 7. 비용의 모습: 훈련 손실 차이의 경과, 기울기 노름, loss 급등 (§5.5, 그림 5)
# ============================================================================
V100R = [mk(r) for r in an.V100.values() if r["cfg"]["arch"] == "resnet18" and r["cfg"]["norm"] == "none"]
DIAG = [mk(r) for r in an.load(f"{an.RES}/v100/diag_gpu*.jsonl", "V100").values()]


def pick(rows, blocks, lr, rs, bias, scope="all", ls=False, wd=5e-4):
    return sorted([r for r in rows if r["key"].split("|")[3] == f"blocks={blocks}" and r["lr"] == lr and r["bias"] == bias
                   and abs((_cfg(r).get("res_scale") or 0) - rs) < 1e-6 and _cfg(r).get("bias_scope", "all") == scope
                   and bool(_cfg(r).get("logit_scale", False)) == ls and _cfg(r).get("wd", 5e-4) == wd
                   and r["epochs"] == 30], key=lambda r: r["seed"])


_CFG = {}
for _src in (an.V100, an.load(f"{an.RES}/v100/diag_gpu*.jsonl", "V100")):
    for _k, _r in _src.items():
        _CFG[_k] = _r["cfg"]


def _cfg(r):
    return _CFG[r["key"]]


# 조건 ①의 '전부'·'없음' 런은 1,080런 본 스윕이 아니라 V100 배율 고정 런(seed 0~5)이다. 조건 ②는 본 스윕(정규화 없는 18층 lr 0.48) 런이다.
COND1 = {"lr": 0.4, "rs": 0.5, "label": "조건 ①(배율 0.5, lr 0.4)", "source": "배율 고정 런(V100, seed 0~5)"}
COND2 = {"lr": 0.48, "rs": 0.0, "label": "조건 ②(기본 배율 0.354, lr 0.48)", "source": "본 스윕 런(V100, seed 0~5)"}
shape = {}
for key_, cd in (("cond1", COND1), ("cond2", COND2)):
    on = pick(V100R, "2,2,2,2", cd["lr"], cd["rs"], True)
    off = pick(V100R, "2,2,2,2", cd["lr"], cd["rs"], False)
    curv = lambda rs: np.array([r["curve"] for r in rs if not r["fail"]])
    c1, c0 = curv(on), curv(off)
    dif = c0.mean(0) - c1.mean(0)
    shape[key_] = {"label": cd["label"], "source": cd["source"], "n_on": len(on), "n_off": len(off), "fail_on": nfail(on), "fail_off": nfail(off),
                   "hw": hw_comp(on + off), "seeds": [r["seed"] for r in on],
                   "loss_diff_by_epoch": dif.tolist(),
                   "loss_diff_ep1": dif[0], "loss_diff_ep2": dif[1], "loss_diff_ep10": dif[9], "loss_diff_ep30": dif[29],
                   "loss_on_ep30": c1.mean(0)[29], "loss_off_ep30": c0.mean(0)[29],
                   "grad_median_on": mean([r["gmed"] for r in on]), "grad_median_off": mean([r["gmed"] for r in off]),
                   "grad_p99_on": mean([r["gp99"] for r in on]), "grad_p99_off": mean([r["gp99"] for r in off]),
                   "spikes_on": [r["spikes"] for r in on], "spikes_off": [r["spikes"] for r in off],
                   "acc_on": mean(ok(on)), "acc_off": mean(ok(off))}
# 이전 판 숫자(+0.04, +0.16, +0.46, +0.32)의 출처: 원인 측정 재실행 런(같은 설정, seed 0~2). 재실행에서 bias 없음 seed 1이 실패했다.
_don = pick(DIAG, "2,2,2,2", 0.4, 0.5, True)
_doff = pick(DIAG, "2,2,2,2", 0.4, 0.5, False)
_dd = np.array([r["curve"] for r in _doff if not r["fail"]]).mean(0) - np.array([r["curve"] for r in _don if not r["fail"]]).mean(0)
shape["cond1_diag_rerun"] = {"n_conv_on": len(ok(_don)), "n_conv_off": len(ok(_doff)), "ep1": _dd[0], "ep2": _dd[1], "ep10": _dd[9], "ep30": _dd[29]}
# 정규화 없는 18층 lr 0.48 최종 훈련 손실(이전 판 §3.2 '1.11 대 0.56')
c048 = next(r for r in RES["conditions"]["A18"]["same_lr"] if r["lr"] == 0.48)
shape["a18_lr0.48_final_train_loss"] = {"on": mean([r["ftl"] for r in G["A18"][0.48][True] if not r["fail"]]),
                                        "off": mean([r["ftl"] for r in G["A18"][0.48][False] if not r["fail"]])}
# 90에폭 훈련 손실 경과(그림 5용)
for lr in (0.4, 0.48):
    c1 = np.array([r["curve"] for r in glen[90][lr][True] if not r["fail"]])
    c0 = np.array([r["curve"] for r in glen[90][lr][False] if not r["fail"]])
    shape[f"len90_lr{lr}_loss_diff_by_epoch"] = (c0.mean(0) - c1.mean(0)).tolist()
RES["cost_shape"] = shape

# ============================================================================
# 8. bias 위치와 원인 후보 (§5.6 표 12, 부록 E) [탐색]
# ============================================================================
NB = {"all": 4900, "late": 4480, "fc": 100, "early": 320, "none": 0}
pos = {}
for key_, cd in (("cond1", COND1), ("cond2", COND2)):
    rows_by = {"all": pick(V100R, "2,2,2,2", cd["lr"], cd["rs"], True),
               "none": pick(V100R, "2,2,2,2", cd["lr"], cd["rs"], False)}
    for sc in ("late", "fc", "early"):
        rows_by[sc] = pick(DIAG, "2,2,2,2", cd["lr"], cd["rs"], True, scope=sc)
    conv = {k: mean(ok(v)) for k, v in rows_by.items()}
    zero = {k: st.mean([0.0 if r["fail"] else r["acc"] for r in v]) for k, v in rows_by.items()}
    # 회복률의 부트스트랩: 세 칸(해당 위치, 전부, 없음)을 따로 다시 뽑는다
    Mc = {k: boot_acc(v, "ok").mean(1) for k, v in rows_by.items()}
    Mz = {k: np.nan_to_num(boot_acc(v, "all", fail_value=0.0)).mean(1) for k, v in rows_by.items()}
    d = {}
    for sc in ("all", "late", "fc", "early", "none"):
        rv = rows_by[sc]
        rc = 100 * (conv[sc] - conv["none"]) / (conv["all"] - conv["none"])
        rz = 100 * (zero[sc] - zero["none"]) / (zero["all"] - zero["none"])
        with np.errstate(invalid="ignore", divide="ignore"):
            bc = 100 * (Mc[sc] - Mc["none"]) / (Mc["all"] - Mc["none"])
            bz = 100 * (Mz[sc] - Mz["none"]) / (Mz["all"] - Mz["none"])
        d[sc] = {"n": len(rv), "fail": nfail(rv), "n_bias": NB[sc], "bias_share_pct": 100 * NB[sc] / 4900,
                 "acc_conv": conv[sc], "acc_fail0": zero[sc], "recovery_conv_pct": rc, "recovery_fail0_pct": rz,
                 "recovery_conv_ci": qci(bc, f"회복률 {key_} {sc}") if sc not in ("all", "none") else None,
                 "recovery_fail0_ci": qci(bz, f"회복률 {key_} {sc} 실패0") if sc not in ("all", "none") else None,
                 "recovery_per_share": (rc / (100 * NB[sc] / 4900)) if sc not in ("none",) else None,
                 "accs": sorted(ok(rv))}
    pos[key_] = {"label": cd["label"], "by_scope": d}
RES["bias_position"] = pos


def inner_dead(rec):
    v = [bl["inner"]["dead"] for bl in rec["blocks"] if "inner" in bl]
    return st.mean(v)


def out_dead(rec):
    v = [bl["out"]["dead"] for bl in rec["blocks"] if bl["name"] != "stem"]
    return st.mean(v)


def l1_zero(rec):
    return st.mean(bl["out"]["zero"] for bl in rec["blocks"] if bl["name"].startswith("layer1"))


def rec_at(r, step):
    for x in r["diag"] or []:
        if x["step"] == step and x.get("finite", True):
            return x
    return None


causes = {"dead_relu_end": {}, "early_inactivity": {}, "layer1_zero_end": {}}
# 죽은 ReLU: 학습 끝, 블록 안쪽 ReLU의 꺼진 채널 비율(블록 평균), 원인 측정 1차 런(seed 0~2) — 이전 판 표 12와 같은 정의
for lr in (0.4, 0.2):
    for rs, lab in ((0.25, "0.25"), (0.0, "0.354"), (0.5, "0.5")):
        for b in (True, False):
            rr = pick(DIAG, "2,2,2,2", lr, rs, b)
            v = [inner_dead(r["diag"][-1]) for r in rr if not r["fail"]]
            causes["dead_relu_end"][f"lr{lr}_scale{lab}_{'on' if b else 'off'}"] = {
                "pct": 100 * st.mean(v) if v else None, "n_conv": len(v), "n": len(rr)}
# 초기 채널 비활성(처음 2에폭 기록): step 0은 갱신 전이라 학습률과 무관하다
STEPS = [0, 50, 100, 200, 390, 780]
for b in (True, False):
    rr = [r for lr in (0.2, 0.4) for rs in (0.25, 0.0, 0.5) for r in pick(DIAG, "2,2,2,2", lr, rs, b)]
    for stp in STEPS:
        recs = [rec_at(r, stp) for r in rr]
        recs = [x for x in recs if x is not None]
        causes["early_inactivity"][f"step{stp}_{'on' if b else 'off'}"] = {
            "inner_dead_pct": 100 * st.mean(inner_dead(x) for x in recs), "out_dead_pct": 100 * st.mean(out_dead(x) for x in recs),
            "stem_dead_pct": 100 * st.mean(x["blocks"][0]["out"]["dead"] for x in recs),
            "layer1_zero_pct": 100 * st.mean(l1_zero(x) for x in recs), "n": len(recs)}
    for rs, lab in ((0.25, "0.25"), (0.0, "0.354"), (0.5, "0.5")):
        rr = pick(DIAG, "2,2,2,2", 0.4, rs, b)
        for stp in (0, 390, 780):
            recs = [x for x in (rec_at(r, stp) for r in rr) if x is not None]
            causes["early_inactivity"][f"lr0.4_scale{lab}_step{stp}_{'on' if b else 'off'}"] = {
                "inner_dead_pct": 100 * st.mean(inner_dead(x) for x in recs) if recs else None, "n": len(recs)}
# 앞쪽 층(layer1) 출력의 0 비율, 학습 끝
for key_, cd in (("cond1", COND1), ("cond2", COND2)):
    for sc, b in (("all", True), ("none", False), ("early", True), ("late", True), ("fc", True)):
        rr = pick(DIAG, "2,2,2,2", cd["lr"], cd["rs"], b, scope=sc if sc not in ("none",) else "all")
        v = [l1_zero(r["diag"][-1]) for r in rr if not r["fail"]]
        causes["layer1_zero_end"][f"{key_}_{sc}"] = {"pct": 100 * st.mean(v) if v else None, "n_conv": len(v), "n": len(rr)}
# 로짓 스칼라와 weight decay 0
ctrl = {}
for key_, cd in (("cond1", COND1), ("cond2", COND2)):
    base_on = pick(V100R, "2,2,2,2", cd["lr"], cd["rs"], True)
    base_off = pick(V100R, "2,2,2,2", cd["lr"], cd["rs"], False)
    ls = pick(DIAG, "2,2,2,2", cd["lr"], cd["rs"], False, ls=True)
    w1 = pick(DIAG, "2,2,2,2", cd["lr"], cd["rs"], True, wd=0.0)
    w0 = pick(DIAG, "2,2,2,2", cd["lr"], cd["rs"], False, wd=0.0)
    z = lambda rs: st.mean([0.0 if r["fail"] else r["acc"] for r in rs])
    ctrl[key_] = {
        "logit_scalar": {"n": len(ls), "fail": nfail(ls), "acc_conv": mean(ok(ls)), "acc_fail0": z(ls),
                         "minus_none_conv": mean(ok(ls)) - mean(ok(base_off)),
                         "rank_p_vs_none": an.mw_p(vals(base_off), vals(ls))},
        "wd0_on": {"n": len(w1), "fail": nfail(w1), "acc_conv": mean(ok(w1)), "acc_fail0": z(w1)},
        "wd0_off": {"n": len(w0), "fail": nfail(w0), "acc_conv": mean(ok(w0)), "acc_fail0": z(w0)},
        "wd0_diff_conv": mean(ok(w0)) - mean(ok(w1)), "wd0_diff_fail0": z(w0) - z(w1),
        "wd0_rank_p": an.mw_p(vals(w1), vals(w0)),
        "wd0_fail_total": f"{nfail(w1) + nfail(w0)}/{len(w1) + len(w0)}",
        "baseline_on_conv": mean(ok(base_on)), "baseline_off_conv": mean(ok(base_off))}
causes["controls"] = ctrl
causes["wd0_fail_both_conditions"] = f"{sum(nfail(pick(DIAG, '2,2,2,2', cd['lr'], cd['rs'], b, wd=0.0)) for cd in (COND1, COND2) for b in (True, False))}/" \
                                     f"{sum(len(pick(DIAG, '2,2,2,2', cd['lr'], cd['rs'], b, wd=0.0)) for cd in (COND1, COND2) for b in (True, False))}"
RES["causes"] = causes

# ============================================================================
# 9. 배율과 깊이 (부록 D) [탐색]
# ============================================================================
SC = {}
for blocks, dep in (("1,1,1,1", 10), ("2,2,2,2", 18), ("3,4,6,3", 34)):
    for rs in (0.0, 0.25, 0.5):
        for lr in (0.4, 0.48):
            on, off = pick(V100R, blocks, lr, rs, True), pick(V100R, blocks, lr, rs, False)
            if on and off:
                SC[(dep, rs, lr)] = (on, off)
nominal = {(10, 0.0): 0.5, (18, 0.0): 0.354, (34, 0.0): 0.25}
scale_tab = {}
SCREP = {}
for (dep, rs, lr), (on, off) in SC.items():
    s_eff = nominal.get((dep, rs), rs)
    rep = fixed_cell_rep(on, off)
    SCREP[(dep, s_eff, lr)] = rep
    s_tag = f"부록 D {dep}층 배율 {s_eff:g} lr {lr:g}"
    scale_tab[f"d{dep}_s{s_eff:g}_lr{lr}"] = {"depth": dep, "scale": s_eff, "default_scale": rs == 0.0, "lr": lr,
                                              "acc_on": mean(ok(on)), "acc_off": mean(ok(off)),
                                              "diff": mean(ok(off)) - mean(ok(on)), "ci": qci(rep, s_tag),
                                              "n_on": len(on), "n_off": len(off), "fail_on": nfail(on), "fail_off": nfail(off)}
scale_diff = {}
for lr in (0.4, 0.48):
    for a_, b_ in ((0.5, 0.25), (0.354, 0.25)):
        ea = scale_tab[f"d18_s{a_:g}_lr{lr}"]["diff"]
        eb = scale_tab[f"d18_s{b_:g}_lr{lr}"]["diff"]
        scale_diff[f"lr{lr}_s{a_:g}_minus_s{b_:g}"] = {"est": ea - eb, "ci": qci(SCREP[(18, a_, lr)] - SCREP[(18, b_, lr)], f"부록 D 배율 차이 lr {lr:g}")}
RES["scale_depth"] = {"cells": scale_tab, "differences_18": scale_diff}

# 배율 고정 실험의 수렴 런 수(부록 B): 배율 0.25에서 10·18층, 같은 학습률·seed 범위의 34층, 배율 0.5의 18층
sf = {}
FIXLR = (0.2, 0.4, 0.48, 0.57, 0.67, 0.8)


def fix_rows(blocks, rs):
    return [r for r in V100R if r["key"].split("|")[3] == f"blocks={blocks}" and abs((_cfg(r).get("res_scale") or 0) - rs) < 1e-6
            and _cfg(r).get("bias_scope", "all") == "all" and not _cfg(r).get("logit_scale") and _cfg(r).get("wd") == 5e-4]


for lab, rows in (("10층 배율 0.25", fix_rows("1,1,1,1", 0.25)), ("18층 배율 0.25", fix_rows("2,2,2,2", 0.25)),
                  ("18층 배율 0.5", fix_rows("2,2,2,2", 0.5))):
    g_ = grid(rows)
    sf[lab] = {"n_per_arm": len([r for r in rows if r["bias"]]), "conv_on": sum(not r["fail"] for r in rows if r["bias"]),
               "conv_off": sum(not r["fail"] for r in rows if not r["bias"]), "lrs": list(g_),
               "fail_p_exact": strat_fail_exact(g_)[1]}
# 34층(원래 배율 0.25): 배율 고정 런과 같은 학습률·seed 범위(0.2·0.67·0.8은 seed 0~2, 0.4·0.48·0.57은 seed 0~5)
seedset = {lr: {r["seed"] for r in fix_rows("2,2,2,2", 0.25) if r["lr"] == lr} for lr in FIXLR}
a34m = [r for r in ROWS["A34"] if r["lr"] in seedset and r["seed"] in seedset[r["lr"]]]
g34 = grid(a34m)
a34all = [r for r in ROWS["A34"] if r["lr"] in FIXLR]
sf["34층(기본 배율 0.25), 같은 학습률·seed"] = {"n_per_arm": len([r for r in a34m if r["bias"]]),
                                         "conv_on": sum(not r["fail"] for r in a34m if r["bias"]),
                                         "conv_off": sum(not r["fail"] for r in a34m if not r["bias"]),
                                         "lrs": list(g34), "fail_p_exact": strat_fail_exact(g34)[1]}
sf["34층(기본 배율 0.25), 해당 학습률 모든 seed"] = {"n_per_arm": len([r for r in a34all if r["bias"]]),
                                            "conv_on": sum(not r["fail"] for r in a34all if r["bias"]),
                                            "conv_off": sum(not r["fail"] for r in a34all if not r["bias"])}
RES["scale_fixed_failures"] = sf

# ViT γ·β 제거 자체의 효과(부록 C 참고): bias 있음 기준 D − C
vitgb = {}
for lr in (0.004, 0.008):
    x, y = G["D"][lr][True], G["C"][lr][True]
    vitgb[f"lr{lr}"] = {"acc_C": mean(ok(y)), "acc_D": mean(ok(x)), "diff_D_minus_C": mean(ok(x)) - mean(ok(y))}
RES["vit_gamma_beta_removal_bias_on"] = vitgb

# ============================================================================
# 9b. 포함률 모의실험 (구간 방식 결정의 근거, checks.coverage_sim)
# ============================================================================
def coverage_sim():
    """① 조건별 최적 차이의 구간 네 가지(학습률 고정 부트스트랩, 선택 포함 백분위, 선택 포함 역백분위, Welch t)의 포함률.
    실제 칸 구조(학습률별 seed 수, 수렴 런 평균·표준편차, 실패 비율)를 참값으로 두고 정규분포로 자료를 다시 만든다.
    참값 θ = max μ_off − max μ_on(실패 비율 0.5 이하 학습률 중). 반복 SIM_R, 반복마다 부트스트랩 SIM_B, seed [SEED, 7]."""
    rng = np.random.default_rng([SEED, 7])

    def spec(g, b):
        out = []
        for lr in g:
            rs = g[lr][b]
            if not rs:
                continue
            a = ok(rs)
            out.append((len(rs), st.mean(a) if a else 0.0, max(st.stdev(a), 0.05) if len(a) >= 2 else 1.0, nfail(rs) / len(rs)))
        return out

    def draw(sp):
        d = []
        for n_, mu, sd, pf in sp:
            x = rng.normal(mu, sd, n_)
            x[rng.random(n_) < pf] = np.nan
            d.append(x)
        return d

    def best_i(d):
        m = [np.nanmean(x) if np.sum(~np.isnan(x)) >= 2 else -np.inf for x in d]
        i = int(np.argmax(m))
        return i, m[i]

    def sel(d):
        rows = []
        for x in d:
            M = x[rng.integers(0, len(x), size=(SIM_B, len(x)))]
            cnt = (~np.isnan(M)).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rows.append(np.where(cnt >= 2, np.nansum(M, 1) / np.maximum(cnt, 1), -np.inf))
        return np.vstack(rows).max(0)

    def fixed(x):
        x = x[~np.isnan(x)]
        return x[rng.integers(0, len(x), size=(SIM_B, len(x)))].mean(1)

    res = {}
    cases = [(n, G[n]) for n in ("A10", "A18", "A34")] + [("A18(V100)", grid([r for r in ROWS["A18"] if r["hw"] == "V100"]))] \
        + [(n, G[n]) for n in ("N10", "N18", "N34", "Nb18", "B")]
    for name, g in cases:
        s1, s0 = spec(g, True), spec(g, False)
        truth = max(mu for n_, mu, sd, pf in s0 if pf <= .5) - max(mu for n_, mu, sd, pf in s1 if pf <= .5)
        cov = {"fixed": 0, "sel_percentile": 0, "sel_basic": 0, "welch": 0}
        wid = {k: 0.0 for k in cov}
        for _ in range(SIM_R):
            d1, d0 = draw(s1), draw(s0)
            i1, m1 = best_i(d1)
            i0, m0 = best_i(d0)
            est = m0 - m1
            sr = sel(d0) - sel(d1)
            sr = sr[np.isfinite(sr)]
            lo, hi = np.quantile(sr, [.025, .975])
            fr = fixed(d0[i0]) - fixed(d1[i1])
            flo, fhi = np.quantile(fr, [.025, .975])
            a0, a1 = d0[i0][~np.isnan(d0[i0])], d1[i1][~np.isnan(d1[i1])]
            wc = welch_ci([a0.tolist(), a1.tolist()], [1, -1])
            ints = {"fixed": (flo, fhi), "sel_percentile": (lo, hi), "sel_basic": (2 * est - hi, 2 * est - lo), "welch": tuple(wc)}
            for k, (x_, y_) in ints.items():
                cov[k] += x_ <= truth <= y_
                wid[k] += y_ - x_
        res[name] = {"truth": truth, "coverage": {k: cov[k] / SIM_R for k in cov}, "mean_width": {k: wid[k] / SIM_R for k in wid}}
    rng_cov = {k: [min(v["coverage"][k] for v in res.values()), max(v["coverage"][k] for v in res.values())] for k in ("fixed", "sel_percentile", "sel_basic", "welch")}
    return {"R": SIM_R, "B_per_rep": SIM_B, "seed": [SEED, 7], "cases": res, "coverage_range": rng_cov,
            "note": "명목 95%. seed 3~6개 칸의 백분위 부트스트랩은 분산을 (n−1)/n로 줄여 잡고 t 꼬리를 반영하지 못해 포함률이 낮다. "
                    "학습률 선택을 넣어도(선택 포함) 포함률은 거의 바뀌지 않았다."}


CHECKS["coverage_sim"] = coverage_sim()
_seen, _mc = set(), []
for tag_, v_, se_ in MCSE:          # 같은 칸을 여러 표에서 쓴 경우(예: 정규화 없음 18층 lr 0.48)는 한 번만 센다
    if (round(v_, 9), round(se_, 9)) not in _seen:
        _seen.add((round(v_, 9), round(se_, 9)))
        _mc.append((tag_, v_, se_))
MCSE[:] = _mc
_ms = [se for _, _, se in MCSE]
_amb = []
for tag_, v_, se_ in MCSE:
    dd = 0 if tag_.startswith("회복률") else 1
    if round(v_ - 2 * se_, dd) != round(v_ + 2 * se_, dd):
        _amb.append({"tag": tag_, "endpoint": v_, "mc_se": se_})
CHECKS["mc_se"] = {"n_endpoints": len(_ms), "max": max(_ms), "median": st.median(_ms),
                   "max_excl_recovery": max(se for t_, _, se in MCSE if not t_.startswith("회복률")),
                   "rounding_ambiguous": _amb,
                   "zero_ambiguous": [{"tag": t_, "endpoint": v_, "mc_se": se_} for t_, v_, se_ in MCSE if abs(v_) < 2 * se_],
                   "note": "끝점의 몬테카를로 표준오차(B 200,000). rounding_ambiguous는 끝점 ±2 표준오차 안에서 표시 자리(회복률 0자리, 나머지 소수 첫째 자리) 반올림이 바뀌는 끝점. zero_ambiguous는 ±2 표준오차 안에 0이 있어 0 판정이 몬테카를로 잡음으로 바뀔 수 있는 끝점"}

# ============================================================================
# 10. 정정 목록 (이전 보고서와 다른 곳)
# ============================================================================
C_ = RES["conditions"]
I_ = RES["interactions"]


def j3(ci_list):
    """구간 여러 개의 0 판정이 모두 같은지."""
    js = [ci_excl(c) for c in ci_list if c is not None]
    return len(set(js)) == 1, js


# 0 판정이 부트스트랩(주)·선택 포함·Welch t에서 같은지 (checks.ci_judgement_agreement)
AGREE = {}
for n in COND:
    be = C_[n]["best"]
    AGREE[f"{n} ①"] = j3([be["ci_fixed"], be["ci_sel"], be["ci_welch"]])
    if C_[n]["boundary"]:
        AGREE[f"{n} ②"] = j3([C_[n]["boundary"]["ci"], C_[n]["boundary"]["ci_welch"]])
for n in ("A10", "A18", "A34"):
    v = RES["v100_only"][n]
    AGREE[f"{n}(V100) ①"] = j3([v["ci_fixed"], v["ci_sel"], v["ci_welch"]])
for k, d in I_.items():
    if "best" in d:
        AGREE[f"{k} ①"] = j3([d["best"]["ci_fixed"], d["best"]["ci_sel"], d["best"]["ci_welch"]])
    if "boundary" in d:
        AGREE[f"{k} ②"] = j3([d["boundary"]["ci"], d["boundary"]["ci_welch"]])
for lr in (0.4, 0.48):
    for ep in (30, 90):
        x = lenres[f"lr{lr}_ep{ep}"]
        AGREE[f"학습 길이 lr {lr:g} {ep}에폭"] = j3([x["ci"], x["ci_welch"]])
    x = lenres[f"lr{lr}_change"]
    AGREE[f"학습 길이 lr {lr:g} 변화량"] = j3([x["ci"], x["ci_welch"]])
for b in ("bias_on", "bias_off"):
    x = beta[b]
    AGREE[f"β 효과 {b}"] = j3([x["ci_fixed"], x["ci_sel"], x["ci_welch"]])
CHECKS["ci_judgement_agreement"] = {k: {"same": v[0], "judgements": v[1]} for k, v in AGREE.items()}
CHECKS["ci_judgement_disagree"] = [k for k, v in AGREE.items() if not v[0]]

# ---------------------------------------------------------------------------
# (가) 정정: 정의·방법이 바뀌었거나 이전 값이 틀린 곳
# ---------------------------------------------------------------------------
OLD_BEST_CI = {"A10": "[−2.3, −1.5]", "A18": "[−2.2, −1.1]", "A34": "[−2.1, −1.4]", "N10": "[−0.5, +0.1]", "N18": "[−0.0, +0.5]",
               "N34": "[−0.1, +0.4]", "Nb18": "[−0.2, +0.1]", "B": "[−0.1, +0.3]", "C": "[−0.6, +0.1]", "D": "[−0.4, +0.5]"}
_dis1 = [k for k in CHECKS["ci_judgement_disagree"] if k.endswith("①")]
corr("① 조건별 최적 차이의 95% 구간(표 4·표 9)", "학습률을 고정한 seed 부트스트랩 구간 하나(B 4,000)",
     "학습률 고정 부트스트랩(B 200,000)을 주 구간으로 두고, 부트스트랩에서 최적 학습률이 뽑힌 비율, 선택 포함 백분위 구간(민감도 분석), "
     "Welch t 구간(소표본 점검)을 병기. " + ("세 구간의 0 판정은 모든 조건·정규화 효과 차이에서 같다" if not _dis1 else f"0 판정이 갈리는 곳: {', '.join(_dis1)}"),
     "선택 포함 백분위 구간은 최대값 통계량이라 넓어지지 않고 치우친다(점추정이 구간 끝 가까이, 고정보다 좁은 칸도 있음). "
     "포함률 모의실험에서 세 부트스트랩 구간은 비슷하게 명목보다 낮았고 Welch t는 명목에 가까웠다(checks.coverage_sim)")
corr("정규화 없음 조건별 최적 비교의 하드웨어('하드웨어 경향은 상쇄된다')", "상쇄된다",
     "bias 있음·없음 최적 칸의 하드웨어 구성: " + "; ".join(f"{LABEL[n]} {C_[n]['best']['hw_on']} / {C_[n]['best']['hw_off']}" for n in ("A10", "A18", "A34"))
     + ". V100 런만으로 다시 고르면 " + ", ".join(f"{n[1:]}층 {f(RES['v100_only'][n]['diff'], 2, True)} {fci(RES['v100_only'][n]['ci_fixed'])}" for n in ("A10", "A18", "A34")),
     "같은 학습률 칸 안에서만 두 쪽 하드웨어가 같다. V100만으로는 lr 0.1·0.2가 seed 3개라 최대값 선택이 그 칸에 유리하다")
for k in ("A10-N10", "A18-N18", "A34-N34", "A18-Nb18", "Nb18-N18"):
    d = I_[k]
    corr(f"정규화 효과 차이 {k} ③(학습률 민감도)", "보고하지 않음(사전 지정 비교인데 이전 판에서 빠짐)",
         f"사전 지정 격자 {f(d['lrs_prereg']['est'], 1, True)} {fci(d['lrs_prereg']['ci'])}, 기본 격자 {f(d['lrs_base']['est'], 1, True)} {fci(d['lrs_base']['ci'])}"
         + f" — 두 정의: {DIVLAB(d['lrs_judgement'])}", "상한 99 때문에 ①의 정확도 차이가 일부 옮겨 온다(부록 B2 분해)")
for n in COND:
    if BASE[n] is None:
        continue
    lp, lb = C_[n]["lrs"]["prereg"], C_[n]["lrs"]["base"]
    corr(f"표 2 학습률 민감도 {LABEL[n]}: 격자 정의", "채운 점이 섞인 격자 하나",
         f"사전 지정 격자 {f(lp['diff'], 1, True)} {fci(lp['ci'])}, 기본 격자(2배 간격 점) {f(lb['diff'], 1, True)} {fci(lb['ci'])} — 두 정의: {DIVLAB(C_[n]['lrs'])}",
         "기본 격자 값을 추가함. 사전 지정 격자 구간의 차이는 아래 재추출 차이" + ("; 기본 격자의 1.6·3.2·6.4도 결과 뒤 추가된 점" if n == "B" else ""))
# 구성안이 말한 '숫자 일곱 곳'(facts-21)
corr("(1) 정규화 없는 18층 기본 배율 lr 0.48 칸의 구간이 표 6과 표 8에서 다름",
     "표 6 [−15.2, −7.1], 표 8 [−15.4, −7.1]", f"{f(C_['A18']['boundary']['diff'], 1, True)} {fci(C_['A18']['boundary']['ci'])}(모든 표에서 같은 값)",
     "같은 칸은 한 번만 계산해 재사용")
corr("(2) 손실 튐 탐색 검정 '나머지 조건은 유의하지 않았다(p ≥ 0.07)'", "p ≥ 0.07",
     f"BatchNorm 18층 수렴 런만의 검정 p = {fp(stab['N18']['spike_test']['converged']['p_exact'])}(정확), 이전 출력 0.0607",
     "모든 조건을 같은 두 부분집합(모든 런, 수렴 런)으로 보고")
corr("(3) 'BatchNorm은 6.4 이상에서는 정확도가 15~33%로 떨어진다'", "6.4 이상 15~33%",
     f"lr 6.4에서 칸 평균 {f(RES['bn_high_lr_acc']['cellmean_at_6.4'][0])}~{f(RES['bn_high_lr_acc']['cellmean_at_6.4'][1])}%, "
     f"7.61 이상에서 칸 평균 {f(RES['bn_high_lr_acc']['cellmean_above_6.4'][0])}~{f(RES['bn_high_lr_acc']['cellmean_above_6.4'][1])}%"
     f"(수렴 런 {f(RES['bn_high_lr_acc']['runs_above_6.4'][0])}~{f(RES['bn_high_lr_acc']['runs_above_6.4'][1])}%)", "15~33%는 lr 6.4에서의 범위")
s34 = sf["34층(기본 배율 0.25), 같은 학습률·seed"]
corr("(4) 배율 0.25에서 수렴 런 '34층 27 대 26'", "27 대 26", f"{s34['conv_on']} 대 {s34['conv_off']}({s34['n_per_arm']}런씩)",
     "배율 고정 런과 같은 학습률·seed 범위로 맞춤")
w1c, w2c = ctrl["cond1"], ctrl["cond2"]
corr("(5) 표 11·§3.6 weight decay 0의 bias 차이 부호", "+6.9 · +5.8%p(있음 − 없음)",
     f"{f(w1c['wd0_diff_conv'], 1, True)} · {f(w2c['wd0_diff_conv'], 1, True)}%p(없음 − 있음, 수렴 런 평균)", "부호 규칙(없음 − 있음)에 맞춤")
lf = RES["lr12.8_failures"]
corr("(6) '튐의 대부분은 발산 직전의 학습률에 몰렸다(N·B는 lr 12.8)'", "lr 12.8은 발산 직전",
     "lr 12.8은 실패가 일어나는 학습률: " + ", ".join(f"{LABEL[n]} {v['on']}·{v['off']}" for n, v in lf.items()), "")
n10b = C_["N10"]["best"]
corr("(7) '최적 학습률 근처는 6개로 늘렸다'", "최적 학습률 근처 seed 6",
     f"BatchNorm 10층의 조건별 최적 lr {n10b['lr_on']:g}는 seed {n10b['n_on']}개(bias 있음·없음 모두)", "")
# 하드웨어 확인
corr("하드웨어 확인 기준 (c)의 V100 값", "기준 문장 −3.7, 판정표 −2.91(문서 안에서 다름)",
     f"seed 0~2 {f(hw['V100_c_seed0_2'], 2, True)}, seed 0~5 {f(hw['V100_c_seed0_5'], 2, True)}(−3.7은 seed 0~5 값)", "")
_nz = list(hw["3090"]["near_zero_cells"].values())
corr("이전 판 §2.3 하드웨어 문단 '3090은 8칸 중 7칸이 음수(부호 검정 p ≈ 0.016)'", "8칸 중 7칸 음수, p ≈ 0.016",
     f"0이 아닌 {hw['3090']['neg'] + hw['3090']['pos']}칸 중 {hw['3090']['neg']}칸 음수, 나머지 {hw['3090']['zero']}칸은 "
     f"{', '.join(f(x, 3, True) for x in _nz)}%p(사실상 0). 양측 부호 검정 p = {fp(hw['3090']['sign_p_excl_zero'])}(그 칸을 동률로 뺌), "
     f"그 칸을 양수로 세면 p = {fp(hw['3090']['sign_p_all_cells_strict'])}", "p ≈ 0.016은 +0.003칸을 동률로 뺀 값")
corr("하드웨어 확인 (c) 값 미보고", "보고하지 않음",
     f"V100 {f(hw['V100_c_seed0_2'], 2, True)}, A6000 {f(hw['A6000']['c_a18_lr0.4_effect'], 2, True)}, 3090 {f(hw['3090']['c_a18_lr0.4_effect'], 2, True)}", "기준 (c)는 한쪽 방향 문턱")
# 원인 측정
dr = causes["dead_relu_end"]
corr("표 12 꺼진 채널 비율의 seed 수 '(lr 0.4, 시드 3)'", "seed 3",
     "수렴 런 기준: " + ", ".join(f"배율 {s} {'있음' if b == 'on' else '없음'} {dr[f'lr0.4_scale{s}_{b}']['n_conv']}개"
                              for s in ("0.25", "0.354", "0.5") for b in ("on", "off")), "실패한 런 1개씩이 빠진 칸이 있다")
corr("손실 튐 방향 '조건마다 방향이 달랐다'", "방향이 달랐다",
     f"1천 step당(모든 런) 10개 조건 중 {RES['stability_summary']['spike_off_fewer_count']}개에서 bias 없는 쪽이 적고 "
     f"{RES['stability_summary']['spike_off_more_count']}개에서 많았다(수렴 런 기준 {RES['stability_summary']['spike_off_fewer_conv_count']}개·"
     f"{RES['stability_summary']['spike_off_more_conv_count']}개)", "칸별 방향을 숫자로")
corr("손실 튐 검정 부분집합", "A18은 수렴 런만(p < 0.001), D는 모든 런(p = 0.019)",
     f"A18 모든 런 p = {fp(stab['A18']['spike_test']['all']['p_exact'])}, 수렴 런 p = {fp(stab['A18']['spike_test']['converged']['p_exact'])}; "
     f"D 모든 런 p = {fp(stab['D']['spike_test']['all']['p_exact'])}, 수렴 런 p = {fp(stab['D']['spike_test']['converged']['p_exact'])}", "같은 부분집합으로 모두 보고")
_l1, _l2 = ctrl["cond1"]["logit_scalar"], ctrl["cond2"]["logit_scalar"]
corr("표 13 로짓 스칼라 정확도(조건 ①: 실패 = 0 평균, 수렴 평균 / 조건 ②: 수렴 평균)", "① 48.5, 58.2 / ② 47.4",
     f"① {f(_l1['acc_fail0'])}, {f(_l1['acc_conv'])} / ② {f(_l2['acc_conv'])}(원자료 평균 {f(_l1['acc_fail0'], 3)}, {f(_l1['acc_conv'], 3)}, {f(_l2['acc_conv'], 3)})",
     "반올림 오류. 같은 key의 런은 하나뿐이라 자료 차이는 아님")
_s1, _d1 = shape["cond1"], shape["cond1_diag_rerun"]
corr("§3.4 훈련 손실 차이(없음 − 있음, 조건 ①) 1·2·10·30에폭", "+0.04, +0.16, +0.46, +0.32",
     f"{f(_s1['loss_diff_ep1'], 2, True)}, {f(_s1['loss_diff_ep2'], 2, True)}, {f(_s1['loss_diff_ep10'], 2, True)}, {f(_s1['loss_diff_ep30'], 2, True)}"
     f"({_s1['source']} {_s1['n_on'] - _s1['fail_on']} 대 {_s1['n_off'] - _s1['fail_off']})",
     f"이전 값은 원인 측정 재실행 런(seed 0~2, bias 없음 seed 1이 재실행에서 실패해 {_d1['n_conv_on']} 대 {_d1['n_conv_off']})의 값이며 그대로 재현된다"
     f"({f(_d1['ep1'], 2, True)}, {f(_d1['ep2'], 2, True)}, {f(_d1['ep10'], 2, True)}, {f(_d1['ep30'], 2, True)}). 조건 ①의 6 대 6 런은 1,080런 본 스윕이 아니라 배율 고정 런이다")
corr("§3.4 '기울기 노름의 중앙값, 99백분위, 손실 튐 수는 bias 유무에 관계없이 같았다'", "같았다",
     f"조건 ① 평균 중앙값 {f(_s1['grad_median_on'], 2)}/{f(_s1['grad_median_off'], 2)}, 99백분위 {f(_s1['grad_p99_on'], 2)}/{f(_s1['grad_p99_off'], 2)}, "
     f"loss 급등 {sum(_s1['spikes_on'])}/{sum(_s1['spikes_off'])}(있음/없음)", "숫자로 적음")

# ---------------------------------------------------------------------------
# (나) 재추출 차이(오류 아님): 같은 정의·같은 자료. 이전 값은 analysis.py(random.Random(0), B 4,000)로 그대로 재현되므로
#      새 값(B 200,000)과의 차이는 몬테카를로 잡음뿐이다. 논문에는 새 값을 쓴다.
# ---------------------------------------------------------------------------
RS = "같은 정의. 이전 값은 B 4,000의 몬테카를로 값(analysis.py로 그대로 재현됨), 새 값은 B 200,000"
for n in COND:
    be = C_[n]["best"]
    if fci(be["ci_fixed"]) != OLD_BEST_CI[n]:
        corr(f"표 4 {LABEL[n]} ① 학습률 고정 구간", f"{f(be['diff'], 1, True)} {OLD_BEST_CI[n]}", f"{f(be['diff'], 1, True)} {fci(be['ci_fixed'])}", RS, "재추출 차이")
OLD_BEST_INTER = {"A10-N10": "−1.8 [−2.3, −1.3]", "A18-N18": "−1.9 [−2.4, −1.3]", "A34-N34": "−1.9 [−2.3, −1.5]",
                  "A18-Nb18": "−1.6 [−2.1, −1.1]", "Nb18-N18": "−0.3 [−0.6, +0.0]"}
OLD_BND_INTER = {"A10-N10": "−1.1 [−5.1, +2.9]", "A18-N18": "−15.9 [−22.8, −9.3]", "A34-N34": "−5.4 [−9.4, −1.3]",
                 "A18-Nb18": "−11.4 [−15.7, −7.3]", "Nb18-N18": "−4.5 [−10.2, +0.9]"}
for k in OLD_BEST_INTER:
    d = I_[k]
    nv = f"{f(d['best']['est'], 1, True)} {fci(d['best']['ci_fixed'])}"
    if nv != OLD_BEST_INTER[k]:
        corr(f"표 9 정규화 효과 차이 {k} ①(학습률 고정)", OLD_BEST_INTER[k], nv, RS, "재추출 차이")
    nv = f"{f(d['boundary']['est'], 1, True)} {fci(d['boundary']['ci'])}"
    if nv != OLD_BND_INTER[k]:
        corr(f"표 9 정규화 효과 차이 {k} ②(경계 직전)", OLD_BND_INTER[k], nv, RS, "재추출 차이")
d6 = I_["A18(A6000 seed0-2)-N18"]["boundary"]
if f"{f(d6['est'], 1, True)} {fci(d6['ci'])}" != "−13.9 [−19.3, −8.6]":
    corr("A6000 기준 정규화 효과 차이(경계 직전, 사전 지정 보강)", "−13.9 [−19.3, −8.6]", f"{f(d6['est'], 1, True)} {fci(d6['ci'])}", RS, "재추출 차이")
OLD_BND = {"A10": "−1.9 [−2.3, −1.5]", "N10": "−0.8 [−4.8, +3.0]", "N18": "+4.9 [−0.1, +10.4]", "Nb18": "+0.4 [−0.9, +1.7]",
           "A34": "−4.5 [−6.3, −2.8]", "N34": "+0.9 [−2.9, +4.4]"}   # 이전 판 표 8(정규화 없는 18층은 위 (1))
for n, ov in OLD_BND.items():
    bd = C_[n]["boundary"]
    nv = f"{f(bd['diff'], 1, True)} {fci(bd['ci'])}"
    if nv != ov:
        corr(f"표 8 {LABEL[n]} ② 경계 직전 차이", ov, nv, RS, "재추출 차이")
OLD_LRS = {"A10": "+1.5 [−4.1, +6.9]", "A18": "+4.1 [−0.9, +8.9]", "A34": "+2.7 [−2.3, +7.9]", "N10": "+0.1 [−0.5, +0.6]",
           "N18": "−0.2 [−1.1, +0.7]", "N34": "−0.9 [−2.0, +0.2]", "Nb18": "−0.1 [−2.4, +2.3]", "B": "+0.1 [−1.2, +1.4]",
           "C": "+0.4 [−0.6, +1.5]", "D": "+0.2 [−0.9, +1.1]"}
for n in COND:
    lp = C_[n]["lrs"]["prereg"]
    nv = f"{f(lp['diff'], 1, True)} {fci(lp['ci'])}"
    if nv != OLD_LRS[n]:
        corr(f"표 2 학습률 민감도 {LABEL[n]}(사전 지정 격자)", OLD_LRS[n], nv, RS, "재추출 차이")
OLD_LEN = {"lr0.4_ep30": "−6.3 [−10.9, −3.7]", "lr0.4_ep90": "−2.7 [−3.3, −2.2]", "lr0.48_ep30": "−7.2 [−9.1, −5.4]",
           "lr0.48_ep90": "−6.3 [−8.1, −4.3]", "lr0.4_change": "+3.6 [+0.8, +8.3]", "lr0.48_change": "+0.9 [−1.7, +3.8]"}
for k, ov in OLD_LEN.items():
    x = lenres[k]
    nv = f"{f(x.get('diff', x.get('est')), 1, True)} {fci(x['ci'])}"
    if nv != ov:
        _lr, _ep = k[2:].split("_")
        corr(f"표 14 학습 길이 lr {_lr} " + ("변화(90 − 30에폭)" if _ep == "change" else f"{_ep[2:]}에폭"), ov, nv, RS, "재추출 차이")
RES["corrections"] = CORRECTIONS

# ============================================================================
# 11. 논문에 들어갈 숫자
# ============================================================================
def ffreq(d, k=3):
    """부트스트랩 최적 학습률 선택 비율: 1% 이상인 학습률을 많은 순으로."""
    it = sorted(((v, lr) for lr, v in d.items() if v >= 0.01), reverse=True)[:k]
    return ", ".join(f"{lr} {100 * v:.0f}%" for v, lr in it)


def best_str(be):
    return (f"{f(be['acc_on'])}(lr {be['lr_on']:g}) → {f(be['acc_off'])}(lr {be['lr_off']:g}), {f(be['diff'], 2, True)} {fci(be['ci_fixed'])}"
            f"; Welch {fci(be['ci_welch'])}; 선택 포함 {fci(be['ci_sel'])}(민감도); n {be['n_on']}/{be['n_off']}, {be['hw_on']} / {be['hw_off']}; "
            f"부트스트랩 최적 lr 있음 {ffreq(be['boot_lr_freq_on'])}, 없음 {ffreq(be['boot_lr_freq_off'])}")


for n in ("A10", "A18", "A34"):
    for r in C_[n]["same_lr"]:
        if r["lr"] in (0.1, 0.2, 0.4, 0.48, 0.57):
            num(f"t9_{n}_lr{r['lr']:g}", f"{LABEL[n]} lr {r['lr']:g}: 있음→없음(수렴 런 평균), 실패 수, 차이, 정확 순위 검정 p, Holm, 완전 분리",
                f"{f(r['acc_on'])} → {f(r['acc_off'])} (실패 {r['fail_on']}/{r['n_on']}·{r['fail_off']}/{r['n_off']}), {f(r['diff'], 1, True)}, p = {fp(r['p'])}, Holm {fp(r['p_holm'])}"
                + (", 완전 분리" if r["separated"] else ""),
                "표 9" if r["lr"] != 0.57 else "부록(lr 0.57)", key=f"conditions.{n}.same_lr[lr={r['lr']:g}]")
sep_ok = all(r["separated"] for n in ("A10", "A18", "A34") for r in C_[n]["same_lr"] if r["lr"] in (0.1, 0.2, 0.4))
num("s52_separation", "lr 0.1~0.4에서 세 깊이 모두 bias 없는 최고 모델 < bias 있는 최저 모델(실패는 최하위)", "예(9칸 모두)" if sep_ok else "아니오",
    "§5.2", key="conditions.A*.same_lr[*].separated")
num("s52_minp_holm", "6 대 6 정확 순위 검정 최소 p, 깊이마다 8개 학습률 Holm 보정 값",
    f"{fp(min_p(6, 6))}, Holm {fp(min(r['p_holm'] for r in C_['A18']['same_lr']))}", "§5.2", key="conditions.A18.same_lr[*].p_holm")
for n in COND:
    num(f"best_{n}", f"{LABEL[n]} 조건별 최적: 있음(lr)→없음(lr), 차이 [학습률 고정 95%, 주 구간], Welch t 95%, 선택 포함 95%(민감도), n, 하드웨어, 부트스트랩 최적 lr 비율",
        best_str(C_[n]["best"]), "표 9b·표 10a" if n[0] in "AN" else "부록", f"{f(C_[n]['best']['diff'], 1, True)} {OLD_BEST_CI[n]}", key=f"conditions.{n}.best")
num("best_A18_bootfreq", "정규화 없음 18층 bias 있음 최적 학습률이 부트스트랩에서 뽑힌 비율",
    ffreq(C_["A18"]["best"]["boot_lr_freq_on"]), "표 9b 주", key="conditions.A18.best.boot_lr_freq_on")
for n in ("A10", "A18", "A34"):
    v = RES["v100_only"][n]
    num(f"best_v100_{n}", f"{LABEL[n]} V100 런만으로 고른 조건별 최적: 있음(lr, n)→없음(lr, n), 차이 [고정 95%], Welch, 선택 포함, 부트스트랩 최적 lr 비율",
        f"{f(v['acc_on'])}(lr {v['lr_on']:g}, n {v['n_on']}) → {f(v['acc_off'])}(lr {v['lr_off']:g}, n {v['n_off']}), {f(v['diff'], 2, True)} {fci(v['ci_fixed'])}; "
        f"Welch {fci(v['ci_welch'])}; 선택 포함 {fci(v['ci_sel'])}; 최적 lr 있음 {ffreq(v['boot_lr_freq_on'])}, 없음 {ffreq(v['boot_lr_freq_off'])}",
        "표 9b", key=f"v100_only.{n}")
nt = RES["notes_table10"]
num("s53_bn_best_range", "BatchNorm 세 깊이 조건별 최적 bias 효과 범위", f"{f(nt['bn_best_diff_range'][0], 1, True)}~{f(nt['bn_best_diff_range'][1], 1, True)}%p",
    "§5.3", key="notes_table10.bn_best_diff_range")
for n in COND:
    bd = C_[n]["boundary"]
    num(f"bnd_{n}", f"{LABEL[n]} 경계 직전 lr: 있음→없음, 차이 [95%], Welch t, n",
        f"lr {bd['lr']:g}: {f(bd['acc_on'])} → {f(bd['acc_off'])}, {f(bd['diff'], 1, True)} {fci(bd['ci'])}; Welch {fci(bd['ci_welch'])}; n {bd['n_on']}/{bd['n_off']}",
        "표 10a" if n[0] in "AN" else "부록", OLD_BND.get(n, "표 6 [−15.2, −7.1], 표 8 [−15.4, −7.1]" if n == "A18" else None), key=f"conditions.{n}.boundary")
num("t10_bn_boundary_acc", "BatchNorm 경계 직전 칸 정확도 범위", f"{f(nt['bn_boundary_acc_range'][0])}~{f(nt['bn_boundary_acc_range'][1])}%", "표 10 주",
    key="notes_table10.bn_boundary_acc_range")
num("t10_bn_3v3", "3 대 3 칸 수/전체 칸, 3 대 3 최소 p",
    ", ".join(f"{LABEL[n]} {nt['bn_3v3_cells'][n]}/{nt['bn_cells_total'][n]}" for n in nt["bn_3v3_cells"]) + f"; 최소 p {nt['min_p_3v3']:.1f}", "표 10 주",
    key="notes_table10.bn_3v3_cells")
for n in COND:
    lp, lb = C_[n]["lrs"]["prereg"], C_[n]["lrs"]["base"]
    if BASE[n] is None:
        num(f"lrs_{n}", f"{LABEL[n]} 학습률 민감도(격자 하나, 11점 모두 2배 간격) 있음/없음, 차이 [95%]",
            f"{f(lp['lrs_on'])}/{f(lp['lrs_off'])}, {f(lp['diff'], 1, True)} {fci(lp['ci'])} ({lp['n_lr']}점)", "부록 B2", OLD_LRS[n], key=f"conditions.{n}.lrs.prereg")
        continue
    num(f"lrs_prereg_{n}", f"{LABEL[n]} 학습률 민감도 사전 지정 격자 있음/없음, 차이 [95%]",
        f"{f(lp['lrs_on'])}/{f(lp['lrs_off'])}, {f(lp['diff'], 1, True)} {fci(lp['ci'])} ({lp['n_lr']}점)", "표 10a·부록 B2" if n != "B" else "부록 B2",
        OLD_LRS[n], key=f"conditions.{n}.lrs.prereg")
    num(f"lrs_base_{n}", f"{LABEL[n]} 학습률 민감도 기본 격자(2배 간격 점) 있음/없음, 차이 [95%], 두 정의 판정",
        f"{f(lb['lrs_on'])}/{f(lb['lrs_off'])}, {f(lb['diff'], 1, True)} {fci(lb['ci'])} ({lb['n_lr']}점), {DIVLAB(C_[n]['lrs'])}", "표 10a·부록 B2" if n != "B" else "부록 B2",
        key=f"conditions.{n}.lrs.base")
for n in FIRST:
    lf_ = C_[n]["lrs"]["first_batch"]
    num(f"lrs_first_{n}", f"[결과 뒤 추가, 참고] {LABEL[n]} 학습률 민감도, 첫 묶음 점만(결과를 보고 넣은 점 제외) 있음/없음, 차이 [95%], 구간 판정",
        f"{', '.join(f'{x:g}' for x in lf_['lrs'])}: {f(lf_['lrs_on'])}/{f(lf_['lrs_off'])}, {f(lf_['diff'], 1, True)} {fci(lf_['ci'])} ({lf_['n_lr']}점), {lf_['judgement']}",
        "부록 B2 주", key=f"conditions.{n}.lrs.first_batch")
for n in ("A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B"):
    parts = []
    for kind, lab in (("prereg", "사전 지정"), ("base", "기본")):
        dc = C_[n]["lrs"][f"decomp_{kind}"]
        ex = dc["excl_all_fail_both"]
        parts.append(f"{lab}: {f(dc['diff'], 2, True)} = 격자 평균 오차 차이 {f(dc['grid_mean_err_diff'], 2, True)} − 최적 오차 차이 {f(dc['best_err_diff'], 2, True)}; "
                     f"양쪽 모두 실패한 lr({', '.join(f'{x:g}' for x in dc['all_fail_both_lrs']) or '없음'})의 몫 {f(dc['all_fail_term'], 2, True)}; "
                     f"그 lr을 빼면 {f(ex['diff'], 1, True)} {fci(ex['ci'])}")
    num(f"lrs_decomp_{n}", f"[결과 뒤 추가, 참고] {LABEL[n]} 학습률 민감도 차이의 분해와 양쪽 모두 실패한 학습률을 뺀 값", " | ".join(parts), "부록 B2 주",
        key=f"conditions.{n}.lrs.decomp_prereg / decomp_base")
ai = RES["a18_lrs_influence"]
num("s53_a18_lrs_lone_run", "정규화 없음 18층 기본 격자 LRS 차이와, lr 0.8 bias 없음 수렴 런 하나를 실패로 바꿨을 때(사전 지정 격자 값)",
    f"{f(ai['base_diff_observed'], 2, True)} → {f(ai['base_diff_if_that_run_failed'], 2, True)}(사전 지정 격자는 {f(ai['prereg_diff_if_that_run_failed'], 2, True)}), 그 런 {f(ai['lone_run_acc_lr0.8_off'])}%",
    "§5.3·부록 B2", key="a18_lrs_influence")
for k in ("A10-N10", "A18-N18", "A34-N34", "A18-Nb18", "Nb18-N18"):
    d = I_[k]
    num(f"inter_{k}", f"정규화 효과 차이 {k}: ①(고정 [주], Welch, 선택 포함) ②(부트스트랩, Welch) ③(사전 지정, 기본, 두 정의) ③ 참고(양쪽 모두 실패한 lr 제외)",
        f"① {f(d['best']['est'], 1, True)} {fci(d['best']['ci_fixed'])}, Welch {fci(d['best']['ci_welch'])}, 선택 포함 {fci(d['best']['ci_sel'])}; "
        f"② {f(d['boundary']['est'], 1, True)} {fci(d['boundary']['ci'])}, Welch {fci(d['boundary']['ci_welch'])}; "
        f"③ 사전 지정 {f(d['lrs_prereg']['est'], 1, True)} {fci(d['lrs_prereg']['ci'])}, 기본 {f(d['lrs_base']['est'], 1, True)} {fci(d['lrs_base']['ci'])}({DIVLAB(d['lrs_judgement'])}); "
        f"③ 참고 공통 실패 제외 사전 지정 {f(d['lrs_prereg_excl_all_fail_both']['est'], 1, True)} {fci(d['lrs_prereg_excl_all_fail_both']['ci'])}, "
        f"기본 {f(d['lrs_base_excl_all_fail_both']['est'], 1, True)} {fci(d['lrs_base_excl_all_fail_both']['ci'])}",
        "표 10b", f"① {OLD_BEST_INTER[k]}; ② {OLD_BND_INTER[k]}; ③ 없음", key=f"interactions.{k}")
for a in ("A10", "A18", "A34"):
    d = I_[f"{a}(V100)-N{a[1:]}"]["best"]
    num(f"inter_V100_{a}", f"[정규화 없음 쪽만 V100 런] 정규화 효과 차이 {a[1:]}층 ①(고정, Welch, 선택 포함). BatchNorm 쪽은 A6000·3090 런 그대로",
        f"{f(d['est'], 1, True)} {fci(d['ci_fixed'])}, Welch {fci(d['ci_welch'])}, 선택 포함 {fci(d['ci_sel'])}", "표 10b", key=f"interactions.{a}(V100)-N{a[1:]}")
d = I_["A18(A6000 seed0-2)-N18"]["boundary"]
num("inter_A6000_prereg", "[A6000 기준, 사전 지정] 정규화 없음 18층(A6000, lr 0.4·0.48, seed 0~2) − BatchNorm 18층 ②(부트스트랩, Welch). 정규화 없음 쪽 lr 0.48은 V100 격자의 경계",
    f"{f(d['est'], 1, True)} {fci(d['ci'])}, Welch {fci(d['ci_welch'])}(경계 lr {d['lr_a']:g}·{d['lr_n']:g})", "표 10b·§5.3", "−13.9 [−19.3, −8.6]",
    key="interactions.A18(A6000 seed0-2)-N18")
d = I_["A18(A6000 seed0-5)-N18"]["boundary"]
num("inter_A6000_posthoc", "[A6000 기준, 결과 뒤 추가] seed 0~5 ②", f"{f(d['est'], 1, True)} {fci(d['ci'])}, Welch {fci(d['ci_welch'])}", "표 10b",
    key="interactions.A18(A6000 seed0-5)-N18")
num("a6000_a18_cells", "A6000 정규화 없음 18층 seed 0~2: lr 0.4, 0.48 있음→없음, 차이 [95%]",
    "; ".join(f"{x['lr']:g}: {f(x['acc_on'])} → {f(x['acc_off'])}, {f(x['diff'], 2, True)} {fci(x['ci'])}" for x in RES["a6000_basis"]["prespecified_seed0_2"]["same_lr"]),
    "표 10b 주·부록 A", key="a6000_basis.prespecified_seed0_2.same_lr")
num("s54_nb_range", "BatchNorm(β=0) 학습률별 bias 효과 범위(lr 6.4·12.8 제외)",
    f"{f(nt['nb18_diff_range_excl_6.4'][0], 1, True)}~{f(nt['nb18_diff_range_excl_6.4'][1], 1, True)}%p", "§5.4", key="notes_table10.nb18_diff_range_excl_6.4")
nb64 = next(r for r in C_["Nb18"]["same_lr"] if r["lr"] == 6.4)
num("s54_nb_6.4", "BatchNorm(β=0) lr 6.4 실패 수", f"{nb64['fail_on']}/{nb64['n_on']} · {nb64['fail_off']}/{nb64['n_off']}", "§5.4", key="conditions.Nb18.same_lr[lr=6.4]")
b16 = next(r for r in beta["per_lr_bias_on"] if r["lr"] == 1.6)
num("t10_beta_removal", "β 제거 자체 효과(bias 있음, lr 1.6): BatchNorm → BatchNorm(β=0)", f"{f(b16['acc_n'])} → {f(b16['acc_nb'])}%", "표 10 주", "72.2 → 69.0%",
    key="beta_effect.per_lr_bias_on[lr=1.6]")
for lab, kor in (("bias_on", "bias 있음"), ("bias_off", "bias 없음")):
    x = beta[lab]
    num(f"beta_{lab}", f"β 효과(β=0 − β 있음, 조건별 최적, {kor}): 차이 [고정 95%], Welch, 선택 포함",
        f"{f(x['est'], 1, True)} {fci(x['ci_fixed'])}, Welch {fci(x['ci_welch'])}, 선택 포함 {fci(x['ci_sel'])}(lr {x['best_lr_nb']:g}·{x['best_lr_n']:g})",
        "표 10 주·부록", key=f"beta_effect.{lab}")
for lr in (0.4, 0.48):
    for ep in (30, 90):
        x = lenres[f"lr{lr}_ep{ep}"]
        num(f"t11_lr{lr}_ep{ep}", f"학습 길이 lr {lr} {ep}에폭: 있음→없음, 실패, 차이 [95%], Welch, 순위 p(실패 최하위; 수렴만), 최종 훈련 손실",
            f"{f(x['acc_on'])} → {f(x['acc_off'])}, {x['fail_on']}/{x['n_on']}·{x['fail_off']}/{x['n_off']}, {f(x['diff'], 1, True)} {fci(x['ci'])}, Welch {fci(x['ci_welch'])}, "
            f"p {fp(x['rank_p_fail_lowest'])}; {fp(x['rank_p_converged_only'])}, 손실 {f(x['ftl_on'], 2)}/{f(x['ftl_off'], 2)}", "표 11", OLD_LEN[f"lr{lr}_ep{ep}"],
            key=f"training_length.lr{lr}_ep{ep}")
    x = lenres[f"lr{lr}_change"]
    num(f"t11_lr{lr}_change", f"학습 길이 lr {lr} 변화량(90 − 30)과 §9 판정(부트스트랩; Welch로 같은 규칙)",
        f"{f(x['est'], 1, True)} {fci(x['ci'])}, Welch {fci(x['ci_welch'])}, {x['rule_judgement']}; Welch {x['rule_judgement_welch'].split('(')[0]}", "표 11·§5.5",
        OLD_LEN[f"lr{lr}_change"], key=f"training_length.lr{lr}_change")
lw = lenres["lr0.4_ep30_low_seed"]
num("t11_low_seed", f"30에폭 lr 0.4 bias 없음 seed {lw['seed']}({f(lw['acc'])}%)을 뺀 30에폭 차이와 변화량[탐색]",
    f"{f(lw['diff_without_it'], 1, True)}, {f(lw['change_without_it'], 1, True)}", "표 11 주", key="training_length.lr0.4_ep30_low_seed")
s1, s2, sd_ = shape["cond1"], shape["cond2"], shape["cond1_diag_rerun"]
num("s55_loss_diff", f"훈련 손실 차이(없음 − 있음) 조건 ① 1·2·10·30에폭({s1['source']} {s1['n_on'] - s1['fail_on']} 대 {s1['n_off'] - s1['fail_off']})",
    f"{f(s1['loss_diff_ep1'], 2, True)}, {f(s1['loss_diff_ep2'], 2, True)}, {f(s1['loss_diff_ep10'], 2, True)}, {f(s1['loss_diff_ep30'], 2, True)}", "§5.5·그림 5",
    "+0.04, +0.16, +0.46, +0.32", key="cost_shape.cond1")
num("s55_loss_diff_cond2", f"훈련 손실 차이 조건 ② 1·2·10·30에폭({s2['source']} {s2['n_on'] - s2['fail_on']} 대 {s2['n_off'] - s2['fail_off']})",
    f"{f(s2['loss_diff_ep1'], 2, True)}, {f(s2['loss_diff_ep2'], 2, True)}, {f(s2['loss_diff_ep10'], 2, True)}, {f(s2['loss_diff_ep30'], 2, True)}", "§5.5·그림 5",
    key="cost_shape.cond2")
num("s55_loss_diff_rerun", f"(참고) 원인 측정 재실행 런 조건 ①, {sd_['n_conv_on']} 대 {sd_['n_conv_off']}",
    f"{f(sd_['ep1'], 2, True)}, {f(sd_['ep2'], 2, True)}, {f(sd_['ep10'], 2, True)}, {f(sd_['ep30'], 2, True)}", "부록 G 정정 설명", key="cost_shape.cond1_diag_rerun")
for key_, x, nm in (("s55_grad", s1, "①"), ("s55_grad_cond2", s2, "②")):
    num(key_, f"조건 {nm} 기울기 노름 중앙값·99백분위 평균, loss 급등(있음/없음)",
        f"{f(x['grad_median_on'], 2)}/{f(x['grad_median_off'], 2)}, {f(x['grad_p99_on'], 2)}/{f(x['grad_p99_off'], 2)}, {sum(x['spikes_on'])}/{sum(x['spikes_off'])}",
        "§5.5", key=f"cost_shape.{'cond1' if nm == '①' else 'cond2'}")
ft = shape["a18_lr0.48_final_train_loss"]
num("s55_ftl_a18_048", "정규화 없음 18층 lr 0.48 30에폭 훈련 손실(있음/없음)", f"{f(ft['on'], 2)} / {f(ft['off'], 2)}", "§5.5", "0.56 / 1.11",
    key="cost_shape.a18_lr0.48_final_train_loss")
SCK = {"late": "뒤쪽", "fc": "분류층", "early": "앞쪽"}
for key_, nm in (("cond1", "①"), ("cond2", "②")):
    for sc in ("late", "fc", "early"):
        x = pos[key_]["by_scope"][sc]
        num(f"t12_pos_{key_}_{sc}", f"조건 {nm} {SCK[sc]}({x['n_bias']:,}개, {f(x['bias_share_pct'], 1)}%): 실패, 수렴 평균, 회복률 [95%] / 실패=0",
            f"{x['fail']}/{x['n']}, {f(x['acc_conv'])}, {f(x['recovery_conv_pct'], 0)}% {fci(x['recovery_conv_ci'], 0)} / {f(x['recovery_fail0_pct'], 0)}%",
            "표 12·§5.6", key=f"bias_position.{key_}.by_scope.{sc}")
    num(f"t12_pos_{key_}_ends", f"조건 {nm} 전부/없음 수렴 평균", f"{f(pos[key_]['by_scope']['all']['acc_conv'])} / {f(pos[key_]['by_scope']['none']['acc_conv'])}",
        "표 12", key=f"bias_position.{key_}.by_scope.all/none")
dr = causes["dead_relu_end"]
num("t12_dead_end", "학습 끝 꺼진 채널 비율 lr 0.4, 배율 0.25/0.354/0.5, 있음/없음(수렴 n)",
    "; ".join(f"{f(dr[f'lr0.4_scale{s}_on']['pct'])}%({dr[f'lr0.4_scale{s}_on']['n_conv']})/{f(dr[f'lr0.4_scale{s}_off']['pct'])}%({dr[f'lr0.4_scale{s}_off']['n_conv']})"
              for s in ("0.25", "0.354", "0.5")), "표 12·부록 E", "같은 값, 'seed 3'", key="causes.dead_relu_end")
ei = causes["early_inactivity"]
num("t12_early_dead", "초기 꺼진 채널 비율(블록 안쪽) step 0·390·780 있음/없음(런 수 있음/없음)",
    "; ".join(f"{f(ei[f'step{s}_on']['inner_dead_pct'])}/{f(ei[f'step{s}_off']['inner_dead_pct'])}%(n {ei[f'step{s}_on']['n']}/{ei[f'step{s}_off']['n']})" for s in (0, 390, 780)),
    "표 12·부록 E", key="causes.early_inactivity.step*")
num("t12_layer1_zero_early", "layer1 출력 0 비율 step 0·390·780 있음/없음(런 수 있음/없음)",
    "; ".join(f"{f(ei[f'step{s}_on']['layer1_zero_pct'])}/{f(ei[f'step{s}_off']['layer1_zero_pct'])}%(n {ei[f'step{s}_on']['n']}/{ei[f'step{s}_off']['n']})" for s in (0, 390, 780)),
    "표 12·부록 E", key="causes.early_inactivity.step*")
lz = causes["layer1_zero_end"]
num("t12_layer1_zero", "layer1 출력 0 비율 학습 끝: 조건 ① 전부/없음/앞쪽만, 조건 ② 앞쪽만(수렴 n)",
    f"{f(lz['cond1_all']['pct'], 0)}%(n {lz['cond1_all']['n_conv']}) / {f(lz['cond1_none']['pct'], 0)}%(n {lz['cond1_none']['n_conv']}) / "
    f"{f(lz['cond1_early']['pct'], 0)}%(n {lz['cond1_early']['n_conv']}), ② {f(lz['cond2_early']['pct'], 0)}%(n {lz['cond2_early']['n_conv']})",
    "표 12·부록 E", "56% / 9% / 59~66%", key="causes.layer1_zero_end")
for key_, nm, oldl, oldw in (("cond1", "①", "1/6, 58.2, 48.5", "+6.9(있음 − 없음)"), ("cond2", "②", "3/6, 47.4, 23.7", "+5.8(있음 − 없음)")):
    c = ctrl[key_]
    num(f"t12_logit_{key_}", f"조건 {nm} 로짓 스칼라: 실패, 수렴 평균, 실패=0 평균, 없음 대비 순위 p",
        f"{c['logit_scalar']['fail']}/{c['logit_scalar']['n']}, {f(c['logit_scalar']['acc_conv'])}, {f(c['logit_scalar']['acc_fail0'])}, p {fp(c['logit_scalar']['rank_p_vs_none'])}",
        "표 12·부록 E", oldl, key=f"causes.controls.{key_}.logit_scalar")
    num(f"t12_wd0_{key_}", f"조건 {nm} weight decay 0: 실패 있음·없음, 수렴 평균, 차이(없음 − 있음), 순위 p",
        f"{c['wd0_on']['fail']}/{c['wd0_on']['n']}·{c['wd0_off']['fail']}/{c['wd0_off']['n']}, {f(c['wd0_on']['acc_conv'])} → {f(c['wd0_off']['acc_conv'])}, "
        f"{f(c['wd0_diff_conv'], 1, True)}, p {fp(c['wd0_rank_p'])}", "표 12·부록 E", oldw, key=f"causes.controls.{key_}")
num("t12_wd0_fail_total", "weight decay 0 런 실패 합계", causes["wd0_fail_both_conditions"], "표 12", key="causes.wd0_fail_both_conditions")
for n in COND:
    s = stab[n]
    num(f"B_fail_{n}", f"{LABEL[n]} 실패(수치적·회복·정체) 있음/없음, 층화 검정 정확 p(MC)",
        f"{s['on']['fail']}({s['on']['nan']}·{s['on']['blowup']}·{s['on']['stuck']})/{s['off']['fail']}({s['off']['nan']}·{s['off']['blowup']}·{s['off']['stuck']}), "
        f"{fp(s['fail_test']['p_exact'])}({fp(s['fail_test']['p_mc20000'])})", "부록 B1", key=f"stability.{n}.fail_test")
ss = RES["stability_summary"]
num("B_fail_minp", "실패 수 검정 정확 p 최솟값(10개 조건), 임계값 바꾼 검정 최솟값", f"{fp(ss['fail_p_exact_min'])}, {fp(RES['threshold_min_p'])}", "부록 A3·B1",
    "p ≥ 0.22, p ≥ 0.07", key="stability_summary.fail_p_exact_min / threshold_min_p")
fc_ = ss["fail_categories_total"]
num("B_fail_cat_total", "실패 범주 합계", f"수치적 {fc_.get('nan', 0)}, 정체 {fc_.get('stuck', 0)}, 회복 실패 {fc_.get('blowup', 0)}" + (f", 그 밖 {fc_['other']}" if fc_.get("other") else ""),
    "부록 A·B", key="stability_summary.fail_categories_total")
for n in COND:
    s = stab[n]
    num(f"B_spike_{n}", f"{LABEL[n]} loss 급등 1천 step당(모든 런; 수렴) 있음/없음, 검정 p(모든 런; 수렴)",
        f"{f(s['on']['spikes_per_1k'], 2)}/{f(s['off']['spikes_per_1k'], 2)}; {f(s['on']['spikes_per_1k_conv'], 2)}/{f(s['off']['spikes_per_1k_conv'], 2)}, "
        f"p {fp(s['spike_test']['all']['p_exact'])}; {fp(s['spike_test']['converged']['p_exact'])}", "부록 B3", key=f"stability.{n}.spike_test")
num("B_spike_direction", "1천 step당 급등이 bias 없는 쪽에서 적은/많은 조건 수(모든 런; 수렴 런)",
    f"{ss['spike_off_fewer_count']}/{ss['spike_off_more_count']}; {ss['spike_off_fewer_conv_count']}/{ss['spike_off_more_conv_count']}", "부록 B3·§5.7",
    key="stability_summary.spike_off_*")
num("B_seed_sd", "seed 간 편차 중앙값 있음/없음(정규화 없음 10·18·34층)",
    ", ".join(f"{f(stab[n]['seed_sd']['median_on'], 2)}/{f(stab[n]['seed_sd']['median_off'], 2)}" for n in ("A10", "A18", "A34")), "부록 B4", key="stability.A*.seed_sd")
_sfk = [("10층 배율 0.25", "10층 0.25"), ("18층 배율 0.25", "18층 0.25"), ("18층 배율 0.5", "18층 0.5"), ("34층(기본 배율 0.25), 같은 학습률·seed", "34층 같은 lr·seed")]
num("B_scalefix", "배율 고정 실험 수렴 수 있음 대 없음(bias 쪽마다 런)",
    "; ".join(f"{lab}: {sf[k]['conv_on']} 대 {sf[k]['conv_off']}({sf[k]['n_per_arm']})" for k, lab in _sfk), "부록 B5", "34층 27 대 26", key="scale_fixed_failures")
num("A_hw_c", "하드웨어 기준 (c) 정규화 없음 18층 lr 0.4 bias 효과: V100 seed 0~2, V100 seed 0~5, A6000, 3090",
    f"{f(hw['V100_c_seed0_2'], 2, True)}, {f(hw['V100_c_seed0_5'], 2, True)}, {f(hw['A6000']['c_a18_lr0.4_effect'], 2, True)}, {f(hw['3090']['c_a18_lr0.4_effect'], 2, True)}",
    "부록 A2", "기준 문장 −3.7", key="hardware_check.*.c_a18_lr0.4_effect, V100_c_seed0_2/5")
num("A_hw_b", "하드웨어 기준 (b) 평균 차이(칸 단위 = 런 단위, 모든 칸 3 대 3 수렴), 중앙값 칸 단위 / 런 단위",
    "; ".join(f"{lab} {f(hw[lab]['b_mean_of_cell_diffs'], 2, True)}, 중앙값 {f(hw[lab]['b_median_of_cell_diffs'], 2, True)} / {f(hw[lab]['b_median_of_run_diffs'], 2, True)}"
              for lab in ("A6000", "3090")), "부록 A2", key="hardware_check.A6000/3090.b_*")
num("A_hw_sign", "3090 칸 부호(음/사실상 0/양), 부호 검정 p(그 칸 제외; 양수로)",
    f"{hw['3090']['neg']}/{hw['3090']['zero']}/{hw['3090']['pos']}({', '.join(f(x, 3, True) for x in hw['3090']['near_zero_cells'].values())}), "
    f"{fp(hw['3090']['sign_p_excl_zero'])}; {fp(hw['3090']['sign_p_all_cells_strict'])}", "부록 A2", "8칸 중 7칸 음수, p ≈ 0.016", key="hardware_check.3090")
num("A_hw_seed0", "같은 key 예: 정규화 없음 18층 bias 없음 lr 0.4 seed 0, V100/A6000/3090",
    " / ".join(f(hw["a18_off_lr0.4_seed0"][h], 2) for h in ("V100", "A6000", "3090")) + "%", "부록 A2", key="hardware_check.a18_off_lr0.4_seed0")
rc = CHECKS["runs_per_condition"]
num("A_runs", "조건별 런 수(정규화 없음 각 깊이, BatchNorm 각 깊이, β=0, 표준, ViT 두 조건), 합계",
    f"{rc['A10']}·{rc['A18']}·{rc['A34']}, {rc['N10']}·{rc['N18']}·{rc['N34']}, {rc['Nb18']}, {rc['B']}, {rc['C']}·{rc['D']}, 합 {CHECKS['runs_total_sweep']:,}",
    "부록 A1", key="checks.runs_per_condition")
num("A_lowacc", "수렴 판정이지만 정확도 15% 미만 모델 수(BatchNorm 10·18·34층, 표준, ViT C·D)",
    ", ".join(str(low[n]["n_conv_below15"]) for n in ("N10", "N18", "N34", "B", "C", "D")), "부록 A4", key="low_acc_converged")
bh = RES["bn_high_lr_acc"]
num("A_bn_highlr", "BatchNorm lr 6.4 칸 평균 범위, 7.61 이상 칸 평균 범위(수렴 런 범위)",
    f"{f(bh['cellmean_at_6.4'][0])}~{f(bh['cellmean_at_6.4'][1])}%, {f(bh['cellmean_above_6.4'][0])}~{f(bh['cellmean_above_6.4'][1])}%"
    f"({f(bh['runs_above_6.4'][0])}~{f(bh['runs_above_6.4'][1])}%)", "부록 A4", "6.4 이상 15~33%", key="bn_high_lr_acc")
num("A_lr12.8", "lr 12.8 실패 있음·없음(BatchNorm 10·18·34층, 표준)", ", ".join(f"{v['on']}·{v['off']}" for v in RES["lr12.8_failures"].values()), "부록 A4",
    key="lr12.8_failures")
for dep in (10, 18, 34):
    cells_ = sorted((v for v in scale_tab.values() if v["depth"] == dep), key=lambda v: (v["scale"], v["lr"]))
    byscale = defaultdict(list)
    for v in cells_:
        byscale[v["scale"]].append(v)
    num(f"D_d{dep}", f"부록 D {dep}층: 배율별 lr 0.4 / 0.48 bias 효과 [95%](기본 배율 표시)",
        "; ".join(f"{s:g}{'(기본)' if vs[0]['default_scale'] else ''}: " + " / ".join(f"{f(v['diff'], 2, True)} {fci(v['ci'])}" for v in vs) for s, vs in byscale.items()),
        "부록 D", key="scale_depth.cells")
num("D_diff18", "18층 배율 간 bias 효과 차이: lr 0.4 (0.5−0.25), (0.354−0.25); lr 0.48 같은 순서",
    "; ".join(", ".join(f"{f(scale_diff[f'lr{lr}_s{a_}_minus_s0.25']['est'], 1, True)} {fci(scale_diff[f'lr{lr}_s{a_}_minus_s0.25']['ci'])}" for a_ in ("0.5", "0.354"))
              for lr in (0.4, 0.48)), "부록 D", key="scale_depth.differences_18")
num("C_vit_gb", "ViT γ·β 제거 자체 효과(bias 있음) lr 0.004, 0.008",
    ", ".join(f"{f(v['acc_C'])} → {f(v['acc_D'])}({f(v['diff_D_minus_C'], 1, True)})" for v in vitgb.values()), "부록 C 참고", key="vit_gamma_beta_removal_bias_on")
cs = CHECKS["coverage_sim"]["coverage_range"]
num("m_coverage", "포함률 모의실험(명목 95%, ① 조건별 최적 차이, 9개 칸 구조): 학습률 고정 / 선택 포함 백분위 / 선택 포함 역백분위 / Welch t 포함률 범위",
    " / ".join(f"{100 * cs[k][0]:.0f}~{100 * cs[k][1]:.0f}%" for k in ("fixed", "sel_percentile", "sel_basic", "welch")), "§5.1 방법·§7 한계", key="checks.coverage_sim")
mc = CHECKS["mc_se"]
num("m_mcse", "구간 끝점 몬테카를로 표준오차(B 200,000): 최대(회복률 제외), 중앙값; 소수 첫째 자리 반올림이 흔들릴 수 있는 끝점 수",
    f"{mc['max_excl_recovery']:.3f}, {mc['median']:.3f}; {len(mc['rounding_ambiguous'])}개", "부록 A", key="checks.mc_se")
num("m_ci_agree", "0 판정이 부트스트랩·선택 포함·Welch t에서 갈리는 비교",
    ", ".join(CHECKS["ci_judgement_disagree"]) or "없음", "§5.2~5.5", key="checks.ci_judgement_disagree")
RES["paper_numbers"] = PAPER_NUMBERS


# ============================================================================
# 12. tables.md
# ============================================================================
def cell(r, d=1):
    return f"{f(r['acc_on'], d)} → {f(r['acc_off'], d)}"


L = []
w = L.append
w("# 연구 2 재분석 표 (reanalysis_2026.py 출력)\n")
w(f"부호: 차이 = bias 없음 − bias 있음(%p). 정규화 효과 차이 = bias 효과(정규화 없음) − bias 효과(BatchNorm): 정확도에서는 음수, "
  f"학습률 민감도에서는 양수가 'BatchNorm이 bias 제거의 손해를 줄였다'는 방향. 구간은 seed 단위 부트스트랩 백분위 95%(B = {B:,}, seed {SEED}). "
  "① 조건별 최적의 주 구간은 학습률을 고정한 부트스트랩이고, 선택 포함 구간(표본마다 최적 학습률을 다시 고름)은 민감도 분석이다. "
  "seed 3~6개의 부트스트랩 구간은 명목보다 좁게 나오므로(맨 끝 '구간 방식 점검') ①②·정규화 효과 차이·학습 길이에는 Welch t 95% 구간을 함께 적는다. "
  "정확도 평균은 수렴 모델만, 실패 수를 함께 적는다. p는 모두 양측.\n")

w("## 표 9. 정규화 없는 ResNet의 같은 학습률 정확도와 조건별 최적 비교\n")
w("### 표 9a. 같은 학습률 (%, 수렴 모델 평균, 있음 → 없음; 괄호는 실패 수 있음·없음, seed는 모든 칸 6)\n")
w("| 깊이(배율) | lr 0.1 | lr 0.2 | lr 0.4 | lr 0.48 |")
w("|---|---|---|---|---|")
for n in ("A10", "A18", "A34"):
    rs = {r["lr"]: r for r in C_[n]["same_lr"]}
    w(f"| {n[1:]}층({SCALE[n]:g}) | " + " | ".join(
        f"{cell(rs[lr])} ({rs[lr]['fail_on']}·{rs[lr]['fail_off']})<br>{f(rs[lr]['diff'], 1, True)}, p {fp(rs[lr]['p'])}, Holm {fp(rs[lr]['p_holm'])}"
        + ("<br>완전 분리" if rs[lr]["separated"] else "") for lr in (0.1, 0.2, 0.4, 0.48)) + " |")
w("\n주: p는 실패 모델을 동률 최하위로 둔 양측 정확 Mann-Whitney 검정(6 대 6 최소 p = 2/924 ≈ 0.0022). Holm 보정은 깊이마다 격자 8개 학습률을 한 묶음으로 했다. "
  "'완전 분리'는 bias 없는 seed 중 가장 좋은 모델이 bias 있는 seed 중 가장 나쁜 모델보다 낮은 칸. 칸의 하드웨어: lr 0.1·0.2는 V100 3 + RTX 3090 3, lr 0.4·0.48은 V100 6.\n")
w("### 표 9b. 조건별 최적 학습률 비교 (학습률 고정 부트스트랩이 주 구간, Welch t와 선택 포함은 점검, V100 런만으로 고른 값)\n")
w("| 깊이 | 있음(lr, n, 하드웨어) | 없음(lr, n, 하드웨어) | 차이 [학습률 고정 95%] | Welch t 95% | 선택 포함 95%(민감도) | 부트스트랩 최적 lr 비율 있음 / 없음 | V100만: 있음 → 없음 | V100만 차이 [고정] / Welch / 선택 포함 |")
w("|---|---|---|---|---|---|---|---|---|")
for n in ("A10", "A18", "A34"):
    be, v = C_[n]["best"], RES["v100_only"][n]
    w(f"| {n[1:]}층 | {f(be['acc_on'])} (lr {be['lr_on']:g}, n {be['n_on']}, {be['hw_on']}) | {f(be['acc_off'])} (lr {be['lr_off']:g}, n {be['n_off']}, {be['hw_off']}) | "
      f"{f(be['diff'], 2, True)} {fci(be['ci_fixed'])} | {fci(be['ci_welch'])} | {fci(be['ci_sel'])} | {ffreq(be['boot_lr_freq_on'])} / {ffreq(be['boot_lr_freq_off'])} | "
      f"{f(v['acc_on'])} (lr {v['lr_on']:g}, n {v['n_on']}) → {f(v['acc_off'])} (lr {v['lr_off']:g}, n {v['n_off']}) | "
      f"{f(v['diff'], 2, True)} {fci(v['ci_fixed'])} / {fci(v['ci_welch'])} / {fci(v['ci_sel'])} |")
w("\n주: 학습률 고정 구간은 고른 두 칸의 수렴 모델만 다시 뽑는다(이전 판과 같은 정의). 선택 포함 구간은 표본마다 모든 학습률 칸을 다시 뽑고(실패 포함) "
  "수렴 모델 2개 이상인 학습률 중 평균이 가장 높은 학습률을 다시 고른다. 최대값을 고르는 통계량이라 이 백분위 구간은 넓어지지 않고 치우치며 "
  "(점추정이 구간 끝 가까이에 놓이고 고정 구간보다 좁은 칸도 있다), 그래서 민감도 분석으로만 둔다. 선택 포함 분포에서 점추정보다 작은 표본의 비율: "
  + ", ".join(f"{n[1:]}층 {100 * C_[n]['best']['sel_rep_below_est']:.0f}%" for n in ("A10", "A18", "A34"))
  + "(V100만 " + ", ".join(f"{n[1:]}층 {100 * RES['v100_only'][n]['sel_rep_below_est']:.0f}%" for n in ("A10", "A18", "A34")) + "). "
  "V100 런만으로 하면 lr 0.1·0.2(·0.67·0.8)는 seed 3개, 0.4·0.48·0.57은 6개라 최대값 선택이 seed가 적은 칸에 유리하다"
  f"(18층 bias 있음: lr {RES['v100_only']['A18']['lr_on']:g} n {RES['v100_only']['A18']['n_on']} {f(RES['v100_only']['A18']['acc_on'], 2)}% 대 "
  f"lr 0.4 n {len(grid([r for r in ROWS['A18'] if r['hw'] == 'V100'])[0.4][True])} {f(mean(ok(grid([r for r in ROWS['A18'] if r['hw'] == 'V100'])[0.4][True])), 2)}%, "
  f"부트스트랩 선택 비율 {ffreq(RES['v100_only']['A18']['boot_lr_freq_on'])}).\n")
w("### 부록: 정규화 없음 lr 0.57 이상\n")
w("| 깊이 | lr | n | 있음 → 없음 | 실패 있음·없음 | 차이 | p | Holm |")
w("|---|---|---|---|---|---|---|---|")
for n in ("A10", "A18", "A34"):
    for r in C_[n]["same_lr"]:
        if r["lr"] >= 0.57:
            w(f"| {n[1:]}층 | {r['lr']:g} | {r['n_on']} | {cell(r)} | {r['fail_on']}·{r['fail_off']} | {f(r['diff'], 1, True)} | {fp(r['p'])} | {fp(r['p_holm'])} |")
w("")

w("## 표 10. 같은 ResNet에서 정규화 층과 β만 바꾼 비교 (①②③, 칸별 seed 수)\n")
w("### 표 10a. 조건별 bias 효과\n")
w("| 깊이 | 모델 조건 | ① 조건별 최적: 있음(lr) → 없음(lr) | ① 차이 [고정 95%] / Welch / [선택 포함] | ① n | ② 경계 직전 lr | ② 있음 → 없음 | ② 차이 [95%] / Welch | ② n | ③ LRS 차이 사전 지정 격자 [95%] | ③ LRS 차이 기본 격자 [95%] |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for dep, names in (("10층", ("A10", "N10")), ("18층", ("A18", "N18", "Nb18")), ("34층", ("A34", "N34"))):
    for n in names:
        be, bd, lp, lb = C_[n]["best"], C_[n]["boundary"], C_[n]["lrs"]["prereg"], C_[n]["lrs"]["base"]
        mname = {"A": "정규화 없음", "N": "BatchNorm"}[n[0]] if n != "Nb18" else "BatchNorm(β=0)"
        w(f"| {dep} | {mname} | {f(be['acc_on'])}({be['lr_on']:g}) → {f(be['acc_off'])}({be['lr_off']:g}) | {f(be['diff'], 1, True)} {fci(be['ci_fixed'])} / {fci(be['ci_welch'])} / {fci(be['ci_sel'])} | "
          f"{be['n_on']}/{be['n_off']} | {bd['lr']:g} | {cell(bd)} | {f(bd['diff'], 1, True)} {fci(bd['ci'])} / {fci(bd['ci_welch'])} | {bd['n_on']}/{bd['n_off']} | "
          f"{f(lp['diff'], 1, True)} {fci(lp['ci'])} ({lp['n_lr']}점) | {f(lb['diff'], 1, True)} {fci(lb['ci'])} ({lb['n_lr']}점) |")
w("\n### 표 10b. 정규화 효과 차이와 β 비교\n")
w("| 비교 | ① 학습률 고정(주) | ① Welch t | ① 선택 포함(민감도) | ② 경계 직전 [95%] / Welch | ③ 사전 지정 격자 | ③ 기본 격자 | ③ 두 정의 |")
w("|---|---|---|---|---|---|---|---|")
NICE = {"A10-N10": "정규화 없음 10층 − BatchNorm 10층", "A18-N18": "정규화 없음 18층 − BatchNorm 18층", "A34-N34": "정규화 없음 34층 − BatchNorm 34층",
        "A18-Nb18": "정규화 없음 18층 − BatchNorm(β=0) 18층", "Nb18-N18": "BatchNorm(β=0) 18층 − BatchNorm 18층"}
for k in NICE:
    d = I_[k]
    w(f"| {NICE[k]} | {f(d['best']['est'], 1, True)} {fci(d['best']['ci_fixed'])} | {fci(d['best']['ci_welch'])} | {fci(d['best']['ci_sel'])} | "
      f"{f(d['boundary']['est'], 1, True)} {fci(d['boundary']['ci'])} / {fci(d['boundary']['ci_welch'])} | "
      f"{f(d['lrs_prereg']['est'], 1, True)} {fci(d['lrs_prereg']['ci'])} | {f(d['lrs_base']['est'], 1, True)} {fci(d['lrs_base']['ci'])} | "
      f"{DIVLAB(d['lrs_judgement'])} ({d['lrs_judgement']['prereg']}·{d['lrs_judgement']['base']}) |")
for a in ("A10", "A18", "A34"):
    d = I_[f"{a}(V100)-N{a[1:]}"]
    w(f"| [정규화 없음 쪽만 V100 런] 정규화 없음 {a[1:]}층(V100 런만) − BatchNorm {a[1:]}층(그대로) | {f(d['best']['est'], 1, True)} {fci(d['best']['ci_fixed'])} | {fci(d['best']['ci_welch'])} | {fci(d['best']['ci_sel'])} | – | – | – | – |")
d = I_["A18(A6000 seed0-2)-N18"]["boundary"]
w(f"| [A6000 기준, 사전 지정] 정규화 없음 18층(A6000 재실행, lr 0.4·0.48, seed 0~2) − BatchNorm 18층 | 계산 불가 | 계산 불가 | 계산 불가 | {f(d['est'], 1, True)} {fci(d['ci'])} / {fci(d['ci_welch'])}(lr {d['lr_a']:g}·{d['lr_n']:g}) | 계산 불가 | 계산 불가 | – |")
d = I_["A18(A6000 seed0-5)-N18"]["boundary"]
w(f"| [A6000 기준, 결과 뒤 추가] 같은 기준에 학습 길이 실험의 30에폭 seed 3~5 추가 | – | – | – | {f(d['est'], 1, True)} {fci(d['ci'])} / {fci(d['ci_welch'])} | – | – | – |")
w(f"\n주: ② BatchNorm 경계 직전 칸은 정확도 {f(nt['bn_boundary_acc_range'][0])}~{f(nt['bn_boundary_acc_range'][1])}% 구간이다(보조 열). "
  f"BatchNorm 조건의 3 대 3 칸 수: " + ", ".join(f"{LABEL[n]} {nt['bn_3v3_cells'][n]}/{nt['bn_cells_total'][n]}칸" for n in nt["bn_3v3_cells"])
  + f". 3 대 3 칸의 정확 순위 검정 최소 p는 {nt['min_p_3v3']:.1f}이므로 유의할 수 없으며 동등성 근거로 쓰지 않는다. "
  f"하드웨어: 정규화 없음은 V100(일부 학습률 V100 + RTX 3090), BatchNorm 10·18층과 BatchNorm(β=0)은 RTX A6000, BatchNorm 34층은 RTX 3090. "
  f"'정규화 없음 쪽만 V100 런' 행의 BatchNorm 쪽은 A6000·3090 런 그대로다. A6000 기준은 격자가 0.4·0.48뿐이라 ①③을 계산할 수 없고, "
  f"정규화 없음 쪽 경계 직전 0.48은 A6000 격자에서 정한 것이 아니라 V100 격자의 경계를 그대로 쓴 것이다(A6000에서는 0.57 이상을 학습하지 않음). ③ 두 정의 열의 '갈림'은 구간 판정(0 아래/0 포함/0 위)이 두 격자에서 다른 경우(결론 강건성 규칙에 따라 판단 보류)이고, "
  f"'점추정 부호 다름'은 두 구간이 모두 0을 포함해 결론은 같지만 점추정 부호가 다른 경우다.\n")
ai = RES["a18_lrs_influence"]
w(f"주(③): 정규화 없는 18층 기본 격자 값({f(ai['base_diff_observed'], 2, True)})은 lr 0.8 bias 없음에서 수렴한 런 하나({f(ai['lone_run_acc_lr0.8_off'])}%, 나머지 5개 실패, bias 있음 6개 모두 실패)에 좌우된다. "
  f"그 런을 실패로 두면 기본 격자 {f(ai['base_diff_if_that_run_failed'], 2, True)}, 사전 지정 격자 {f(ai['prereg_diff_if_that_run_failed'], 2, True)}로 바뀐다. "
  "또 ③은 상한 99 때문에 ①의 정확도 차이를 일부 옮겨 온다: 양쪽 모두 모든 런이 실패한 학습률마다 −(최적 오차 차이)/점 수가 더해져, "
  "bias 없는 쪽의 최적 정확도가 낮은 정규화 없음 조건에서 ③과 정규화 효과 차이 ③이 BatchNorm이 손해를 줄였다는 방향의 반대쪽(음수)으로 밀린다. "
  "분해와 그 학습률을 뺀 값은 부록 B2 보조 표[결과 뒤 추가].\n")
w("주(β): BatchNorm(β=0) 학습률별 bias 효과 범위(lr 6.4·12.8 제외) "
  f"{f(nt['nb18_diff_range_excl_6.4'][0], 1, True)}~{f(nt['nb18_diff_range_excl_6.4'][1], 1, True)}%p, lr 6.4 실패 {nb64['fail_on']}/{nb64['n_on']}·{nb64['fail_off']}/{nb64['n_off']}. "
  f"β 제거 자체의 효과(bias 있음, BatchNorm → BatchNorm(β=0)): " + ", ".join(f"lr {r['lr']:g} {f(r['acc_n'])} → {f(r['acc_nb'])}" for r in beta["per_lr_bias_on"] if r["diff"] is not None)
  + f". 조건별 최적 기준 β 효과(β=0 − β 있음, [고정] / Welch / [선택 포함]): bias 있음 {f(beta['bias_on']['est'], 1, True)} {fci(beta['bias_on']['ci_fixed'])} / {fci(beta['bias_on']['ci_welch'])} / {fci(beta['bias_on']['ci_sel'])}, "
  f"bias 없음 {f(beta['bias_off']['est'], 1, True)} {fci(beta['bias_off']['ci_fixed'])} / {fci(beta['bias_off']['ci_welch'])} / {fci(beta['bias_off']['ci_sel'])}.\n")
w("### 표 10 보조: BatchNorm·BatchNorm(β=0)·표준 ResNet의 학습률별 정확도와 seed 수\n")
w("| 모델 조건 | lr | n | 있음 → 없음 | 실패 | 차이 | p | Holm | 최소 가능 p |")
w("|---|---|---|---|---|---|---|---|---|")
for n in ("N10", "N18", "N34", "Nb18", "B"):
    for r in C_[n]["same_lr"]:
        w(f"| {LABEL[n]} | {r['lr']:g} | {r['n_on']} | {cell(r)} | {r['fail_on']}·{r['fail_off']} | {f(r['diff'], 1, True)} | {fp(r['p'])} | {fp(r['p_holm'])} | {fp(r['min_p'])} |")
w("")

w("## 표 11. 학습 길이에 따른 비용 (정규화 없는 18층, RTX A6000, seed 0~5)\n")
w("| lr | 에폭 | 있음 → 없음 (%) | 실패 있음·없음 | 차이 [95%] | Welch t 95% | 순위 p(실패 최하위) | 순위 p(수렴 모델만) | 최종 훈련 손실 있음/없음 |")
w("|---|---|---|---|---|---|---|---|---|")
for lr in (0.4, 0.48):
    for ep in (30, 90):
        x = lenres[f"lr{lr}_ep{ep}"]
        w(f"| {lr:g} | {ep} | {cell(x)} | {x['fail_on']}/{x['n_on']}·{x['fail_off']}/{x['n_off']} | {f(x['diff'], 1, True)} {fci(x['ci'])} | {fci(x['ci_welch'])} | {fp(x['rank_p_fail_lowest'])} | "
          f"{fp(x['rank_p_converged_only'])} | {f(x['ftl_on'], 2)} / {f(x['ftl_off'], 2)} |")
    x = lenres[f"lr{lr}_change"]
    w(f"| {lr:g} | 변화(90 − 30) | | | {f(x['est'], 1, True)} {fci(x['ci'])} | {fci(x['ci_welch'])} | | | 사전 규칙: {x['rule_judgement']}(Welch로도 {x['rule_judgement_welch'].split('(')[0]}) |")
lw = lenres["lr0.4_ep30_low_seed"]
w(f"\n주: 30에폭 기준은 하드웨어 확인 런(seed 0~2)과 학습 길이 실험과 함께 돈 seed 3~5. 90에폭은 워밍업 1에폭 뒤 89에폭 코사인. "
  f"30에폭 lr 0.4 bias 없음에는 seed {lw['seed']}의 {f(lw['acc'])}%가 있다(나머지 {', '.join(f(a) for a in lenres['lr0.4_ep30']['accs_off'] if a != lw['acc'])}). "
  f"그 seed를 빼면 30에폭 차이 {f(lw['diff_without_it'], 1, True)}, 변화량 {f(lw['change_without_it'], 1, True)}[탐색]. "
  "사전 규칙은 '지속'과 '지연' 둘로만 나누므로 줄어드는 중이어도 90에폭 구간이 0 아래면 '지속'으로 분류된다(표 4 주석).\n")

w("## 비용의 모습 (§5.5, 그림 5) [탐색]\n")
w("| 항목 | 조건 ①(배율 0.5, lr 0.4) | 조건 ②(배율 0.354, lr 0.48) |")
w("|---|---|---|")
s2 = shape["cond2"]
for lab, kk in (("훈련 손실 차이 1에폭", "loss_diff_ep1"), ("2에폭", "loss_diff_ep2"), ("10에폭", "loss_diff_ep10"), ("30에폭", "loss_diff_ep30")):
    w(f"| {lab} | {f(s1[kk], 2, True)} | {f(s2[kk], 2, True)} |")
w(f"| 기울기 노름 중앙값 평균 있음/없음 | {f(s1['grad_median_on'], 2)} / {f(s1['grad_median_off'], 2)} | {f(s2['grad_median_on'], 2)} / {f(s2['grad_median_off'], 2)} |")
w(f"| 기울기 노름 99백분위 평균 있음/없음 | {f(s1['grad_p99_on'], 2)} / {f(s1['grad_p99_off'], 2)} | {f(s2['grad_p99_on'], 2)} / {f(s2['grad_p99_off'], 2)} |")
w(f"| loss 급등 수(seed별) 있음 / 없음 | {s1['spikes_on']} / {s1['spikes_off']} | {s2['spikes_on']} / {s2['spikes_off']} |")
w(f"| 실패 있음·없음, seed 수 | {s1['fail_on']}·{s1['fail_off']}, {s1['n_on']} | {s2['fail_on']}·{s2['fail_off']}, {s2['n_on']} |")
w(f"| 30에폭 훈련 손실 있음/없음 | {f(s1['loss_on_ep30'], 2)} / {f(s1['loss_off_ep30'], 2)} | {f(s2['loss_on_ep30'], 2)} / {f(s2['loss_off_ep30'], 2)} |")
w(f"\n주: 훈련 손실은 epoch 평균, 수렴 모델의 seed 평균 차이(없음 − 있음). 조건 ①은 {s1['source']}으로 1,080런 본 스윕이 아니고, 조건 ②는 {s2['source']}이다.\n")

w("## 표 12. 원인 후보와 말할 수 있는 범위 (정규화 없는 18층) [탐색]\n")
w("### bias 위치별 정확도와 회복률\n")
w("| 조건 | bias 위치(개수, 비율) | 실패 | 수렴 모델 평균 | 회복률(수렴 모델) [95%] | 실패 = 0 평균 | 회복률(실패 = 0) [95%] | 개수 비율당 회복 |")
w("|---|---|---|---|---|---|---|---|")
SCN = {"all": "전부", "late": "뒤쪽 2~4단계(shortcut 포함)", "fc": "분류층만", "early": "앞쪽 stem + 1단계", "none": "없음"}
for key_ in ("cond1", "cond2"):
    for sc in ("all", "late", "fc", "early", "none"):
        x = pos[key_]["by_scope"][sc]
        w(f"| {pos[key_]['label']} | {SCN[sc]}({x['n_bias']:,}, {f(x['bias_share_pct'], 1)}%) | {x['fail']}/{x['n']} | {f(x['acc_conv'])} | "
          f"{f(x['recovery_conv_pct'], 0)}% {fci(x['recovery_conv_ci'], 0)} | {f(x['acc_fail0'])} | {f(x['recovery_fail0_pct'], 0)}% {fci(x['recovery_fail0_ci'], 0)} | "
          f"{f(x['recovery_per_share'], 2) if x['recovery_per_share'] is not None else '–'} |")
w("\n주: 회복률 = (해당 위치만 − 없음)/(전부 − 없음). '전부'와 '없음'은 30에폭 본 스윕·배율 실험 런(V100), 위치별은 원인 측정 런(V100). 실패 = 0은 정해 둔 실패 점수이지 실제 정확도가 아니다. "
  "조건 ①은 결과를 본 뒤 고른 조건이다.\n")
w("### 원인 후보\n")
w("| 후보 | 측정 | 결과 | 판정 |")
w("|---|---|---|---|")
w("| 죽은 ReLU(학습 끝) | 블록 안쪽 ReLU에서 512장 어디에서도 켜지지 않은 채널 비율(블록 평균), lr 0.4 | "
  + "; ".join(f"배율 {s}: 있음 {f(dr[f'lr0.4_scale{s}_on']['pct'])}%(n {dr[f'lr0.4_scale{s}_on']['n_conv']}) / 없음 {f(dr[f'lr0.4_scale{s}_off']['pct'])}%(n {dr[f'lr0.4_scale{s}_off']['n_conv']})" for s in ("0.25", "0.354", "0.5"))
  + " | 학습 끝 512장 기준으로는 설명되지 않음 |")
w("| 초기 채널 비활성(처음 2에폭) | 같은 비율, 원인 측정 1차 런(lr 0.2·0.4 × 배율 3 × seed 3 = bias 쪽마다 18런, 그 step 전에 실패한 런은 기록 없음) | "
  + "; ".join(f"step {s}: 있음 {f(ei[f'step{s}_on']['inner_dead_pct'])}% / 없음 {f(ei[f'step{s}_off']['inner_dead_pct'])}%(n {ei[f'step{s}_on']['n']}/{ei[f'step{s}_off']['n']})" for s in STEPS)
  + " | [탐색] 이 측정에서는 지지되지 않음(양쪽 모두 3% 이하, 차이 1%p 이하). 측정이 문헌의 양과 같은지 확인하지 않아 배제까지는 하지 않음 |")
w("| 앞쪽 블록 출력 0 비율(처음 2에폭) | layer1 출력 중 0인 비율(블록 평균), 같은 런 | "
  + "; ".join(f"step {s_}: 있음 {f(ei[f'step{s_}_on']['layer1_zero_pct'])}% / 없음 {f(ei[f'step{s_}_off']['layer1_zero_pct'])}%(n {ei[f'step{s_}_on']['n']}/{ei[f'step{s_}_off']['n']})" for s_ in (0, 390, 780))
  + " | [탐색] 1에폭부터 bias 있는 쪽만 0 비율이 올라감 |")
w(f"| 앞쪽 층 선형화 | layer1 출력 0 비율(학습 끝) | 조건 ①: 전부 {f(lz['cond1_all']['pct'], 0)}%(n {lz['cond1_all']['n_conv']}), 없음 {f(lz['cond1_none']['pct'], 0)}%(n {lz['cond1_none']['n_conv']}), 앞쪽만 {f(lz['cond1_early']['pct'], 0)}%; 조건 ② 앞쪽만 {f(lz['cond2_early']['pct'], 0)}%. 앞쪽만의 정확도 회복 {f(pos['cond1']['by_scope']['early']['recovery_conv_pct'], 0)}%·{f(pos['cond2']['by_scope']['early']['recovery_conv_pct'], 0)}% | 앞쪽 활성 패턴이 돌아와도 손해 대부분이 남음 |")
w(f"| 출력 크기(로짓 스칼라) | bias 없음 + 학습 스칼라 1개 | ① 실패 {ctrl['cond1']['logit_scalar']['fail']}/6, 수렴 평균 {f(ctrl['cond1']['logit_scalar']['acc_conv'])}(없음 {f(ctrl['cond1']['baseline_off_conv'])}); ② 실패 {ctrl['cond2']['logit_scalar']['fail']}/6, {f(ctrl['cond2']['logit_scalar']['acc_conv'])}(없음 {f(ctrl['cond2']['baseline_off_conv'])}) | 판단 보류(스칼라 자체의 학습 동역학 가능성) |")
w(f"| weight decay 범위 | weight decay 0에서 bias 있음·없음 | ① 실패 {ctrl['cond1']['wd0_on']['fail']}·{ctrl['cond1']['wd0_off']['fail']}/6, {f(ctrl['cond1']['wd0_on']['acc_conv'])} → {f(ctrl['cond1']['wd0_off']['acc_conv'])}({f(ctrl['cond1']['wd0_diff_conv'], 1, True)}, p {fp(ctrl['cond1']['wd0_rank_p'])}); "
  f"② 실패 {ctrl['cond2']['wd0_on']['fail']}·{ctrl['cond2']['wd0_off']['fail']}/6, {f(ctrl['cond2']['wd0_on']['acc_conv'])} → {f(ctrl['cond2']['wd0_off']['acc_conv'])}({f(ctrl['cond2']['wd0_diff_conv'], 1, True)}, p {fp(ctrl['cond2']['wd0_rank_p'])}); 실패 합계 {causes['wd0_fail_both_conditions']} | 판단 보류(실패가 많음) |")
w("\n주(초기 비활성): step 0은 첫 갱신 전이다. 이 측정은 학습 중 고정 시험 이미지 512장의 블록 안쪽 ReLU이고, RescaleNet이 다룬 초기화 직후 현상과 같은 양인지는 확인하지 않았다. "
  "배율별 lr 0.4 값은 reanalysis.json causes.early_inactivity에 있다.\n")

w("## 부록 A. 칸별 seed 수와 하드웨어, 하드웨어 확인, 판정 임계값\n")
w("### A1. 학습률별 seed 수(bias 쪽마다)와 하드웨어 구성\n")
w("| 모델 조건 | 학습률: seed 수(하드웨어) |")
w("|---|---|")
for n in COND:
    w(f"| {LABEL[n]} | " + "; ".join(f"{c['lr']:g}: {c['n_per_arm']}({c['hw']})" for c in RES["cell_counts"][n]) + " |")
w(f"\n모든 칸에서 bias 있음과 없음의 seed 수와 하드웨어 구성이 같다: {CHECKS['arms_same_hw_every_cell']}. 조건별 런 수: "
  + ", ".join(f"{LABEL[n]} {CHECKS['runs_per_condition'][n]}" for n in COND) + f", 합계 {CHECKS['runs_total_sweep']}.\n")
w("### A2. 하드웨어 확인 (V100과 같은 key, seed 0~2)\n")
w("| 하드웨어 | 런 | (a) 칸별 실패 수 | (b) 칸 평균 차이의 평균(중앙값) | (b′) 런별 차이의 평균(중앙값) | (c) 정규화 없는 18층 lr 0.4 bias 효과 | 칸 부호(음/사실상 0/양) | 부호 검정 p(사실상 0 제외; 그 칸을 양수로) |")
w("|---|---|---|---|---|---|---|---|")
for lab in ("A6000", "3090"):
    h = hw[lab]
    w(f"| {lab} | {h['n_runs']} | {'모두 같음' if h['a_all_cells_same'] else '다름'} | {f(h['b_mean_of_cell_diffs'], 2, True)}({f(h['b_median_of_cell_diffs'], 2, True)}) | "
      f"{f(h['b_mean_of_run_diffs'], 2, True)}({f(h['b_median_of_run_diffs'], 2, True)}) | {f(h['c_a18_lr0.4_effect'], 2, True)} | {h['neg']}/{h['zero']}/{h['pos']} | {fp(h['sign_p_excl_zero'])}; {fp(h['sign_p_all_cells_strict'])} |")
w(f"\n'사실상 0'은 칸 평균 차이가 0.01%p 미만(3090의 BatchNorm 18층 bias 있음 lr 0.4 칸, {f(_nz[0], 4, True)}%p). "
  + ("확인 런은 모든 칸이 3 대 3이고 모두 수렴해서 (b)의 평균은 칸 단위(칸 평균 차이의 평균)와 런 단위(런별 차이의 평균)가 정확히 같다. 단위가 갈리는 것은 중앙값뿐이다"
     f"(칸 단위 A6000 {f(hw['A6000']['b_median_of_cell_diffs'], 2, True)}·3090 {f(hw['3090']['b_median_of_cell_diffs'], 2, True)}, "
     f"런 단위 {f(hw['A6000']['b_median_of_run_diffs'], 2, True)}·{f(hw['3090']['b_median_of_run_diffs'], 2, True)}). 그래서 평균과 런 단위 중앙값을 함께 적으면(A6000 '평균 −0.16%p, 중앙값 −0.24') 단위가 섞이지 않는다."
     if hw["A6000"]["cell_mean_equals_run_mean"] and hw["3090"]["cell_mean_equals_run_mean"] else "(b)의 평균이 칸 단위와 런 단위에서 다르다.") + "\n")
w(f"\nV100의 (c) 값: seed 0~2 {f(hw['V100_c_seed0_2'], 2, True)}, seed 0~5 {f(hw['V100_c_seed0_5'], 2, True)}(사전 설계 기준 문장의 −3.7은 seed 0~5 값). "
  f"기준 (c)는 −2%p 이하이면 통과하는 한쪽 방향 문턱이라 새 하드웨어에서 효과가 더 크게 나오는 경우는 걸러 내지 못한다. "
  f"같은 key 예: 정규화 없는 18층 bias 없음 lr 0.4 seed 0 = V100 {f(hw['a18_off_lr0.4_seed0']['V100'], 2)}, A6000 {f(hw['a18_off_lr0.4_seed0']['A6000'], 2)}, 3090 {f(hw['a18_off_lr0.4_seed0']['3090'], 2)}%.\n")
w("### A3. 실패 판정 임계값을 바꿨을 때 판정이 바뀐 런 수와 실패 수 검정의 정확 p\n")
w("| 모델 조건 | " + " | ".join(lab for lab, *_ in THR) + " |")
w("|---|" + "---|" * len(THR))
for n in COND:
    w(f"| {LABEL[n]} | " + " | ".join(f"{thr[n][lab]['changed']}(있음 {thr[n][lab]['changed_on']}·없음 {thr[n][lab]['changed_off']}), p {fp(thr[n][lab]['fail_p_exact'])}" for lab, *_ in THR) + " |")
w(f"\n기본 임계값으로 다시 판정했을 때 원래 판정과 다른 런: {CHECKS['rejudge_default_mismatch']}개. 바꾼 임계값에서 실패 수 검정 정확 p의 최솟값: {fp(RES['threshold_min_p'])}.\n")
w("### A4. 정체 기준을 통과해 수렴으로 남은 정확도 15% 미만 모델\n")
w("| 모델 조건 | 개수 | 학습률 | 최저 정확도 |")
w("|---|---|---|---|")
for n in COND:
    x = low[n]
    if x["n_conv_below15"]:
        w(f"| {LABEL[n]} | {x['n_conv_below15']} | {', '.join(f'{lr:g}' for lr in x['lrs'])} | {f(x['acc_min'])} |")
bh = RES["bn_high_lr_acc"]
w(f"\nBatchNorm 세 깊이: lr 6.4의 칸 평균 {f(bh['cellmean_at_6.4'][0])}~{f(bh['cellmean_at_6.4'][1])}%, 7.61 이상 칸 평균 {f(bh['cellmean_above_6.4'][0])}~{f(bh['cellmean_above_6.4'][1])}%. "
  f"lr 12.8 실패: " + ", ".join(f"{LABEL[n]} {v['on']}·{v['off']}" for n, v in RES["lr12.8_failures"].items()) + ".\n")

w("## 부록 B. 같은 학습률스윕의 안정성 지표\n")
w("### B1. 학습 실패 수(범주별)와 층화 순열검정\n")
w("| 모델 조건 | 런 수 | 실패 있음(수치적·회복 실패·정체) | 실패 없음(…) | 통계량(없음 − 있음) | 정확 p | 몬테카를로 p(20,000회) |")
w("|---|---|---|---|---|---|---|")
for n in COND:
    s = stab[n]
    w(f"| {LABEL[n]} | {s['on']['n']}/{s['off']['n']} | {s['on']['fail']}({s['on']['nan']}·{s['on']['blowup']}·{s['on']['stuck']}) | {s['off']['fail']}({s['off']['nan']}·{s['off']['blowup']}·{s['off']['stuck']}) | "
      f"{STAT(s['fail_test']['stat_off_minus_on'])} | {fp(s['fail_test']['p_exact'])} | {fp(s['fail_test']['p_mc20000'])} |")
w(f"\n실패 범주 합계: {ss['fail_categories_total']}. 이 검정에는 양성 대조가 없고 사건이 적으며, BatchNorm 조건의 bias 토글은 분류층 bias 100개뿐이라 주장 1의 근거로 세지 않는다.\n")
w("### B2. 학습률 민감도 두 정의 (값 = 테스트 오차 %p, 실패 = 오차 99)\n")
w("| 모델 조건 | 사전 지정 격자: 점 수, 있음/없음, 차이 [95%] | 기본 격자: 점 수, 있음/없음, 차이 [95%] | 판정(사전 지정·기본) | 두 정의 |")
w("|---|---|---|---|---|")
for n in COND:
    lp, lb, j = C_[n]["lrs"]["prereg"], C_[n]["lrs"]["base"], C_[n]["lrs"]["judgement"]
    same_def = BASE[n] is None
    w(f"| {LABEL[n]} | {lp['n_lr']}, {f(lp['lrs_on'])}/{f(lp['lrs_off'])}, {f(lp['diff'], 1, True)} {fci(lp['ci'])} | "
      + ("(같은 격자)" if same_def else f"{lb['n_lr']}, {f(lb['lrs_on'])}/{f(lb['lrs_off'])}, {f(lb['diff'], 1, True)} {fci(lb['ci'])}")
      + f" | {j['prereg']}·{j['base']} | {'같은 격자' if same_def else DIVLAB(C_[n]['lrs'])} |")
w("\n주: 사전 지정 격자는 조건의 모든 학습률(결과를 보고 채운 점 포함, 11-15 사전 설계 §5 지표 3의 정의), 기본 격자는 2배 간격 점만이다. "
  "기본 격자는 '결과 전 격자'와 같지 않다: 표준 ResNet의 1.6·3.2·6.4는 V100에서 0.05~0.8 결과가 나온 뒤, ViT 선형층 bias만 뺀 조건의 0.064·0.128은 0.0005~0.032 결과 뒤에 "
  "추가되었는데 둘 다 2배 간격이라 기본 격자에 들어간다(표준 ResNet의 '갈림'도 이 점들을 포함한 기본 격자에 기댄다). "
  "학습률 민감도는 11-15에 첫 결과를 본 뒤 추가한 지표이고, 원래 코드의 주 지표는 최대 학습률, 이전 판의 주 지표는 같은 학습률 실패 비율이었다. 조건 사이 값은 격자가 달라 비교하지 않는다.\n")
w("[결과 뒤 추가, 참고] 첫 묶음 점만(그 조건의 결과가 나오기 전에 함께 돈 학습률, seed는 모두): "
  + "; ".join(f"{LABEL[n]} {', '.join(f'{x:g}' for x in C_[n]['lrs']['first_batch']['lrs'])}: {f(C_[n]['lrs']['first_batch']['diff'], 1, True)} {fci(C_[n]['lrs']['first_batch']['ci'])}({C_[n]['lrs']['first_batch']['judgement']})"
              for n in FIRST) + ". 정규화 없음과 BatchNorm 계열은 기본 격자가 곧 첫 묶음이다.\n")
w("#### B2 보조 [결과 뒤 추가]. 학습률 민감도 차이의 분해와 양쪽 모두 모든 런이 실패한 학습률을 뺀 값\n")
w("LRS 차이 = 격자 평균 오차 차이 − 최적 오차 차이. 양쪽 모두 모든 런이 실패한 학습률(오차 99 = 99)마다 −(최적 오차 차이)/점 수가 더해진다(공통 실패 몫). "
  "최적 오차 차이는 ①의 정확도 차이와 부호만 반대인 양이라, 상한 99가 ①의 비용을 ③으로 기계적으로 옮겨 온다.\n")
w("| 모델 조건 | 격자 | LRS 차이 | 격자 평균 오차 차이 | 최적 오차 차이 | 공통 실패 학습률 | 공통 실패 몫 | 그 학습률을 뺀 LRS 차이 [95%] |")
w("|---|---|---|---|---|---|---|---|")
for n in ("A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B"):
    for kind, lab in (("prereg", "사전 지정"), ("base", "기본")):
        dc = C_[n]["lrs"][f"decomp_{kind}"]
        ex = dc["excl_all_fail_both"]
        w(f"| {LABEL[n]} | {lab} | {f(dc['diff'], 2, True)} | {f(dc['grid_mean_err_diff'], 2, True)} | {f(dc['best_err_diff'], 2, True)} | "
          f"{', '.join(f'{x:g}' for x in dc['all_fail_both_lrs']) or '없음'} | {f(dc['all_fail_term'], 2, True)} | {f(ex['diff'], 2, True)} {fci(ex['ci'])} ({ex['n_lr']}점) |")
w("\n정규화 효과 차이 ③, 양쪽 모두 실패한 학습률을 조건마다 뺀 값(사전 지정 / 기본): "
  + "; ".join(f"{k} {f(I_[k]['lrs_prereg_excl_all_fail_both']['est'], 1, True)} {fci(I_[k]['lrs_prereg_excl_all_fail_both']['ci'])} / "
              f"{f(I_[k]['lrs_base_excl_all_fail_both']['est'], 1, True)} {fci(I_[k]['lrs_base_excl_all_fail_both']['ci'])}" for k in NICE) + ".\n")
w("### B3. loss 급등(직전 50 step 중앙값의 2배 초과)\n")
w("| 모델 조건 | 1천 step당 있음/없음(모든 런) | 모델당 있음/없음 | 1천 step당(수렴 모델) | 검정 p 모든 런(정확·MC) | 검정 p 수렴 모델(정확·MC) | 안정적 학습률 범위 | 범위 안 1천 step당 있음/없음 |")
w("|---|---|---|---|---|---|---|---|")
for n in COND:
    s = stab[n]
    u = s["usable_range"]
    w(f"| {LABEL[n]} | {f(s['on']['spikes_per_1k'], 2)}/{f(s['off']['spikes_per_1k'], 2)} | {f(s['on']['spikes_per_run'], 2)}/{f(s['off']['spikes_per_run'], 2)} | "
      f"{f(s['on']['spikes_per_1k_conv'], 2)}/{f(s['off']['spikes_per_1k_conv'], 2)} | {fp(s['spike_test']['all']['p_exact'])}·{fp(s['spike_test']['all']['p_mc20000'])} | "
      f"{fp(s['spike_test']['converged']['p_exact'])}·{fp(s['spike_test']['converged']['p_mc20000'])} | {u['lrs'][0]:g}~{u['lrs'][-1]:g}({len(u['lrs'])}개) | {f(u['on']['per_1k'], 2)}/{f(u['off']['per_1k'], 2)} |")
w(f"\n1천 step당(모든 런) bias 없는 쪽이 적은 조건 {ss['spike_off_fewer_count']}개, 많은 조건 {ss['spike_off_more_count']}개; 수렴 모델 기준 {ss['spike_off_fewer_conv_count']}개·{ss['spike_off_more_conv_count']}개. "
  "결과를 보고 덧붙인 탐색적 검정이며 조건 20개(두 부분집합)를 검정했다. 안정적 학습률 범위는 loss_spike_test.py의 정의(bias 있음 평균 정확도가 최고값에서 10%p 이내)[탐색].\n")
w("### B4. seed 간 정확도 편차(보조)\n")
w("| 모델 조건 | 편차 중앙값 있음/없음 | 없음 쪽이 큰 학습률/작은 학습률(비교 학습률 수) | 부호 검정 p |")
w("|---|---|---|---|")
for n in COND:
    s = stab[n]["seed_sd"]
    w(f"| {LABEL[n]} | {f(s['median_on'], 2)}/{f(s['median_off'], 2)} | {s['off_larger']}/{s['off_smaller']}({s['n_lr']}) | {fp(s['sign_p'])} |")
w("\n주: 문헌의 안정성 정의가 아닌 보조 지표. 요약값(중앙값)과 학습률별 방향이 반대인 조건이 있다(예: ViT 선형층 bias만 뺀 조건).\n")
w("### B5. 배율 고정 실험의 수렴 모델 수\n")
w("| 설정 | bias 쪽마다 런 | 수렴 있음 대 없음 | 실패 수 검정 정확 p |")
w("|---|---|---|---|")
for lab, v in sf.items():
    w(f"| {lab} | {v['n_per_arm']} | {v['conv_on']} 대 {v['conv_off']} | {fp(v.get('fail_p_exact'))} |")
w("")

w("## 부록 D. 배율과 깊이 [탐색]\n")
w("### D1·D2. 깊이·배율별 같은 학습률 bias 효과 (V100, seed 0~5, 수렴 모델 평균)\n")
w("| 깊이 | 배율 | lr | 있음 → 없음 | 실패 있음·없음 | 차이 [95%] |")
w("|---|---|---|---|---|---|")
for k in sorted(scale_tab, key=lambda k: (scale_tab[k]["depth"], scale_tab[k]["scale"], scale_tab[k]["lr"])):
    v = scale_tab[k]
    w(f"| {v['depth']}층 | {v['scale']:g}{'(기본)' if v['default_scale'] else ''} | {v['lr']:g} | {cell(v)} | {v['fail_on']}/{v['n_on']}·{v['fail_off']}/{v['n_off']} | {f(v['diff'], 2, True)} {fci(v['ci'])} |")
w("\n### D3. 18층 배율 간 bias 효과의 차이\n")
w("| 비교 | 차이 [95%] |")
w("|---|---|")
for k, v in scale_diff.items():
    w(f"| {k} | {f(v['est'], 1, True)} {fci(v['ci'])} |")
w("\n주: 18층 기본 배율 lr 0.48 칸은 표 9·10과 같은 런이라 같은 부트스트랩 표본을 쓴다.\n")

w("## 부록 C 참고. ViT γ·β 제거 자체의 효과(bias 있음, 상수 제거 조건 − 선형층 bias만 뺀 조건)\n")
for k, v in vitgb.items():
    w(f"- {k}: {f(v['acc_C'])} → {f(v['acc_D'])} ({f(v['diff_D_minus_C'], 1, True)}%p)")
w("")

w("## 구간 방식 점검\n")
cov = CHECKS["coverage_sim"]
w(f"### 포함률 모의실험(① 조건별 최적 차이, 명목 95%, 반복 {cov['R']:,}, 반복마다 부트스트랩 {cov['B_per_rep']:,})\n")
w("실제 칸 구조(학습률별 seed 수, 수렴 모델 평균·표준편차, 실패 비율)를 참값으로 두고 정규분포로 자료를 다시 만들었다. 참값 = 각 쪽 최고 평균의 차이.\n")
w("| 칸 구조 | 참값 | 학습률 고정 | 선택 포함 백분위 | 선택 포함 역백분위 | Welch t | 평균 폭(고정 / 선택 포함 / Welch) |")
w("|---|---|---|---|---|---|---|")
for nm, v in cov["cases"].items():
    c_, w_ = v["coverage"], v["mean_width"]
    w(f"| {nm} | {f(v['truth'], 2, True)} | {100 * c_['fixed']:.1f}% | {100 * c_['sel_percentile']:.1f}% | {100 * c_['sel_basic']:.1f}% | {100 * c_['welch']:.1f}% | "
      f"{f(w_['fixed'], 2)} / {f(w_['sel_percentile'], 2)} / {f(w_['welch'], 2)} |")
w("\n해석: 학습률 선택을 넣어도 부트스트랩 구간의 포함률은 거의 바뀌지 않았고, 세 부트스트랩 구간 모두 seed 3~6개에서 명목보다 낮았다. "
  "Welch t는 명목에 가까웠다. 그래서 ①의 주 구간은 이전 판과 같은 정의(학습률 고정)로 두고 Welch t를 함께 적는다.\n")
mc = CHECKS["mc_se"]
w(f"### 몬테카를로 정밀도\n\n구간 끝점 {mc['n_endpoints']}개의 몬테카를로 표준오차(B {B:,}): 최대 {mc['max_excl_recovery']:.3f}(회복률 % 제외; 회복률 포함 최대 {mc['max']:.2f}), 중앙값 {mc['median']:.3f}. "
  f"±2 표준오차 안에서 표시 자리 반올림이 바뀔 수 있는 끝점 {len(mc['rounding_ambiguous'])}개(목록은 reanalysis.json checks.mc_se.rounding_ambiguous). "
  "'−0.0'·'−0'은 0보다 조금 작은 값을 반올림한 표기다. "
  "이 끝점은 소수 둘째 자리에서 경계에 걸쳐 있을 뿐이고, 고정 seed라 다시 실행하면 같은 값이 나온다. "
  + (("±2 표준오차 안에 0이 있어 0 판정이 잡음에 걸린 끝점: " + "; ".join(f"{a['tag']} {a['endpoint']:+.4f}(표준오차 {a['mc_se']:.4f})".replace("-", MINUS) for a in mc["zero_ambiguous"]))
     if mc["zero_ambiguous"] else "±2 표준오차 안에 0이 있는 끝점은 없다(0 판정은 몬테카를로 잡음에 걸리지 않는다).") + "\n")
w("### 0 판정 일치(부트스트랩 주 구간·선택 포함·Welch t)\n")
dis = CHECKS["ci_judgement_disagree"]
w(("갈리는 비교: " + "; ".join(f"{k}({' / '.join(CHECKS['ci_judgement_agreement'][k]['judgements'])})" for k in dis)) if dis else "모든 비교에서 같다.")
w("")
w("## 정정 목록 (이전 보고서와 다른 곳)\n")
w("### 정정(정의·방법이 바뀌었거나 이전 값이 틀린 곳)\n")
w("| 항목 | 이전 값 | 새 값 | 비고 |")
w("|---|---|---|---|")
for c in CORRECTIONS:
    if c["kind"] == "정정":
        w(f"| {c['item']} | {c['old_value']} | {c['new_value']} | {c['note']} |")
w("\n### 재추출 차이(오류 아님)\n")
w("같은 정의·같은 자료다. 이전 값은 analysis.py(random.Random(0), B 4,000)로 그대로 재현되므로(reanalysis.json old_reproduced) 차이는 몬테카를로 잡음뿐이다. 논문에는 새 값(B 200,000)을 쓴다.\n")
w("| 항목 | 이전 값 | 새 값 |")
w("|---|---|---|")
for c in CORRECTIONS:
    if c["kind"] == "재추출 차이":
        w(f"| {c['item']} | {c['old_value']} | {c['new_value']} |")
w("")


# ============================================================================
# 12b. 요약.md (논문 숫자 전체, 이전 보고서와 달라진 숫자와 이유, 남은 문제)
# ============================================================================
def write_summary(path):
    esc = lambda x: str(x).replace("|", "\\|").replace("\n", " ")
    cs = CHECKS["coverage_sim"]["coverage_range"]
    mc = CHECKS["mc_se"]
    dis = CHECKS["ci_judgement_disagree"]
    a18d = C_["A18"]["lrs"]["decomp_base"]
    S = []
    p = S.append
    p("# 연구 2 재분석 요약 (2026-12-26, 수정판)\n")
    p("실행: `python code/analysis/reanalysis_2026.py` (저장소 루트에서). 출력은 이 폴더의 reanalysis.json, tables.md, 그림 2개, 이 파일이다. "
      f"난수: 부트스트랩 seed {SEED}(칸마다 런 목록의 crc32로 흐름을 나눔), B {B:,}, 백분위 95%. 포함률 모의실험 seed [{SEED}, 7]. "
      "다시 실행하면 같은 출력이 나온다. 이후 연구 2의 숫자는 이 출력만 쓴다.\n")
    p("부호: 차이 = bias 없음 − bias 있음. 정규화 효과 차이 = bias 효과(정규화 없음) − bias 효과(BatchNorm).\n")
    p("## 1. 독립 확인 결과의 처리\n")
    p("| 지적 | 판단 | 처리와 결과 |")
    p("|---|---|---|")
    bB, lA = C_["B"]["boundary"], C_["A10"]["lrs"]["prereg"]
    p(f"| 불일치: 표준 ResNet 경계 직전 아래끝(보고 −0.46, 고정밀 −0.67) | 맞음. 계산 오류가 아니라 B 1만의 몬테카를로 잡음 | B를 20만으로 올림. 새 값 {esc(f(bB['diff'], 1, True) + ' ' + fci(bB['ci']))} |")
    p(f"| 불일치: 정규화 없음 10층 LRS 사전 지정 아래끝(보고 −3.74, 수렴값 −3.85) | 맞음. 같은 이유 | 새 값 {esc(f(lA['diff'], 1, True) + ' ' + fci(lA['ci']))}. 이전 판 −4.1과의 차이는 정정이 아니라 재추출 차이로 옮김 |")
    p(f"| 참고: 18층 bias 있음 최적 lr 0.4 선택 비율 67.6%(확인 66.3%) | 잡음 범위 | B 20만 값 {esc(ffreq(C_['A18']['best']['boot_lr_freq_on']))} |")
    p("| 방법 문제 1: 선택 포함 백분위 구간은 최대값 통계량이라 넓어지지 않고 치우친다 | 맞음. 포함률 모의실험을 더해 확인 | "
      f"모의실험(실제 칸 구조, 명목 95%)에서 포함률: 학습률 고정 {100 * cs['fixed'][0]:.0f}~{100 * cs['fixed'][1]:.0f}%, 선택 포함 백분위 {100 * cs['sel_percentile'][0]:.0f}~{100 * cs['sel_percentile'][1]:.0f}%, "
      f"역백분위 {100 * cs['sel_basic'][0]:.0f}~{100 * cs['sel_basic'][1]:.0f}%, Welch t {100 * cs['welch'][0]:.0f}~{100 * cs['welch'][1]:.0f}%. 선택을 넣어도 포함률이 나아지지 않고, 진짜 문제는 seed 3~6개의 소표본이었다. "
      "확인 담당의 고칠 방향대로 ① 주 구간을 학습률 고정(이전 판과 같은 정의)으로 되돌리고 부트스트랩 최적 학습률 비율을 함께 적으며, 선택 포함은 민감도 분석으로 둔다. "
      "역백분위는 모의실험에서 이점이 없어 JSON(ci_sel_basic)에만 둔다. 대신 Welch t 구간을 ①②·정규화 효과 차이·학습 길이에 병기 |")
    p(f"| 방법 문제 2: 재추출 차이가 정정에 섞임 | 맞음 | B 20만, 끝점마다 몬테카를로 표준오차(최대 {mc['max_excl_recovery']:.3f}, 회복률 % 제외), 정정 목록을 '정정'과 '재추출 차이(오류 아님)'로 나눔 |")
    fB = C_["B"]["lrs"]["first_batch"]
    fC = C_["C"]["lrs"]["first_batch"]
    p(f"| 방법 문제 3: 기본 격자를 '결과 전 격자'로 부름 | 맞음(r2-grid-09로 확인: 표준 ResNet 1.6·3.2·6.4, ViT 선형층 bias만 뺀 조건 0.064·0.128은 결과 뒤) | "
      f"코드·표 주석을 '2배 간격 점'으로 고침. [결과 뒤 추가] 첫 묶음 점만의 LRS: 표준 ResNet {esc(f(fB['diff'], 1, True) + ' ' + fci(fB['ci']))}({fB['judgement']}), "
      f"ViT 선형층 bias만 뺀 조건 {esc(f(fC['diff'], 1, True) + ' ' + fci(fC['ci']))}({fC['judgement']}) |")
    p(f"| 방법 문제 4: LRS 상한 99가 ①의 정확도 차이를 ③으로 옮김 | 맞음. 다만 숫자는 조금 다르다 | 분해 LRS 차이 = 격자 평균 오차 차이 − 최적 오차 차이를 추가. 정규화 없음 18층 기본 격자 {f(a18d['diff'], 2, True)} = "
      f"{f(a18d['grid_mean_err_diff'], 2, True)} − {f(a18d['best_err_diff'], 2, True)}. 양쪽 모든 런이 실패한 학습률은 lr {', '.join(f'{x:g}' for x in a18d['all_fail_both_lrs'])} 하나라 그 몫은 {f(a18d['all_fail_term'], 2, True)}이다"
      "(lr 0.8은 bias 없음 한 런이 수렴해 엄밀한 공통 실패가 아니다. 확인 담당의 −0.66은 lr 0.8을 공통 실패로 센 근사). 공통 실패 학습률을 뺀 값과 정규화 효과 차이 ③ 참고값을 부록 B2 보조 표에 넣음 |")
    p(f"| 방법 문제 5: 하드웨어 (b) '서로 다른 단위' 서술 | 맞음 | 코드에서 확인: 모든 확인 칸이 3 대 3 수렴(A6000 {hw['A6000']['all_cells_3v3_converged']}, 3090 {hw['3090']['all_cells_3v3_converged']}), "
      f"평균은 칸 단위 = 런 단위({f(hw['A6000']['b_mean_of_cell_diffs'], 3, True)}, {f(hw['3090']['b_mean_of_cell_diffs'], 3, True)}). 문구 수정 |")
    p(f"| 방법 문제 6: 표기 두 곳 | 맞음 | 조건 ①은 '{s1['source']}', 조건 ②는 '{s2['source']}'로 표기. 초기 비활성·layer1 0 비율은 step별 런 수를 같이 적음(step 390·780은 "
      f"{ei['step390_on']['n']}/{ei['step390_off']['n']}런) |")
    p("| 방법 문제 7: V100만 최적의 seed 수, '[V100 기준]' 이름, A6000 경계 | 맞음 | 표 9b 주에 칸별 seed 수 영향과 선택 비율, 행 이름을 '정규화 없음 쪽만 V100 런'으로, A6000 행에 'lr 0.48은 V100 경계를 그대로 씀' |")
    p("| 비고 '①(18·34층)은 0 아래' | 맞음(10층 ①도 0 아래). 이전 보고의 비고 문장 오류이고 코드 값은 같다 | 아래 3절 숫자 그대로 |")
    p("")
    p("## 2. 구간과 판정의 지위 (논문 방법 절에 옮길 내용)\n")
    p("- ① 조건별 최적: 주 구간은 학습률을 고정한 seed 부트스트랩(고른 두 칸의 수렴 모델만 다시 뽑음, 이전 판과 같은 정의). 부트스트랩에서 최적 학습률이 뽑힌 비율을 함께 낸다. "
      "표본마다 최적을 다시 고른 선택 포함 구간은 민감도 분석이다(최대값 통계량이라 넓어지지 않고 치우치며, 점추정이 끝 가까이에 놓이거나 고정보다 좁은 칸이 있다).")
    p(f"- seed 3~6개의 백분위 부트스트랩은 명목보다 좁다(모의실험 포함률 {100 * min(cs['fixed'][0], cs['sel_percentile'][0]):.0f}~{100 * max(cs['fixed'][1], cs['sel_percentile'][1]):.0f}%). "
      f"그래서 ①②·정규화 효과 차이·학습 길이에 Welch t 95% 구간(모의실험 {100 * cs['welch'][0]:.0f}~{100 * cs['welch'][1]:.0f}%)을 병기한다. "
      + ("0 판정이 부트스트랩·선택 포함·Welch t에서 갈리는 비교: " + ", ".join(dis) + "." if dis else "0 판정은 모든 비교에서 세 구간이 같다."))
    p("- ③ 학습률 민감도는 사전 지정 정의 그대로다. 두 격자 정의에 결론 강건성 규칙을 적용한다. 상한 99 때문에 ①의 비용이 일부 옮겨 온다는 점과 분해를 부록 B2 주에 둔다.")
    p("- 05a 57행 문장 제안: '이전 판의 ① 신뢰구간은 고른 학습률의 모델만 다시 뽑았다. 본 연구는 같은 구간을 주 구간으로 두되, 부트스트랩 표본마다 최적 학습률을 다시 고른 구간을 민감도 분석으로, "
      "seed 수가 적을 때 명목 포함률에 가까운 Welch t 구간을 점검으로 함께 보고한다. 선택 포함 구간은 고정 구간보다 항상 넓지는 않다[결과 뒤 추가]. 재계산 코드는 `code/analysis/reanalysis_2026.py`이다.'")
    p("")
    p("## 3. 논문에 들어갈 숫자 전체\n")
    p("값의 구간은 따로 적지 않으면 부트스트랩 백분위 95%(B 200,000). '출력 키'는 reanalysis.json 안의 위치다. '이전 값'은 이전 보고서(이전 판 원고)의 값이고, 빈칸은 이전 보고서에 없던 숫자다.\n")
    p("| id | 뜻 | 값 | 출력 키 | 쓰는 곳 | 이전 값 |")
    p("|---|---|---|---|---|---|")
    for d in PAPER_NUMBERS:
        p(f"| {esc(d['id'])} | {esc(d['what'])} | {esc(d['value'])} | {esc(d.get('key', ''))} | {esc(d['where_used'])} | {esc(d.get('old_value', ''))} |")
    p("")
    p("## 4. 이전 보고서와 달라진 숫자와 이유\n")
    p("### 4.1 정정(정의·방법이 바뀌었거나 이전 값이 틀린 곳)\n")
    p("| 항목 | 이전 값 | 새 값 | 이유 |")
    p("|---|---|---|---|")
    for c in CORRECTIONS:
        if c["kind"] == "정정":
            p(f"| {esc(c['item'])} | {esc(c['old_value'])} | {esc(c['new_value'])} | {esc(c['note'])} |")
    p("\n### 4.2 재추출 차이(오류 아님)\n")
    p("같은 정의·같은 자료. 이전 값은 analysis.py(random.Random(0), B 4,000)로 그대로 재현되므로 차이는 몬테카를로 잡음뿐이다. 논문에는 새 값을 쓰고 정정 기록(부록 G)에는 넣지 않는다.\n")
    p("| 항목 | 이전 값 | 새 값 |")
    p("|---|---|---|")
    for c in CORRECTIONS:
        if c["kind"] == "재추출 차이":
            p(f"| {esc(c['item'])} | {esc(c['old_value'])} | {esc(c['new_value'])} |")
    p("\n처음 재분석 보고(B 10,000)와 달라진 점: ① 주 구간을 선택 포함에서 학습률 고정으로 바꿈, B 10,000 → 200,000으로 모든 구간 끝점이 소수 첫째 자리에서 조금씩 바뀜, "
      "Welch t·분해·첫 묶음 점·포함률 모의실험 추가, 표기 수정(조건 ① 출처, step별 런 수, 하드웨어 (b) 문구, '[V100 기준]' 이름, '판단 불가' → '판정 불가').\n")
    p("## 5. 남은 문제\n")
    p(f"1. seed 3~6개 부트스트랩 구간의 포함률이 명목보다 낮다(모의실험 {100 * min(cs['fixed'][0], cs['sel_percentile'][0]):.0f}~{100 * max(cs['fixed'][1], cs['sel_percentile'][1]):.0f}%). "
      "사전 지정 방법이 부트스트랩이라 주 구간은 그대로 두고 Welch t를 병기했다. ③ 학습률 민감도와 부록 D·회복률 구간에는 Welch 대안이 없다. 방법 절과 한계 절(§7)에 적어야 한다.")
    p("2. ① 주 구간을 무엇으로 둘지는 저자가 정한다. 구성안 §5.2는 '선택을 포함한 부트스트랩으로 재계산'이라 했으나, 모의실험에서 선택 포함이 포함률을 높이지 못해 학습률 고정을 주로 두고 선택 포함을 병기했다. "
      "어느 쪽이든 0 판정은 " + ("같다." if not [k for k in dis if k.endswith('①')] else "갈리는 곳이 있다: " + ", ".join(k for k in dis if k.endswith('①')) + "."))
    p("3. 05a의 자리표시 두 곳([재분석 뒤: …])은 이 파일 3절의 best_*, bnd_*, lrs_*, inter_*(①②③)과 t11_*로 채운다. 57행 문장은 2절 제안으로 바꾼다. 이 작업에서는 05a를 고치지 않았다.")
    p("4. 집필_주의사항 3절의 '(c)의 V100 값 −3.7과 −2.91'은 seed 0~2 −2.91, seed 0~5 −3.69로, '(b)의 평균 단위 불일치'는 숫자에 영향이 없는 것으로 해소되었다(평균은 칸 단위 = 런 단위). 그 문서에 '해소'로 적어야 한다(이 작업에서는 고치지 않았다).")
    p("5. 기본 격자(2배 간격 점)에도 결과 뒤 추가 점이 있다(표준 ResNet, ViT 선형층 bias만 뺀 조건). 표준 ResNet의 '갈림(판단 보류)'은 그 점들을 포함한 기본 격자에 기대며, "
      f"첫 묶음 점만으로는 {fB['judgement']}이다[결과 뒤 추가].")
    p("6. ③은 상한 99 때문에 ①의 정확도 비용이 섞인다. 정규화 효과 차이 ③이 0을 포함한다는 결과를 'BatchNorm이 학습률 민감도 손해를 줄였다는 근거가 없다'로 쓸 때 이 기계적 항(정규화 없음 쪽 손해를 작게 보이게 하는 방향)을 같은 문장이나 주석에 적어야 한다.")
    ex10 = C_["A10"]["lrs"]["decomp_base"]["excl_all_fail_both"]
    ix10 = I_["A10-N10"]["lrs_base_excl_all_fail_both"]
    flips = [f"{LABEL[n]}({'사전 지정' if kd == 'prereg' else '기본'})" for n in ("A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B") for kd in ("prereg", "base")
             if ci_excl(C_[n]["lrs"][kd]["ci"]) != ci_excl(C_[n]["lrs"][f"decomp_{kd}"]["excl_all_fail_both"]["ci"])]
    flips += [f"정규화 효과 차이 {k}({'사전 지정' if kd == 'prereg' else '기본'})" for k in NICE for kd in ("prereg", "base")
              if ci_excl(I_[k][f"lrs_{kd}"]["ci"]) != ci_excl(I_[k][f"lrs_{kd}_excl_all_fail_both"]["ci"])]
    p(f"   공통 실패 학습률을 뺀 참고값에서 판정이 바뀌는 곳: {', '.join(flips) if flips else '없음'}. 예를 들어 정규화 없음 10층 기본 격자는 {f(C_['A10']['lrs']['base']['diff'], 1, True)} {fci(C_['A10']['lrs']['base']['ci'])} → "
      f"{f(ex10['diff'], 1, True)} {fci(ex10['ci'])}({ex10['n_lr']}점), 10층 정규화 효과 차이 ③ 기본 격자는 {f(I_['A10-N10']['lrs_base']['est'], 1, True)} {fci(I_['A10-N10']['lrs_base']['ci'])} → "
      f"{f(ix10['est'], 1, True)} {fci(ix10['ci'])}이다. 결과를 보고 만든 참고값이고 점 수가 {ex10['n_lr']}개로 줄어 판정은 사전 지정 정의 그대로 두되, "
      "'정규화 효과 차이 ③은 모두 0을 포함한다'는 문장에는 상한 99가 그 방향을 가렸을 수 있다는 단서를 붙여야 한다.")
    lc = lenres["lr0.4_change"]
    if "학습 길이 lr 0.4 변화량" in dis:
        p(f"   학습 길이 lr 0.4의 비용 변화(90 − 30에폭)는 부트스트랩 {f(lc['est'], 1, True)} {fci(lc['ci'])}로 0 위지만 Welch t {fci(lc['ci_welch'])}는 0을 포함한다. "
          f"30에폭 bias 없음의 낮은 seed 하나({f(lenres['lr0.4_ep30_low_seed']['acc'])}%)가 분산을 키운 탓이다. '90에폭에서 비용이 줄었다'는 단정하지 말고 '줄어드는 경향, 구간 방식에 따라 0 포함'으로 쓴다. 사전 규칙 판정('지속')은 어느 구간으로도 같다.")
    p("7. 최적 학습률을 시험 데이터로 골랐다(검증 세트 없음, facts-10 (3)). 재분석으로 고칠 수 없다. 한계 절에 적는다.")
    p("8. 정규화 효과 차이는 서로 다른 하드웨어의 런을 비교한다(정규화 없음 V100·3090, BatchNorm A6000·3090). '정규화 없음 쪽만 V100' 값은 BatchNorm 쪽 하드웨어를 바꾸지 못한다. 같은 하드웨어 기준은 A6000 ②(사전 지정)뿐이다.")
    if mc["rounding_ambiguous"]:
        p(f"9. 몬테카를로 표준오차 ±2 안에서 표시 자리 반올림이 바뀔 수 있는 끝점이 {len(mc['rounding_ambiguous'])}개 있다(tables.md '몬테카를로 정밀도'). " + ("0 판정에는 영향이 없다(±2 표준오차 안에 0이 있는 끝점 없음)." if not mc["zero_ambiguous"] else f"그중 0 판정이 걸린 끝점 {len(mc['zero_ambiguous'])}개: " + ", ".join(a["tag"] for a in mc["zero_ambiguous"]) + ".") + " 논문에는 이 출력 값을 그대로 옮긴다.")
    p("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(S) + "\n")


# ============================================================================
# 13. 그림
# ============================================================================
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    ON, OFF = "#257de0", "#f47230"       # 기본 범주 색 1·2(검증된 순서)
    INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
    out = []

    # 그림 4: 같은 ResNet-18(배율 0.354)의 정규화 없음, BatchNorm, BatchNorm(β=0) 학습률별 정확도
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    for ax, n, title in zip(axes, ("A18", "N18", "Nb18"), ("정규화 없음", "BatchNorm", "BatchNorm(β=0)")):
        g = G[n]
        lrs = list(g)
        for b, col, lab, dx in ((True, ON, "bias 있음", 0.97), (False, OFF, "bias 없음", 1.03)):
            xs, ys = [], []
            for lr in lrs:
                for r in g[lr][b]:
                    if r["fail"]:
                        ax.scatter(lr * dx, 1.5, marker="x", s=28, color=col, linewidths=1.2, zorder=3)
                    else:
                        ax.scatter(lr * dx, r["acc"], s=12, color=col, alpha=0.55, linewidths=0, zorder=2)
                m = mean(ok(g[lr][b]))
                if m is not None and len(ok(g[lr][b])) >= 2:
                    xs.append(lr)
                    ys.append(m)
            ax.plot(xs, ys, color=col, lw=2, label=lab, zorder=4)
        ax.set_xscale("log")
        # 로그 축 기본 눈금은 mathtext(10^-1)로 그려 U+2212 글리프가 필요하다. 학습률 값을 그대로 적는다.
        tk = [x for x in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8) if min(lrs) * 0.9 <= x <= max(lrs) * 1.1]
        ax.set_xticks(tk)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xlabel("학습률(로그 축)", color=INK2)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_ylim(-2, 82)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("테스트 정확도(%)", color=INK2)
    axes[0].text(0.105, 4.5, "× = 학습 실패", color=INK2, fontsize=8)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    p4 = os.path.join(OUT, "fig4_normalization_lr.png")
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    out.append(p4)

    # 그림 5: 훈련 손실 차이의 학습 중 변화(왼쪽)와 30·90에폭 비용(오른쪽)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.4, 1]})
    for key_, col, lab in (("cond1", INK, "조건 ①(배율 0.5, lr 0.4)"), ("cond2", INK2, "조건 ②(배율 0.354, lr 0.48)")):
        y = shape[key_]["loss_diff_by_epoch"]
        a1.plot(range(1, len(y) + 1), y, color=col, lw=2, ls="-" if key_ == "cond1" else "--", label=lab)
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_xlabel("에폭(30에폭 학습, V100)", color=INK2)
    a1.set_ylabel("훈련 손실 차이(없음 - 있음)", color=INK2)
    a1.legend(frameon=False, fontsize=9)
    a1.grid(True, color=GRID, lw=0.6)
    xs = []
    for i, lr in enumerate((0.4, 0.48)):
        for j, ep in enumerate((30, 90)):
            x = lenres[f"lr{lr}_ep{ep}"]
            xpos = i * 3 + j
            xs.append((xpos, f"lr {lr:g}\n{ep}에폭"))
            # 이 패널의 값은 차이(없음 − 있음)라 bias 있음·없음 색(파랑·주황)을 쓰지 않는다. 30에폭 = 속 빈 원, 90에폭 = 속 찬 원.
            a2.errorbar(xpos, x["diff"], yerr=[[x["diff"] - x["ci"][0]], [x["ci"][1] - x["diff"]]], fmt="o", color=INK,
                        mfc="white" if ep == 30 else INK, mec=INK, ms=8, capsize=3, lw=1.5)
            a2.annotate(f"{x['diff']:+.1f}", (xpos, x["diff"]), textcoords="offset points", xytext=(8, -3), fontsize=8, color=INK)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_xticks([p for p, _ in xs])
    a2.set_xticklabels([t for _, t in xs], fontsize=8.5)
    a2.set_ylabel("정확도 차이(없음 - 있음, %p)", color=INK2)
    a2.set_title("정규화 없는 18층, RTX A6000, seed 0~5", fontsize=9.5, color=INK2)
    a2.grid(True, axis="y", color=GRID, lw=0.6)
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    p5 = os.path.join(OUT, "fig5_cost_training.png")
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    out.append(p5)
    return out


# ============================================================================
# 쓰기
# ============================================================================
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    try:
        RES["figures"] = [os.path.relpath(p, REPO) for p in figures()]
    except ImportError as e:  # matplotlib이 없으면 그림만 건너뛴다
        RES["figures"] = f"건너뜀: {e}"
    with open(os.path.join(OUT, "reanalysis.json"), "w", encoding="utf-8") as fh:
        json.dump(clean(RES), fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    write_summary(os.path.join(OUT, "요약.md"))
    print(f"저장: {os.path.relpath(OUT, REPO)}/reanalysis.json, tables.md, 요약.md, 그림 {RES['figures']}")
    print(f"논문 숫자 {len(PAPER_NUMBERS)}개, 정정 {sum(c['kind'] == '정정' for c in CORRECTIONS)}개, 재추출 차이 {sum(c['kind'] == '재추출 차이' for c in CORRECTIONS)}개")
    print("0 판정 불일치:", CHECKS["ci_judgement_disagree"], "| 몬테카를로 표준오차 최대(회복률 제외):", round(CHECKS["mc_se"]["max_excl_recovery"], 4),
          "| 반올림 흔들림 끝점:", len(CHECKS["mc_se"]["rounding_ambiguous"]))
    print("재구현 대조:", all(all(v.values()) for v in CHECKS["reimpl_vs_analysis"].values()),
          "| 기본 임계값 재판정 불일치:", CHECKS["rejudge_default_mismatch"],
          "| 칸마다 bias 양쪽 하드웨어 같음:", CHECKS["arms_same_hw_every_cell"])
