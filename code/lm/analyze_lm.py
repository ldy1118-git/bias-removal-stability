"""언어 모델 추가 실험 분석. 사전 설계 §5(지표와 판정)와 §6(파일럿 관문)을 결과를 보기 전에 코드로 옮긴 것.

    python code/lm/analyze_lm.py noise    # P0-4 재실행 잡음(p0noise_a·b)
    python code/lm/analyze_lm.py gate --precision fp16   # P1 불안정 재현 관문(fp16)
    python code/lm/analyze_lm.py gate --precision fp32   # fp32 관문(설계 §11, 2026-12-25)
    python code/lm/analyze_lm.py p2       # P2 정밀도 확인(fp16 대 fp32)
    python code/lm/analyze_lm.py main     # 본 실험(common.MAIN_PRECISION): 양성 대조, Q1~Q4, 보조·탐색 지표
결과는 화면에 쓰고 results_lm/analysis_<명령>.json(gate는 analysis_gate_<정밀도>.json)에도 저장한다.
본 실험 분석은 큐가 쓴 결과 파일(results_<host>_g*_s*.jsonl)만 읽는다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BATCH, GRID, LAYERS, MAIN_CFG, MAIN_LOGITS, MAIN_PRECISION, RES, SEQ, STEPS, WIDTHS  # noqa: E402

B_BOOT = 4000
B_PERM = 20000
SEEDS = (0, 1, 2)
Q4_MARGIN = 0.02        # 최적 학습률 loss 차이가 이 안이면 "실질적 차이 없음"
USABLE = 0.1            # 칸 최저 loss + 이 값 이내 = 쓸 만한 학습률
GATE_LRS = (1e-2, 3e-2, 1e-1, 3e-1)
RESULT_GLOB = "results_*_g*_s*.jsonl"
OUT: dict = {}


def load(pattern=RESULT_GLOB):
    """key마다 가장 늦게 끝난 기록 하나를 쓴다. 같은 key가 여러 번 있으면 OUT['duplicates']에 센다."""
    recs, dup = {}, defaultdict(int)
    for f in sorted(RES.glob(pattern)):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "error" in r or "key" not in r:
                continue
            k = r["key"]
            if k in recs:
                dup[k] += 1
                if r.get("finished", "") < recs[k].get("finished", ""):
                    continue
            recs[k] = r
    if dup:
        OUT.setdefault("duplicates", {}).update(dup)
    return list(recs.values())


def is_main(r, precision=MAIN_PRECISION):
    """본 실험 설정의 런인가. key에 없는 설정(common.MAIN_CFG: 워밍업·weight decay·z-loss·클리핑·compile 등)도
    확인한다. fp16이면 출력층 정밀도도 본 실험 값이어야 한다."""
    c = r["cfg"]
    if not (c["precision"] == precision and c["steps"] == STEPS and c["pos"] == "rope" and c["batch"] == BATCH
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
    ix = index([r for r in load() if is_main(r, prec)])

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
    깨진 것이기 때문이다. 비교하지 않은 학습률은 이유와 함께 남긴다. 런이 빠지면 판정하지 않는다('결과 부족')."""
    recs = load()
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
    res = {"missing": missing,
           "a_div_agree": None if missing else agree,
           "b_mean_absdiff": mean_diff, "b_n": len(diffs),
           "b_ok": None if missing else (mean_diff is not None and mean_diff <= 0.02),
           "c_sign_agree": None if (missing or not comp) else all(x["agree"] for x in comp),
           "c_signs": signs, "rows": rows,
           "verdict": "결과 부족" if missing else ("통과" if agree and mean_diff is not None and mean_diff <= 0.02
                                                    and comp and all(x["agree"] for x in comp) else "일부 불통")}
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


def cmd_main(_):
    recs = [r for r in load() if is_main(r)]
    ix = index(recs)
    rng = np.random.default_rng(0)
    res = {"widths": {}}
    say("== 학습률 민감도(LRS, Wortsman 정의) · 짝 부트스트랩 4,000회 ==")
    for d in WIDTHS:
        V = {(b, q): cell_matrix(ix, d, b, q) for b in (True, False) for q in (False, True)}
        complete = {k: not np.isnan(v).any() for k, v in V.items()}
        if not any(complete.values()):
            continue
        idx = rng.integers(0, len(SEEDS), size=(B_BOOT, len(GRID), len(SEEDS)))
        boot = {k: np.take_along_axis(v[None].repeat(B_BOOT, 0), idx, axis=2) for k, v in V.items() if complete[k]}
        L = {k: float(lrs_of(v)) for k, v in V.items() if complete[k]}
        Lb = {k: lrs_of(v) for k, v in boot.items()}
        best = {k: float(best_of(v)) for k, v in V.items() if complete[k]}
        bestb = {k: best_of(v) for k, v in boot.items()}
        w = {"LRS": {f"bias={'on' if b else 'off'},qk={'on' if q else 'off'}": L.get((b, q)) for (b, q) in V}}
        # 보조: Wortsman 정의 그대로의 LRS(정체는 최종 검증 loss, 회복 실패는 중단 시점 검증 loss). 같은 부트스트랩 표본.
        Vw = {k: cell_matrix(ix, d, k[0], k[1], fn=value_w) for k in V}
        Lw = {k: float(lrs_of(v)) for k, v in Vw.items() if complete[k]}
        Lwb = {k: lrs_of(np.take_along_axis(v[None].repeat(B_BOOT, 0), idx, axis=2)) for k, v in Vw.items() if complete[k]}
        w["sens_wortsman"] = {}
        for name, k1, k0, lev in (("dQ_bias_off", (False, True), (False, False), 0.95),
                                  ("dB_qk_off", (False, False), (True, False), 1 - 0.05 / 3),
                                  ("dB_qk_on", (False, True), (True, True), 1 - 0.05 / 3)):
            if k1 in Lw and k0 in Lw:
                w["sens_wortsman"][name] = {"est": Lw[k1] - Lw[k0], "ci": ci(Lwb[k1] - Lwb[k0], lev), "level": lev}

        def diff(k1, k0, level, store, src=(L, Lb)):
            P, PB = src
            if k1 in P and k0 in P:
                est, c = P[k1] - P[k0], ci(PB[k1] - PB[k0], level)
                w[store] = {"est": est, "ci": c, "level": level}
                return est, c
            return None, None

        # 양성 대조: bias 없음에서 ΔQ = LRS(QK 있음) − LRS(QK 없음)
        dq, dq_ci = diff((False, True), (False, False), 0.95, "PC_dQ_bias_off")
        diff((True, True), (True, False), 0.95, "dQ_bias_on")
        power = dq_ci is not None and dq_ci[1] < 0
        w["power_confirmed"] = power
        # Q1: QK 없음에서 ΔB = LRS(없음) − LRS(있음), 98.3% 구간
        db, db_ci = diff((False, False), (True, False), 1 - 0.05 / 3, "Q1_dB_qk_off")
        diff((False, True), (True, True), 1 - 0.05 / 3, "dB_qk_on")
        if db_ci is not None:
            if db_ci[1] < 0:
                v = "bias 제거가 학습률 민감도를 낮췄다(H1 지지)"
            elif db_ci[0] > 0:
                v = "bias 제거가 학습률 민감도를 높였다"
            else:
                v = "차이를 관측하지 못했다"
                if power and dq < 0 and db_ci[0] < 0:
                    v += f"; 효과가 있더라도 QK-norm 효과의 {100 * abs(db_ci[0]) / abs(dq):.0f}% 이하"
            w["Q1_verdict"] = v
            seedwise = []
            for j in range(len(SEEDS)):
                seedwise.append(float(lrs_of(V[(False, False)][:, j:j + 1]) - lrs_of(V[(True, False)][:, j:j + 1])))
            w["Q1_dB_seedwise"] = seedwise
        if complete[(False, True)] and complete[(True, True)]:
            w["dB_qk_on_seedwise"] = [float(lrs_of(V[(False, True)][:, j:j + 1]) - lrs_of(V[(True, True)][:, j:j + 1]))
                                      for j in range(len(SEEDS))]
        # Q2: 상호작용 = ΔB(QK 없음) − ΔB(QK 있음)
        if all(k in L for k in V):
            est = (L[(False, False)] - L[(True, False)]) - (L[(False, True)] - L[(True, True)])
            bb = (Lb[(False, False)] - Lb[(True, False)]) - (Lb[(False, True)] - Lb[(True, True)])
            c = ci(bb, 0.95)
            w["Q2_interaction"] = {"est": est, "ci": c, "differs": not (c[0] <= 0 <= c[1])}
        # Q4: 각자 최적 학습률의 검증 loss 차이(없음 − 있음)
        for q in (False, True):
            k1, k0 = (False, q), (True, q)
            if k1 in best and k0 in best:
                est, c = best[k1] - best[k0], ci(bestb[k1] - bestb[k0], 0.95)
                # 설계 §5.2 Q4의 두 문장은 함께 적용한다(구간이 ±0.02 안이면서 0을 빼면 둘 다 쓴다)
                parts = (["실질적 차이 없음(±0.02 안)"] if -Q4_MARGIN <= c[0] and c[1] <= Q4_MARGIN else [])
                parts += ["bias 없음이 낮음"] if c[1] < 0 else (["bias 없음이 높음"] if c[0] > 0 else [])
                verdict = ", ".join(parts) if parts else "판정 보류"
                w[f"Q4_best_qk_{'on' if q else 'off'}"] = {"est": est, "ci": c, "verdict": verdict,
                                                           "best_on": best[k0], "best_off": best[k1]}
        res["widths"][d] = w
        say(f"\n[폭 {d}] 칸 완성 {sum(complete.values())}/4")
        for name, x in w["LRS"].items():
            say(f"  LRS {name}: {x if x is None else round(x, 4)}")
        for kname in ("PC_dQ_bias_off", "dQ_bias_on", "Q1_dB_qk_off", "dB_qk_on"):
            if kname in w:
                say(f"  {kname}: {fmt_ci(w[kname]['est'], w[kname]['ci'])} ({w[kname]['level']:.1%})")
        say(f"  검출력 확인: {power}")
        if "Q1_verdict" in w:
            say(f"  Q1: {w['Q1_verdict']} | 시드별 ΔB {['%+.4f' % x for x in w['Q1_dB_seedwise']]}")
        if "dB_qk_on_seedwise" in w:
            say(f"  QK 있음 시드별 ΔB {['%+.4f' % x for x in w['dB_qk_on_seedwise']]}")
        for kname, x in w["sens_wortsman"].items():
            say(f"  보조(Wortsman 정의 그대로) {kname}: {fmt_ci(x['est'], x['ci'])} ({x['level']:.1%})")
        if "Q2_interaction" in w:
            say(f"  Q2 상호작용: {fmt_ci(w['Q2_interaction']['est'], w['Q2_interaction']['ci'])}")
        for q in ("off", "on"):
            k = f"Q4_best_qk_{q}"
            if k in w:
                say(f"  Q4 (QK {q}) 최적 loss 차이: {fmt_ci(w[k]['est'], w[k]['ci'])} → {w[k]['verdict']}")

    # 양성 대조 단서 규칙(설계 §5.2): 어느 크기에서도 양성 대조가 0 아래가 아니면 bias 안정성 결론을 내리지 않는다
    any_power = any(w.get("power_confirmed") for w in res["widths"].values())
    res["any_power"] = any_power
    if res["widths"] and not any_power:
        note = "[양성 대조가 어느 크기에서도 0 아래가 아니어서 bias 안정성 결론을 내리지 않음(설계 §5.2)] "
        res["stability_caveat"] = note
        say("\n" + note)
        for d, w in res["widths"].items():
            if "Q1_verdict" in w:
                w["Q1_verdict"] = note + w["Q1_verdict"]
                say(f"  [폭 {d}] Q1: {w['Q1_verdict']}")

    # Q3: 크기 경향
    dbs = [(d, res["widths"][d]["Q1_dB_qk_off"]) for d in WIDTHS if d in res["widths"] and "Q1_dB_qk_off" in res["widths"][d]]
    if len(dbs) == 3:
        e = [x["est"] for _, x in dbs]
        mono = (e[0] < 0 and e[1] < e[0] and e[2] < e[1]) or (e[0] > 0 and e[1] > e[0] and e[2] > e[1])
        last = dbs[-1][1]["ci"]
        res["Q3"] = {"dB": e, "monotone": mono, "largest_excludes_0": not (last[0] <= 0 <= last[1]),
                     "trend": mono and not (last[0] <= 0 <= last[1]) and any_power}
        say(f"\nQ3: ΔB {['%+.4f' % x for x in e]} 단조 {mono}, 가장 큰 크기 구간이 0 제외 "
            f"{res['Q3']['largest_excludes_0']} → 경향 {'있음' if res['Q3']['trend'] else '말하지 않음'}")

    # 보조: 발산 비율(보강 런 포함), 범주, 짝 단위
    say("\n== 같은 학습률 발산 비율(보강 포함) · 층화 순열 검정 20,000회 ==")
    res["divergence"] = {}
    prng = np.random.default_rng(1)
    for d in WIDTHS:
        for q in (False, True):
            runs = [r for r in recs if r["cfg"]["d"] == d and (r["cfg"]["qk"] == "on") == q]
            if not runs:
                continue
            obs, p = strat_perm([(r["cfg"]["lr"], r["cfg"]["bias"] == "on", r["diverged"]) for r in runs], prng)
            kinds = defaultdict(lambda: defaultdict(int))
            for r in runs:
                kinds["on" if r["cfg"]["bias"] == "on" else "off"][r["div_kind"] or "none"] += 1
            pairs = defaultdict(int)
            for r in runs:
                if r["cfg"]["bias"] != "on":
                    continue
                o = ix.get((d, False, q, r["cfg"]["lr"], r["cfg"]["seed"]))
                if o is not None and r["diverged"] != o["diverged"]:
                    pairs["on_only" if r["diverged"] else "off_only"] += 1
            k = f"d={d},qk={'on' if q else 'off'}"
            res["divergence"][k] = {"obs_off_minus_on": obs, "p": p, "kinds": {b: dict(v) for b, v in kinds.items()},
                                    "pairs": dict(pairs), "n": len(runs)}
            say(f"  {k}: {len(runs)}런, 없음−있음 발산 {obs:+d}, p = {p if p is None else round(p, 3)} | "
                f"범주 {res['divergence'][k]['kinds']} | 짝 {dict(pairs)}")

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
                expl = {}
                for lr in GRID:
                    rr = [ix[(d, b, q, lr, s)] for s in SEEDS if (d, b, q, lr, s) in ix]
                    if rr:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)     # 모두 NaN인 칸
                            expl[lr] = {
                                "att_max": float(np.nanmax([r["max_att_logit"] or np.nan for r in rr])),
                                "resid_max": float(np.nanmax([r["max_resid"] or np.nan for r in rr])),
                                "sink_frac_end": float(np.nanmean([np.nanmean(np.asarray(r["final_snapshot"]["sink_frac"],
                                                                                         float)) for r in rr])),
                                "logz_absmax": float(np.nanmax([r.get("max_logz_abs") or np.nan for r in rr])),   # E2
                                "logit_max_end": float(np.nanmax([r["final_snapshot"].get("logit_max", np.nan)
                                                                  for r in rr])),
                                "fp16_range": sum(bool(r["fp16_range_flag"]) for r in rr),                         # E3
                                "n_div": sum(r["diverged"] for r in rr), "n": len(rr),
                                "flags": sum(r["precision_flag"] for r in rr)}
                name = f"d={d},qk={'on' if q else 'off'},bias={'on' if b else 'off'}"
                res["cells"][name] = {"usable_lrs": usable, "spikes_per1k": sp, "explore": expl,
                                      "seed_mean": m.tolist()}
                say(f"  {name}: 쓸 만한 lr {usable} 손실 튐/1k {({k: round(v, 2) for k, v in sp.items()})}")
                say("     lr별 최대 att logit " + " ".join(f"{lr:g}:{v['att_max']:.3g}" for lr, v in expl.items()))
                say("     lr별 최대 |log Z| " + " ".join(f"{lr:g}:{v['logz_absmax']:.3g}" for lr, v in expl.items()))
    res["precision_flag_runs"] = [r["key"] for r in recs if r.get("precision_flag")]
    revs = defaultdict(int)
    for r in recs:
        revs[r.get("code_rev", "기록 없음(2026-12-25 수정 전 코드)")] += 1
    res["code_revs"] = dict(revs)
    say(f"\n정밀도 영향 가능(건너뛴 step > 1%) 런 {len(res['precision_flag_runs'])}개: {res['precision_flag_runs']}")
    say(f"코드 버전별 런 수: {res['code_revs']}")
    OUT.update(res)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    for name, f in (("noise", cmd_noise), ("gate", cmd_gate), ("p2", cmd_p2), ("main", cmd_main)):
        p = sub.add_parser(name)
        p.set_defaults(f=f, name=name)
        if name == "noise":
            p.add_argument("--pair", default="p0noise_c,p0noise_d", help="비교할 두 결과 태그")
        if name == "gate":
            p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    a = ap.parse_args()
    a.f(a)
    RES.mkdir(parents=True, exist_ok=True)
    out_name = f"analysis_gate_{a.precision}" if a.name == "gate" else f"analysis_{a.name}"
    (RES / f"{out_name}.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
