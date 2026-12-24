"""언어 모델 추가 실험 분석. 사전 설계 §5(지표와 판정)와 §6(파일럿 관문)을 결과를 보기 전에 코드로 옮긴 것.

    python code/lm/analyze_lm.py noise    # P0-4 재실행 잡음(p0noise_a·b)
    python code/lm/analyze_lm.py gate     # P1 불안정 재현 관문
    python code/lm/analyze_lm.py p2       # P2 정밀도 확인(fp16 대 fp32)
    python code/lm/analyze_lm.py main     # 본 실험: 양성 대조, Q1~Q4, 보조·탐색 지표
결과는 화면에 쓰고 results_lm/analysis_<명령>.json에도 저장한다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BATCH, GRID, LAYERS, MAIN_LOGITS, RES, SEQ, STEPS, WIDTHS  # noqa: E402

B_BOOT = 4000
B_PERM = 20000
SEEDS = (0, 1, 2)
Q4_MARGIN = 0.02        # 최적 학습률 loss 차이가 이 안이면 "실질적 차이 없음"
USABLE = 0.1            # 칸 최저 loss + 이 값 이내 = 쓸 만한 학습률
OUT: dict = {}


def load(pattern="results_*.jsonl"):
    recs = {}
    for f in sorted(RES.glob(pattern)):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "error" not in r and "key" in r:
                recs[r["key"]] = r
    return list(recs.values())


def is_main(r, precision="fp16"):
    """본 실험 설정의 런인가(fp32는 P2 비교용). fp16이면 출력층 정밀도도 본 실험 값이어야 한다."""
    c = r["cfg"]
    return (c["precision"] == precision and c["steps"] == STEPS and c["pos"] == "rope" and c["batch"] == BATCH
            and c["T"] == SEQ and c["layers"] == LAYERS and (precision == "fp32" or c["logits"] == MAIN_LOGITS))


def value(r):
    """Wortsman 정의의 min(ℓ, ℓ0). 발산한 런은 ℓ0."""
    if r["diverged"] or r["val_loss"] is None:
        return r["l0"]
    return min(r["val_loss"], r["l0"])


def index(recs):
    """(d, bias, qk, lr, seed) -> 기록"""
    return {(r["cfg"]["d"], r["cfg"]["bias"] == "on", r["cfg"]["qk"] == "on", r["cfg"]["lr"], r["cfg"]["seed"]): r
            for r in recs}


def cell_matrix(ix, d, bias, qk):
    """7개 학습률 × 시드 0~2의 min(ℓ, ℓ0). 빠진 런은 NaN."""
    V = np.full((len(GRID), len(SEEDS)), np.nan)
    for i, lr in enumerate(GRID):
        for j, s in enumerate(SEEDS):
            r = ix.get((d, bias, qk, lr, s))
            if r is not None:
                V[i, j] = value(r)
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


def cmd_gate(_):
    """P1 통과: QK-norm 없음에서 어떤 학습률이 발산하거나 최대 attention logit이 1e3을 넘고,
    같은 학습률·같은 bias 수준에서 QK-norm 있음은 발산하지 않는다."""
    ix = index([r for r in load() if is_main(r)])
    rows, passed = [], []
    for bias in (True, False):
        for lr in (1e-2, 3e-2, 1e-1, 3e-1):
            off, on = ix.get((256, bias, False, lr, 0)), ix.get((256, bias, True, lr, 0))
            if off is None or on is None:
                rows.append({"bias": bias, "lr": lr, "missing": True})
                continue
            unstable = off["diverged"] or (off["max_att_logit"] or 0) > 1e3
            ok = unstable and not on["diverged"]
            rows.append({"bias": bias, "lr": lr,
                         "qk_off": {"div": off["div_kind"], "att": off["max_att_logit"], "val": off["val_loss"]},
                         "qk_on": {"div": on["div_kind"], "att": on["max_att_logit"], "val": on["val_loss"]},
                         "pass": ok})
            if ok:
                passed.append((bias, lr))
            say(f"bias={'on ' if bias else 'off'} lr={lr:<5}: QK없음 발산 {off['div_kind']}, 최대 logit "
                f"{off['max_att_logit']:.3g}, val {off['val_loss']} | QK있음 발산 {on['div_kind']}, 최대 logit "
                f"{on['max_att_logit']:.3g}, val {on['val_loss']} → {'충족' if ok else '-'}")
    missing = sum(1 for r in rows if r.get("missing"))
    verdict = "통과" if passed else ("결과 부족" if missing else "불통")
    say(f"\nP1 관문: {verdict} (충족한 (bias, lr): {passed}, 빠진 칸 {missing})")
    OUT.update({"rows": rows, "verdict": verdict, "passed": passed})


def cmd_p2(_):
    """P2 통과: (a) 칸별 발산 여부가 같다 (b) 수렴한 런의 최종 검증 loss 차이 평균 절댓값 ≤ 0.02
    (c) bias 효과(없음 − 있음)의 부호가 같다."""
    recs = load()
    i16 = index([r for r in recs if is_main(r, "fp16")])
    i32 = index([r for r in recs if is_main(r, "fp32")])
    rows, agree, diffs, signs = [], True, [], []
    for lr in (3e-3, 3e-2, 1e-1):
        eff = {}
        for bias in (True, False):
            k = (256, bias, False, lr, 0)
            a, b = i16.get(k), i32.get(k)
            if a is None or b is None:
                rows.append({"lr": lr, "bias": bias, "missing": True})
                continue
            agree &= a["diverged"] == b["diverged"]
            if not a["diverged"] and not b["diverged"]:
                diffs.append(abs(a["val_loss"] - b["val_loss"]))
            eff[bias] = (value(a), value(b))
            rows.append({"lr": lr, "bias": bias, "fp16": [a["div_kind"], a["val_loss"]],
                         "fp32": [b["div_kind"], b["val_loss"]], "skip_frac16": a["skip_frac"]})
            say(f"lr={lr:<5} bias={'on ' if bias else 'off'}: fp16 {a['div_kind']} {a['val_loss']} | "
                f"fp32 {b['div_kind']} {b['val_loss']} | fp16 건너뜀 {a['skip_frac']:.3%}")
        if len(eff) == 2:
            s16 = np.sign(eff[False][0] - eff[True][0])
            s32 = np.sign(eff[False][1] - eff[True][1])
            signs.append(bool(s16 == s32))
    mean_diff = float(np.mean(diffs)) if diffs else None
    res = {"a_div_agree": agree, "b_mean_absdiff": mean_diff, "b_ok": mean_diff is not None and mean_diff <= 0.02,
           "c_sign_agree": all(signs) if signs else None, "rows": rows}
    say(f"\nP2: (a) 발산 일치 {agree} (b) 평균 |차이| {mean_diff} (c) 부호 일치 {signs}")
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
                verdict = ("실질적 차이 없음" if -Q4_MARGIN <= c[0] and c[1] <= Q4_MARGIN else
                           ("bias 없음이 낮음" if c[1] < 0 else ("bias 없음이 높음" if c[0] > 0 else "판정 보류")))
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
        if "Q2_interaction" in w:
            say(f"  Q2 상호작용: {fmt_ci(w['Q2_interaction']['est'], w['Q2_interaction']['ci'])}")
        for q in ("off", "on"):
            k = f"Q4_best_qk_{q}"
            if k in w:
                say(f"  Q4 (QK {q}) 최적 loss 차이: {fmt_ci(w[k]['est'], w[k]['ci'])} → {w[k]['verdict']}")

    # Q3: 크기 경향
    dbs = [(d, res["widths"][d]["Q1_dB_qk_off"]) for d in WIDTHS if d in res["widths"] and "Q1_dB_qk_off" in res["widths"][d]]
    if len(dbs) == 3:
        e = [x["est"] for _, x in dbs]
        mono = (e[0] < 0 and e[1] < e[0] and e[2] < e[1]) or (e[0] > 0 and e[1] > e[0] and e[2] > e[1])
        last = dbs[-1][1]["ci"]
        res["Q3"] = {"dB": e, "monotone": mono, "largest_excludes_0": not (last[0] <= 0 <= last[1]),
                     "trend": mono and not (last[0] <= 0 <= last[1])}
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
                        expl[lr] = {"att_max": float(np.nanmax([r["max_att_logit"] or np.nan for r in rr])),
                                    "resid_max": float(np.nanmax([r["max_resid"] or np.nan for r in rr])),
                                    "sink_frac_end": float(np.nanmean([np.mean(r["final_snapshot"]["sink_frac"]) for r in rr])),
                                    "n_div": sum(r["diverged"] for r in rr), "n": len(rr),
                                    "flags": sum(r["precision_flag"] for r in rr)}
                name = f"d={d},qk={'on' if q else 'off'},bias={'on' if b else 'off'}"
                res["cells"][name] = {"usable_lrs": usable, "spikes_per1k": sp, "explore": expl,
                                      "seed_mean": m.tolist()}
                say(f"  {name}: 쓸 만한 lr {usable} 손실 튐/1k {({k: round(v, 2) for k, v in sp.items()})}")
                say("     lr별 최대 att logit " + " ".join(f"{lr:g}:{v['att_max']:.3g}" for lr, v in expl.items()))
    OUT.update(res)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    for name, f in (("noise", cmd_noise), ("gate", cmd_gate), ("p2", cmd_p2), ("main", cmd_main)):
        p = sub.add_parser(name)
        p.set_defaults(f=f, name=name)
        if name == "noise":
            p.add_argument("--pair", default="p0noise_c,p0noise_d", help="비교할 두 결과 태그")
    a = ap.parse_args()
    a.f(a)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"analysis_{a.name}.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str),
                                                 encoding="utf-8")


if __name__ == "__main__":
    main()
