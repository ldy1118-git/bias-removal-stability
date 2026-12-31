"""가짜 결과로 분석·그림 코드를 시험한다(본 실험 결과를 읽지 않는다). 2026-12-26, 결과 전.

    python -I -X utf8 code/lm/sim/fake_results.py <빈 폴더>

<빈 폴더>에 train.py와 같은 모양의 가짜 기록(results_fake_g0_s0.jsonl)과 곡선(curves/*.npz)을 만들고,
analyze_lm.py의 gate(fp16·fp32)와 main을 그 폴더에서 돌린 뒤 figures_lm.py all --note "가짜 자료"를 부른다.
값은 손으로 정한 모양(학습률 2차 곡선 + 잡음, QK 없음은 높은 학습률에서 발산)일 뿐 아무 결과도 뜻하지 않는다.
폭 768은 QK-norm 있음 칸을 일부러 비워 '미완료' 처리를 본다.
2026-12-31(결과 전): 곡선에 step별 훈련 loss(ce)를 넣고, 엄격한 실패 기준 재판정을 시험하는 런을 손으로 만든다.
폭 256 QK 없음 bias 있음 시드 1의 lr 1e-3은 높이 1.5·1,200 step 솟음(높이 1.0 기준만 걸림), lr 3e-3은 높이 2.5·700 step
솟음(500 step 기준만 걸림), 폭 256 QK 있음 bias 없음 시드 1의 lr 1e-2는 주 기준 회복 실패(정체 3.0에서 5.5로 올라
step 2039부터 세어 step 3038에서 멈춤). 손실 튐 횟수는 모델마다 다르게 두고, 관측 step이 없는 모델도 하나 둔다.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LM = HERE.parent
sys.path.insert(0, str(LM))
from common import BATCH, GRID, LAYERS, MAIN_CFG, MAIN_LOGITS, SEQ, STEPS, WIDTHS  # noqa: E402


def rec(d, bias, qk, lr, seed, prec, rng, out):
    x = np.log10(lr) + 2.5
    base = 3.3 + 0.25 * (6 - np.log2(d)) * 0.1 + 0.12 * x * x + (0.01 if bias else 0)
    val = float(base + rng.normal(0, 0.01))
    l0 = 10.83
    div = None
    if not qk and lr >= (1e-1 if bias else 3e-1):
        div = "numeric"
    if not qk and lr == 3e-2 and seed == 2 and not bias:
        div = "stagnation"
    main = prec == "fp32"
    rec_run = main and d == 256 and qk and not bias and lr == 1e-2 and seed == 1
    if rec_run:
        div = "recovery"
    div_step = 3038 if div == "recovery" else (3000 if div else None)
    # step별 훈련 loss(ce)
    t = np.arange(STEPS, dtype=np.float64)
    if div == "recovery":       # 600 step부터 정확히 3.0, 2000 step부터 5.5(주 기준: step 2039부터 세어 3038에서 멈춤)
        ce = 3.0 + 7.83 * np.exp(-t[:div_step + 1] / 100)
        ce[600:2000] = 3.0
        ce[2000:] = 5.5
    elif div == "numeric":
        ce = val + (l0 - val) * np.exp(-t[:div_step + 1] / 300) + rng.normal(0, 0.005, div_step + 1)
        ce[-10:] = np.nan
    elif div == "stagnation":
        ce = 7.7 + (l0 - 7.7) * np.exp(-t / 300) + rng.normal(0, 0.005, STEPS)
    else:
        ce = val + (l0 - val) * np.exp(-t / 300) + rng.normal(0, 0.005, STEPS)
        if main and d == 256 and not qk and bias and seed == 1 and lr == 1e-3:
            ce[2000:3200] += 1.5
        if main and d == 256 and not qk and bias and seed == 1 and lr == 3e-3:
            ce[2000:2700] += 2.5
    # 손실 튐: 모델마다 다른 횟수. 폭 512 QK 없음 bias 있음 lr 3e-1 시드 0은 관측 step 없음
    no_obs = main and d == 512 and not qk and bias and lr == 3e-1 and seed == 0
    obs = 0 if no_obs else (len(ce) - 500 if div != "numeric" else div_step - 500)
    cnt = {1.25: int(rng.integers(0, 6)), 1.5: int(rng.integers(0, 3)), 2.0: int(rng.integers(0, 2))}
    if no_obs:
        cnt = dict.fromkeys(cnt, 0)
    spikes = {"obs_steps": obs, **{f"x{k}": c for k, c in cnt.items()},
              **{f"per1k_x{k}": (1000.0 * c / obs if obs else None) for k, c in cnt.items()}}
    steps = np.arange(0, STEPS + 1, 500)
    grow = 1e2 * (1 + 30 * lr) ** (steps / STEPS * (3 if not qk else 0.5))
    att = np.tile(grow[:, None], (1, LAYERS)) * rng.uniform(0.5, 1.0, LAYERS)
    resid = att * 20
    name = f"fake_d{d}_b{bias}_q{qk}_lr{lr:g}_s{seed}_{prec}.npz"
    (out / "curves").mkdir(exist_ok=True)
    np.savez_compressed(out / "curves" / name, ce=ce.astype(np.float32), stat_steps=steps.astype(np.int32),
                        att_logit_max=att.astype(np.float32), resid_max=resid.astype(np.float32),
                        logz_mean=np.full(len(steps), 2.0, np.float32), logit_max=np.full(len(steps), 20.0, np.float32))
    cfg = {"d": d, "layers": LAYERS, "bias": "on" if bias else "off", "qk": "on" if qk else "off", "pos": "rope",
           "lr": lr, "seed": seed, "steps": STEPS, "batch": BATCH, "T": SEQ, "precision": prec,
           "logits": MAIN_LOGITS, **MAIN_CFG}
    return {"key": f"fake|{d}|{bias}|{qk}|{lr}|{seed}|{prec}", "cfg": cfg, "l0": l0,
            "val_loss": None if div in ("numeric", "recovery") else (7.7 if div else val), "val_curve": [[STEPS, val]],
            "diverged": div is not None, "div_kind": div, "div_step": div_step,
            "val_loss_at_stop": 5.6 if div == "recovery" else None,
            "train_last500": 7.7 if div == "stagnation" else (5.5 if div == "recovery" else val),
            "unigram_entropy": 7.664, "max_att_logit": float(att.max()), "max_resid": float(resid.max()),
            "curves": f"curves/{name}", "finished": "2026-12-26 00:00:00", "code_rev": "fake",
            "spikes": spikes,
            "precision_flag": False, "fp16_range_flag": bool(resid.max() > 1e4), "max_logz_abs": 3.0,
            "final_snapshot": {"att_logit_max": att[-1].tolist(), "resid_max": resid[-1].tolist(),
                               "sink_frac": [0.3] * LAYERS},
            "train_ms_per_step_median": 400.0}


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit(f"{out}가 비어 있지 않다")
    rng = np.random.default_rng(0)
    rows = []
    for d in WIDTHS:
        for qk in (False, True):
            if d == 768 and qk:
                continue
            for bias in (True, False):
                for lr in GRID:
                    for s in (0, 1, 2):
                        rows.append(rec(d, bias, qk, lr, s, "fp32", rng, out))
    for bias in (True, False):          # fp16 관문 런(폭 256, 시드 0)
        for qk in (False, True):
            for lr in (1e-2, 3e-2, 1e-1, 3e-1):
                rows.append(rec(256, bias, qk, lr, 0, "fp16", rng, out))
    (out / "results_fake_g0_s0.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    run = ("import sys; sys.path.insert(0, sys.argv[1]); import analyze_lm as A; from pathlib import Path; "
           "A.RES = Path(sys.argv[2]); sys.argv = ['analyze_lm.py'] + sys.argv[3:]; A.main()")
    for args in (["gate", "--precision", "fp16"], ["gate", "--precision", "fp32"], ["main"]):
        p = subprocess.run([sys.executable, "-X", "utf8", "-c", run, str(LM), str(out), *args],
                           capture_output=True, text=True, encoding="utf-8")
        print(f"== analyze_lm {' '.join(args)}: 종료 코드 {p.returncode}")
        if p.returncode:
            print(p.stdout[-3000:], p.stderr[-3000:])
            sys.exit(1)
    p = subprocess.run([sys.executable, "-X", "utf8", str(LM / "figures_lm.py"), "all", "--res", str(out),
                        "--out", str(out / "fig"), "--note", "가짜 자료"], capture_output=True, text=True,
                       encoding="utf-8")
    print(f"== figures_lm all: 종료 코드 {p.returncode}\n{p.stdout}{p.stderr[-3000:]}")


if __name__ == "__main__":
    main()
