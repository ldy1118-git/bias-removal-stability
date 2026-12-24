"""언어 모델 추가 실험: 한 런 학습. 사전 설계: docs/언어모델_추가실험_사전설계.md (§4·§5).

nanoGPT(Andrej Karpathy, MIT License)의 train.py 흐름을 바탕으로 설계에 맞춰 다시 썼다.

예:
    python code/lm/train.py --d 256 --bias off --qk off --lr 0.01 --seed 0
결과:
    results_lm/results_<tag>.jsonl   한 런 한 줄(key, 설정, ℓ0, 최종 검증 loss, 발산 판정, 요약)
    results_lm/curves/<key>.npz      step별 훈련 loss·그래디언트 노름·loss scale, 검증 곡선, 탐색 기록(§5.4)과
                                     파라미터별 L2 노름(§13.3)
체크포인트는 저장하지 않는다.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
import traceback
import warnings
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAIN_COMPILE, MAIN_LOGITS, RES, code_rev, file_name, micro_for, run_key  # noqa: E402
from data import ChunkSampler, load_meta, open_tokens, train_files, val_batch, val_file  # noqa: E402
from model import GPT, GPTConfig, count_params, expected_counts, init_weights  # noqa: E402

# 발산 판정(설계 §4.4)
NAN_RUN = 10            # 순전파 loss가 NaN/Inf인 step이 이만큼 연속이면 수치적 발산
MA_WIN = 50             # 이동평균 창
RECOVER_GAP = 2.0       # 워밍업 뒤 이동평균이 그때까지의 최솟값보다 이만큼 이상 높은 상태가
RECOVER_STEPS = 1000    # 이만큼 이어지면 회복 실패
STAG_WIN = 500          # 마지막 이만큼의 평균 훈련 loss가 유니그램 엔트로피 이상이면 학습 정체
# 손실 튐(설계 §5.3)
SPIKE_WIN = 50
SPIKE_K = (1.25, 1.5, 2.0)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256, help="폭")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--bias", choices=("on", "off"), required=True)
    ap.add_argument("--qk", choices=("on", "off"), required=True)
    ap.add_argument("--pos", choices=("rope", "learned"), default="rope")
    ap.add_argument("--lr", type=float, required=True, help="최대 학습률")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=64, help="실효 배치(시퀀스 수)")
    ap.add_argument("--micro", type=int, default=0,
                    help="마이크로 배치. 0이면 common.MICRO의 정밀도·크기별 값(표에 없거나 배치보다 크면 배치)")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--wd", type=float, default=1e-4, help="독립 weight decay. PyTorch에는 wd/lr로 넘긴다")
    ap.add_argument("--zloss", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--logits", choices=("fp32", "fp16"), default=MAIN_LOGITS, help="출력층 계산 정밀도(fp16 학습일 때)")
    ap.add_argument("--compile", choices=("none", "loss", "full"), default=MAIN_COMPILE,
                    help="torch.compile: loss는 loss 계산만, full은 학습용 순전파와 loss. 평가·탐색 기록은 항상 eager")
    ap.add_argument("--train-files", type=int, default=4)
    ap.add_argument("--eval-seqs", type=int, default=8192, help="최종 검증 덩어리 수(8192×512 = 약 420만 토큰)")
    ap.add_argument("--curve-seqs", type=int, default=1024, help="곡선용 검증 덩어리 수(약 52만 토큰)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--stats-every", type=int, default=250)
    ap.add_argument("--stats-seqs", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--tag", default="manual", help="결과 파일 이름(results_<tag>.jsonl)")
    ap.add_argument("--out", default=str(RES))
    ap.add_argument("--no-save", action="store_true", help="결과를 쓰지 않는다(점검용)")
    return ap.parse_args(argv)


def key_of(a) -> str:
    return run_key(a.d, a.bias == "on", a.qk == "on", a.lr, a.seed, layers=a.layers, steps=a.steps,
                   batch=a.batch, seq=a.T, precision=a.precision, pos=a.pos, logits=a.logits)


def micro_of(a) -> int:
    m = a.micro or micro_for(a.d, a.precision, a.batch)
    if a.batch % m:
        raise ValueError(f"배치 {a.batch}가 마이크로 배치 {m}로 나눠지지 않는다")
    return m


# ----------------------------------------------------------------------------
# 구성 요소 (check_p0.py에서도 쓴다)
# ----------------------------------------------------------------------------
def lr_at(step: int, a) -> float:
    """선형 워밍업 뒤 코사인 감쇠, 최저 lr_min (설계 §4.1)."""
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup - 1))
    return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1.0 + math.cos(math.pi * p))


def build_model(a, dev) -> GPT:
    cfg = GPTConfig(block_size=a.T, n_layer=a.layers, n_embd=a.d, bias=a.bias == "on",
                    qk_norm=a.qk == "on", pos=a.pos)
    model = GPT(cfg)
    init_weights(model, a.seed)
    model.logits_fp32 = a.precision == "fp32" or a.logits == "fp32"
    return model.to(dev)


def make_optimizer(model, a):
    """독립 weight decay: PyTorch AdamW는 매 step p ← p·(1 − lr_t·wd)이므로 wd = 1e-4/η_max로 두면
    빼는 비율이 (lr_t/η_max)·1e-4가 된다. 2차원 가중치에만 걸고 bias·LayerNorm γ·β에는 걸지 않는다."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": a.wd / a.lr}, {"params": other, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), eps=1e-8)


def amp_factory(a):
    if a.precision == "fp16":
        return lambda: torch.autocast("cuda", dtype=torch.float16)
    return nullcontext


def lm_loss(logits, y, zcoef: float):
    """cross entropy와 z-loss(zcoef·log²Z)를 fp32로 계산한다. 둘 다 토큰 평균."""
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    ce = (lse - lf.gather(-1, y.unsqueeze(-1)).squeeze(-1)).mean()
    return ce, zcoef * lse.pow(2).mean()


def make_fns(model, a):
    """학습용 순전파와 loss 함수. compile을 켜도 파라미터는 model과 같다."""
    fwd, loss_fn = model, lm_loss
    if a.compile in ("loss", "full"):
        loss_fn = torch.compile(lm_loss, dynamic=False)
    if a.compile == "full":
        fwd = torch.compile(model, dynamic=False)
    return fwd, loss_fn


def train_step(model, opt, scaler, sampler, a, micro: int, amp, dev, fns=None):
    """한 step(그래디언트 누적 포함). 반환: (훈련 CE, 클리핑 전 그래디언트 노름, 이 step의 loss scale, 건너뜀 여부)"""
    fwd, loss_fn = fns or (model, lm_loss)
    n_micro = a.batch // micro
    ce_acc = torch.zeros((), device=dev)
    for _ in range(n_micro):
        xy = sampler.next(micro).to(dev, non_blocking=True)
        with amp():
            logits = fwd(xy[:, :-1])
        ce, z = loss_fn(logits, xy[:, 1:], a.zloss)
        scaler.scale((ce + z) / n_micro).backward()
        ce_acc += ce.detach() / n_micro
        del logits, ce, z
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
    scale0 = scaler.get_scale()
    scaler.step(opt)          # fp16에서 그래디언트에 Inf/NaN이 있으면 이 step은 건너뛴다
    scaler.update()
    opt.zero_grad(set_to_none=True)
    skipped = scaler.get_scale() < scale0
    return ce_acc.item(), gn.item(), scale0, skipped


@torch.no_grad()
def evaluate(model, val, n_seqs: int, bs: int, T: int, dev, amp) -> float:
    """검증 파일 앞 n_seqs개 덩어리의 평균 CE(z-loss 제외)."""
    tot, n = 0.0, 0
    for s in range(0, n_seqs, bs):
        b = min(bs, n_seqs - s)
        xy = val_batch(val, s, b, T).to(dev)
        with amp():
            logits = model(xy[:, :-1])
        lf = logits.float()
        ce = torch.logsumexp(lf, -1) - lf.gather(-1, xy[:, 1:, None]).squeeze(-1)
        tot += ce.double().sum().item()
        n += ce.numel()
        del logits, lf, ce
    return tot / n


@torch.no_grad()
def snapshot(model, xy, amp):
    """탐색 기록(설계 §5.4): 층별 attention logit·첫 토큰 attention·잔차 활성값, 출력 logit(E2).
    no_grad이고 난수를 쓰지 않는다."""
    rows: list = []
    with amp():
        logits = model(xy[:, :-1], stats=rows)
    lf = logits.float()
    lse = torch.logsumexp(lf, -1)
    out = {"logz_mean": lse.mean().item(), "logz_absmax": lse.abs().max().item(),
           "logit_max": lf.max().item(), "logit_min": lf.min().item()}
    return rows, out


@torch.no_grad()
def param_norms(model) -> np.ndarray:
    """파라미터마다 L2 노름(fp32, named_parameters 순서). 탐색 기록용(설계 §13.3)이고 학습에는 쓰지 않는다.
    난수를 쓰지 않고 파라미터를 바꾸지 않는다. 장치 동기화는 마지막 .cpu() 한 번이다."""
    return torch.stack([torch.linalg.vector_norm(p.detach(), dtype=torch.float32)
                        for _, p in model.named_parameters()]).cpu().numpy()


def spike_counts(ce, warmup: int) -> dict:
    """워밍업 뒤, 훈련 loss가 직전 50 step 중앙값의 k배를 넘은 횟수(설계 §5.3)."""
    a = np.asarray(ce, dtype=np.float64)
    t0 = max(warmup, SPIKE_WIN)
    out = {"obs_steps": 0}
    if len(a) <= t0:
        for k in SPIKE_K:
            out[f"x{k}"], out[f"per1k_x{k}"] = 0, None
        return out
    win = np.lib.stride_tricks.sliding_window_view(a[:-1], SPIKE_WIN)   # win[i] = a[i:i+W] (t = i+W의 직전 창)
    prev = np.where(np.isfinite(win[t0 - SPIKE_WIN:]), win[t0 - SPIKE_WIN:], np.nan)
    cur = a[t0:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # 창 전체가 NaN인 경우
        med = np.nanmedian(prev, axis=1)
    ok = np.isfinite(cur) & np.isfinite(med)
    out["obs_steps"] = int(ok.sum())
    for k in SPIKE_K:
        c = int(((cur > k * med) & ok).sum())
        out[f"x{k}"] = c
        out[f"per1k_x{k}"] = 1000.0 * c / out["obs_steps"] if out["obs_steps"] else None
    return out


def _finite_max(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return max(xs) if xs else None


# ----------------------------------------------------------------------------
# 한 런
# ----------------------------------------------------------------------------
def run(a, key: str, dev: str) -> dict:
    t_start = time.time()
    torch.manual_seed(a.seed)                      # 학습 중 난수를 쓰는 곳은 없다(dropout 0). 혹시 몰라 고정.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False   # fp16 GEMM 누적은 fp32
    torch.cuda.reset_peak_memory_stats()
    meta = load_meta()
    H = meta.get("unigram_entropy")
    if H is None and not a.no_save:      # 없으면 학습 정체 판정(§4.4)이 꺼진다
        raise RuntimeError("meta.json에 유니그램 엔트로피가 없다(prep_data.py를 먼저 돌린다)")
    micro = micro_of(a)
    rev = code_rev()

    model = build_model(a, dev)
    pc = count_params(model)
    exp_total, exp_bias = expected_counts(model.cfg)
    if (pc["n_params"], pc["n_bias_params"]) != (exp_total, exp_bias):
        raise RuntimeError(f"파라미터 수가 계산과 다르다: {pc} 대 ({exp_total}, {exp_bias})")
    if a.bias == "off" and any(n.endswith(".bias") for n, _ in model.named_parameters()):
        raise RuntimeError("bias 없음 모델에 bias·β 파라미터가 있다")
    pn_names = [n for n, _ in model.named_parameters()]    # param_norms와 같은 순서. compile한 fwd가 아니라 model에서 읽는다
    opt = make_optimizer(model, a)
    scaler = torch.cuda.amp.GradScaler(enabled=a.precision == "fp16")
    amp = amp_factory(a)
    fns = make_fns(model, a)

    sampler = ChunkSampler(train_files(a.train_files), a.T, a.seed)
    if a.steps * a.batch > sampler.n:
        raise RuntimeError(f"필요한 덩어리 {a.steps * a.batch}개 > 학습 파일의 덩어리 {sampler.n}개")
    val = open_tokens(val_file())
    if (a.eval_seqs * a.T + 1) > len(val):
        raise RuntimeError("검증 파일이 짧다")
    stat_xy = val_batch(val, 0, a.stats_seqs, a.T).to(dev)

    print(f"[start] {key} | 파라미터 {pc['n_params']:,} (bias 묶음 {pc['n_bias_params']:,}) | micro {micro} "
          f"| 덩어리 {sampler.n:,} 중 {a.steps * a.batch:,} 사용 | 유니그램 엔트로피 {H}", flush=True)

    t_eval = time.time()
    l0 = evaluate(model, val, a.eval_seqs, micro, a.T, dev, amp)
    t_eval = time.time() - t_eval
    print(f"[l0] {l0:.4f}", flush=True)

    ce_h, gn_h, sc_h, sk_h, dt_h = [], [], [], [], []
    snaps, curve, pn_h = [], [], []
    win = deque(maxlen=MA_WIN)
    min_ma, bad, nan_run = math.inf, 0, 0
    div_kind = div_step = None
    t_train = 0.0
    for step in range(a.steps):
        if step % a.stats_every == 0:
            snaps.append((step, *snapshot(model, stat_xy, amp)))
            pn_h.append(param_norms(model))
        if step > 0 and step % a.eval_every == 0:
            te = time.time()
            curve.append((step, evaluate(model, val, a.curve_seqs, micro, a.T, dev, amp)))
            t_eval += time.time() - te
        lr_t = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr_t
        t0 = time.time()
        ce, gn, sc, sk = train_step(model, opt, scaler, sampler, a, micro, amp, dev, fns)
        dt = time.time() - t0
        t_train += dt
        ce_h.append(ce), gn_h.append(gn), sc_h.append(sc), sk_h.append(sk), dt_h.append(dt)

        if not math.isfinite(ce):
            nan_run += 1
            if nan_run >= NAN_RUN:
                div_kind, div_step = "numeric", step
        else:
            nan_run = 0
            win.append(ce)
            if len(win) == MA_WIN:
                ma = sum(win) / MA_WIN
                min_ma = min(min_ma, ma)
                if step >= a.warmup and ma >= min_ma + RECOVER_GAP:
                    bad += 1
                    if bad >= RECOVER_STEPS:
                        div_kind, div_step = "recovery", step
                else:
                    bad = 0
        if step % a.log_every == 0 or div_kind:
            print(f"step {step:6d} lr {lr_t:.3e} ce {ce:.4f} gn {gn:9.3f} scale {sc:8.0f} "
                  f"{1000 * t_train / (step + 1):6.1f}ms/step", flush=True)
        if div_kind:
            print(f"[stop] {div_kind} at step {div_step}", flush=True)
            break

    steps_done = len(ce_h)
    val_loss = None
    if div_kind is None:
        te = time.time()
        val_loss = evaluate(model, val, a.eval_seqs, micro, a.T, dev, amp)
        t_eval += time.time() - te
        if not math.isfinite(val_loss):
            div_kind, div_step = "numeric", steps_done
    val_at_stop = None
    if div_kind == "recovery":      # 보조 분석(Wortsman 정의 그대로의 민감도)용. 학습 경로는 바뀌지 않는다.
        te = time.time()
        val_at_stop = evaluate(model, val, a.eval_seqs, micro, a.T, dev, amp)
        t_eval += time.time() - te
    snaps.append((steps_done, *snapshot(model, stat_xy, amp)))     # 마지막(또는 중단 시점) 상태
    pn_h.append(param_norms(model))
    tail = [c for c in ce_h[-STAG_WIN:] if math.isfinite(c)]
    last500 = float(np.mean(tail)) if tail else None
    if div_kind is None and H is not None and (last500 is None or last500 >= H):
        div_kind, div_step = "stagnation", steps_done

    n_skip = int(sum(sk_h))
    skip_frac = n_skip / max(1, steps_done)
    L = a.layers

    def per_layer(name):
        return np.array([[r[name] for r in rows] for _, rows, _ in snaps], dtype=np.float32).reshape(len(snaps), L)

    def outv(name):
        return np.array([o[name] for _, _, o in snaps], dtype=np.float32)

    att = per_layer("att_logit_max")
    resid = per_layer("resid_max")
    rec = {
        "key": key,
        "cfg": {k: getattr(a, k) for k in ("d", "layers", "bias", "qk", "pos", "lr", "seed", "steps", "warmup",
                                            "lr_min", "batch", "T", "wd", "zloss", "clip", "precision", "logits",
                                            "compile", "train_files", "eval_seqs", "curve_seqs")},
        "micro": micro,
        "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        **pc,
        "l0": l0, "val_loss": val_loss, "val_curve": curve,
        "diverged": div_kind is not None, "div_kind": div_kind, "div_step": div_step,
        "val_loss_at_stop": val_at_stop,
        "steps_done": steps_done, "train_last500": last500, "unigram_entropy": H,
        "n_skipped": n_skip, "skip_frac": skip_frac, "precision_flag": skip_frac > 0.01,
        "min_scale": float(min(sc_h)) if (sc_h and a.precision == "fp16") else None,
        "spikes": spike_counts(ce_h, a.warmup),
        "max_att_logit": _finite_max(att.ravel().tolist()),
        "att_nonfinite": int((~np.isfinite(att)).sum()),     # 탐색 기록에서 NaN·Inf가 된 (시점, 층) 수
        "max_resid": _finite_max(resid.ravel().tolist()),
        "fp16_range_flag": bool((resid > 1e4).any()),
        "max_logz_abs": _finite_max(outv("logz_absmax").tolist()),
        "final_snapshot": {"att_logit_max": att[-1].tolist(), "resid_max": resid[-1].tolist(),
                           "sink_frac": per_layer("sink_frac")[-1].tolist(), **snaps[-1][2]},
        "train_ms_per_step": 1000 * t_train / max(1, steps_done), "eval_s": t_eval,
        # 중앙값: compile이 걸리는 첫 step과 양보 모드의 일시정지에 흔들리지 않는 속도
        "train_ms_per_step_median": 1000 * float(np.median(dt_h[1:])) if len(dt_h) > 1 else None,
        "time_s": time.time() - t_start, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
        "data_pos": sampler.pos, "code_rev": rev,
        "curves": f"curves/{file_name(key)}__{a.tag}.npz",     # 같은 key를 다시 돌려도 덮어쓰지 않게 태그를 붙인다
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not a.no_save:
        out = Path(a.out)
        (out / "curves").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / rec["curves"],
            ce=np.array(ce_h, np.float32), gn=np.array(gn_h, np.float32), scale=np.array(sc_h, np.float32),
            skipped=np.array(sk_h, bool), stat_steps=np.array([s for s, _, _ in snaps], np.int32),
            att_logit_max=att, att_logit_absmax=per_layer("att_logit_absmax"), sink_frac=per_layer("sink_frac"),
            first_attn_mean=per_layer("first_attn_mean"), resid_max=resid, resid_median=per_layer("resid_median"),
            logz_mean=outv("logz_mean"), logz_absmax=outv("logz_absmax"), logit_max=outv("logit_max"),
            logit_min=outv("logit_min"),
            val_steps=np.array([s for s, _ in curve], np.int32), val_loss=np.array([v for _, v in curve], np.float64),
            # 파라미터별 L2 노름 [시점, 파라미터]. 시점은 stat_steps와 같다
            pnorm=np.stack(pn_h).astype(np.float32), pnorm_names=np.array(pn_names, dtype=np.str_))
        with open(out / f"results_{a.tag}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[done] {key} | l0 {l0:.4f} val {val_loss} | 발산 {div_kind} | 건너뜀 {n_skip} | "
          f"{rec['train_ms_per_step']:.1f}ms/step | 최대 메모리 {rec['peak_mem_gb']:.1f}GB | {rec['time_s']:.0f}s", flush=True)
    return rec


def main(argv=None):
    a = parse(argv)
    key = key_of(a)
    try:
        run(a, key, "cuda")
    except Exception as e:
        if not a.no_save:
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / f"results_{a.tag}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "error": repr(e), "traceback": traceback.format_exc(),
                                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
        raise


if __name__ == "__main__":
    main()
