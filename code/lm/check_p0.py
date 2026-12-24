"""P0 코드 점검(설계 §6 P0). GPU 1장. 데이터를 먼저 준비해야 한다(prep_data.py).

    python code/lm/check_p0.py checks     # P0-1 짝 출력 일치, P0-2 파라미터, P0-3 탐색 기록 영향, 계산 확인
    python code/lm/check_p0.py bench      # P0-6 크기별 속도·메모리(마이크로 배치, 출력층 정밀도)
P0-4(재실행 잡음)는 train.py를 같은 설정으로 두 번 돌린다:
    python code/lm/train.py --d 256 --bias on --qk off --lr 0.003 --steps 2000 --tag p0noise_a   (그리고 _b)
P0-5(데이터 헤더·유니그램 엔트로피)는 prep_data.py가 한다.
결과는 results_lm/p0_checks.json, results_lm/p0_bench.json에도 쓴다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as tr  # noqa: E402
from common import RES, WIDTHS  # noqa: E402
from data import ChunkSampler, open_tokens, train_files, val_batch, val_file  # noqa: E402
from model import apply_rope, count_params, expected_counts, rope_tables  # noqa: E402

DEV = "cuda"
REPORT: dict = {}


def args_of(**kw):
    base = dict(d=256, bias="on", qk="off", lr=1e-3, seed=0)
    base.update(kw)
    argv = []
    for k, v in base.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return tr.parse(argv)


def ok(name, cond, detail=""):
    REPORT[name] = {"ok": bool(cond), "detail": detail}
    print(f"[{'통과' if cond else '실패'}] {name} {detail}", flush=True)
    return cond


# ----------------------------------------------------------------------------
def check_pairs():
    """P0-1: 같은 시드의 bias 있음/없음 모델은 step 0에서 같은 함수(fp32, logit 최대 차이 1e-5 이하)."""
    val = open_tokens(val_file())
    xy = val_batch(val, 0, 8, 512).to(DEV)
    for qk in ("off", "on"):
        ms = {b: tr.build_model(args_of(bias=b, qk=qk, precision="fp32"), DEV) for b in ("on", "off")}
        with torch.no_grad():
            out = {b: ms[b](xy[:, :-1]) for b in ms}
        diff = (out["on"] - out["off"]).abs().max().item()
        ok(f"P0-1 짝 출력 일치 fp32 (qk={qk})", diff <= 1e-5, f"최대 차이 {diff:.2e}")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            d16 = (ms["on"](xy[:, :-1]) - ms["off"](xy[:, :-1])).abs().max().item()
        print(f"      (참고) fp16 autocast 최대 차이 {d16:.2e}")
        son, soff = ms["on"].state_dict(), ms["off"].state_dict()
        same = all(torch.equal(son[k], soff[k]) for k in soff)
        zero = all(son[k].abs().max().item() == 0 for k in son if k not in soff)
        ok(f"P0-1 공유 가중치 동일·bias 0 (qk={qk})", same and zero, f"공유 {len(soff)}개, bias 묶음 {len(son) - len(soff)}개")
    a = {q: tr.build_model(args_of(bias="off", qk=q, precision="fp32"), DEV).state_dict() for q in ("off", "on")}
    shared = [k for k in a["off"] if k in a["on"]]
    ok("P0-1 QK-norm 있음/없음 공유 가중치 동일", all(torch.equal(a["off"][k], a["on"][k]) for k in shared)
       and len(shared) == len(a["off"]), f"{len(shared)}개")
    s1 = tr.build_model(args_of(bias="off", seed=1, precision="fp32"), DEV).state_dict()
    ok("P0-1 시드가 다르면 가중치가 다름", not torch.equal(s1["blocks.0.attn.qkv.weight"], a["off"]["blocks.0.attn.qkv.weight"]))
    p = tr.build_model(args_of(bias="off", pos="learned", precision="fp32"), DEV).state_dict()
    ok("S1 학습 위치 임베딩 모델도 나머지 가중치 동일", all(torch.equal(p[k], a["off"][k]) for k in a["off"]))


def check_params():
    """P0-2: bias 없음 모델에 bias·β가 없는지, 파라미터 수가 계산과 맞는지. 크기별 표."""
    rows = []
    good = True
    for d in WIDTHS:
        for qk in ("off", "on"):
            for b in ("on", "off"):
                m = tr.build_model(args_of(d=d, bias=b, qk=qk), "cpu")
                pc = count_params(m)
                et, eb = expected_counts(m.cfg)
                names_ok = b == "on" or not any(n.endswith(".bias") for n, _ in m.named_parameters())
                good &= pc["n_params"] == et and pc["n_bias_params"] == eb and names_ok
                rows.append({"d": d, "qk": qk, "bias": b, **pc})
                print(f"      d={d} qk={qk} bias={b}: 전체 {pc['n_params']:,} / 임베딩 제외 {pc['n_nonemb_params']:,} "
                      f"/ bias 묶음 {pc['n_bias_params']:,}")
                del m
    ok("P0-2 파라미터 이름·수", good)
    REPORT["param_table"] = rows


def check_snapshot_invariance():
    """P0-3: 탐색 기록 전후로 난수 상태·파라미터가 바뀌지 않고, 기록을 끼워도 학습 경로가 같은지."""
    a = args_of(bias="on", qk="off", lr=3e-3, steps=10000)
    m = tr.build_model(a, DEV)
    amp = tr.amp_factory(a)
    xy = val_batch(open_tokens(val_file()), 0, 8, 512).to(DEV)
    cpu0, cuda0 = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    p0 = [p.detach().clone() for p in m.parameters()]
    tr.snapshot(m, xy, amp)
    same_rng = torch.equal(cpu0, torch.get_rng_state()) and torch.equal(cuda0, torch.cuda.get_rng_state())
    same_p = all(torch.equal(x, p) for x, p in zip(p0, m.parameters()))
    ok("P0-3 탐색 기록이 난수 상태·파라미터를 바꾸지 않음", same_rng and same_p)

    def run20(with_snap):
        mm = tr.build_model(a, DEV)
        opt = tr.make_optimizer(mm, a)
        sc = torch.cuda.amp.GradScaler()
        smp = ChunkSampler(train_files(a.train_files), a.T, a.seed)
        ces = []
        for s in range(20):
            if with_snap and s % 5 == 0:
                tr.snapshot(mm, xy, amp)
            for g in opt.param_groups:
                g["lr"] = tr.lr_at(s, a)
            ces.append(tr.train_step(mm, opt, sc, smp, a, tr.micro_of(a), amp, DEV)[0])
        return np.array(ces)
    c1, c2, c3 = run20(True), run20(False), run20(False)
    d12, d23 = float(np.abs(c1 - c2).max()), float(np.abs(c2 - c3).max())
    ok("P0-3 기록을 끼운 학습과 안 끼운 학습의 차이가 재실행 차이 수준", d12 <= max(d23 * 10, 1e-6) or d12 < 1e-4,
       f"기록 유무 차이 {d12:.2e}, 같은 설정 재실행 차이 {d23:.2e} (20 step 훈련 loss)")


def check_math():
    """attention·RoPE·초기화·학습률 일정·데이터 확인."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 128, 64, device=DEV) for _ in range(3))
    ref = torch.softmax((q @ k.transpose(-2, -1)) / 8.0 + torch.full((128, 128), float("-inf"), device=DEV).triu(1), -1) @ v
    d = (F.scaled_dot_product_attention(q, k, v, is_causal=True) - ref).abs().max().item()
    ok("SDPA(인과) = 직접 계산 (fp32)", d < 1e-4, f"최대 차이 {d:.2e}")
    d16 = (F.scaled_dot_product_attention(q.half(), k.half(), v.half(), is_causal=True).float() - ref).abs().max().item()
    print(f"      (참고) SDPA fp16 최대 차이 {d16:.2e}")

    cos, sin = rope_tables(512, 64, 10000.0)
    cos, sin = cos.to(DEV), sin.to(DEV)
    x = torch.randn(1, 1, 512, 64, device=DEV)
    y = torch.randn(1, 1, 512, 64, device=DEV)
    qq = apply_rope(x.expand(1, 1, 512, 64).clone() * 0 + x[:, :, :1], cos, sin)   # 같은 벡터를 모든 위치에
    kk = apply_rope(y.expand(1, 1, 512, 64).clone() * 0 + y[:, :, :1], cos, sin)
    dots = (qq[0, 0] @ kk[0, 0].T)
    rel = [dots.diagonal(o) for o in (0, 5, 100)]
    spread = max((r.max() - r.min()).item() for r in rel)
    ok("RoPE 내적이 상대 위치에만 의존", spread < 1e-3, f"같은 거리 내적의 최대 폭 {spread:.2e}")

    m = tr.build_model(args_of(d=768), "cpu")
    ratios = []
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight
            ratios.append(w.std().item() * math.sqrt(mod.in_features))
            assert w.abs().max().item() <= 2.0 / 0.87962566103423978 / math.sqrt(mod.in_features) + 1e-6
    e = m.wte.weight.std().item() * math.sqrt(768)
    ok("초기화 표준편차 = 1/sqrt(fan_in) (선형층), 1/sqrt(d) (임베딩)",
       all(0.98 < r < 1.02 for r in ratios) and 0.98 < e < 1.02,
       f"선형층 비율 {min(ratios):.3f}~{max(ratios):.3f}, 임베딩 {e:.3f}")

    a = args_of(lr=1e-2)
    lrs = {s: tr.lr_at(s, a) for s in (0, 499, 500, 5000, 9999)}
    ok("학습률 일정(워밍업 500 → 코사인 → 1e-5)", abs(lrs[499] - 1e-2) < 1e-12 and abs(lrs[9999] - 1e-5) < 1e-12
       and abs(lrs[0] - 1e-2 / 500) < 1e-12, str({k: f"{v:.3e}" for k, v in lrs.items()}))

    s0a, s0b, s1 = (ChunkSampler(train_files(4), 512, s) for s in (0, 0, 1))
    ba, bb, bc = s0a.next(64), s0b.next(64), s1.next(64)
    idx = int(s0a.perm[0])
    fi = int(np.searchsorted(s0a.offsets, idx, side="right") - 1)
    st = (idx - int(s0a.offsets[fi])) * 512
    direct = torch.from_numpy(np.asarray(open_tokens(train_files(4)[fi])[st:st + 513]).astype(np.int64))
    ok("데이터 순서: 같은 시드 같음, 다른 시드 다름, 파일에서 직접 읽은 값과 같음",
       torch.equal(ba, bb) and not torch.equal(ba, bc) and torch.equal(ba[0], direct)
       and len(np.unique(s0a.perm)) == s0a.n, f"덩어리 {s0a.n:,}개")
    REPORT["train_chunks"] = s0a.n


def cmd_checks(_):
    t0 = time.time()
    check_math()
    check_params()
    check_pairs()
    check_snapshot_invariance()
    RES.mkdir(parents=True, exist_ok=True)
    REPORT["gpu"] = torch.cuda.get_device_name()
    REPORT["torch"] = torch.__version__
    REPORT["time_s"] = time.time() - t0
    (RES / "p0_checks.json").write_text(json.dumps(REPORT, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [k for k, v in REPORT.items() if isinstance(v, dict) and "ok" in v and not v["ok"]]
    print(f"\n점검 {sum(1 for v in REPORT.values() if isinstance(v, dict) and 'ok' in v)}개 중 실패 {len(bad)}개 {bad}")


# ----------------------------------------------------------------------------
def bench_one(d, micro, logits, compile_mode="none", qk="off", steps=12, warm=3):
    """속도·메모리. 첫 3 step(컴파일 포함)은 빼고 잰다. ce·gn은 같은 시드·데이터의 첫 step 값(모드 사이 비교용)."""
    a = args_of(d=d, bias="on", qk=qk, lr=1e-3, micro=micro, logits=logits, compile=compile_mode)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = opt = None
    try:
        m = tr.build_model(a, DEV)
        opt = tr.make_optimizer(m, a)
        sc = torch.cuda.amp.GradScaler()
        smp = ChunkSampler(train_files(a.train_files), a.T, 0)
        amp = tr.amp_factory(a)
        fns = tr.make_fns(m, a)
        tc = time.time()
        first = None
        for s in range(warm + steps):
            if s == warm:
                torch.cuda.synchronize()
                t0 = time.time()
            for g in opt.param_groups:
                g["lr"] = tr.lr_at(s, a)
            r = tr.train_step(m, opt, sc, smp, a, micro, amp, DEV, fns)
            if s == 0:
                first = r
                t_first = time.time() - tc
        torch.cuda.synchronize()
        ms = 1000 * (time.time() - t0) / steps
        return {"ms": round(ms, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                "h_per_10k": round(ms * 10000 / 3.6e6, 3), "first_step_s": round(t_first, 1),
                "ce0": first[0], "gn0": first[1], "ce_last": r[0]}
    except torch.cuda.OutOfMemoryError:
        return {"ms": None, "mem_gb": None, "oom": True}
    except Exception as e:      # 컴파일 실패 등
        return {"ms": None, "error": repr(e)[:300]}
    finally:
        del m, opt
        torch._dynamo.reset()
        torch.cuda.empty_cache()


def cmd_bench(a):
    rows = []
    for d in [int(x) for x in a.widths.split(",")]:
        for micro in [int(x) for x in a.micros.split(",")]:
            for logits in a.logits.split(","):
                for cm in a.compiles.split(","):
                    r = {"d": d, "micro": micro, "logits": logits, "compile": cm, **bench_one(d, micro, logits, cm)}
                    rows.append(r)
                    print(json.dumps(r, ensure_ascii=False), flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"p0_bench{a.suffix}.json"
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    sub.add_parser("checks").set_defaults(f=cmd_checks)
    b = sub.add_parser("bench")
    b.add_argument("--widths", default="256,512,768")
    b.add_argument("--micros", default="64,32,16")
    b.add_argument("--logits", default="fp32,fp16")
    b.add_argument("--compiles", default="none")
    b.add_argument("--suffix", default="", help="결과 파일 이름 뒤에 붙일 말")
    b.set_defaults(f=cmd_bench)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
