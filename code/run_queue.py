"""GPU 작업 큐 — 2026-11-15 추가 실험(같은 모델에서 한 요인만 바꾼 비교)을 여러 GPU에서 돌리는 데 쓴 코드.

사전 설계 문서: docs/추가실험_사전설계.md

사용법:
    python code/run_queue.py plan        # 07_실험/queue_plan.jsonl 생성 (이미 있는 key는 건너뜀)
    nohup setsid python code/run_queue.py run --slots 0,0,0,1,1,1,2,2,2 --workers 2 &
    python code/run_queue.py status      # 그룹·단계별 완료 수
    touch STOP                           # 지금 런까지만 끝내고 멈춤
    (여러 서버에서 나눠 돌릴 때는 --host <이름> 과 plan --groups <그룹들> 로 서버마다 다른 그룹을 맡긴다)

- 우선순위(prio)가 낮은 것부터 꺼낸다. 경계 보강(refine) 런은 그 그룹의 prio로 들어가 뒤 단계보다 먼저 돈다.
- **자동 경계 보강**: BN 그룹(p1·p2·p3_10·p3_34)은 거친 격자(x2, 시드 3)가 끝나면
  ① 발산이 하나도 없으면 x2 위로 격자를 넓히고(최대 2번)
  ② 처음 발산이 나온 학습률 f와 그 아래 격자점 lo 사이를 2^(1/4) 간격으로 채워 시드 6개로 돌리고
  ③ lo · f · 결과가 갈린 학습률 · 최고 정확도 학습률에 시드 3~5를 더한다 (A·C·D의 기존 규칙과 같음).
  ViT 아래쪽 그룹(vlow_C·vlow_D)은 0.00025가 0.0005보다 좋으면 0.000125를 추가한다.
- 결과는 슬롯마다 07_실험/results_<host>_g<gpu>_s<slot>.jsonl (한 파일 동시 append 금지 규칙).
- 끝난 key(오류 없는 것)는 건너뛴다 → 다시 띄워도 이어서 돈다. V100 기존 결과(ref_v100.jsonl)는
  보강 판단에만 쓰고 완료 판정에는 쓰지 않는다(하드웨어 확인 런이 같은 key라서).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import bias_stability as bs  # noqa: E402

EXP = ROOT / "07_실험"
PLAN = EXP / "queue_plan.jsonl"
REF = EXP / "ref_v100.jsonl"
LOG = ROOT / "logs"
STOP = ROOT / "STOP"
RS = {"1,1,1,1": 0.5, "2,2,2,2": 8 ** -0.5, "3,4,6,3": 0.25}   # A의 기본 배율 1/sqrt(L)과 같은 값
HOST = "local"   # --host 로 바꾼다 (결과 파일·로그 이름에 들어감)
PRIO = {"hw": 0, "hwv": 0, "p1": 1, "p2": 2, "vit": 3, "vlow_C": 3, "vlow_D": 3, "p3_10": 4, "p3_34": 4, "B": 5, "A": 6}
BN_GROUPS = ("p1", "p2", "p3_10", "p3_34")
VIT = dict(arch="vitlite", norm="ln", blocks="2,2,2,2", optimizer="adamw", wd=0.05)


def items(group, stage, lrs, seeds, **base):
    for bias in (True, False):
        for lr in lrs:
            for seed in seeds:
                yield {"group": group, "stage": stage, "prio": PRIO[group], **base,
                       "bias": bias, "lr": lr, "seed": seed}


def base_of(group):
    if group in ("p1", "p2"):
        b = dict(arch="resnet18", norm="bn", blocks="2,2,2,2", res_scale=RS["2,2,2,2"])
        return {**b, "zero_norm_beta": True} if group == "p2" else b
    if group == "p3_10":
        return dict(arch="resnet18", norm="bn", blocks="1,1,1,1", res_scale=RS["1,1,1,1"])
    if group == "p3_34":
        return dict(arch="resnet18", norm="bn", blocks="3,4,6,3", res_scale=RS["3,4,6,3"])
    if group == "vlow_C":
        return dict(VIT)
    if group == "vlow_D":
        return {**VIT, "strip_norm_affine": True}
    raise KeyError(group)


def make_plan():
    S3, S6, S35 = (0, 1, 2), (0, 1, 2, 3, 4, 5), (3, 4, 5)
    bn_lrs = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8]
    out = []
    # 0) 하드웨어 확인 (V100 결과와 같은 key를 A6000에서 다시): A 18층 · B · C
    out += items("hw", "check", [0.4, 0.48], S3, arch="resnet18", norm="none", blocks="2,2,2,2")
    out += items("hw", "check", [0.4, 3.2], S3, arch="resnet18", norm="bn", blocks="2,2,2,2")
    out += items("hwv", "check", [0.004], S3, **VIT)
    # 1·2·3) BN ResNet, A와 같은 배율 — 거친 격자 (보강은 자동)
    for g in BN_GROUPS:
        out += items(g, "coarse", bn_lrs, S3, **base_of(g))
    # 4) ViT: 모든 학습률을 시드 6으로 + 격자 확장(0.00025 · 0.256)
    out += items("vlow_C", "coarse", [0.00025], S6, **VIT)
    out += items("vlow_C", "coarse", [0.0005], S35, **VIT)
    out += items("vit", "seeds", [0.001, 0.032, 0.064, 0.128], S35, **VIT)
    out += items("vit", "ext", [0.256], S6, **VIT)
    D = {**VIT, "strip_norm_affine": True}
    out += items("vlow_D", "coarse", [0.00025], S6, **D)
    out += items("vlow_D", "coarse", [0.0005], S35, **D)
    out += items("vit", "seeds", [0.016, 0.032, 0.064, 0.128], S35, **D)
    out += items("vit", "ext", [0.256], S6, **D)
    # 5) 기존 B(배율 1): 경계 6.4 위아래 확인 + 경계 보강 + 최적·경계 학습률 시드 6
    Bb = dict(arch="resnet18", norm="bn", blocks="2,2,2,2")
    out += items("B", "ext", [12.8], S3, **Bb)
    out += items("B", "refine", [3.81, 4.53, 5.38], S6, **Bb)
    out += items("B", "seeds", [0.2, 0.4, 3.2, 6.4], S35, **Bb)
    # 6) 기존 A: 최적 학습률 쪽(0.1·0.2)과 결과가 갈린 0.67·0.8을 시드 6으로
    for bl in ("1,1,1,1", "2,2,2,2", "3,4,6,3"):
        out += items("A", "seeds", [0.1, 0.2, 0.67, 0.8], S35, arch="resnet18", norm="none", blocks=bl)
    return out


def cfg_of(item) -> "bs.Cfg":
    F = bs.Cfg.__dataclass_fields__
    return bs.Cfg(**{k: v for k, v in item.items() if k in F})


def cli_of(item, workers, tag):
    c = cfg_of(item)
    a = ["run", "--arch", c.arch, "--norm", c.norm, "--bias", "on" if c.bias else "off",
         "--blocks", c.blocks, "--lr", repr(c.lr), "--seed", str(c.seed), "--epochs", str(c.epochs),
         "--optimizer", c.optimizer, "--wd", repr(c.wd), "--workers", str(workers), "--results-tag", tag]
    if c.res_scale > 0:
        a += ["--res-scale", repr(c.res_scale)]
    if c.strip_norm_affine:
        a.append("--strip-norm-affine")
    if c.zero_norm_beta:
        a.append("--zero-norm-beta")
    if c.bias_scope != "all":
        a += ["--bias-scope", c.bias_scope]
    return a


def read_jsonl(pattern):
    out = []
    for f in sorted(glob.glob(str(pattern))):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "key" in r and "error" not in r:
                out.append(r)
    return out


def srv_results():
    return {r["key"]: r for r in read_jsonl(EXP / f"results_{HOST}_*.jsonl")}


def read_plan():
    return [json.loads(l) for l in open(PLAN, encoding="utf-8") if l.strip()] if PLAN.exists() else []


def append_plan(new):
    with open(PLAN, "a", encoding="utf-8") as f:
        for i in new:
            f.write(json.dumps(i, ensure_ascii=False) + "\n")


def sig3(x):
    return float(f"{x:.3g}")


# ----------------------------------------------------------------------------
# 자동 경계 보강
# ----------------------------------------------------------------------------
def cell_stats(recs):
    """lr -> {True/False: [(diverged, acc)]}"""
    g = defaultdict(lambda: {True: [], False: []})
    for r in recs:
        g[r["cfg"]["lr"]][r["cfg"]["bias"]].append((r["diverged"], r["test_acc"]))
    return g


def refine_bn(group, plan, res, say):
    gi = [i for i in plan if i.get("group") == group]
    if not gi or any(i["stage"] == "refine" for i in gi):   # 이 서버 계획에 없는 그룹이면 건너뜀
        return []
    keys = [cfg_of(i).key() for i in gi]
    if any(k not in res for k in keys):
        return []                                    # 아직 다 안 끝남
    g = cell_stats([res[k] for k in keys])
    lrs = sorted(g)
    div_lrs = [l for l in lrs if any(d for b in (True, False) for d, _ in g[l][b])]
    have = set(keys)
    base = base_of(group)

    def mk(stage, lr_list, seeds):
        out = []
        for i in items(group, stage, lr_list, seeds, **base):
            k = cfg_of(i).key()
            if k not in have:
                have.add(k)
                out.append(i)
        return out

    if not div_lrs:
        n_ext = len({i["lr"] for i in gi if i["stage"] == "ext"})
        if n_ext < 2:
            new = mk("ext", [max(lrs) * 2], (0, 1, 2))
            say(f"[auto] {group}: {max(lrs):g}까지 발산 없음 → {max(lrs) * 2:g} 추가 ({len(new)}런)")
            return new
        f = None
    else:
        f = min(div_lrs)
    new = []
    six = set()
    if f is not None:
        below = [l for l in lrs if l < f]
        if below:
            lo = max(below)
            pts, k = [], 1
            while lo * 2 ** (k / 4) < f * 0.98:
                pts.append(sig3(lo * 2 ** (k / 4)))
                k += 1
            new += mk("refine", pts, (0, 1, 2, 3, 4, 5))
            six |= {lo}
        six |= {f}
    for l in lrs:                                     # 결과가 갈린 학습률
        outs = [d for b in (True, False) for d, _ in g[l][b]]
        if 0 < sum(outs) < len(outs):
            six.add(l)

    def mean_ok(l):
        a = [acc for b in (True, False) for d, acc in g[l][b] if not d]
        return st.mean(a) if len(a) >= 2 else -1
    six.add(max(lrs, key=mean_ok))                    # 최고 정확도 학습률
    new += mk("refine", sorted(six), (3, 4, 5))
    say(f"[auto] {group}: 첫 발산 {f} · 보강 {len(new)}런 (시드6 학습률 {sorted(six)})")
    # 더할 런이 없어도 "판단 끝" 표식을 남겨 다시 계산하지 않게 한다
    return new or [{**gi[0], "stage": "refine", "marker": True}]


def refine_vlow(group, plan, res, ref, say):
    gi = [i for i in plan if i.get("group") == group]
    if not gi or any(i["stage"] == "refine" for i in gi):   # 이 서버 계획에 없는 그룹이면 건너뜀
        return []
    keys = [cfg_of(i).key() for i in gi]
    if any(k not in res for k in keys):
        return []
    base = base_of(group)
    pool = [res[k] for k in keys] + [
        r for r in ref if r["cfg"]["arch"] == "vitlite" and r["cfg"]["lr"] == 0.0005
        and bool(r["cfg"].get("strip_norm_affine")) == bool(base.get("strip_norm_affine", False))]
    g = cell_stats(pool)

    def m(l, b):
        a = [acc for d, acc in g[l][b] if not d]
        return st.mean(a) if a else -1
    better = [b for b in (True, False) if m(0.00025, b) > m(0.0005, b)]
    if better:
        new = list(items(group, "refine", [0.000125], (0, 1, 2, 3, 4, 5), **base))
        say(f"[auto] {group}: 0.00025가 0.0005보다 좋음(bias {better}) → 0.000125 추가")
        return new
    say(f"[auto] {group}: 최적이 격자 안쪽 → 추가 없음")
    return [{**gi[0], "stage": "refine", "marker": True}]


# ----------------------------------------------------------------------------
def cmd_plan(args):
    EXP.mkdir(exist_ok=True)
    old = read_plan()
    have = {cfg_of(i).key() for i in old if not i.get("marker")}
    want = set(args.groups.split(",")) if args.groups else None
    new = [i for i in make_plan() if cfg_of(i).key() not in have and (want is None or i["group"] in want)]
    append_plan(new)
    print(f"계획: 기존 {len(old)} + 새로 {len(new)} = {len(old) + len(new)}")


def cmd_status(_):
    res = srv_results()
    by = defaultdict(lambda: [0, 0])
    for i in read_plan():
        if i.get("marker"):
            continue
        k = (i["prio"], i["group"], i["stage"])
        by[k][0] += cfg_of(i).key() in res
        by[k][1] += 1
    tot = [0, 0]
    for (p, g, s), (d, t) in sorted(by.items()):
        print(f"{p} {g:<7} {s:<7} {d:>4} / {t}")
        tot[0] += d
        tot[1] += t
    print(f"합계 {tot[0]} / {tot[1]}")


ME = os.environ.get("USER", "")


def gpu_state(gpu):
    """(다른 사용자의 compute 프로세스가 GPU를 쓰는 중인가, 남은 메모리 GB)"""
    busy = False
    try:
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u", "-i", str(gpu)],
                             capture_output=True, text=True, timeout=30).stdout
        for line in out.splitlines():
            f = line.split()
            if not f or f[0].startswith("#") or len(f) < 4 or f[2] != "C":
                continue
            pid, sm = f[1], f[3]
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
            if user and user != ME and sm not in ("-",) and int(sm) >= 10:
                busy = True
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                              "-i", str(gpu)], capture_output=True, text=True, timeout=30).stdout.strip()
        free = float(mem) / 1024
    except Exception:
        return True, 0.0     # 확인이 안 되면 쓰지 않는 쪽으로
    return busy, free


def watch_polite(pr, gpu, tag, args, say):
    """돌리는 동안 30초마다 확인. 다른 사용자가 GPU를 쓰기 시작하면 일시정지(SIGSTOP),
    5분 연속 조용하면 재개(SIGCONT). 남은 메모리가 바닥나면 우리 런을 끝내 자리를 비운다(나중에 다시 돈다)."""
    import signal
    hot, quiet, stopped = 0, 0, False
    while pr.poll() is None:
        time.sleep(30)
        busy_other, free = gpu_state(gpu)
        if free < args.kill_free_gb:
            say(f"[yield] {tag} 남은 메모리 {free:.1f}GB → 우리 런 중단(다시 돈다)")
            try:
                os.killpg(pr.pid, signal.SIGCONT if stopped else signal.SIGTERM)
                os.killpg(pr.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            return True
        hot = hot + 1 if busy_other else 0
        quiet = quiet + 1 if not busy_other else 0
        if not stopped and hot >= 2:
            os.killpg(pr.pid, signal.SIGSTOP)
            stopped = True
            say(f"[pause] {tag} 다른 사용자가 GPU {gpu} 사용 시작 → 일시정지")
        elif stopped and quiet >= 10:
            os.killpg(pr.pid, signal.SIGCONT)
            stopped = False
            say(f"[resume] {tag} 5분간 조용함 → 재개")
    return False


def cmd_run(args):
    LOG.mkdir(exist_ok=True)
    slots = [int(x) for x in args.slots.split(",")]
    lock, running, failed = threading.Lock(), set(), {}
    log = open(LOG / f"{HOST}_queue.log", "a", encoding="utf-8")
    ref = read_jsonl(REF) if REF.exists() else []

    def say(msg):
        log.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")
        log.flush()

    def auto(plan, res):
        new = []
        for g in BN_GROUPS:
            new += refine_bn(g, plan + new, res, say)
        for g in ("vlow_C", "vlow_D"):
            new += refine_vlow(g, plan + new, res, ref, say)
        if new:
            append_plan(new)
        return plan + new

    def next_job():
        with lock:
            res = srv_results()
            plan = auto(read_plan(), res)
            pend = [(i["prio"], n, i) for n, i in enumerate(plan) if not i.get("marker")]
            for _, _, i in sorted(pend, key=lambda t: (t[0], t[1])):
                k = cfg_of(i).key()
                if k not in res and k not in running and failed.get(k, 0) < 2:
                    running.add(k)
                    return i, k
        return None, None

    def worker(gpu, sid):
        tag = f"{HOST}_g{gpu}_s{sid}"
        idle = 0
        while not STOP.exists():
            item, k = next_job()
            if item is None:
                # 다른 슬롯의 런이 끝나면 보강 런이 생길 수 있다 → 잠시 기다렸다 다시 본다
                with lock:
                    busy = bool(running)
                if not busy or idle > 120:
                    break
                idle += 1
                time.sleep(30)
                continue
            idle = 0
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            if args.polite:
                waited = 0
                while not STOP.exists():
                    busy_other, free = gpu_state(gpu)
                    if not busy_other and free >= args.min_free_gb + 5:
                        break
                    if waited % 20 == 0:
                        say(f"[wait] {tag} 다른 사용자 사용 중={busy_other} 남은 메모리={free:.1f}GB")
                    waited += 1
                    time.sleep(60)
            t0 = time.time()
            with lock:
                say(f"[start] {tag} {item['group']}/{item['stage']} {k}")
            preempted = False
            with open(LOG / f"{tag}.log", "a", encoding="utf-8") as out:
                pr = subprocess.Popen([sys.executable, str(ROOT / "code" / "bias_stability.py"),
                                       *cli_of(item, args.workers, tag)], env=env, stdout=out, stderr=out,
                                      start_new_session=True)
                if args.polite:
                    preempted = watch_polite(pr, gpu, tag, args, say)
                rc = pr.wait()
            with lock:
                running.discard(k)
                if rc != 0 and not preempted:
                    failed[k] = failed.get(k, 0) + 1
                say(f"[end rc={rc}{' 양보로 중단' if preempted else ''} {time.time() - t0:.0f}s] {tag} {k}")
            if rc != 0:
                time.sleep(30)  # 같은 오류로 계획을 연달아 태우지 않도록

    ths = []
    per = defaultdict(int)
    for gpu in slots:
        t = threading.Thread(target=worker, args=(gpu, per[gpu]), daemon=False)
        per[gpu] += 1
        t.start()
        ths.append(t)
        time.sleep(5)
    for t in ths:
        t.join()
    with lock:
        say("[queue] 모든 슬롯 종료")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    q = sub.add_parser("plan")
    q.add_argument("--groups", default=None, help="이 서버가 맡을 그룹만 (쉼표)")
    q.set_defaults(f=cmd_plan)
    sub.add_parser("status").set_defaults(f=cmd_status)
    q = sub.add_parser("run")
    q.add_argument("--slots", default="0,0,0,1,1,1,2,2,2")
    q.add_argument("--workers", type=int, default=2)
    q.add_argument("--polite", action="store_true", help="공용 GPU 예의 모드: 다른 사용자가 GPU를 쓰면 일시정지·양보")
    q.add_argument("--min-free-gb", type=float, default=8.0, help="런 시작 전 남겨 둘 메모리")
    q.add_argument("--kill-free-gb", type=float, default=2.0, help="이보다 줄면 우리 런을 끝낸다")
    q.set_defaults(f=cmd_run)
    ap.add_argument("--host", default="local")
    a = ap.parse_args()
    global HOST
    HOST = a.host
    a.f(a)


if __name__ == "__main__":
    main()
