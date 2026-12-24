"""언어 모델 추가 실험 GPU 작업 큐. 기존 code/run_queue.py(CIFAR 추가 실험)를 이 실험에 맞게 고친 것.

사전 설계: docs/언어모델_추가실험_사전설계.md (§3.2 조건, §4.3 경계 보강, §6 파일럿, §7 순서, §11 변경 기록)

사용법(서버의 ~/bias_lm에서):
    python code/lm/queue_lm.py plan --groups p1,p2          # 계획 추가(이미 있는 key는 건너뜀)
    nohup setsid python code/lm/queue_lm.py run --slots 0,1,2,3 --polite > logs_lm/queue_stdout.log 2>&1 &
    python code/lm/queue_lm.py status
    touch STOP_LM                                            # 지금 런까지만 끝내고 멈춤

그룹(우선순위 순): p1(fp16 관문 16런) → p2(fp32 확인 6런 + 비교할 fp16 2런)·p1f32(fp32 관문, 설계 §11)
                  → m256 → m512 → m768_qkoff → m768_qkon (시간이 모자랄 때의 순서, 설계 §7) → s1(선택 실험)
- 계획 항목에는 정밀도를 적는다. 정밀도가 없는 옛 항목(p1)은 fp16이다. 본 실험·s1은 common.MAIN_PRECISION.
- 같은 key는 한 번만 돈다. p1f32·p2의 fp32 런은 본 실험(fp32)과 key가 같아서 본 실험에서 다시 돌지 않는다.
- 자동 경계 보강(설계 §4.3): 본 실험 묶음(크기·QK-norm·정밀도)의 7점 격자 × 시드 0~2가 bias 있음/없음 모두
  끝나면(다른 그룹이 계획한 같은 key 포함)
  ① 칸(bias 수준)마다 처음 발산한 학습률 f와 그 아래 격자점 lo 사이를 10^(1/8)배 간격 3점으로 채운다(시드 0~2).
     두 bias 수준의 점을 합쳐 둘 다 돌린다.
  ② ①이 끝나면 결과가 갈린 학습률(두 bias 수준을 합쳐 발산 수가 0도 전부도 아닌 곳)에 시드 3~5를 더한다.
  보강 런은 학습률 민감도 계산에 쓰지 않는다(분석 코드가 격자 × 시드 0~2만 쓴다).
- 결과는 슬롯마다 results_lm/results_<host>_g<gpu>_s<slot>.jsonl (한 파일 동시 append 금지).
  큐는 이 이름의 결과 파일만 읽는다(수동 런이 본 실험 key를 가리지 않게).
- 끝난 key(오류 없는 것)와 지금 도는 train.py의 key는 건너뛰므로, 큐를 다시 띄우면 이어서 돈다.
- 양보 모드: 자기 GPU를 쓸 수 있을 때만 런을 잡는다. 돌다가 다른 사용자가 GPU를 쓰면 일시정지하고,
  일시정지가 2시간을 넘으면 런을 놓아 준다(다른 GPU에서 다시 돈다). 큐는 한 번에 하나만 뜬다(잠금 파일).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (GRID, LOGS, MAIN_COMPILE, MAIN_LOGITS, MAIN_PRECISION, RES, ROOT, STEPS,  # noqa: E402
                    micro_for, run_key, sig3)

PLAN = RES / "queue_plan.jsonl"
STOP = ROOT / "STOP_LM"
HOST = "ahnbi3"
PRIO = {"p1": 1, "p2": 2, "p1f32": 2, "m256": 3, "m512": 4, "m768_qkoff": 5, "m768_qkon": 6, "s1": 7}
# 경계 보강(refine·seeds)은 학습률 민감도에 쓰지 않으므로 모든 본 실험 격자 뒤, S1 격자 앞에 둔다.
# S1의 보강은 S1 격자 뒤. (설계 §11, 2026-12-25 재검토: 전에는 그룹 우선순위를 그대로 받아
# m256·m512 보강이 m768 격자보다 먼저 돌았다)
REFINE_PRIO = {"m256": 6.1, "m512": 6.2, "m768_qkoff": 6.3, "m768_qkon": 6.4, "s1": 7.5}
REFINABLE = ("m256", "m512", "m768_qkoff", "m768_qkon", "s1")
S3, S35 = (0, 1, 2), (3, 4, 5)
RESULT_GLOB = "results_*_g*_s*.jsonl"
PAUSE_MAX_S = 2 * 3600      # 일시정지가 이보다 길면 런을 놓아 준다(다른 사용자에게 메모리를 돌려준다). fp32 런은
                            # 폭 256·512·768에서 약 1.3·2.5~3.1·4.4~5.7시간이라, 놓아 주면 그 진행분은 버린다
IDLE_EXIT = 10              # 할 일도, 돌거나 잡힌 런도 없는 확인이 이만큼(30초 간격) 이어지면 작업자를 끝낸다


def items(group, stage, lrs, seeds, d, qks=(False, True), biases=(True, False), **extra):
    """시드 → 학습률 → QK-norm → bias 순서(같은 시드의 bias 짝이 이웃하게). extra로 prio를 덮어쓸 수 있다."""
    for seed in seeds:
        for lr in lrs:
            for qk in qks:
                for bias in biases:
                    yield {"group": group, "stage": stage, "prio": PRIO[group], "d": d, "qk": qk,
                           "bias": bias, "lr": lr, "seed": seed, **extra}


def make_plan(groups):
    out = []
    M = {"precision": MAIN_PRECISION}
    if "p1" in groups:
        out += items("p1", "gate", [1e-2, 3e-2, 1e-1, 3e-1], (0,), 256)
    if "p2" in groups:
        out += items("p2", "fp32", [3e-3, 3e-2, 1e-1], (0,), 256, qks=(False,), precision="fp32")
        out += items("p2", "fp16", [3e-3], (0,), 256, qks=(False,))      # 3e-2·1e-1의 fp16은 p1에 있음
    if "p1f32" in groups:
        # P1(fp16) 불통 뒤의 fp32 관문(설계 §11, 2026-12-25): QK-norm 있음 런이 fp16 범위를 넘어 발산했으므로
        # 같은 16칸을 fp32로 본다. 판정에 가장 중요한 QK-norm 있음 3e-2·1e-1을 먼저 돌린다.
        # QK-norm 없음 3e-2·1e-1의 fp32는 p2에 있어서 key가 같으면 다시 넣지 않는다.
        out += items("p1f32", "gate", [3e-2, 1e-1], (0,), 256, qks=(True,), precision="fp32", prio=1)
        out += items("p1f32", "gate", [1e-2, 3e-2, 1e-1, 3e-1], (0,), 256, precision="fp32")
    if "m256" in groups:
        out += items("m256", "grid", GRID, S3, 256, **M)
    if "m512" in groups:
        out += items("m512", "grid", GRID, S3, 512, **M)
    if "m768_qkoff" in groups:
        out += items("m768_qkoff", "grid", GRID, S3, 768, qks=(False,), **M)
    if "m768_qkon" in groups:
        # bias 없음 칸을 먼저 끝낸다: 시간이 모자라 중간에 멈춰도 폭 768의 양성 대조(bias 없음 쪽 ΔQ)는
        # 계산할 수 있게(설계 §11, 2026-12-25 재검토)
        out += items("m768_qkon", "grid", GRID, S3, 768, qks=(True,), biases=(False,), **M)
        out += items("m768_qkon", "grid", GRID, S3, 768, qks=(True,), biases=(True,), **M)
    if "s1" in groups:
        out += items("s1", "grid", GRID, S3, 256, qks=(False,), pos="learned", **M)
    return out


def key_of(i) -> str:
    return run_key(i["d"], i["bias"], i["qk"], i["lr"], i["seed"], steps=i.get("steps", STEPS),
                   precision=i.get("precision", "fp16"), pos=i.get("pos", "rope"))


def cli_of(i, tag):
    prec = i.get("precision", "fp16")
    return ["--d", str(i["d"]), "--bias", "on" if i["bias"] else "off", "--qk", "on" if i["qk"] else "off",
            "--lr", repr(i["lr"]), "--seed", str(i["seed"]), "--steps", str(i.get("steps", STEPS)),
            "--precision", prec, "--pos", i.get("pos", "rope"),
            "--micro", str(micro_for(i["d"], prec)), "--logits", MAIN_LOGITS, "--compile", MAIN_COMPILE, "--tag", tag]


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


def results():
    return {r["key"]: r for r in read_jsonl(RES / RESULT_GLOB)}


def read_plan():
    return [json.loads(l) for l in open(PLAN, encoding="utf-8") if l.strip()] if PLAN.exists() else []


def append_plan(new):
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    with open(PLAN, "a", encoding="utf-8") as f:
        for i in new:
            f.write(json.dumps(i, ensure_ascii=False) + "\n")


ME = os.environ.get("USER", "")


def alive_keys() -> set:
    """지금 도는 우리 train.py의 key. 큐를 다시 띄웠을 때 살아남은 런을 또 돌리지 않으려고 쓴다."""
    try:
        out = subprocess.run(["ps", "-u", ME, "-o", "args="], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return set()
    keys = set()
    for line in out.splitlines():
        if "code/lm/train.py" not in line:
            continue
        t = line.split()

        def arg(name, default=None):
            return t[t.index(name) + 1] if name in t and t.index(name) + 1 < len(t) else default
        try:
            keys.add(run_key(int(arg("--d")), arg("--bias") == "on", arg("--qk") == "on", float(arg("--lr")),
                             int(arg("--seed")), steps=int(arg("--steps", STEPS)),
                             precision=arg("--precision", "fp16"), pos=arg("--pos", "rope"),
                             logits=arg("--logits", MAIN_LOGITS)))
        except Exception:
            continue
    return keys


# ----------------------------------------------------------------------------
# 자동 경계 보강 (설계 §4.3)
# ----------------------------------------------------------------------------
def family(i):
    return (i["group"], i["d"], i["qk"], i.get("pos", "rope"), i.get("precision", "fp16"))


def refine(fam, plan, res, say):
    """한 묶음(그룹, 폭, QK-norm, 위치, 정밀도)의 보강 런. 더할 것이 없으면 표식만 남긴다."""
    group, d, qk, pos, prec = fam
    fi = [i for i in plan if family(i) == fam]
    stages = {i["stage"] for i in fi}
    extra = {"precision": prec, **({"pos": pos} if pos != "rope" else {})}

    def k_of(lr, bias, s):
        return run_key(d, bias, qk, lr, s, pos=pos, precision=prec)

    def done(stage):
        if stage == "grid":     # 다른 그룹(p1f32·p2)이 계획한 같은 key까지 격자 전체를 확인한다
            ks = [k_of(lr, b, s) for lr in GRID for b in (True, False) for s in S3]
        else:
            ks = [key_of(i) for i in fi if i["stage"] == stage and not i.get("marker")]
        return all(k in res for k in ks)

    def outcome(lr, bias, seeds):
        return [res[k]["diverged"] for s in seeds if (k := k_of(lr, bias, s)) in res]

    have = {key_of(i) for i in fi if not i.get("marker")}

    rp = REFINE_PRIO.get(group, PRIO[group] + 0.5)

    def mk(stage, lrs, seeds):
        out = []
        for i in items(group, stage, lrs, seeds, d, qks=(qk,), prio=rp, **extra):
            if key_of(i) not in have:
                have.add(key_of(i))
                out.append(i)
        return out

    marker = {"group": group, "stage": None, "prio": rp, "d": d, "qk": qk, "pos": pos,
              "precision": prec, "marker": True}
    if "refine" not in stages and done("grid"):
        pts = set()
        for bias in (True, False):
            div_lrs = [lr for lr in GRID if any(outcome(lr, bias, S3))]
            if not div_lrs:
                continue
            f = min(div_lrs)
            below = [lr for lr in GRID if lr < f]
            if below:
                lo = max(below)
                pts |= {sig3(lo * 10 ** (k / 8)) for k in (1, 2, 3)}
        new = mk("refine", sorted(pts), S3)
        say(f"[auto] {fam}: 경계 보강 {sorted(pts)} ({len(new)}런)")
        return new or [{**marker, "stage": "refine"}]
    if "refine" in stages and "seeds" not in stages and done("refine"):
        lrs = sorted({i["lr"] for i in fi if not i.get("marker") and i["stage"] == "refine"} | set(GRID))
        split = []
        for lr in lrs:
            outs = outcome(lr, True, S3) + outcome(lr, False, S3)
            if 0 < sum(outs) < len(outs):
                split.append(lr)
        new = mk("seeds", split, S35)
        say(f"[auto] {fam}: 결과가 갈린 학습률 {split} → 시드 3~5 ({len(new)}런)")
        return new or [{**marker, "stage": "seeds"}]
    return []


# ----------------------------------------------------------------------------
def cmd_plan(a):
    old = read_plan()
    have = {key_of(i) for i in old if not i.get("marker")}
    want = set(a.groups.split(","))
    unknown = want - set(PRIO)
    if unknown:
        sys.exit(f"모르는 그룹: {unknown}")
    new = []
    for i in make_plan(want):
        if key_of(i) not in have:
            have.add(key_of(i))
            new.append(i)
    append_plan(new)
    print(f"계획: 기존 {len(old)} + 새로 {len(new)} = {len(old) + len(new)}")


def cmd_status(_):
    res = results()
    by = defaultdict(lambda: [0, 0, 0])
    for i in read_plan():
        if i.get("marker"):
            continue
        k = (i["prio"], i["group"], i["stage"], i.get("precision", "fp16"))
        r = res.get(key_of(i))
        by[k][0] += r is not None
        by[k][1] += bool(r and r["diverged"])
        by[k][2] += 1
    tot = [0, 0]
    print("우선순위 그룹 단계 정밀도 | 완료 / 계획 | 완료 중 발산")
    for (p, g, s, pr), (d, dv, t) in sorted(by.items()):
        print(f"{p} {g:<11} {s:<6} {pr} | {d:>4} / {t:<4} | {dv}")
        tot[0] += d
        tot[1] += t
    print(f"합계 {tot[0]} / {tot[1]} | 지금 도는 train.py {len(alive_keys())}개")


def gpu_state(gpu, exclude=frozenset()):
    """(다른 사용자의 프로세스가 계산 중인가, 이 큐가 띄우지 않은 우리 프로세스가 있는가, 남은 메모리 GB).
    확인이 안 되면 None(부르는 쪽이 아무것도 하지 않거나 기다린다)."""
    try:
        busy, own = False, False
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u", "-i", str(gpu)],
                             capture_output=True, text=True, timeout=30).stdout
        for line in out.splitlines():
            f = line.split()
            if not f or f[0].startswith("#") or len(f) < 4 or "C" not in f[2] or not f[1].isdigit():
                continue
            pid, sm = f[1], f[3]
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
            if user == ME:
                own |= int(pid) not in exclude
            elif user and sm != "-" and int(sm) >= 10:
                busy = True
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader", "-i", str(gpu)],
                              capture_output=True, text=True, timeout=30).stdout.split()
        for pid in apps:
            if not pid.isdigit():       # 프로세스가 없을 때 안내 문구가 나오는 드라이버가 있어도 무시한다
                continue
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
            if user == ME and int(pid) not in exclude:
                own = True
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                              "-i", str(gpu)], capture_output=True, text=True, timeout=30).stdout.strip()
        free = float(mem) / 1024
    except Exception:
        return None
    return busy, own, free


def watch_polite(pr, gpu, tag, a, say):
    """30초마다 확인. 다른 사용자가 GPU를 쓰기 시작하면 일시정지(SIGSTOP), 5분 연속 조용하면 재개(SIGCONT).
    남은 메모리가 두 번 연속 바닥이거나 일시정지가 PAUSE_MAX_S를 넘으면 우리 런을 끝낸다(나중에 다시 돈다).
    GPU 상태 확인이 실패한 때는 아무것도 하지 않는다."""
    hot = quiet = low = 0
    stopped, t_stop = False, 0.0
    while pr.poll() is None:
        time.sleep(30)
        st = gpu_state(gpu, exclude={pr.pid})
        if st is None:
            continue
        busy_other, _, free = st
        low = low + 1 if free < a.kill_free_gb else 0
        too_long = stopped and time.time() - t_stop > PAUSE_MAX_S
        if low >= 2 or too_long:
            why = f"남은 메모리 {free:.1f}GB" if low >= 2 else f"일시정지 {PAUSE_MAX_S // 3600}시간 넘음"
            say(f"[yield] {tag} {why} → 우리 런 중단(다시 돈다)")
            try:
                if stopped:
                    os.killpg(pr.pid, signal.SIGCONT)
                os.killpg(pr.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            return True
        hot = hot + 1 if busy_other else 0
        quiet = quiet + 1 if not busy_other else 0
        if not stopped and hot >= 2:
            os.killpg(pr.pid, signal.SIGSTOP)
            stopped, t_stop = True, time.time()
            say(f"[pause] {tag} 다른 사용자가 GPU {gpu} 사용 시작 → 일시정지")
        elif stopped and quiet >= 10:
            os.killpg(pr.pid, signal.SIGCONT)
            stopped = False
            say(f"[resume] {tag} 5분간 조용함 → 재개")
    return False


def cmd_run(a):
    import fcntl     # 서버(리눅스)에서만 쓴다
    LOGS.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    lockf = open(RES / "queue.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("다른 큐가 이미 돌고 있다(results_lm/queue.lock)")
    slots = [int(x) for x in a.slots.split(",")]
    lock, running, failed, mine = threading.Lock(), set(), {}, set()
    log = open(LOGS / f"{HOST}_queue.log", "a", encoding="utf-8")

    def say(msg):
        log.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")
        log.flush()

    def auto(plan, res):
        new = []
        fams = sorted({family(i) for i in plan if i["group"] in REFINABLE}, key=str)
        for fam in fams:
            new += refine(fam, plan + new, res, say)
        if new:
            append_plan(new)
        return plan + new

    def next_job():
        with lock:
            res = results()
            plan = auto(read_plan(), res)
            alive = alive_keys()
            pend = [(i["prio"], n, i) for n, i in enumerate(plan) if not i.get("marker")]
            for _, _, i in sorted(pend, key=lambda t: (t[0], t[1])):
                k = key_of(i)
                if k not in res and k not in running and k not in alive and failed.get(k, 0) < 2:
                    running.add(k)
                    return i, k
        return None, None

    def worker(gpu, sid):
        tag = f"{HOST}_g{gpu}_s{sid}"
        idle = waited = 0
        while not STOP.exists():
            if a.polite:        # 자기 GPU를 쓸 수 있을 때만 런을 잡는다(잡은 채 기다리면 다른 GPU가 못 돌린다)
                with lock:
                    ex = frozenset(mine)
                st = gpu_state(gpu, exclude=ex)
                if st is None or st[0] or st[1] or st[2] < a.min_free_gb:
                    if waited % 20 == 0:
                        say(f"[wait] {tag} (다른 사용자 계산, 큐 밖 우리 프로세스, 남은 GB) = {st}")
                    waited += 1
                    time.sleep(60)
                    continue
                waited = 0
            item, k = next_job()
            if item is None:
                with lock:
                    busy = bool(running)
                idle = 0 if busy else idle + 1
                if idle >= IDLE_EXIT:
                    break
                time.sleep(30)      # 다른 슬롯의 런이 끝나면 보강 런이 생길 수 있다
                continue
            idle = 0
            # torch.compile 작업자는 기본이 런마다 최대 32개라 공용 서버에서는 8개로 줄인다
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       TORCHINDUCTOR_COMPILE_THREADS="8")
            t0 = time.time()
            with lock:
                say(f"[start] {tag} {item['group']}/{item['stage']} {k}")
            preempted = False
            with open(LOGS / f"{tag}.log", "a", encoding="utf-8") as out:
                pr = subprocess.Popen([sys.executable, str(ROOT / "code" / "lm" / "train.py"), *cli_of(item, tag)],
                                      env=env, stdout=out, stderr=out, start_new_session=True)
                with lock:
                    mine.add(pr.pid)
                if a.polite:
                    preempted = watch_polite(pr, gpu, tag, a, say)
                rc = pr.wait()
            with lock:
                mine.discard(pr.pid)
                running.discard(k)
                if rc != 0 and not preempted:
                    failed[k] = failed.get(k, 0) + 1
                say(f"[end rc={rc}{' 양보로 중단' if preempted else ''} {time.time() - t0:.0f}s] {tag} {k}")
            if rc != 0:
                time.sleep(30)      # 같은 오류로 계획을 연달아 태우지 않도록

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
    lockf.close()


def main():
    global HOST
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=HOST)
    sub = ap.add_subparsers(required=True)
    q = sub.add_parser("plan")
    q.add_argument("--groups", required=True, help="쉼표로: " + ",".join(PRIO))
    q.set_defaults(f=cmd_plan)
    sub.add_parser("status").set_defaults(f=cmd_status)
    q = sub.add_parser("run")
    q.add_argument("--slots", default="0,1,2,3", help="GPU 번호(한 GPU에 여러 런이면 번호를 반복)")
    q.add_argument("--polite", action="store_true", help="다른 사용자가 GPU를 쓰면 일시정지·양보")
    q.add_argument("--min-free-gb", type=float, default=24.0, help="런 시작 전 필요한 남은 메모리")
    q.add_argument("--kill-free-gb", type=float, default=1.0, help="이보다 줄면(두 번 연속) 우리 런을 끝낸다")
    q.set_defaults(f=cmd_run)
    a = ap.parse_args()
    HOST = a.host
    a.f(a)


if __name__ == "__main__":
    main()
