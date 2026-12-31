"""언어 모델 추가 실험 GPU 작업 큐. 기존 code/run_queue.py(CIFAR 추가 실험)를 이 실험에 맞게 고친 것.

사전 설계: docs/언어모델_추가실험_사전설계.md (§3.2 조건, §4.3 경계 보강, §6 파일럿, §7 순서, §11 변경 기록)

사용법(서버의 ~/bias_lm에서):
    python code/lm/queue_lm.py plan --groups p1,p2          # 계획 추가(이미 있는 key는 건너뜀)
    nohup setsid python code/lm/queue_lm.py run --slots 0,1,2,3 --polite > logs_lm/queue_stdout.log 2>&1 &
    python code/lm/queue_lm.py status
    touch STOP_LM                                            # 지금 런까지만 끝내고 멈춤
큐가 죽었을 때 다시 띄우는 감시자는 code/lm/supervise_lm.py.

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
  일시정지가 2시간을 넘으면 런을 놓아 준다(다른 GPU에서 다시 돈다). 일시정지·재개 로그를 쓰지 못해도 감시는
  계속한다. 큐는 한 번에 하나만 뜬다(잠금 파일).
- 종료: 할 일(이 큐가 돌리는 런, 큐 밖에서 도는 우리 train.py, 이번 큐에서 제외되지 않은 결과 없는 계획 key.
  4시간 제외 중인 key도 할 일로 센다)이 30분 동안 없으면 모든 작업자가 함께 끝난다. SIGTERM·SIGINT를 받으면
  일시정지해 둔 런을 놓아 주고 끝난다(일시정지하지 않은 train.py는 별도 세션이라 끝까지 돈다). 시작할 때는
  일시정지된 채 남은 우리 train.py를 처리한다.
- 실패: 실패한 GPU에는 같은 key를 다시 주지 않는다. 서로 다른 GPU 두 곳에서 실패한 key는 마지막 실패 뒤 4시간 동안
  제외하고, 그 뒤 어느 GPU에든 한 번 더 준다. 모두 3번 실패하면 이번 큐에서 제외한다(큐를 다시 띄우면 풀린다).
  4시간 제외는 일시적인 장애로 우선순위가 높은 칸이 맨 뒤로 밀리지 않게 하려는 것이다(설계 §11, 2026-12-25 최종 검증).
  한 작업자가 3번 연달아 실패하면 30분 쉰다.
  알려진 한계: ① GPU 하나짜리 큐(--slots 0 등)에는 기한이 없다. 같은 GPU에 바로 다시 주고, 모두 3번 실패하면 이번
  큐에서 제외한다. ② 한 GPU에서만 실패한 key는 이번 큐가 살아 있는 동안 그 GPU에 다시 주지 않는다(고장 GPU가 key를
  태우지 않게). 다른 GPU가 모두 다른 사용자 때문에 오래 막히면 그 key는 그 GPU들이 빌 때까지 밀린다.
- 멈춘 런(양보 모드 --polite에서만): 런 로그(logs_lm/<태그>.log, train.py가 200 step마다 쓴다)가 1시간 동안 늘지
  않으면 멈춘 런으로 보고 끝낸다(실패로 센다). 일시정지 중에는 세지 않고, 재개하면 처음부터 다시 센다. 큐가 SIGTERM을
  보낸 런(멈춤·양보)이 2분 안에 끝나지 않으면 프로세스 그룹에 SIGKILL을 보내고, 그 뒤 5분 안에도 끝나지 않으면
  기다리지 않는다. 신호는 큐 로그보다 먼저 보낸다(로그 쓰기가 실패해도 런을 끝내게).
- GPU 비워 두기(2026-12-31 추가, 설계 §11): 설정 파일 reserve_gpus.json(서버에만 두고 저장소에는 넣지 않는다)이 있으면
  켜진다. 거기 적은 사용자가 새로 접속하거나(systemd-logind 세션. 설정할 때 이미 있던 세션은 뺀다) 어느 GPU에서든
  프로세스를 띄우면, 적은 GPU에서 도는 우리 런을 끝내고(실패로 세지 않고 나중에 다시 돈다. 큐 밖 런도 끝낸다) 새 런을
  잡지 않는다. 새 접속과 GPU 사용이 모두 없어진 지 quiet_s(기본 600초)가 지나면 다시 쓴다. 감지가 실패하면 직전 상태를
  유지한다. 끄려면 설정 파일을 지우거나 이름을 바꾼다(20초 안에 반영). 상태 확인: queue_lm.py reserve
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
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
IDLE_EXIT_S = 30 * 60       # 할 일이 이만큼 없으면 큐 전체가 끝난다. 감시 스크립트의 확인 간격(300초)보다 넉넉히 길게
FAIL_GPUS, FAIL_MAX = 2, 3  # 서로 다른 GPU 두 곳에서 실패한 key는 EXCL_RETRY_S 동안 제외, 모두 3번 실패하면 이번 큐에서 제외
EXCL_RETRY_S = 4 * 3600     # 두 곳 실패로 제외한 key를 마지막 실패 뒤 이만큼 지나면 한 번 더 준다(실패했던 GPU 포함)
CONSEC_FAIL = 3             # 한 작업자가 이만큼 연달아 실패하면 CONSEC_REST_S 쉰다(같은 원인으로 계획을 태우지 않게)
CONSEC_REST_S = 30 * 60
OWN_WARN_S = 6 * 3600       # 큐 밖 우리 프로세스 때문에 한 GPU를 이보다 오래 기다리면 경고(가장 긴 런보다 길게)
STALL_S = 3600              # 일시정지 중이 아닌 시간으로 런 로그가 이만큼 늘지 않으면 멈춘 런으로 본다. train.py는
                            # 200 step마다 쓴다(폭 256 fp32에서 약 90초, 평가는 런 전체에서 약 70초)
KILL_WAIT_S = 120           # 우리가 SIGTERM을 보낸 런(양보·멈춤)이 이만큼 안에 끝나지 않으면 프로세스 그룹에 SIGKILL
KILLED_WAIT_S = 300         # SIGKILL 뒤에도 이만큼 안에 끝나지 않으면(D 상태 등) 기다리지 않는다
RETRY = "retry"             # next_job: 도는 train.py를 확인하지 못해 이번에는 런을 잡지 않음
STALLED = "stalled"         # watch_polite: 멈춘 런으로 보고 끝냄
RESERVE_CFG = ROOT / "reserve_gpus.json"    # GPU 비워 두기 설정(머리말). 없으면 꺼짐
RESERVE_CHECK_S = 20        # 감지 결과를 이만큼 다시 쓴다(작업자 여럿이 30초마다 부르므로)
RESERVE_QUIET_S = 600       # 설정에 quiet_s가 없을 때: 새 접속·GPU 사용이 없어진 뒤 이만큼 지나면 다시 쓴다
ORPHAN_MIN_AGE_S = 60       # 이보다 젊은 train.py는 큐 밖 런으로 보지 않는다(막 띄워 mine에 들어가기 전인 런을 건드리지 않게)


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
        with open(f, encoding="utf-8", errors="replace") as fh:     # 다중 바이트 문자가 잘린 줄이 있어도 멈추지 않게
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if isinstance(r, dict) and "key" in r and "error" not in r:
                    out.append(r)
    return out


def results():
    return {r["key"]: r for r in read_jsonl(RES / RESULT_GLOB)}


def read_plan():
    """계획 항목. 해석되지 않는 줄(다른 프로세스가 덧붙이는 중인 마지막 줄 등)은 건너뛴다."""
    if not PLAN.exists():
        return []
    out = []
    with open(PLAN, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                i = json.loads(line)
            except Exception:
                continue
            if isinstance(i, dict):
                out.append(i)
    return out


def append_plan(new):
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    with open(PLAN, "a", encoding="utf-8") as f:
        for i in new:
            f.write(json.dumps(i, ensure_ascii=False) + "\n")


ME = os.environ.get("USER", "")


def alive_keys() -> set | None:
    """지금 도는 우리 train.py의 key. 큐를 다시 띄웠을 때 살아남은 런을 또 돌리지 않으려고 쓴다.
    ps가 실패하면 None(빈 집합으로 보면 큐 밖에서 도는 런을 중복으로 돌릴 수 있다)."""
    try:
        out = subprocess.run(["ps", "-u", ME, "-o", "args="], capture_output=True, text=True, errors="replace",
                             timeout=30).stdout     # 다른 프로세스 명령줄의 깨진 바이트로 실패하지 않게
    except Exception:
        return None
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


def pending_keys(plan, res) -> set:
    """결과 없는 계획 key(표식 제외)."""
    return {key_of(i) for i in plan if not i.get("marker")} - set(res)


def unrefined(plan) -> dict:
    """경계 보강의 마지막 단계(seeds, 항목이나 표식)가 계획에 아직 없는 본 실험 묶음 → 없는 단계."""
    st = defaultdict(set)
    for i in plan:
        if i.get("group") in REFINABLE:
            st[family(i)].add(i.get("stage"))
    return {fam: ("seeds" if "refine" in s else "refine·seeds") for fam, s in st.items() if "seeds" not in s}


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


def prec_width(key):
    """key의 (정밀도, 폭). 예: gpt|d=256|...|fp32 → ("fp32", 256)"""
    t = key.split("|")
    try:
        return t[8], int(t[1].split("=")[1])
    except (IndexError, ValueError):
        return None


def cmd_status(_):
    res = results()
    plan = read_plan()
    by = defaultdict(lambda: [0, 0, 0])
    for i in plan:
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
    alive = alive_keys()
    n_alive = "확인 실패" if alive is None else f"{len(alive)}개"
    print(f"합계 {tot[0]} / {tot[1]} | 지금 도는 train.py {n_alive}")

    # 런 시간 추정: 결과마다 step 시간(train_ms_per_step_median, 없으면 train_ms_per_step)의 (정밀도, 폭)별 중앙값
    ms = defaultdict(list)
    for k, r in res.items():
        v = r.get("train_ms_per_step_median")
        if v is None:
            v = r.get("train_ms_per_step")
        pw = prec_width(k)
        if pw and isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            ms[pw].append(float(v))
    med = {pw: statistics.median(v) for pw, v in ms.items()}
    print(f"\n정밀도 폭 | 결과 수 | step 시간 중앙값 | 런당 시간 추정(× {STEPS} step, 평가 시간 빼고)")
    for pw in sorted(med):
        print(f"{pw[0]} {pw[1]:>4} | {len(ms[pw]):>7} | {med[pw]:10.1f}ms | {med[pw] * STEPS / 3.6e6:.2f}시간")
    if not med:
        print("측정 없음")
    left = {}
    for i in plan:
        if not i.get("marker") and key_of(i) not in res:
            left[key_of(i)] = (i.get("precision", "fp16"), i["d"])
    hours, nom = 0.0, Counter()
    for pw in left.values():
        if pw in med:
            hours += med[pw] * STEPS / 3.6e6
        else:
            nom[pw] += 1
    n_meas = len(left) - sum(nom.values())
    est = []
    if n_meas:
        est.append(f"{hours:.1f}시간({n_meas}런)")
    if nom:
        est.append("측정 없음 " + ", ".join(f"{p} 폭 {d} {n}런" for (p, d), n in sorted(nom.items())))
    print(f"남은 계획 런 {len(left)}개(지금 도는 런 포함) | 남은 GPU시간 추정: {' + '.join(est) if est else '0시간'}")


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
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
            if user == ME:
                own |= int(pid) not in exclude
            elif user and sm != "-" and int(sm) >= 10:
                busy = True
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader", "-i", str(gpu)],
                              capture_output=True, text=True, timeout=30).stdout.split()
        for pid in apps:
            if not pid.isdigit():       # 프로세스가 없을 때 안내 문구가 나오는 드라이버가 있어도 무시한다
                continue
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
            if user == ME and int(pid) not in exclude:
                own = True
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                              "-i", str(gpu)], capture_output=True, text=True, timeout=30).stdout.strip()
        free = float(mem) / 1024
    except Exception:
        return None
    return busy, own, free


def watch_polite(pr, gpu, tag, a, say, paused=None):
    """30초마다 확인. 다른 사용자가 GPU를 쓰기 시작하면 일시정지(SIGSTOP), 5분 연속 조용하면 재개(SIGCONT).
    남은 메모리가 두 번 연속 바닥이거나 일시정지가 PAUSE_MAX_S를 넘으면 우리 런을 끝낸다(나중에 다시 돈다).
    일시정지 상한은 GPU 상태 확인이 실패해도 지킨다. 그 밖에 확인이 실패한 때는 아무것도 하지 않는다.
    일시정지 중이 아닌 시간으로 런 로그가 STALL_S 동안 늘지 않으면 멈춘 런으로 보고 SIGTERM을 보낸 뒤 STALLED를
    돌려준다(기다림과 SIGKILL은 부르는 쪽의 wait_end). 양보로 SIGTERM을 보냈으면 True, 런이 스스로 끝났으면 False.
    paused: 일시정지해 둔 런을 적는 공유 dict(pgid → tag). 큐가 종료 신호를 받으면 이것을 보고 놓아 준다."""
    if paused is None:
        paused = {}
    hot = quiet = low = 0
    stopped, t_stop = False, 0.0

    def log_size():
        try:
            return (LOGS / f"{tag}.log").stat().st_size
        except OSError:
            return None
    size, t_prog = log_size(), time.time()      # 진행 기준: 런 로그 크기가 마지막으로 바뀐 시각
    while pr.poll() is None:
        time.sleep(30)
        if not stopped:
            s = log_size()
            if s is not None and s != size:
                size, t_prog = s, time.time()
            elif s is not None and time.time() - t_prog > STALL_S:
                try:        # 신호를 먼저 보낸다(로그 쓰기가 실패해도 멈춘 런은 끝낸다)
                    os.killpg(pr.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                paused.pop(pr.pid, None)
                try:
                    say(f"[warn] {tag} 런 로그가 {STALL_S // 60}분 넘게 늘지 않음 → 멈춘 런으로 보고 끝냄(실패로 셈)")
                except Exception:
                    pass
                return STALLED
        if gpu in RSV.current(say):     # GPU 비워 두기(머리말): 양보와 같이 끝내고 나중에 다시 돈다
            try:        # 신호를 먼저 보낸다(로그 쓰기가 실패해도 비운다)
                if stopped:
                    os.killpg(pr.pid, signal.SIGCONT)
                os.killpg(pr.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            paused.pop(pr.pid, None)
            try:
                say(f"[yield] {tag} GPU {gpu} 비워 두기 → 우리 런 중단(다시 돈다)")
            except Exception:
                pass
            return True
        st = gpu_state(gpu, exclude={pr.pid})
        too_long = stopped and time.time() - t_stop > PAUSE_MAX_S
        if st is not None:
            low = low + 1 if st[2] < a.kill_free_gb else 0
        mem_low = st is not None and low >= 2
        if mem_low or too_long:
            why = f"남은 메모리 {st[2]:.1f}GB" if mem_low else f"일시정지 {PAUSE_MAX_S // 3600}시간 넘음"
            try:        # 신호를 먼저 보낸다(로그 쓰기가 실패해도 양보한다)
                if stopped:
                    os.killpg(pr.pid, signal.SIGCONT)
                os.killpg(pr.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            paused.pop(pr.pid, None)
            try:
                say(f"[yield] {tag} {why} → 우리 런 중단(다시 돈다)")
            except Exception:
                pass
            return True
        if st is None:
            continue
        busy_other = st[0]
        hot = hot + 1 if busy_other else 0
        quiet = quiet + 1 if not busy_other else 0
        try:
            if not stopped and hot >= 2:
                paused[pr.pid] = tag        # 먼저 적는다(그 사이에 종료 신호가 와도 놓치지 않게)
                os.killpg(pr.pid, signal.SIGSTOP)
                stopped, t_stop = True, time.time()
                try:        # 로그를 쓰지 못해도 감시는 계속한다(신호·상태는 이미 바꿨다)
                    say(f"[pause] {tag} 다른 사용자가 GPU {gpu} 사용 시작 → 일시정지")
                except OSError:
                    pass
            elif stopped and quiet >= 10:
                os.killpg(pr.pid, signal.SIGCONT)
                paused.pop(pr.pid, None)
                stopped = False
                t_prog = time.time()        # 일시정지한 시간은 진행 없음으로 세지 않는다
                try:
                    say(f"[resume] {tag} 5분간 조용함 → 재개")
                except OSError:
                    pass
        except ProcessLookupError:      # 그 사이에 런이 끝났다(다음 확인에서 빠져나간다)
            paused.pop(pr.pid, None)
    paused.pop(pr.pid, None)
    return False


def release_paused_orphans(say):
    """큐 시작 때: 일시정지(SIGSTOP)된 채 남은 우리 train.py(큐가 죽거나 교체될 때 남는다)를 처리한다. 그대로 두면 새 큐는
    그 GPU를 큐 밖 우리 프로세스로 보고 계속 기다리고, 그 key는 도는 것으로 보여 다시 돌지 않는다.
    태그의 GPU에서 다른 사용자가 계산 중이거나 확인이 안 되면 재개 뒤 끝내고(나중에 다시 돈다), 아니면 재개만 한다."""
    try:
        out = subprocess.run(["ps", "-u", ME, "-o", "pid=,pgid=,stat=,args="], capture_output=True, text=True,
                             errors="replace", timeout=30).stdout
    except Exception as e:
        say(f"[orphan] ps 실패 {e!r} → 일시정지된 런을 확인하지 못함")
        return
    groups = {}
    for line in out.splitlines():
        f = line.split(None, 3)
        if len(f) < 4 or "code/lm/train.py" not in f[3] or "T" not in f[2]:
            continue
        try:
            pid, pgid = int(f[0]), int(f[1])
        except ValueError:
            continue
        groups.setdefault(pgid, [set(), f[3]])[0].add(pid)
    for pgid, (pids, args) in sorted(groups.items()):
        t = args.split()
        tag = t[t.index("--tag") + 1] if "--tag" in t[:-1] else None
        m = re.search(r"_g(\d+)_s\d+$", tag or "")
        st = gpu_state(int(m.group(1)), exclude=frozenset(pids)) if m else None
        release = st is None or st[0]
        try:
            os.killpg(pgid, signal.SIGCONT)
            if release:
                os.killpg(pgid, signal.SIGTERM)
        except OSError:
            continue
        if m is None:
            why = "태그에서 GPU를 못 읽음 → 재개 뒤 끝냄(나중에 다시 돈다)"
        elif st is None:
            why = f"GPU {m.group(1)} 상태 확인 실패 → 재개 뒤 끝냄(나중에 다시 돈다)"
        elif st[0]:
            why = f"GPU {m.group(1)}에서 다른 사용자가 계산 중 → 재개 뒤 끝냄(나중에 다시 돈다)"
        else:
            why = "재개(큐 밖 런으로 끝까지 돈다)"
        say(f"[orphan] 일시정지된 채 남은 런 pgid {pgid} {tag}: {why}")


def reserve_cfg():
    """GPU 비워 두기 설정. 파일이 없거나 읽히지 않으면 None(꺼짐)."""
    try:
        with open(RESERVE_CFG, encoding="utf-8") as f:
            c = json.load(f)
        return {"users": {str(u) for u in c["users"]}, "gpus": frozenset(int(g) for g in c["gpus"]),
                "base": {str(s) for s in c.get("baseline_sessions", [])},
                "quiet": float(c.get("quiet_s", RESERVE_QUIET_S))}
    except Exception:
        return None


def reserve_signals(cfg):
    """비워 둘 이유 목록(없으면 빈 목록). 확인이 안 되면 예외. 사용자 이름은 로그에 적지 않는다.
    ① 지정 사용자의 새 접속 세션(설정할 때 있던 세션 빼고, 상태가 closing이 아닌 것. closing은 접속을 끊고 남은
    프로세스만 있는 세션이다) ② 어느 GPU에서든 지정 사용자의 프로세스."""
    why = []
    r = subprocess.run(["loginctl", "list-sessions", "--no-legend"], capture_output=True, text=True,
                       errors="replace", timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"loginctl list-sessions rc={r.returncode}")
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) < 3 or f[2] not in cfg["users"] or f[0] in cfg["base"]:
            continue
        s = subprocess.run(["loginctl", "show-session", f[0], "-p", "State"], capture_output=True, text=True,
                           errors="replace", timeout=30)
        if s.returncode != 0:       # 그 사이에 없어진 세션
            continue
        state = s.stdout.strip().partition("=")[2]
        if state != "closing":
            why.append(f"지정 사용자의 새 접속 세션 {f[0]}({state or '상태 모름'})")
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                       text=True, errors="replace", timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"nvidia-smi rc={r.returncode}")
    for pid in r.stdout.split():
        if not pid.isdigit():
            continue
        user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True,
                              timeout=30).stdout.strip()
        if user in cfg["users"]:
            why.append(f"지정 사용자의 GPU 프로세스 pid {pid}")
    return why


class Reserve:
    """GPU 비워 두기 상태(머리말). current()는 지금 비워 둘 GPU 집합을 돌려주고 예외를 내지 않는다."""

    def __init__(self, cfg_fn=reserve_cfg, sig_fn=reserve_signals, clock=time.time):
        self.cfg_fn, self.sig_fn, self.clock = cfg_fn, sig_fn, clock
        self.lock = threading.Lock()
        self.on, self.gpus = False, frozenset()
        self.t_check = self.t_seen = self.t_fail_log = -1e18

    def current(self, say):
        with self.lock:
            try:
                now = self.clock()
                if now - self.t_check < RESERVE_CHECK_S:
                    return self.gpus if self.on else frozenset()
                self.t_check = now
                cfg = self.cfg_fn()
                if cfg is None:
                    if self.on:
                        self.on = False
                        say(f"[reserve] 설정 파일 없음 → 비워 두기 끝, GPU {sorted(self.gpus)} 다시 씀")
                    return frozenset()
                try:
                    why = self.sig_fn(cfg)
                except Exception as e:
                    why = None
                    if now - self.t_fail_log >= 600:
                        self.t_fail_log = now
                        say(f"[reserve] 감지 실패 {e!r} → 직전 상태 유지(비워 두는 중 {self.on})")
                if why:
                    self.t_seen = now
                    if not self.on or cfg["gpus"] != self.gpus:
                        self.on, self.gpus = True, cfg["gpus"]
                        say(f"[reserve] {'; '.join(why)[:300]} → GPU {sorted(self.gpus)} 비워 둠"
                            "(우리 런 끝냄, 새 런 안 잡음)")
                elif why is not None and self.on and now - self.t_seen >= cfg["quiet"]:
                    self.on = False
                    say(f"[reserve] 새 접속·GPU 사용 없이 {cfg['quiet'] / 60:.0f}분 → GPU {sorted(self.gpus)} 다시 씀")
                return self.gpus if self.on else frozenset()
            except Exception:
                return self.gpus if self.on else frozenset()


RSV = Reserve()


def reserve_orphan_groups(ps_out, kids, gpus):
    """ps 출력(pid pgid etimes args)에서 비워 둘 GPU의 큐 밖 우리 train.py 프로세스 그룹 [(pgid, 태그, GPU)].
    이 큐가 띄운 런(kids, pgid = pid)과 ORPHAN_MIN_AGE_S보다 젊은 그룹은 뺀다."""
    groups = {}
    for line in ps_out.splitlines():
        f = line.split(None, 3)
        if len(f) < 4 or "code/lm/train.py" not in f[3]:
            continue
        try:
            pgid, age = int(f[1]), int(f[2])
        except ValueError:
            continue
        g = groups.setdefault(pgid, [0, f[3]])
        g[0] = max(g[0], age)
    out = []
    for pgid, (age, args) in sorted(groups.items()):
        if pgid in kids or age < ORPHAN_MIN_AGE_S:
            continue
        t = args.split()
        tag = t[t.index("--tag") + 1] if "--tag" in t[:-1] else None
        m = re.search(r"_g(\d+)_s\d+$", tag or "")
        if m and int(m.group(1)) in gpus:
            out.append((pgid, tag, int(m.group(1))))
    return out


def cmd_reserve(a):
    """GPU 비워 두기 설정과 지금 감지되는 이유를 보여 준다(아무것도 바꾸지 않는다)."""
    cfg = reserve_cfg()
    if cfg is None:
        print(f"설정 파일 없음 또는 읽기 실패({RESERVE_CFG}) → 꺼짐")
        return
    print(f"켜짐: GPU {sorted(cfg['gpus'])}, 지정 사용자 {len(cfg['users'])}명, 뺄 세션 {sorted(cfg['base'])}, "
          f"조용 시간 {cfg['quiet']:.0f}초")
    try:
        why = reserve_signals(cfg)
    except Exception as e:
        print(f"감지 실패: {e!r}")
        return
    print("지금 비워 둘 이유: " + ("; ".join(why) if why else "없음"))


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
    paused = {}                 # 일시정지해 둔 런: pgid → 태그. 종료 신호를 받으면 놓아 준다
    own_wait = {}               # GPU → [큐 밖 우리 프로세스 때문에 기다리기 시작한 시각, 경고했나]
    stop_all = threading.Event()
    last_busy = [time.time()]   # 마지막으로 할 일이 있었던 시각(모든 작업자가 함께 본다)
    log = open(LOGS / f"{HOST}_queue.log", "a", encoding="utf-8")
    log_lock = threading.RLock()

    def say(msg):
        with log_lock:
            log.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")
            log.flush()

    def expired(f):
        """두 곳 실패 제외의 기한(마지막 실패 뒤 EXCL_RETRY_S)이 지났나."""
        return time.time() - f["t"] >= EXCL_RETRY_S

    def excluded_for_good(k):
        """이번 큐에서 다시 돌리지 않는 key(모두 FAIL_MAX번 실패). 할 일로 세지 않는다."""
        f = failed.get(k)
        return f is not None and f["n"] >= FAIL_MAX

    def excluded(k):
        """지금 주지 않는 key: 이번 큐에서 제외했거나, 서로 다른 GPU 두 곳에서 실패하고 기한이 아직 안 지남.
        기한이 지나도 gpus·n은 지우지 않는다(다음 실패에서 바로 FAIL_MAX에 닿는다)."""
        f = failed.get(k)
        if f is None:
            return False
        return f["n"] >= FAIL_MAX or (len(f["gpus"]) >= FAIL_GPUS and not expired(f))

    def gpu_ok(k, gpu):
        # 실패한 GPU에는 그 key를 주지 않는다. 큐의 GPU 모두에서 실패했거나(GPU가 하나뿐인 큐) 두 곳 실패 제외의
        # 기한이 지났으면 그대로 준다
        f = failed.get(k)
        return (f is None or gpu not in f["gpus"] or set(slots) <= f["gpus"]
                or (len(f["gpus"]) >= FAIL_GPUS and expired(f)))

    def auto(plan, res):
        new = []
        fams = sorted({family(i) for i in plan if i["group"] in REFINABLE}, key=str)
        for fam in fams:
            new += refine(fam, plan + new, res, say)
        if new:
            append_plan(new)
        return plan + new

    def has_work():
        """할 일이 있나: 이 큐가 돌리는 런, 큐 밖에서 도는 우리 train.py(확인이 안 되면 있다고 본다),
        이번 큐에서 제외되지 않은 결과 없는 계획 key(두 곳 실패로 기한까지 제외 중인 key 포함: 기다리면 다시 준다).
        격자가 끝나면 보강 런이 생기므로 auto도 부른다. 할 일이 없는 상태가 IDLE_EXIT_S를 넘으면 stop_all을 세운다."""
        with lock:
            res = results()
            plan = auto(read_plan(), res)
            alive = alive_keys()
            work = (bool(running) or alive is None or bool(alive)
                    or any(not excluded_for_good(k) for k in pending_keys(plan, res)))
            now = time.time()
            if work:
                last_busy[0] = now
            elif now - last_busy[0] > IDLE_EXIT_S and not stop_all.is_set():
                stop_all.set()
                say(f"[queue] 할 일 없음 {IDLE_EXIT_S // 60}분 → 종료")
            return work

    def next_job(gpu):
        """이 GPU가 돌릴 (항목, key). 없으면 (None, None), 도는 train.py를 확인하지 못하면 (RETRY, None)."""
        with lock:
            res = results()
            plan = auto(read_plan(), res)
            alive = alive_keys()
            if alive is None:       # 큐 밖에서 도는 런을 모르면 중복으로 돌릴 수 있어서 잡지 않는다
                return RETRY, None
            pend = [(i["prio"], n, i) for n, i in enumerate(plan) if not i.get("marker")]
            for _, _, i in sorted(pend, key=lambda t: (t[0], t[1])):
                k = key_of(i)
                if k not in res and k not in running and k not in alive and not excluded(k) and gpu_ok(k, gpu):
                    f = failed.get(k)
                    if f is not None and len(f["gpus"]) >= FAIL_GPUS:
                        # 로그를 먼저 쓴다: 로그 쓰기가 실패해도 key를 잡지 않은 채 예외가 나야 running에 남지 않는다
                        say(f"[retry] {k} 두 곳 실패 뒤 {EXCL_RETRY_S // 3600}시간 지남 → GPU {gpu}에 한 번 더"
                            f"(실패 {f['n']}번, GPU {sorted(f['gpus'])}, 또 실패하면 이번 큐에서 제외)")
                    running.add(k)
                    last_busy[0] = time.time()
                    return i, k
        return None, None

    def summary(why):
        """끝날 때 요약: 결과 없는 계획 key 수, 제외된 key(이번 큐 전체 또는 기한까지), 보강이 아직 없는 본 실험 묶음."""
        res = results()
        plan = read_plan()
        pend = pending_keys(plan, res)
        ex = sorted(k for k in pend if excluded(k))
        good = sum(excluded_for_good(k) for k in ex)
        say(f"[summary] {why}: 결과 없는 계획 key {len(pend)}개, 제외된 key {len(ex)}개"
            f"(이번 큐에서 {good}개, 기한까지 {len(ex) - good}개)")
        for k in ex[:20]:
            kind = "이번 큐에서" if excluded_for_good(k) else f"기한까지(마지막 실패 {time.strftime('%m-%d %H:%M', time.localtime(failed[k]['t']))})"
            say(f"[summary] 제외 {kind}: {k} (실패 {failed[k]['n']}번, GPU {sorted(failed[k]['gpus'])})")
        if len(ex) > 20:
            say(f"[summary] 제외된 key {len(ex) - 20}개 더 있음")
        for fam, miss in sorted(unrefined(plan).items(), key=str):
            say(f"[summary] 보강 전 묶음: {fam} ({miss} 없음)")

    def on_signal(signum, frame):
        """종료 신호: 일시정지해 둔 런은 재개 뒤 끝내고(나중에 다시 돈다), 요약을 남기고 바로 끝난다.
        일시정지하지 않은 train.py는 별도 세션이라 건드리지 않는다(큐 밖 런으로 끝까지 돈다)."""
        try:
            for pgid, t in list(paused.items()):
                try:
                    os.killpg(pgid, signal.SIGCONT)
                    os.killpg(pgid, signal.SIGTERM)
                    say(f"[signal] {t} 일시정지해 둔 런 놓아 줌(SIGCONT 뒤 SIGTERM, 나중에 다시 돈다)")
                except OSError:
                    pass
            got = lock.acquire(timeout=10)      # 작업자가 잠금을 쥐고 있으면 잠시 기다린다(못 얻어도 요약은 남긴다)
            try:
                summary("종료 신호")
            except Exception as e:
                say(f"[summary] 요약 실패 {e!r}")
            finally:
                if got:
                    lock.release()
            say(f"[queue] 종료 신호로 끝남(신호 {signum})")
        finally:
            os._exit(0)

    def stop_file():
        try:
            return STOP.exists()
        except OSError:         # 파일 시스템 오류 한 번으로 작업자를 잃지 않는다
            return False

    def wait_end(pr, tag, k, signaled):
        """런이 끝나기를 기다려 종료 코드를 돌려준다. signaled(양보·멈춤으로 우리가 SIGTERM을 보냄)이면 KILL_WAIT_S 안에
        안 끝날 때 프로세스 그룹에 SIGKILL을 보낸다. 양보 모드에서는 런이 스스로 끝난 뒤에 부르므로 곧바로 돌아온다.
        SIGKILL 뒤에도 KILLED_WAIT_S 안에 안 끝나면(D 상태 등) 기다리지 않고 -9를 돌려준다(그 프로세스는 큐 밖 우리
        프로세스로 남아 그 GPU를 막고, alive_keys가 그 key의 중복을 막는다)."""
        if not signaled:
            return pr.wait()
        try:
            return pr.wait(timeout=KILL_WAIT_S)
        except subprocess.TimeoutExpired:
            pass
        try:        # 신호를 먼저 보낸다(로그 쓰기가 실패해도 끝낸다)
            os.killpg(pr.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            say(f"[warn] {tag} SIGTERM 뒤 {KILL_WAIT_S}초 안에 안 끝남 → 프로세스 그룹에 SIGKILL")
        except Exception:
            pass
        try:
            return pr.wait(timeout=KILLED_WAIT_S)
        except subprocess.TimeoutExpired:
            try:
                say(f"[warn] {tag} {k} SIGKILL 뒤에도 {KILLED_WAIT_S}초 안에 안 끝남 → 기다리지 않음(사람이 확인)")
            except Exception:
                pass
            return -9

    def rest(sec):
        """sec초 쉰다(30초마다 STOP_LM과 큐 종료를 확인)."""
        end = time.time() + sec
        while time.time() < end and not stop_file() and not stop_all.is_set():
            time.sleep(30)

    def note_own_wait(gpu, tag, st):
        """큐 밖 우리 프로세스 때문에 한 GPU를 OWN_WARN_S 넘게 기다리면 한 번 경고한다(멈춘 채 남은 런일 수 있다)."""
        if st is None:
            return
        with lock:
            if not st[1]:
                own_wait.pop(gpu, None)
                return
            w = own_wait.setdefault(gpu, [time.time(), False])
            if not w[1] and time.time() - w[0] > OWN_WARN_S:
                w[1] = True
                say(f"[warn] {tag} 큐 밖 우리 프로세스 때문에 GPU {gpu} 대기 {OWN_WARN_S // 3600}시간 넘음"
                    "(멈춘 채 남은 런인지 사람이 확인)")

    def worker(gpu, sid):
        tag = f"{HOST}_g{gpu}_s{sid}"
        waited = retried = consec = 0
        last_err = [None, 0.0]
        why = "예외로 끝남"
        try:
            while True:
                if stop_file():
                    why = "STOP_LM 있음 → 끝남"
                    break
                if stop_all.is_set():
                    why = f"큐에 할 일 없음 {IDLE_EXIT_S // 60}분 → 끝남"
                    break
                k = pid = None
                try:
                    if not has_work():
                        time.sleep(30)      # 런이 끝나거나 감시 스크립트가 계획을 넣으면 할 일이 생긴다
                        continue
                    if gpu in RSV.current(say):     # GPU 비워 두기(머리말): 새 런을 잡지 않는다
                        if waited % 20 == 0:
                            say(f"[wait] {tag} GPU {gpu} 비워 두는 중")
                        waited += 1
                        time.sleep(60)
                        continue
                    if a.polite:        # 자기 GPU를 쓸 수 있을 때만 런을 잡는다(잡은 채 기다리면 다른 GPU가 못 돌린다)
                        with lock:
                            ex = frozenset(mine)
                        st = gpu_state(gpu, exclude=ex)
                        note_own_wait(gpu, tag, st)
                        if st is None or st[0] or st[1] or st[2] < a.min_free_gb:
                            if waited % 20 == 0:
                                say(f"[wait] {tag} (다른 사용자 계산, 큐 밖 우리 프로세스, 남은 GB) = {st}")
                            waited += 1
                            time.sleep(60)
                            continue
                        waited = 0
                    item, k = next_job(gpu)
                    if item is RETRY:
                        if retried % 20 == 0:
                            say(f"[wait] {tag} 도는 train.py 확인(ps) 실패 → 런을 잡지 않고 60초 뒤 다시")
                        retried += 1
                        time.sleep(60)
                        continue
                    retried = 0
                    if item is None:
                        time.sleep(30)      # 남은 key를 다른 슬롯이 돌리는 중이거나 이 GPU에서 실패한 key뿐
                        continue
                    # torch.compile 작업자는 기본이 런마다 최대 32개라 공용 서버에서는 8개로 줄인다
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                               TORCHINDUCTOR_COMPILE_THREADS="8")
                    t0 = time.time()
                    say(f"[start] {tag} {item['group']}/{item['stage']} {k}")
                    preempted = stalled = False
                    with open(LOGS / f"{tag}.log", "a", encoding="utf-8") as out:
                        pr = subprocess.Popen([sys.executable, str(ROOT / "code" / "lm" / "train.py"),
                                               *cli_of(item, tag)],
                                              env=env, stdout=out, stderr=out, start_new_session=True)
                        pid = pr.pid
                        with lock:
                            mine.add(pid)
                        if a.polite:
                            r = watch_polite(pr, gpu, tag, a, say, paused)
                            preempted, stalled = r is True, r == STALLED
                        rc = wait_end(pr, tag, k, preempted or stalled)
                    fail = rc != 0 and not preempted       # 멈춘 런으로 끝낸 것은 실패로 센다
                    with lock:
                        mine.discard(pid)
                        running.discard(k)
                        paused.pop(pid, None)
                        last_busy[0] = time.time()      # 30분은 마지막 런이 끝난 때부터 센다
                        note, newly = "", False
                        if fail:
                            was = excluded(k)
                            f = failed.setdefault(k, {"gpus": set(), "n": 0, "t": 0.0})
                            f["gpus"].add(gpu)
                            f["n"] += 1
                            f["t"] = time.time()
                            newly = not was and excluded(k)
                            note = f" 실패 {f['n']}번째, 실패한 GPU {sorted(f['gpus'])}"
                        how = " 양보로 중단" if preempted else " 멈춘 런으로 끝냄" if stalled else ""
                        say(f"[end rc={rc}{how}{note} {time.time() - t0:.0f}s] {tag} {k}")
                        if newly:
                            if f["n"] >= FAIL_MAX:
                                say(f"[exclude] {k} 실패 {f['n']}번(GPU {sorted(f['gpus'])}) → 이번 큐에서 다시 돌리지 않음"
                                    "(큐를 다시 띄우면 풀린다)")
                            else:
                                say(f"[exclude] {k} 실패 {f['n']}번(GPU {sorted(f['gpus'])}) → {EXCL_RETRY_S // 3600}시간 동안"
                                    " 돌리지 않음(그 뒤 한 번 더, 또 실패하면 이번 큐에서 제외)")
                    k = pid = None
                    consec = consec + 1 if fail else 0
                    if rc != 0:
                        time.sleep(30)      # 같은 오류로 계획을 연달아 태우지 않도록
                    if consec >= CONSEC_FAIL:
                        say(f"[warn] {tag} 연속 실패 {consec}번 → {CONSEC_REST_S // 60}분 쉼")
                        consec = 0
                        rest(CONSEC_REST_S)
                except Exception as e:
                    # 작업자를 잃지 않는다. 잡은 key와 띄운 pid를 정리하고 60초 뒤 다시 돈다. train.py가 아직 돌면
                    # gpu_state가 큐 밖 우리 프로세스로 보고 기다리고, alive_keys가 중복을 막는다
                    try:
                        with lock:
                            last_busy[0] = time.time()      # 런 중에 난 예외면 30분은 지금부터 센다
                            if k is not None:
                                running.discard(k)
                            if pid is not None:
                                mine.discard(pid)
                                if paused.pop(pid, None) is not None:   # 일시정지한 채 두면 아무도 재개하지 않는다
                                    for s in (signal.SIGCONT, signal.SIGTERM):
                                        try:
                                            os.killpg(pid, s)
                                        except OSError:
                                            pass
                        now = time.time()
                        if repr(e) != last_err[0] or now - last_err[1] >= 600:     # 같은 오류는 10분에 한 번만
                            last_err[:] = [repr(e), now]
                            tb = " | ".join(traceback.format_exc().strip().splitlines()[-3:])
                            say(f"[error] {tag} {e!r} | {tb}")
                    except Exception:
                        pass
                    time.sleep(60)
        finally:
            say(f"[exit] {tag} {why}")

    def reserve_enforcer():
        """30초마다: 비워 둘 GPU에서 도는 큐 밖 우리 train.py(큐를 다시 띄우기 전에 시작한 런 등)를 끝낸다(나중에 다시
        돈다). 이 큐가 띄운 런은 watch_polite가 끝낸다. SIGTERM 뒤 KILL_WAIT_S 안에 안 끝나면 SIGKILL."""
        sent, t_err = {}, -1e18      # pgid → SIGTERM 보낸 시각
        while True:
            time.sleep(30)
            try:
                gpus = RSV.current(say)
                now = time.time()
                for pgid, t in list(sent.items()):
                    try:
                        os.killpg(pgid, 0)
                    except OSError:
                        sent.pop(pgid, None)        # 끝났다
                        continue
                    if now - t > KILL_WAIT_S:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except OSError:
                            pass
                        sent.pop(pgid, None)
                        say(f"[reserve] 큐 밖 런 pgid {pgid} SIGTERM 뒤 {KILL_WAIT_S}초 안에 안 끝남 → SIGKILL")
                if not gpus:
                    continue
                with lock:
                    kids = set(mine)
                out = subprocess.run(["ps", "-u", ME, "-o", "pid=,pgid=,etimes=,args="], capture_output=True,
                                     text=True, errors="replace", timeout=30).stdout
                for pgid, tag, g in reserve_orphan_groups(out, kids, gpus):
                    if pgid in sent:
                        continue
                    for s in (signal.SIGCONT, signal.SIGTERM):
                        try:
                            os.killpg(pgid, s)
                        except OSError:
                            pass
                    sent[pgid] = now
                    say(f"[reserve] 큐 밖 런 pgid {pgid} {tag}: GPU {g} 비워 두기 → 끝냄(나중에 다시 돈다)")
            except Exception as e:
                if time.time() - t_err >= 600:
                    t_err = time.time()
                    try:
                        say(f"[reserve] 큐 밖 런 확인 실패 {e!r}")
                    except Exception:
                        pass

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, on_signal)
    release_paused_orphans(say)
    threading.Thread(target=reserve_enforcer, daemon=True).start()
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
        if STOP.exists():
            why = "STOP_LM"
        elif stop_all.is_set():
            why = "할 일 없음"
        else:
            why = "작업자 종료"
        summary(why)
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
    sub.add_parser("reserve", help="GPU 비워 두기 설정과 지금 감지되는 이유(바꾸지 않음)").set_defaults(f=cmd_reserve)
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
