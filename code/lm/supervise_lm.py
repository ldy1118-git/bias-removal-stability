"""본 실험 감시자(설계 §11, 2026-12-25 재검토). 관문 통과 뒤 watch_gate.py가 끝나도 계획이 다 끝날 때까지 큐를 살려 둔다.
watch_gate.py와 따로 도는 프로세스다(지금 도는 watch_gate.py는 건드리지 않는다).

    nohup setsid python code/lm/supervise_lm.py > logs_lm/supervise_stdout.log 2>&1 < /dev/null &

- 300초마다 확인한다. 남은 일 = 결과 없는 계획 key(표식 제외), 또는 경계 보강의 마지막 단계(seeds, 항목이나 표식)가
  계획에 아직 없는 본 실험 묶음(큐가 보강이나 표식을 덧붙여야 끝난다).
- 남은 일이 있는데 큐가 죽어 있으면 다시 띄운다. 최대 6번, 간격 30분 이상(다시 띄우면 큐의 실패 기록이 풀려서
  늘 실패하는 런도 다시 돌기 때문). 상한에 걸리면 더 띄우지 않고 감시만 한다. 일시적인 장애로 두 곳에서 실패한
  key는 큐가 살아 있는 동안에도 4시간 뒤 한 번 더 돈다(queue_lm.py 머리말의 '실패'). STOP_LM이 있으면 띄우지 않고
  횟수도 세지 않는다.
- 남은 일이 없고 큐와 watch_gate.py가 모두 죽어 있으면 끝난다(watch_gate.py가 살아 있으면 본 실험 계획이 나중에
  들어올 수 있어서 기다린다).
- 6시간마다 상태를 한 줄 남긴다. 하나만 뜬다(results_lm/supervise.lock). 로그: logs_lm/supervise.log
- fp32 관문 16칸이 다 차면 최종 판정을 results_lm/analysis_gate_fp32_final.json에 한 번 남긴다(관문은 5/16칸에서
  통과했다. 나머지 칸을 채운 판정도 기록으로 남기려는 것이고, 계획에는 영향이 없다).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_lm as q  # noqa: E402
from common import LOGS, RES, ROOT, run_key  # noqa: E402

POLL_S = 300
RESTART_MAX = 6
RESTART_GAP_S = 30 * 60
STATUS_S = 6 * 3600
# 큐 슬롯. 2026-12-30 GPU 4~7번을 더했다(다른 사용자 실험이 끝나 비었고 사용자가 정함, 같은 V100-SXM2-32GB. 설계 §11).
SLOTS = "0,1,2,3,4,5,6,7"
USER = os.environ.get("USER", "")
GATE_FINAL = "analysis_gate_fp32_final"
GATE_KEYS = [run_key(256, b, qk, lr, 0, precision="fp32")
             for lr in (1e-2, 3e-2, 1e-1, 3e-1) for b in (True, False) for qk in (False, True)]


def log(msg: str):
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(LOGS / "supervise.log", "a", encoding="utf-8") as f:
            f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")
    except Exception as e:      # 로그를 못 써도 감시는 이어 간다(stdout 로그에는 남는다)
        try:
            print(f"로그 쓰기 실패 {e!r}: {msg}", flush=True)
        except Exception:       # 디스크가 가득 차면 stdout 쓰기도 실패한다(감시자를 잃지 않게 삼킨다)
            pass


def pgrep(pattern: str):
    """명령줄에 pattern이 든 우리 프로세스가 있나. 확인이 안 되면 None."""
    try:
        r = subprocess.run(["pgrep", "-u", USER, "-f", pattern], capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    if r.returncode == 0:
        return bool(r.stdout.strip())
    return False if r.returncode == 1 else None


def queue_alive():
    return pgrep("code/lm/queue_lm.py run")


def gate_alive():
    return pgrep("code/lm/watch_gate.py")


def start_queue():
    """watch_gate.start_queue와 같은 명령으로 큐를 띄운다(슬롯만 SLOTS, 12-30부터 GPU 0~7)."""
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    with open(LOGS / "queue_stdout.log", "a", encoding="utf-8") as out:
        subprocess.Popen([sys.executable, str(ROOT / "code" / "lm" / "queue_lm.py"), "run", "--slots", SLOTS,
                          "--polite", "--min-free-gb", "18"], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)


def gate_final(st: dict, res: dict):
    """fp32 관문 16칸이 다 차면 최종 판정을 한 번 남긴다. 실패해도 다시 하지 않는다(로그에 남긴다)."""
    if st["gate_final"]:
        return
    if (RES / f"{GATE_FINAL}.json").exists():
        st["gate_final"] = True
        return
    if not all(k in res for k in GATE_KEYS):
        return
    st["gate_final"] = True
    try:
        r = subprocess.run([sys.executable, str(ROOT / "code" / "lm" / "analyze_lm.py"), "gate", "--precision", "fp32",
                            "--out", GATE_FINAL], cwd=ROOT, capture_output=True, text=True, errors="replace",
                           timeout=1800)
        lines = [x for x in r.stdout.splitlines() if x.startswith("관문(") or x.startswith("단서:")]
        log(f"fp32 관문 16칸 다 참 → 최종 판정 {GATE_FINAL}.json(rc={r.returncode}): " + " / ".join(lines)[-600:])
    except Exception as e:
        log(f"fp32 관문 최종 판정 실패 {e!r}")


def check(st: dict) -> bool:
    """한 번 확인한다. 감시를 끝낼 때 True."""
    now = time.time()
    plan, res = q.read_plan(), q.results()
    gate_final(st, res)
    pend, unref = q.pending_keys(plan, res), q.unrefined(plan)
    work = bool(pend or unref)
    stop = q.STOP.exists()
    if stop != st["stop"]:
        if stop:
            log("STOP_LM 있음 → 큐를 다시 띄우지 않음(횟수도 세지 않음)")
        elif st["stop"] is not None:
            log("STOP_LM 없어짐 → 다시 감시")
        st["stop"] = stop
    qa = queue_alive()
    if st["status_at"] is None or now - st["status_at"] >= STATUS_S:
        st["status_at"] = now
        keys = {q.key_of(i) for i in plan if not i.get("marker")}
        alive = q.alive_keys()
        n_alive = "확인 실패" if alive is None else len(alive)
        log(f"[status] 완료 {len(keys) - len(pend)}/{len(keys)}, 보강 전 묶음 {len(unref)}개, 도는 train.py {n_alive}, "
            f"큐 생존 {qa}, 재시작 {st['restarts']}번")
    if qa is None:
        if not st["pgrep_fail"]:
            log("큐 생존 확인(pgrep) 실패 → 다음 확인 때 다시")
        st["pgrep_fail"] = True
        return False
    st["pgrep_fail"] = False
    if qa:
        return False
    if work:
        if stop:
            return False
        if st["restarts"] >= RESTART_MAX:
            if not st["capped"]:
                st["capped"] = True
                log(f"큐가 죽어 있고 남은 일이 있으나 재시작 {RESTART_MAX}번을 다 씀 → 더 띄우지 않고 감시만 함(사람이 확인)")
            return False
        if st["restart_at"] is not None and now - st["restart_at"] < RESTART_GAP_S:
            return False
        st["restarts"] += 1
        st["restart_at"] = now
        log(f"큐가 죽어 있음(결과 없는 key {len(pend)}개, 보강 전 묶음 {len(unref)}개) → 다시 띄움({st['restarts']}번째)")
        start_queue()
        return False
    ga = gate_alive()
    return ga is False      # watch_gate.py가 살아 있거나 확인이 안 되면 기다린다


def main():
    import fcntl     # 서버(리눅스)에서만 쓴다
    LOGS.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    lockf = open(RES / "supervise.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("다른 감시자가 이미 돌고 있다(results_lm/supervise.lock)")
    log(f"감시 시작: {POLL_S}초마다 확인, 큐 재시작 최대 {RESTART_MAX}번(간격 {RESTART_GAP_S // 60}분 이상)")
    st = {"restarts": 0, "restart_at": None, "capped": False, "stop": None, "status_at": None, "pgrep_fail": False,
          "gate_final": False}
    while True:
        try:
            if check(st):
                break
        except Exception as e:
            log(f"[error] {e!r} | " + " | ".join(traceback.format_exc().strip().splitlines()[-3:]))
        time.sleep(POLL_S)
    log("모든 계획 끝 → 감시 끝")
    lockf.close()


if __name__ == "__main__":
    main()
