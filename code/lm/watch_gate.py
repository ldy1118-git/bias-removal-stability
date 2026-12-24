"""fp32 관문 감시(설계 §6, §11). 서버에서 nohup으로 띄워 둔다.

P1(fp16) 관문은 2026-12-25 00:31에 불통이었다(QK-norm 있음 런이 fp16 표현 범위를 넘어 발산). 그래서 같은 16칸을
fp32로 보는 fp32 관문(큐 그룹 p1f32와 p2의 fp32 런)을 두었다. 이 스크립트는 관문 칸에 새 결과가 생길 때마다
`analyze_lm.py gate --precision fp32`로 판정한다(판정 규칙은 analyze_lm.cmd_gate의 설명, 결과를 보기 전에 정함).
  통과      → 본 실험(m256, m512, m768_qkoff, m768_qkon)과 선택 실험 S1을 큐 계획에 추가한다(정밀도 common.MAIN_PRECISION).
  사람 확인·불통 → 아무것도 추가하지 않고 기록만 남긴다.
  결과 부족 → 기다린다.
큐가 멈춰 있으면 다시 띄운다(최대 3번). STOP_LM이 있으면 띄우지 않는다(2026-12-25 재검토 반영).

    nohup setsid python code/lm/watch_gate.py > logs_lm/watch_gate_stdout.log 2>&1 < /dev/null &
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_lm as q  # noqa: E402
from common import LOGS, RES, ROOT, run_key  # noqa: E402

MAIN_GROUPS = "m256,m512,m768_qkoff,m768_qkon,s1"
GATE_PREC = "fp32"
POLL_S = 300


def log(msg: str):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "watch_gate.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")


def queue_alive() -> bool:
    r = subprocess.run(["pgrep", "-u", os.environ.get("USER", ""), "-f", "code/lm/queue_lm.py run"],
                       capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def start_queue():
    out = open(LOGS / "queue_stdout.log", "a", encoding="utf-8")
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    subprocess.Popen([sys.executable, str(ROOT / "code" / "lm" / "queue_lm.py"), "run", "--slots", "0,1,2,3",
                      "--polite", "--min-free-gb", "18"], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)


def gate_keys():
    return [run_key(256, b, qk, lr, 0, precision=GATE_PREC)
            for lr in (1e-2, 3e-2, 1e-1, 3e-1) for b in (True, False) for qk in (False, True)]


def run_gate():
    r = subprocess.run([sys.executable, str(ROOT / "code" / "lm" / "analyze_lm.py"), "gate", "--precision", GATE_PREC],
                       cwd=ROOT, capture_output=True, text=True)
    try:
        verdict = json.loads((RES / f"analysis_gate_{GATE_PREC}.json").read_text(encoding="utf-8"))["verdict"]
    except Exception:
        verdict = None
    if r.returncode != 0:
        verdict = None
    return verdict, r


def main():
    keys = gate_keys()
    log(f"감시 시작: fp32 관문 {len(keys)}칸, 새 결과가 생길 때마다 판정")
    restarts, last_done, verdict, stop_logged = 0, -1, None, False
    while True:
        res = q.results()
        done = sum(k in res for k in keys)
        if done != last_done:
            last_done = done
            verdict, r = run_gate()
            log(f"fp32 관문 {done}/{len(keys)}칸 → {verdict}")
            if verdict is None:
                log("판정 실패:\n" + r.stdout[-3000:] + "\n[stderr]\n" + r.stderr[-3000:])
                if done == len(keys):
                    log("칸이 다 찼는데 판정을 못 함 → 감시 중단, 사람이 확인")
                    return
            elif verdict != "결과 부족":
                log("판정 출력:\n" + r.stdout)
                break
        if not queue_alive():
            if q.STOP.exists():     # 사람이 멈춘 큐는 다시 띄우지 않는다
                if not stop_logged:
                    log(f"STOP_LM 있음({done}/{len(keys)}칸) → 큐를 다시 띄우지 않음")
                    stop_logged = True
            elif restarts >= 3:       # 계속 실패하는 런이 있으면 끝없이 다시 띄우지 않는다
                log(f"큐가 다시 멈춤({done}/{len(keys)}칸), 재시작 {restarts}번 → 감시 중단, 사람이 확인")
                return
            else:
                restarts += 1
                log(f"큐가 멈춰 있음({done}/{len(keys)}칸) → 다시 띄움({restarts}번째)")
                start_queue()
        time.sleep(POLL_S)
    if verdict != "통과":
        log(f"fp32 관문 {verdict} → 본 실험을 추가하지 않음(사람이 확인)")
        return
    r = subprocess.run([sys.executable, str(ROOT / "code" / "lm" / "queue_lm.py"), "plan", "--groups", MAIN_GROUPS],
                       cwd=ROOT, capture_output=True, text=True)
    log(f"fp32 관문 통과 → 계획 추가: {r.stdout.strip()} {r.stderr.strip()}")
    if not queue_alive() and not q.STOP.exists():
        log("큐가 멈춰 있음 → 다시 띄움")
        start_queue()
    log("감시 끝")


if __name__ == "__main__":
    main()
