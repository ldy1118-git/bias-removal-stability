"""11-15 추가 실험 분석 — 설계 문서 `07_실험/추가실험_설계_1115.md` §4·§5를 그대로 코드로 옮긴 것.
(판정 기준과 비교 방식은 결과를 보기 전에 정했다. 바꾸지 말 것.)

    python code/analysis/analysis.py          # 보고 출력 + docs/analysis_outputs/분석_1115.json

데이터
  V100(기존): results/v100/results*.jsonl · noaff_gpu*.jsonl
  A6000:      results/a6000/results_a6000_*.jsonl
  RTX 3090:   results/rtx3090/results_rtx3090_*.jsonl
하드웨어 확인 런은 V100과 key가 같다 → 본 분석에는 V100 쪽을 쓰고, 확인 런은 §4 판정에만 쓴다.
"""
import glob
import itertools
import json
import math
import random
import re
import statistics as st
from collections import defaultdict

import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
RES = _os.path.join(_REPO, "results")
EXP = _os.path.join(_REPO, "docs", "analysis_outputs")   # 분석 결과(json)를 쓰는 곳
ERR0 = 99.0          # 발산 = 무작위 수준 오차 (100클래스)
SPE = 50000 // 128   # drop_last → 390 스텝/에폭


def load(pattern, hw=None):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "key" in r and "error" not in r and r["key"] not in out:
                r["_hw"] = hw
                out[r["key"]] = r
    return out


V100 = load(f"{RES}/v100/results*.jsonl", "V100")      # results_timing.jsonl 포함 (기존 stats.py와 같은 범위)
V100.update({k: v for k, v in load(f"{RES}/v100/noaff_gpu*.jsonl", "V100").items() if k not in V100})
A6K = load(f"{RES}/a6000/results_a6000_*.jsonl", "A6000")
R3090 = load(f"{RES}/rtx3090/results_rtx3090_*.jsonl", "3090")
# 하드웨어 확인 런(사전 지정 30·24런)의 key — 계획 파일의 그룹 hw/hwv로 가린다.
# (11-16 학습 길이 실험의 30에폭 A6000 시드 3~5도 V100과 key가 같아서, 이렇게 가리지 않으면 확인 런에 섞인다)
def _hw_keys():
    sys_path_ok = True
    import os
    out = set()
    for f in (f"{RES}/a6000/plan_a6000.jsonl", f"{RES}/rtx3090/plan_rtx3090.jsonl"):
        if not os.path.exists(f):
            continue
        for line in open(f, encoding="utf-8"):
            it = json.loads(line)
            if it.get("group") in ("hw", "hwv") and not it.get("marker"):
                c_ = it
                out.add(f"{c_['arch']}|{c_['norm']}|bias={'on' if c_['bias'] else 'off'}|blocks={c_['blocks']}"
                        f"|lr={c_['lr']:g}|seed={c_['seed']}|ep=30|wdbn=n|affine={'off' if c_.get('strip_norm_affine') else 'on'}"
                        + (f"|opt={c_['optimizer']}" if c_.get('optimizer', 'sgd') != 'sgd' else "")
                        + (f"|wd={c_['wd']:g}" if c_.get('wd', 5e-4) != 5e-4 else ""))
    return out


HW_KEYS = _hw_keys()
ALL = dict(V100)
for d in (A6K, R3090):
    for k, v in d.items():
        ALL.setdefault(k, v)          # 같은 key(하드웨어 확인 런)는 V100 유지


def c(r, k, default=None):
    return r["cfg"].get(k, default)


def cond_rows(name):
    """조건 이름 → 런 목록. 정의는 설계 문서 §2. 30에폭 런만(학습 길이 실험의 90에폭은 따로 본다)."""
    rs = [r for r in ALL.values() if r["cfg"].get("epochs", 30) == 30]
    blk = {"10": "1,1,1,1", "18": "2,2,2,2", "34": "3,4,6,3"}
    def resnet(r, norm, b, rs_on, beta0=False):
        return (c(r, "arch") == "resnet18" and c(r, "norm") == norm and c(r, "blocks") == blk[b]
                and ((c(r, "res_scale") or 0) > 0) == rs_on and bool(c(r, "zero_norm_beta")) == beta0
                and c(r, "bias_scope", "all") == "all" and not c(r, "logit_scale") and c(r, "wd") == 5e-4
                and c(r, "optimizer", "sgd") == "sgd")
    if name.startswith("A"):     # 정규화 없음, 기본 배율 1/sqrt(L)
        return [r for r in rs if resnet(r, "none", name[1:], False)]
    if name == "B":              # BN, 배율 1 (표준)
        return [r for r in rs if resnet(r, "bn", "18", False)]
    if name.startswith("Nb"):    # BN, A와 같은 배율, beta = 0
        return [r for r in rs if resnet(r, "bn", name[2:], True, beta0=True)]
    if name.startswith("N"):     # BN, A와 같은 배율
        return [r for r in rs if resnet(r, "bn", name[1:], True)]
    if name in ("C", "D"):
        return [r for r in rs if c(r, "arch") == "vitlite" and bool(c(r, "strip_norm_affine")) == (name == "D")]
    raise KeyError(name)


def grid(rows):
    g = defaultdict(lambda: {True: [], False: []})
    for r in rows:
        g[c(r, "lr")][c(r, "bias")].append(r)
    return g


def acc_ok(rs):
    return [r["test_acc"] for r in rs if not r["diverged"]]


def mean(x):
    return st.mean(x) if x else None


def mw_p(on, off):
    """양측 정확 순위 검정(발산 = 동률 최하위, 평균 순위). 논문 §2.4와 같음."""
    allv = on + off
    n = len(on)
    order = sorted(allv)
    rk = {v: (sum(i for i, x in enumerate(order) if x == v) / order.count(v)) + 1 for v in set(allv)}
    ranks = [rk[v] for v in allv]
    obs = sum(ranks[:n])
    mu = n * (len(allv) + 1) / 2
    cnt = tot = 0
    for comb in itertools.combinations(range(len(allv)), n):
        s = sum(ranks[i] for i in comb)
        tot += 1
        cnt += abs(s - mu) >= abs(obs - mu) - 1e-9
    return cnt / tot


def vals(rs):
    return [-1e9 if r["diverged"] else r["test_acc"] for r in rs]


def strat_test(rows, B=20000, seed=0):
    g = defaultdict(list)
    for r in rows:
        g[c(r, "lr")].append((c(r, "bias"), r["diverged"]))
    stat = lambda S: sum((-1 if b else 1) * e for s in S for b, e in s)
    obs = stat(g.values())
    if obs == 0 and not any(e for s in g.values() for _, e in s):
        return 0, None
    rnd, cnt = random.Random(seed), 0
    for _ in range(B):
        perm = []
        for s in g.values():
            labs = [b for b, _ in s]
            rnd.shuffle(labs)
            perm.append([(labs[i], s[i][1]) for i in range(len(s))])
        cnt += abs(stat(perm)) >= abs(obs)
    return obs, cnt / B


def lr_sens(g, b, rnd=None):
    """Wortsman 등의 학습률 민감도를 시험 오차로: 평균_η [min(오차(η), 99) − 최적 오차]. 발산 = 99."""
    m = {}
    for lr, d in g.items():
        v = [ERR0 if r["diverged"] else 100 - r["test_acc"] for r in d[b]]
        if not v:
            continue
        if rnd:
            v = [rnd.choice(v) for _ in v]
        m[lr] = st.mean(v)
    best = min(m.values())
    return st.mean(min(x, ERR0) - best for x in m.values())


def boot(fn, B=4000, seed=0):
    rnd = random.Random(seed)
    xs = sorted(fn(rnd) for _ in range(B))
    return xs[int(.025 * B)], xs[int(.975 * B) - 1]


def boundary_lr(g):
    """경계 직전 학습률 = 두 쪽 모두 모든 런이 수렴한 가장 큰 학습률 (그보다 작은 학습률도 전부 수렴)."""
    out = None
    for lr in sorted(g):
        if all(not r["diverged"] for b in (True, False) for r in g[lr][b]) and g[lr][True] and g[lr][False]:
            out = lr
        else:
            break
    return out


def best_lr(g, b):
    cand = [(mean(acc_ok(g[lr][b])), lr) for lr in g if len(acc_ok(g[lr][b])) >= 2]
    return max(cand)[1] if cand else None


def diff_ci(on, off, seed=0):
    def f(rnd):
        return st.mean(rnd.choices(off, k=len(off))) - st.mean(rnd.choices(on, k=len(on)))
    return boot(f, seed=seed)


def summarize(name):
    rows = cond_rows(name)
    if not rows:
        return None
    g = grid(rows)
    s = {"name": name, "n": len(rows), "hw": sorted({r["_hw"] for r in rows}), "lrs": sorted(g)}
    s["div"] = {str(b): sum(r["diverged"] for r in rows if c(r, "bias") == b) for b in (True, False)}
    s["n_arm"] = {str(b): sum(1 for r in rows if c(r, "bias") == b) for b in (True, False)}
    s["strat"] = strat_test(rows)
    for b in (True, False):
        rr = [r for r in rows if c(r, "bias") == b]
        steps = sum(int(m.group(1)) if (m := re.match(r"nan_at_step_(\d+)", r["reason"])) else r["epochs_completed"] * SPE for r in rr)
        s[f"spk_{b}"] = 1000 * sum(r["loss_spikes"] for r in rr) / steps if steps else None
    if all(g[lr][True] and g[lr][False] for lr in g):
        on, off = lr_sens(g, True), lr_sens(g, False)
        s["sens"] = (on, off, off - on, boot(lambda rnd: lr_sens(g, False, rnd) - lr_sens(g, True, rnd)))
    bl = boundary_lr(g)
    s["boundary_lr"] = bl
    if bl is not None:
        on, off = acc_ok(g[bl][True]), acc_ok(g[bl][False])
        s["at_boundary"] = (mean(on), mean(off), mean(off) - mean(on), diff_ci(on, off), mw_p(vals(g[bl][True]), vals(g[bl][False])),
                            len(on), len(off))
    bo, bf = best_lr(g, True), best_lr(g, False)
    if bo and bf:
        on, off = acc_ok(g[bo][True]), acc_ok(g[bf][False])
        s["best"] = (bo, mean(on), bf, mean(off), mean(off) - mean(on), diff_ci(on, off), len(on), len(off))
    s["cells"] = {lr: {str(b): (len(g[lr][b]), sum(r["diverged"] for r in g[lr][b]), mean(acc_ok(g[lr][b])))
                       for b in (True, False)} for lr in sorted(g)}
    return s


def a18_a6000():
    """설계 §4 판정 결과의 사전 지정 보강(11-15 09:20): A6000에서 다시 돈 A18(하드웨어 확인 런, lr 0.4·0.48, 시드 0~2)."""
    return [r for k, r in A6K.items() if k in HW_KEYS and c(r, "arch") == "resnet18" and c(r, "norm") == "none"
            and c(r, "blocks") == "2,2,2,2" and not (c(r, "res_scale") or 0)]


def interaction(name_a, name_n, lr_a=None, lr_n=None, seed=0, rows_a=None):
    """(없음 − 있음)_a − (없음 − 있음)_n, 각자 경계 직전 학습률(또는 지정) 기준, 수렴한 런, 부트스트랩."""
    ga, gn = grid(rows_a if rows_a is not None else cond_rows(name_a)), grid(cond_rows(name_n))
    la = lr_a or boundary_lr(ga)
    ln = lr_n or boundary_lr(gn)
    if la is None or ln is None:
        return None
    a_on, a_off = acc_ok(ga[la][True]), acc_ok(ga[la][False])
    n_on, n_off = acc_ok(gn[ln][True]), acc_ok(gn[ln][False])
    if min(map(len, (a_on, a_off, n_on, n_off))) < 2:
        return None
    est = (mean(a_off) - mean(a_on)) - (mean(n_off) - mean(n_on))
    def f(rnd):
        r = lambda x: st.mean(rnd.choices(x, k=len(x)))
        return (r(a_off) - r(a_on)) - (r(n_off) - r(n_on))
    return {"lr_a": la, "lr_n": ln, "a_eff": mean(a_off) - mean(a_on), "n_eff": mean(n_off) - mean(n_on),
            "inter": est, "ci": boot(f, seed=seed)}


def hw_check(newd, label):
    """설계 §4: (a) 칸별 발산 수 차이 ≤ 1, (b) 전체 평균 정확도 차이 |·| ≤ 1%p, (c) A18 lr 0.4 bias 효과 ≤ −2%p."""
    same = [k for k in newd if k in V100 and k in HW_KEYS]
    if not same:
        return None
    cells = defaultdict(lambda: {"v": [], "n": []})
    for k in same:
        cl = re.sub(r"\|seed=\d+", "", k)
        cells[cl]["v"].append(V100[k])
        cells[cl]["n"].append(newd[k])
    a_ok, diffs, rows = True, [], []
    for cl, d in sorted(cells.items()):
        dv, dn = sum(r["diverged"] for r in d["v"]), sum(r["diverged"] for r in d["n"])
        a_ok &= abs(dv - dn) <= 1
        mv, mn = mean(acc_ok(d["v"])), mean(acc_ok(d["n"]))
        if mv is not None and mn is not None:
            diffs.append(mn - mv)
        rows.append((cl, len(d["n"]), dv, dn, mv, mn))
    pooled = st.mean(diffs) if diffs else None
    a18 = lambda b: [r["test_acc"] for k, r in newd.items() if k in V100 and k in HW_KEYS and not r["diverged"]
                     and c(r, "norm") == "none" and c(r, "lr") == 0.4 and c(r, "bias") == b]
    eff = mean(a18(False)) - mean(a18(True)) if a18(False) and a18(True) else None
    ok = a_ok and pooled is not None and abs(pooled) <= 1.0 and eff is not None and eff <= -2.0
    return {"label": label, "n": len(same), "a": a_ok, "pooled": pooled, "a18_eff": eff, "pass": ok, "rows": rows}


def fmt_ci(ci):
    return f"[{ci[0]:+.1f}, {ci[1]:+.1f}]"


if __name__ == "__main__":
    out = {"hw": {}, "cond": {}, "inter": {}}
    print("== §4 하드웨어 확인")
    for d, lab in ((A6K, "A6000"), (R3090, "3090")):
        h = hw_check(d, lab)
        out["hw"][lab] = h
        if not h:
            print(f"  {lab}: 아직 없음")
            continue
        print(f"  {lab}: {h['n']}런 | (a) 발산 수 {'통과' if h['a'] else '불통'} | (b) 평균 차이 {h['pooled']:+.2f}%p "
              f"| (c) A18 lr0.4 bias 효과 {h['a18_eff']:+.2f}%p → {'통과' if h['pass'] else '불통'}")
        for cl, n, dv, dn, mv, mn in h["rows"]:
            short = cl.replace("resnet18|", "").replace("|ep=30|wdbn=n|affine=on", "").replace("|blocks=2,2,2,2", "")
            print(f"     {short:<55} n={n} 발산 {dv}/{dn}  정확도 {mv if mv is None else round(mv,2)} → {mn if mn is None else round(mn,2)}")
    print("\n== 조건별 요약 (bias 있음 / 없음)")
    for name in ["A10", "A18", "A34", "N10", "N18", "N34", "Nb18", "B", "C", "D"]:
        s = summarize(name)
        if not s:
            print(f"  {name}: 데이터 없음")
            continue
        out["cond"][name] = s
        line = f"  {name:<5} {s['n']:>3}런 {'+'.join(s['hw']):<11} 발산 {s['div']['True']}/{s['div']['False']} 층화p {s['strat'][1] if s['strat'][1] is None else round(s['strat'][1],2)}"
        if "sens" in s:
            line += f" | 민감도 {s['sens'][0]:.1f}/{s['sens'][1]:.1f} 차 {s['sens'][2]:+.1f} {fmt_ci(s['sens'][3])}"
        if "at_boundary" in s:
            ab = s["at_boundary"]
            line += f" | 경계직전 lr {s['boundary_lr']:g}: {ab[0]:.1f}→{ab[1]:.1f} ({ab[2]:+.1f} {fmt_ci(ab[3])}, p={ab[4]:.3f}, n {ab[5]}/{ab[6]})"
        if "best" in s:
            b = s["best"]
            line += f" | 최적 {b[1]:.1f}(lr {b[0]:g})→{b[3]:.1f}(lr {b[2]:g}) {b[4]:+.1f}"
        print(line)
    print("\n== 큰 1·2: 같은 모델·같은 배율에서 한 요인만 다른 비교 (경계 직전 학습률, 수렴한 런)")
    for a, n in (("A10", "N10"), ("A18", "N18"), ("A34", "N34"), ("Nb18", "N18"), ("A18", "Nb18")):
        it = interaction(a, n)
        out["inter"][f"{a}-{n}"] = it
        if it:
            print(f"  {a}(lr {it['lr_a']:g}) bias 효과 {it['a_eff']:+.1f} − {n}(lr {it['lr_n']:g}) {it['n_eff']:+.1f} = {it['inter']:+.1f} {fmt_ci(it['ci'])}")
        else:
            print(f"  {a} − {n}: 데이터 부족")
    # 사전 지정 보강: A18 기준을 A6000 재실행 런으로 바꿔도 결론이 같은가 (하드웨어를 맞춘 비교)
    it = interaction("A18", "N18", rows_a=a18_a6000())
    out["inter"]["A18a6k-N18"] = it
    if it:
        print(f"  [A6000 기준] A18(lr {it['lr_a']:g}, 시드 0~2) {it['a_eff']:+.1f} − N18(lr {it['lr_n']:g}) {it['n_eff']:+.1f} = {it['inter']:+.1f} {fmt_ci(it['ci'])}")
    else:
        print("  [A6000 기준] A18 − N18: 데이터 부족")
    json.dump(out, open(f"{EXP}/분석_1115.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(f"\n저장: {_os.path.relpath(EXP, _REPO)}/분석_1115.json")
