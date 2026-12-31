"""언어 모델 추가 실험의 논문 그림·표(그림 1~3, 표 7~9. 구성안 2026-12-25의 표 6~8을 원고에서 판정 표가 표 6이 되며 하나씩 밀었다, 2026-12-31). 본 실험 결과를 보기 전에 만들고
가짜 자료로만 시험했다(code/lm/sim/fake_results.py). 판정은 하지 않고 analyze_lm.py가 낸 값을 옮겨 그리기만 한다.

    python code/lm/analyze_lm.py main            # 먼저 results_lm/analysis_main.json을 만든다
    python code/lm/analyze_lm.py gate --precision fp16 ; python code/lm/analyze_lm.py gate --precision fp32
    python code/lm/figures_lm.py all             # 그림 1~3과 표 7~9
    python code/lm/figures_lm.py all --res <결과 폴더> --out <출력 폴더>

그림 1: 학습률별 최종 검증 loss. 행 = QK-norm 없음·있음, 열 = 폭. 칸마다 bias 있음·없음 두 선.
        점 = 시드(주 규칙 값 min(ℓ, ℓ0)), 선 = 시드 평균, × = 학습 실패(값은 ℓ0, 축 위 끝에 찍음).
그림 2: 폭별 ΔQ(bias 없음, 95%), ΔB(QK 없음·있음, 98.3%), 상호작용(95%)의 짝 부트스트랩 구간과 시드별 t 구간.
        검출력이 확인되지 않은 폭은 회색. 음수 = bias를 빼면(또는 QK-norm을 넣으면) 덜 민감.
그림 3(탐색): 층 최댓값으로 줄인 최대 attention logit과 잔차 최댓값의 학습 중 변화. 폭 256, 시드 0,
        학습률 1e-2·1e-1(fp32 관문 학습률 가운데 둘, 결과 전에 정함), 색 = bias, 선 모양 = QK-norm.
표 7: fp16 P1과 fp32 관문(analysis_gate_fp16/fp32.json). 표 8: 칸별 LRS·구간·ℓ*·최적 학습률·실패 수.
표 9: 폭별 판정 요약(ΔQ, ΔB, 상호작용, Q4, 판정 문장). 표는 마크다운(tables_lm.md)으로 쓴다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_lm as A  # noqa: E402
from common import GRID, ROOT, WIDTHS  # noqa: E402

C_ON, C_OFF = "#257de0", "#f47230"      # bias 있음 = 파랑, bias 없음 = 주황(검사를 통과한 기본 범주 색 1·2번)
INK, INK2, GRIDC, GREY = "#191919", "#666666", "#e6e6e6", "#a8a8a8"
EXPLORE_LRS = (1e-2, 1e-1)
EXPLORE_D, EXPLORE_SEED = 256, 0
NOTE = None             # --note: 모든 그림 위에 찍는 글(가짜 자료로 시험할 때 "가짜 자료")


def save(fig, path, plt):
    if NOTE:
        fig.text(0.99, 0.995, NOTE, ha="right", va="top", color="#ec4647", fontsize=11, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    else:
        print("[경고] 한글 글꼴이 없어 글자가 깨질 수 있다", file=sys.stderr)
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                         "grid.color": GRIDC, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    return plt


def lr_label(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


# ---------------------------------------------------------------- 그림 1
def fig1(ix, out, plt):
    fig, axes = plt.subplots(2, len(WIDTHS), figsize=(3.1 * len(WIDTHS), 5.4), sharex=True, squeeze=False)
    x = np.log10(GRID)
    for row, qk in enumerate((False, True)):
        for col, d in enumerate(WIDTHS):
            ax = axes[row][col]
            any_run = False
            cells = []
            for bias, color, mk, ls, off in ((True, C_ON, "o", "-", -0.04), (False, C_OFF, "s", "--", 0.04)):
                V = A.cell_matrix(ix, d, bias, qk)              # 주 규칙 값(실패 = ℓ0)
                F = np.full(V.shape, False)
                for i, lr in enumerate(GRID):
                    for j, s in enumerate(A.SEEDS):
                        r = ix.get((d, bias, qk, lr, s))
                        F[i, j] = bool(r is not None and (r["diverged"] or r["val_loss"] is None))
                if not np.isnan(V).all():
                    cells.append((bias, color, mk, ls, off, V, F))
            ok_vals = np.concatenate([V[~np.isnan(V) & ~F] for *_, V, F in cells]) if cells else np.array([])
            if ok_vals.size:                    # 축은 실패하지 않은 런에 맞춘다. 실패(ℓ0)는 위 끝에 ×로 찍는다
                lo, hi = float(ok_vals.min()), float(ok_vals.max())
                pad = max(0.02, 0.08 * (hi - lo))
                top = hi + 2.5 * pad
                ax.set_ylim(lo - pad, top)
            else:
                top = None
            for bias, color, mk, ls, off, V, F in cells:
                any_run = True
                for j in range(V.shape[1]):
                    ok = ~np.isnan(V[:, j]) & ~F[:, j]
                    ax.scatter(x[ok] + off, V[ok, j], s=12, marker=mk, facecolor="white", edgecolor=color,
                               linewidth=0.9, zorder=3)
                    bad = F[:, j]
                    yb = np.full(bad.sum(), top) if top is not None else V[bad, j]
                    ax.scatter(x[bad] + off, yb, s=30, marker="x", color=color, linewidth=1.3, zorder=4,
                               clip_on=False)
                with np.errstate(all="ignore"):
                    m = np.where(np.isnan(V).any(axis=1), np.nan, V.mean(axis=1))
                ax.plot(x + off, m, color=color, ls=ls, lw=2, zorder=2, label=f"bias {'있음' if bias else '없음'}")
            if not any_run:
                ax.text(0.5, 0.5, "미완료", transform=ax.transAxes, ha="center", va="center", color=INK2)
            if row == 0:
                ax.set_title(f"폭 {d}", color=INK)
            if col == 0:
                ax.set_ylabel(f"QK-norm {'있음' if qk else '없음'}\n최종 검증 loss (nats)")
            if row == 1:
                ax.set_xticks(x, [lr_label(v) for v in GRID], rotation=45)
                ax.set_xlabel("학습률")
    h, lab = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="x", color=INK2, ls="", markersize=6)]
    lab += ["학습 실패(축 위 끝에 표시)"]
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.02, "점 = 시드, 선 = 시드 평균(주 규칙 값 min(ℓ, ℓ0), 실패 런은 ℓ0로 넣어 평균). 축은 실패하지 않은 런에 맞췄고 "
             "축 밖으로 나간 선은 실패 런이 섞인 평균이다. 시드가 다 차지 않은 학습률은 선을 끊는다.",
             ha="center", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out / "fig_lm1_lr_loss.png", plt)


# ---------------------------------------------------------------- 그림 2
ITEMS = (("PC_dQ_bias_off", "ΔQ (bias 없음, 95%)"), ("Q1_dB_qk_off", "ΔB (QK 없음, 98.3%)"),
         ("dB_qk_on", "ΔB (QK 있음, 98.3%)"), ("Q2_interaction", "상호작용 (95%)"))


def fig2(an, out, plt):
    W = {int(k): v for k, v in an.get("widths", {}).items()}
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(ITEMS) * max(1, len(W)) + 1.2))
    ys, labels, y = [], [], 0
    for d in WIDTHS:
        w = W.get(d)
        if w is None:
            continue
        col = INK if w.get("power_confirmed") else GREY
        for key, name in ITEMS:
            if key not in w:
                continue
            b, t = w[key], w.get(key + "_t")
            ax.plot(b["ci"], [y, y], color=col, lw=2.2, solid_capstyle="round")
            ax.plot([b["est"]], [y], "o", color=col, markersize=6, markeredgecolor="white", zorder=3)
            if t and t.get("ci") and all(v is not None and math.isfinite(v) for v in t["ci"]):
                ax.plot(t["ci"], [y - 0.22, y - 0.22], color=col, lw=1, ls=":")
            ys.append(y)
            labels.append(f"폭 {d}  {name}")
            y -= 1
        y -= 0.6
    if not ys:
        ax.text(0.5, 0.5, "analysis_main.json에 폭별 결과 없음", transform=ax.transAxes, ha="center")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(ys, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("← bias를 빼면(QK-norm을 넣으면) 덜 민감 | 더 민감 →   ΔLRS (nats)")
    ax.set_title("실선 = 짝 부트스트랩 구간, 점선 = 시드별 t 구간(자유도 2), 회색 = 검출력 미확인 폭",
                 fontsize=8, color=INK2, loc="left")
    save(fig, out / "fig_lm2_intervals.png", plt)


# ---------------------------------------------------------------- 그림 3(탐색)
def fig3(ix, res, out, plt):
    fig, axes = plt.subplots(2, len(EXPLORE_LRS), figsize=(4.2 * len(EXPLORE_LRS), 5.6), sharex=True, squeeze=False)
    for col, lr in enumerate(EXPLORE_LRS):
        for bias, color in ((True, C_ON), (False, C_OFF)):
            for qk, ls in ((False, "-"), (True, "--")):
                r = ix.get((EXPLORE_D, bias, qk, lr, EXPLORE_SEED))
                if r is None or not r.get("curves"):
                    continue
                f = res / r["curves"]
                if not f.exists():
                    continue
                z = np.load(f)
                st = z["stat_steps"]
                with np.errstate(all="ignore"):
                    att = np.nanmax(np.where(np.isfinite(z["att_logit_max"]), z["att_logit_max"], np.nan), axis=1)
                    rs = np.nanmax(np.where(np.isfinite(z["resid_max"]), z["resid_max"], np.nan), axis=1)
                lab = f"bias {'있음' if bias else '없음'}, QK {'있음' if qk else '없음'}"
                axes[0][col].plot(st, att, color=color, ls=ls, lw=1.6, label=lab)
                axes[1][col].plot(st, rs, color=color, ls=ls, lw=1.6, label=lab)
                if r["diverged"] and r.get("div_step"):
                    for a in (axes[0][col], axes[1][col]):
                        a.axvline(r["div_step"], color=color, ls=ls, lw=0.7, alpha=0.6)
        for row, (name, lines) in enumerate((("층별 최대 attention logit의 최댓값", (1e3, 1e4)),
                                             ("잔차 최댓값(층 최댓값)", (1e4,)))):
            a = axes[row][col]
            a.set_yscale("log")
            for v in lines:
                a.axhline(v, color=INK2, lw=0.7, ls=":")
            if col == 0:
                a.set_ylabel(name)
        axes[0][col].set_title(f"폭 {EXPLORE_D}, 시드 {EXPLORE_SEED}, 학습률 {lr_label(lr)}", color=INK)
        axes[1][col].set_xlabel("step")
    h, lab = axes[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.02, "탐색 지표(판정에 쓰지 않음). 세로 가는 선 = 그 런이 실패로 멈춘 step. 점선 가로선 = 1e3·1e4.",
             ha="center", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "fig_lm3_explore.png", plt)


# ---------------------------------------------------------------- 표
def f4(x, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.4f}" if sign else f"{x:.4f}"


def ci_s(c, sign=True):
    return "-" if not c else f"[{f4(c[0], sign)}, {f4(c[1], sign)}]"


def table6(res):
    out = ["### 표 7. fp16 P1과 fp32 관문(폭 256, 시드 0)", "",
           "| 정밀도 | bias | 학습률 | QK 없음: 실패(step) | 최대 logit | 잔차 최댓값 | 검증 loss | "
           "QK 있음: 실패(step) | 최대 logit | 잔차 최댓값 | 검증 loss | 충족 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for prec in ("fp16", "fp32"):
        f = res / f"analysis_gate_{prec}.json"
        if not f.exists():
            out.append(f"| {prec} | (analysis_gate_{prec}.json 없음) |||||||||||")
            continue
        g = json.loads(f.read_text(encoding="utf-8"))
        for r in g.get("rows", []):
            if r.get("missing"):
                out.append(f"| {prec} | {'있음' if r['bias'] else '없음'} | {lr_label(r['lr'])} | 칸 빠짐 |||||||||")
                continue
            a, b = r["qk_off"], r["qk_on"]

            def fl(x):
                return "-" if x["div"] is None else f"{x['div']}({x['div_step']})"

            def g3(v):
                return "-" if v is None else f"{v:.3g}"
            out.append(f"| {prec} | {'있음' if r['bias'] else '없음'} | {lr_label(r['lr'])} | {fl(a)} | {g3(a['att'])} | "
                       f"{g3(a['resid'])} | {f4(a['val'])} | {fl(b)} | {g3(b['att'])} | {g3(b['resid'])} | "
                       f"{f4(b['val'])} | {'예' if r['pass'] else '-'} |")
        verdicts.append(f"{prec}: {g.get('verdict')}{' (근거 ' + g['basis'] + ')' if g.get('basis') else ''}")
    out += ["", "관문 판정: " + "; ".join(verdicts) if verdicts else "", ""]
    return out


def table7(an):
    out = ["### 표 8. 칸별 학습률 민감도(LRS)와 구간, ℓ*, 각자 최적 학습률, 학습 실패 수", "",
           "| 폭 | 칸 | LRS | 95% 구간 | ℓ* | 최적 학습률 | 실패 런 | 실패 종류 | LRS(Wortsman 정의) | LRS(유니그램 대체) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for d in WIDTHS:
        w = an.get("widths", {}).get(str(d))
        if w is None:
            out.append(f"| {d} | 미완료 |||||||||")
            continue
        cells = w["desc"]["cells"]
        for name in w["LRS"]:
            c = cells.get(name)
            if c is None:
                out.append(f"| {d} | {name} | 미완료 ||||||||")
                continue
            kinds = ", ".join(f"{k} {v}" for k, v in c["fail_kinds"].items()) or "-"
            out.append(f"| {d} | {name} | {f4(c['LRS'])} | {ci_s(c['ci95'], False)} | {f4(c['l_star'])} | "
                       f"{lr_label(c['best_lr'])} | {c['n_fail']} | {kinds} | {f4(c['LRS_wortsman'])} | "
                       f"{f4(c['LRS_unigram'])} |")
    out.append("")
    return out


def table8(an):
    out = ["### 표 9. 폭별 판정 요약", "",
           "| 폭 | 검출력 확인 | ΔQ (bias 없음) [95%] | ΔB (QK 없음) [98.3%] | ΔB (QK 있음) [98.3%] | 상호작용 [95%] | "
           "Q4 QK 없음 | Q4 QK 있음 | Q1 판정 |",
           "|---|---|---|---|---|---|---|---|---|"]

    def cell(w, k):
        if k not in w:
            return "-"
        t = w.get(k + "_t")
        s = f"{f4(w[k]['est'], True)} {ci_s(w[k]['ci'])}"
        if t and t.get("ci"):
            s += f"<br>t {ci_s(t['ci'])}"
        return s

    def q4(w, q):
        k = f"Q4_best_qk_{q}"
        return "-" if k not in w else f"{f4(w[k]['est'], True)} {ci_s(w[k]['ci'])}<br>{w[k]['verdict']}"
    for d in WIDTHS:
        w = an.get("widths", {}).get(str(d))
        if w is None:
            out.append(f"| {d} | 미완료 ||||||||")
            continue
        pw = "예" if w.get("power_confirmed") else f"아니오({w.get('power_reason', '')})"
        out.append(f"| {d} | {pw} | {cell(w, 'PC_dQ_bias_off')} | {cell(w, 'Q1_dB_qk_off')} | {cell(w, 'dB_qk_on')} | "
                   f"{cell(w, 'Q2_interaction')} | {q4(w, 'off')} | {q4(w, 'on')} | {w.get('Q1_verdict', '-')} |")
    if an.get("stability_caveat"):
        out += ["", "단서: " + an["stability_caveat"]]
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("all", "fig1", "fig2", "fig3", "tables"))
    ap.add_argument("--res", default=None, help="결과 폴더(기본 results_lm)")
    ap.add_argument("--out", default=None, help="출력 폴더(기본 figures/lm)")
    ap.add_argument("--note", default=None, help="그림마다 찍을 글(예: 가짜 자료)")
    a = ap.parse_args()
    global NOTE
    NOTE = a.note
    res = Path(a.res) if a.res else A.RES
    out = Path(a.out) if a.out else ROOT / "figures" / "lm"
    out.mkdir(parents=True, exist_ok=True)
    A.RES = res
    plt = setup_mpl()
    need_runs = a.what in ("all", "fig1", "fig3")
    ix = A.index(A.load(pred=A.is_main)) if need_runs else None
    an_f = res / "analysis_main.json"
    an = json.loads(an_f.read_text(encoding="utf-8")) if an_f.exists() else {}
    if a.what in ("all", "fig2", "tables") and not an:
        print(f"[경고] {an_f} 없음: 먼저 analyze_lm.py main을 돌린다", file=sys.stderr)
    if a.what in ("all", "fig1"):
        fig1(ix, out, plt)
    if a.what in ("all", "fig2"):
        fig2(an, out, plt)
    if a.what in ("all", "fig3"):
        fig3(ix, res, out, plt)
    if a.what in ("all", "tables"):
        lines = table6(res) + table7(an) + table8(an)
        if NOTE:
            lines = [f"> {NOTE}", ""] + lines
        (out / "tables_lm.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"출력: {out}")


if __name__ == "__main__":
    main()
