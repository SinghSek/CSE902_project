"""Build the IEEE-format report (report/report.tex -> report/report.pdf) from an eval run.

    python eval/make_report.py results/overnight          # rebuild any time from saved results

Numbers, tables and figures are generated from results.jsonl / judgments.jsonl / traces;
the prose around them lives in report/sections/*.tex when present (hand-edited), else a
built-in template is used.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# System labels and display order
SYS_LABEL = {"norag": "Qwen, no retrieval", "rag5": "Naive RAG (top-5)",
             "rag25": "Naive RAG (top-25, budget-matched)", "pmoe": "Pseudo-MoE (ours)"}
SYS_SHORT = {"norag": "No-RAG", "rag5": "RAG-5", "rag25": "RAG-25", "pmoe": "Pseudo-MoE"}
ORDER = ["norag", "rag5", "rag25", "pmoe"]


# --- statistics -----------------------------------------------------------------------

# 95% Wilson interval for k/n
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# Percentile bootstrap CI of the mean
def bootstrap_ci(values: list[float], iters: int = 4000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return (means[int(0.025 * iters)], means[int(0.975 * iters) - 1])


# --- loading ----------------------------------------------------------------------------

# Read results (last write wins), judgments, sample and usage
def load(out: Path):
    res: dict[tuple[str, str], dict] = {}
    errors = Counter()
    for line in (out / "results.jsonl").open():
        r = json.loads(line)
        if r.get("error"):
            errors[r["system"]] += 1
            continue
        res[(r["qid"], r["system"])] = r          # last write wins
    judg = [json.loads(l) for l in (out / "judgments.jsonl").open()] if (out / "judgments.jsonl").exists() else []
    sample = json.loads((out / "sample.json").read_text())
    usage = json.loads((out / "llm_usage.json").read_text()) if (out / "llm_usage.json").exists() else {}
    return res, judg, sample, errors, usage


def compute(out: Path) -> dict:
    # All metrics as one dict
    res, judg, sample, errors, usage = load(out)
    m: dict = {"errors": dict(errors), "usage": usage, "n_mcq_sample": len(sample["mcq"]),
               "n_open_sample": len(sample["open"])}

    # MCQ accuracy: all answered questions per system, and the paired subset with Pseudo-MoE
    mcq_ids = sample["mcq"]
    paired = [q for q in mcq_ids if all((q, s) in res for s in ORDER)]
    m["mcq_paired_n"] = len(paired)
    m["mcq"] = {}
    for s in ORDER:
        ids_all = [q for q in mcq_ids if (q, s) in res]
        k_all = sum(res[(q, s)]["correct"] for q in ids_all)
        k_p = sum(res[(q, s)]["correct"] for q in paired)
        m["mcq"][s] = {"n_all": len(ids_all), "acc_all": k_all / len(ids_all) if ids_all else float("nan"),
                       "ci_all": wilson(k_all, len(ids_all)),
                       "n_paired": len(paired), "acc_paired": k_p / len(paired) if paired else float("nan"),
                       "ci_paired": wilson(k_p, len(paired))}
    # McNemar: Pseudo-MoE vs. each baseline on the paired set
    m["mcnemar"] = {}
    for s in ["norag", "rag5", "rag25"]:
        b = sum(res[(q, "pmoe")]["correct"] and not res[(q, s)]["correct"] for q in paired)
        c = sum(res[(q, s)]["correct"] and not res[(q, "pmoe")]["correct"] for q in paired)
        m["mcnemar"][s] = {"pmoe_only": b, "base_only": c, "p": mcnemar_exact(b, c)}

    # Expert majority vote vs aggregator (MCQ)
    maj_k = agg_k = unan = n_v = 0
    for q in paired:
        r = res[(q, "pmoe")]
        votes = [v for v in (r.get("expert_votes") or []) if v is not None]
        if not votes:
            continue
        n_v += 1
        top = Counter(votes).most_common(1)[0][0]
        maj_k += top == r["gold_index"]
        agg_k += bool(r["correct"])
        unan += len(set(votes)) == 1
    m["votes"] = {"n": n_v, "majority_acc": maj_k / n_v if n_v else float("nan"),
                  "aggregator_acc": agg_k / n_v if n_v else float("nan"),
                  "unanimous_frac": unan / n_v if n_v else float("nan")}

    # Open: pairwise win rate vs no-RAG, rubric scores
    open_ids = sample["open"]
    pair = defaultdict(lambda: defaultdict(list))
    rub = defaultdict(dict)
    for j in judg:
        if j["kind"] == "pair":
            pair[j["system"]][j["qid"]].append(j["system_score"])
        else:
            rub[j["system"]][j["qid"]] = j["score"]
    open_paired = [q for q in open_ids if all((q, s) in res for s in ORDER)]
    m["open_paired_n"] = len(open_paired)
    m["winrate"] = {}
    for s in ["rag5", "rag25", "pmoe"]:
        vals = [statistics.mean(pair[s][q]) for q in open_paired if len(pair[s][q]) == 2]
        cons = sum(1 for q in open_paired if len(pair[s][q]) == 2 and pair[s][q][0] == pair[s][q][1])
        m["winrate"][s] = {"n": len(vals), "rate": 100 * statistics.mean(vals) if vals else float("nan"),
                           "ci": tuple(100 * x for x in bootstrap_ci(vals)),
                           "order_consistency": cons / len(vals) if vals else float("nan")}
    m["rubric"] = {}
    for s in ORDER:
        vals = [rub[s][q] for q in open_paired if q in rub[s]]
        m["rubric"][s] = {"n": len(vals), "mean": statistics.mean(vals) if vals else float("nan"),
                          "ci": bootstrap_ci([float(v) for v in vals])}
    # paired rubric differences (bootstrap over questions scored for both systems)
    m["rubric_diff"] = {}
    for a, b in [("rag5", "norag"), ("rag25", "norag"), ("pmoe", "norag"), ("pmoe", "rag5"), ("pmoe", "rag25")]:
        d = [float(rub[a][q] - rub[b][q]) for q in open_paired if q in rub[a] and q in rub[b]]
        m["rubric_diff"][f"{a}-{b}"] = {"n": len(d), "mean": statistics.mean(d) if d else float("nan"),
                                        "ci": bootstrap_ci(d)}

    # MCQ accuracy by number of components Stage 1 selected (single vs. multi-component questions)
    m["by_ncomp"] = {}
    for label, test in [("single", lambda k: k == 1), ("multi", lambda k: k >= 2)]:
        ids = [q for q in paired if test(len(res[(q, "pmoe")]["components"]))]
        m["by_ncomp"][label] = {"n": len(ids), **{s: (sum(res[(q, s)]["correct"] for q in ids) / len(ids)
                                                      if ids else float("nan")) for s in ORDER}}

    # Pseudo-MoE pipeline statistics
    pm = [res[(q, "pmoe")] for q in sample["order"] if (q, "pmoe") in res]
    m["pmoe_n"] = len(pm)
    if pm:
        stage_keys = ["1_components", "2_broad_retrieval", "3_assign", "4_experts", "5_aggregate"]
        m["stage_seconds"] = {k: statistics.mean(r["stage_seconds"].get(k, 0.0) for r in pm) for k in stage_keys}
        m["pmoe_seconds"] = statistics.mean(r["seconds"] for r in pm)
        m["pmoe_seconds_median"] = statistics.median(r["seconds"] for r in pm)
        m["n_components"] = statistics.mean(r["n_components"] for r in pm)
        m["fallback_rate"] = sum(r["fallbacks"] for r in pm) / max(1, sum(r["n_components"] for r in pm))
        m["unique_chunks"] = statistics.mean(r["n_unique_chunks"] for r in pm)
        m["llm_calls"] = statistics.mean(r["llm_usage"]["calls"] for r in pm)
        m["tokens_in"] = statistics.mean(r["llm_usage"]["input_tokens"] for r in pm)
        m["tokens_out"] = statistics.mean(r["llm_usage"]["output_tokens"] for r in pm)
        comp_counter = Counter(c for r in pm for c in r["components"])
        m["top_components"] = comp_counter.most_common(12)
        m["disagreement_frac"] = (sum(bool(r.get("disagreements")) for r in pm if r["format"] == "open")
                                  / max(1, sum(r["format"] == "open" for r in pm)))
    m["baseline_seconds"] = {s: statistics.mean([res[k]["seconds"] for k in res if k[1] == s] or [float("nan")])
                             for s in ["norag", "rag5", "rag25"]}
    return m


# --- figures ----------------------------------------------------------------------------

def figures(m: dict, fig_dir: Path) -> list[str]:
    # Matplotlib, headless, paper style
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False})
    colors = {"norag": "#9e9e9e", "rag5": "#7fa7d1", "rag25": "#3b6fb6", "pmoe": "#d1495b"}
    made = []
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure: MCQ accuracy with CIs
    if m["mcq_paired_n"]:
        fig, ax = plt.subplots(figsize=(3.4, 2.0))
        xs = range(len(ORDER))
        acc = [100 * m["mcq"][s]["acc_paired"] for s in ORDER]
        lo = [100 * (m["mcq"][s]["acc_paired"] - m["mcq"][s]["ci_paired"][0]) for s in ORDER]
        hi = [100 * (m["mcq"][s]["ci_paired"][1] - m["mcq"][s]["acc_paired"]) for s in ORDER]
        ax.bar(xs, acc, yerr=[lo, hi], capsize=3, color=[colors[s] for s in ORDER], width=0.62)
        for x, a, h in zip(xs, acc, hi):     # label above the CI whisker so they don't overlap
            ax.text(x, a + h + 1.5, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(list(xs), [SYS_SHORT[s] for s in ORDER])
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 108)
        ax.set_title(f"TeleQnA Rel-18 (n={m['mcq_paired_n']}, 95% Wilson CI)", fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "mcq_accuracy.pdf")
        plt.close(fig)
        made.append("mcq_accuracy.pdf")

    # Figure: open win rate vs. no-RAG
    if m["open_paired_n"] and any(m["winrate"][s]["n"] for s in m["winrate"]):
        fig, ax = plt.subplots(figsize=(3.4, 1.9))
        ss = ["rag5", "rag25", "pmoe"]
        rate = [m["winrate"][s]["rate"] for s in ss]
        lo = [m["winrate"][s]["rate"] - m["winrate"][s]["ci"][0] for s in ss]
        hi = [m["winrate"][s]["ci"][1] - m["winrate"][s]["rate"] for s in ss]
        ax.barh(range(3), rate, xerr=[lo, hi], capsize=3, color=[colors[s] for s in ss], height=0.6)
        ax.axvline(50, color="black", lw=0.8, ls="--")
        for y, (r, h) in enumerate(zip(rate, hi)):   # label right of the CI whisker
            ax.text(min(r + h + 2, 92), y, f"{r:.1f}", va="center", fontsize=7)
        ax.set_yticks(range(3), [SYS_SHORT[s] for s in ss])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Win rate vs. No-RAG (%)")
        ax.set_title(f"DeepSpecs real-world QA (n={m['open_paired_n']})", fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "open_winrate.pdf")
        plt.close(fig)
        made.append("open_winrate.pdf")

    # Figure: time per stage
    if m.get("pmoe_n"):
        fig, ax = plt.subplots(figsize=(3.4, 1.35))
        labels = ["S1 components", "S2 retrieval", "S3 assign", "S4 experts", "S5 aggregate"]
        vals = list(m["stage_seconds"].values())
        left = 0
        cmap = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
        for lab, v, c in zip(labels, vals, cmap):
            ax.barh([0], [v], left=left, color=c, label=f"{lab} ({v:.0f}s)")
            left += v
        ax.set_yticks([])
        ax.set_xlabel("Mean seconds per question")
        ax.legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "stage_time.pdf", bbox_inches="tight")
        plt.close(fig)
        made.append("stage_time.pdf")
    return made


# --- LaTeX --------------------------------------------------------------------------------

# Escape text for LaTeX
def tex_escape(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(ch, ch) for ch in s)


# Number formatting for tables
def fmt_p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def pct(x: float) -> str:
    return "--" if x != x else f"{100 * x:.1f}"


def macros(m: dict) -> str:
    """\\newcommand definitions so hand-written prose can cite live numbers."""
    def d(name, val):
        return f"\\newcommand{{\\{name}}}{{{val}}}\n"
    # Per-system accuracy, rubric and win-rate macros
    out = ""
    for s, tag in [("norag", "NoRag"), ("rag5", "RagFive"), ("rag25", "RagTwentyFive"), ("pmoe", "Pmoe")]:
        out += d(f"accP{tag}", pct(m["mcq"][s]["acc_paired"]))
        out += d(f"accA{tag}", pct(m["mcq"][s]["acc_all"]))
        out += d(f"nA{tag}", m["mcq"][s]["n_all"])
        out += d(f"rub{tag}", f"{m['rubric'][s]['mean']:.2f}" if m["rubric"][s]["n"] else "--")
        if s != "norag":
            w = m["winrate"][s]
            out += d(f"win{tag}", f"{w['rate']:.1f}" if w["n"] else "--")
            out += d(f"winN{tag}", w["n"])
    # Sample sizes
    out += d("nMcqPaired", m["mcq_paired_n"]) + d("nOpenPaired", m["open_paired_n"])
    out += d("nMcqSample", m["n_mcq_sample"]) + d("nOpenSample", m["n_open_sample"])
    out += d("nPmoe", m.get("pmoe_n", 0))
    # Pipeline cost and expert-vote macros
    if m.get("pmoe_n"):
        out += d("pmoeSec", f"{m['pmoe_seconds']:.0f}") + d("pmoeSecMed", f"{m['pmoe_seconds_median']:.0f}")
        out += d("nComp", f"{m['n_components']:.1f}") + d("fallbackRate", pct(m["fallback_rate"]))
        out += d("uniqueChunks", f"{m['unique_chunks']:.1f}") + d("llmCalls", f"{m['llm_calls']:.1f}")
        out += d("tokIn", f"{m['tokens_in'] / 1000:.1f}k") + d("tokOut", f"{m['tokens_out'] / 1000:.1f}k")
        out += d("majAcc", pct(m["votes"]["majority_acc"])) + d("aggAcc", pct(m["votes"]["aggregator_acc"]))
        out += d("unanFrac", pct(m["votes"]["unanimous_frac"]))
        out += d("disagreeFrac", pct(m.get("disagreement_frac", float("nan"))))
    # Paired rubric differences
    tags = {"norag": "NoRag", "rag5": "RagFive", "rag25": "RagTwentyFive", "pmoe": "Pmoe"}
    for key, x in m.get("rubric_diff", {}).items():
        a, b = key.split("-")
        name = f"rd{tags[a]}{tags[b]}"
        out += d(name, f"${x['mean']:+.2f}$" if x["n"] else "--")
        out += d(name + "CI", f"$[{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]$" if x["n"] else "--")
    # Single- vs. multi-component accuracy
    for label, tag in [("single", "Single"), ("multi", "Multi")]:
        x = m.get("by_ncomp", {}).get(label)
        if x:
            out += d(f"n{tag}", x["n"])
            for s in ORDER:
                out += d(f"acc{tag}{tags[s]}", pct(x[s]))
    for s, tag in [("norag", "NoRag"), ("rag5", "RagFive"), ("rag25", "RagTwentyFive")]:
        mc = m["mcnemar"].get(s)
        if mc:   # McNemar Pseudo-MoE vs. baseline: p-value and discordant counts
            out += d(f"p{tag}", fmt_p(mc["p"])) + d(f"pmoeOnly{tag}", mc["pmoe_only"])
            out += d(f"baseOnly{tag}", mc["base_only"])
    # Baseline seconds
    for s in ["norag", "rag5", "rag25"]:
        out += d(f"sec{ {'norag': 'NoRag', 'rag5': 'RagFive', 'rag25': 'RagTwentyFive'}[s] }",
                 f"{m['baseline_seconds'][s]:.1f}")
    return out


def results_tables(m: dict) -> str:
    # Table 1 rows: MCQ accuracy
    rows = []
    for s in ORDER:
        x = m["mcq"][s]
        lo, hi = x["ci_paired"]
        mc = m["mcnemar"].get(s)
        ptxt = fmt_p(mc["p"]) if mc else "--"
        rows.append(f"{SYS_SHORT[s]} & {pct(x['acc_paired'])} & [{pct(lo)}, {pct(hi)}] & {ptxt} & "
                    f"{pct(x['acc_all'])} ({x['n_all']}) \\\\")
    t1 = (r"""\begin{table}[t]
\centering
\caption{TeleQnA Rel-18 3GPP multiple-choice accuracy (\%). ``Paired'' = the """ + str(m["mcq_paired_n"]) +
          r""" questions answered by every system; $p$ = exact McNemar test vs.\ Pseudo-MoE.
``All'' = every sampled question the system answered (count in parentheses).}
\label{tab:mcq}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
System & Paired & 95\% CI & $p$ & All \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    # Table 2 rows: open win rate and rubric
    rows2 = []
    for s in ORDER:
        w = m["winrate"].get(s)
        r = m["rubric"][s]
        wtxt = "50.0 (ref.)" if s == "norag" else (
            f"{w['rate']:.1f} [{w['ci'][0]:.0f}, {w['ci'][1]:.0f}]" if w and w["n"] else "--")
        rtxt = f"{r['mean']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if r["n"] else "--"
        rows2.append(f"{SYS_SHORT[s]} & {wtxt} & {rtxt} \\\\")
    t2 = (r"""\begin{table}[t]
\centering
\caption{DeepSpecs real-world open questions (n=""" + str(m["open_paired_n"]) + r"""). Win rate vs.\ the
no-retrieval answer (\%, both answer orders, tie = 0.5) and 0--5 rubric score; 95\% bootstrap CIs.}
\label{tab:open}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcc}
\toprule
System & Win rate (\%) & Rubric (0--5) \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return t1 + "\n" + t2


# Table 3: cost per question
def cost_table(m: dict) -> str:
    if not m.get("pmoe_n"):
        return ""
    return (r"""\begin{table}[t]
\centering
\caption{Mean cost per question (M1 Max, local \texttt{qwen3.6:35b}).}
\label{tab:cost}
\begin{tabular}{lrr}
\toprule
System & Seconds & LLM calls \\
\midrule
""" + f"No-RAG & {m['baseline_seconds']['norag']:.1f} & 1 \\\\\n"
          f"RAG-5 & {m['baseline_seconds']['rag5']:.1f} & 1 \\\\\n"
          f"RAG-25 & {m['baseline_seconds']['rag25']:.1f} & 1 \\\\\n"
          f"Pseudo-MoE & {m['pmoe_seconds']:.1f} & {m['llm_calls']:.1f} \\\\\n" + r"""\bottomrule
\end{tabular}
\end{table}
""")


def build_report(out: Path, report_dir: Path) -> Path | None:
    # Metrics and figures
    out, report_dir = Path(out), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    m = compute(out)
    (report_dir / "metrics.json").write_text(json.dumps(m, indent=2, default=str))
    figs = figures(m, report_dir / "figures")
    # Generated .tex pieces the report includes
    (report_dir / "generated").mkdir(exist_ok=True)
    (report_dir / "generated" / "macros.tex").write_text(macros(m))
    (report_dir / "generated" / "tables.tex").write_text(results_tables(m))
    (report_dir / "generated" / "cost_table.tex").write_text(cost_table(m))
    # Figure blocks
    figtex = ""
    caps = {"mcq_accuracy.pdf": "TeleQnA Rel-18 accuracy on the paired subset.",
            "open_winrate.pdf": "Win rate against the no-retrieval answer on DeepSpecs real-world QA (50\\% = parity).",
            "stage_time.pdf": "Where Pseudo-MoE spends its time (mean seconds per question, by stage). "
                              "S2 is near zero because the evaluation reuses the retrieval computed for the baselines."}
    for f in figs:
        figtex += (f"\\begin{{figure}}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{{figures/{f}}}\n"
                   f"\\caption{{{caps[f]}}}\n\\label{{fig:{f.split('.')[0]}}}\n\\end{{figure}}\n\n")
    (report_dir / "generated" / "figures.tex").write_text(figtex)
    comps = ", ".join(f"{tex_escape(c)} ({n})" for c, n in m.get("top_components", []))
    (report_dir / "generated" / "top_components.tex").write_text(comps or "--")

    # Copy the template only if report.tex is missing (keeps hand edits)
    main_tex = report_dir / "report.tex"
    if not main_tex.exists():
        tmpl = REPO / "eval" / "report_template.tex"
        shutil.copy(tmpl, main_tex)
    return compile_pdf(report_dir)


def compile_pdf(report_dir: Path) -> Path | None:
    # Compile with tectonic; log to report/build.log
    tectonic = shutil.which("tectonic") or str(Path(sys.executable).parent / "tectonic")
    if not Path(tectonic).exists():
        print("tectonic not found; report.tex written but not compiled")
        return None
    r = subprocess.run([tectonic, "report.tex"], cwd=report_dir, capture_output=True, text=True)
    (report_dir / "build.log").write_text(r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        print("tectonic failed; see report/build.log")
        return None
    return report_dir / "report.pdf"


if __name__ == "__main__":
    # CLI: the study directory is required
    if len(sys.argv) != 2:
        sys.exit("usage: python eval/make_report.py results/<study name>")
    out = Path(sys.argv[1])
    if not (out / "results.jsonl").exists():
        sys.exit(f"{out} has no results.jsonl")
    pdf = build_report(out, REPO / "report")
    print(pdf or "report.tex written; PDF not built")
