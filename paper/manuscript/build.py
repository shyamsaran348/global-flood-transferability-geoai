"""Build the MDPI manuscript: number citations in order of first appearance, label figures, write the
reference list and supplementary tables, and export Markdown + Word (.docx) with pandoc.

Usage: python paper/manuscript/build.py
"""

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from references import REFS  # noqa: E402

OUT = HERE / "build"
OUT.mkdir(exist_ok=True)
CITE = re.compile(r"\[(@[\w-]+(?:;\s*@[\w-]+)*)\]")


def compress(nums):
    """[1, 2, 3, 5] -> '1–3,5' (MDPI style)."""
    nums, parts, i = sorted(set(nums)), [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(map(str, nums[i:j + 1])))
        i = j + 1
    return ",".join(parts)


def number_citations(text):
    order = {}

    def repl(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        for k in keys:
            if k not in REFS:
                raise KeyError(f"unknown reference key: {k}")
            order.setdefault(k, len(order) + 1)
        return f"[{compress(order[k] for k in keys)}]"

    return CITE.sub(repl, text), order


def label_figures(text):
    n = 0

    def repl(m):
        nonlocal n
        n += 1
        return f"![**Figure {n}.** {m.group(1)}]({m.group(2)})"

    return re.sub(r"!\[(.+?)\]\((.+?)\)", repl, text)


def table_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def supplementary():
    t = REPO / "outputs/tables"
    aoa = pd.read_csv(t / "m05_aoa_threshold_sensitivity.csv")
    aoa = aoa.assign(threshold=aoa.threshold.map({"iqr": "Q3 + 1.5 IQR", "q95": "0.95 quantile"}),
                     inside_aoa=aoa.inside_aoa.map({True: "inside", False: "outside"}),
                     share=(aoa.share * 100).round(1), n=aoa.n.map("{:,}".format))
    aoa = aoa[["continent", "threshold", "di_threshold", "inside_aoa", "share", "roc_auc", "ece", "n"]]
    aoa.columns = ["Continent", "Threshold", "DI threshold", "Samples", "Share (%)", "ROC-AUC", "ECE", "n"]
    cp = pd.read_csv(t / "s_clear_perc_sensitivity.csv")
    cp = cp.assign(scheme=cp.scheme.map({"group_event_id": "unseen events", "random": "random pixels"}),
                   n_events=cp.n_events.astype(int), n_samples=cp.n_samples.astype(int).map("{:,}".format))
    cp.columns = ["Filter", "Validation", "ROC-AUC", "PR-AUC", "MCC", "ECE", "Events", "Samples"]
    s1 = pd.read_csv(t / "s_sen1floods11_check.csv")
    s1 = s1[s1.model == "xgb"][["setup", "event", "roc_auc", "pr_auc", "mcc", "n"]]
    s1["n"] = s1.n.map("{:,}".format)
    s1.columns = ["Training data", "Sen1Floods11 event", "ROC-AUC", "PR-AUC", "MCC", "Cells"]
    ag = pd.read_csv(t / "s_sen1floods11_gfd_agreement.csv")
    ag.columns = ["Event", "Cells", "Agreement", "Cohen's κ", "P(GFD flooded | hand-labelled flooded)",
                  "P(GFD flooded | hand-labelled dry)"]
    return "\n\n".join([
        "# Supplementary Materials",
        "**How Well Do Machine-Learning Flood Extent Models Transfer to Unseen Regions? A Global Assessment "
        "with 879 Flood Events**",
        "**Table S1.** Area of applicability (AOA) on each unseen continent under two dissimilarity-index (DI) "
        "thresholds (XGBoost, all predictors).",
        table_md(aoa),
        "**Table S2.** Sensitivity to the cloud-free observation filter: the same 148 randomly selected events "
        "extracted with clear_perc ≥ 0.5 (main analysis) and ≥ 0.8 (XGBoost, five-fold).",
        table_md(cp),
        "**Table S3.** (a) XGBoost trained on the Global Flood Database and evaluated on Sen1Floods11 hand "
        "labels aggregated to 250 m, overall and by event (flooded share 20%).",
        table_md(s1),
        "(b) Agreement between GFD and Sen1Floods11 labels where a GFD event covers the same place within "
        "±15 days of the Sentinel-1 acquisition.",
        table_md(ag),
    ])


def main():
    src = (HERE / "manuscript_src.md").read_text()
    body, order = number_citations(src)
    body = label_figures(body)
    refs = sorted(order, key=order.get)
    body += "\n" + "\n".join(f"{order[k]}. {REFS[k]}" for k in refs) + "\n"
    (OUT / "manuscript.md").write_text(body)
    (OUT / "supplementary.md").write_text(supplementary())
    for name in ("manuscript", "supplementary"):
        subprocess.run(["pandoc", str(OUT / f"{name}.md"), "-o", str(OUT / f"{name}.docx"),
                        "--resource-path", str(HERE)], check=True, cwd=HERE)
    unused = sorted(set(REFS) - set(order))
    words = len(re.sub(r"[*\[\]]", "", src.split("**Abstract:**")[1].split("**Keywords:**")[0]).split())
    print(f"{len(order)} references cited; unused keys: {unused or 'none'}; abstract {words} words")
    print("written:", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
