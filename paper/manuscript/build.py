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
    ci = pd.read_csv(t / "r_bootstrap_ci.csv").rename(columns={"Unnamed: 0": "Scheme"})
    diff = pd.read_csv(t / "r_bootstrap_differences.csv").round(3)
    restricted = pd.read_csv(t / "r_restricted_evaluation.csv").set_index("evaluation set").T.reset_index()
    restricted = restricted.rename(columns={"index": "Scheme / share"})
    fixed_n = pd.read_csv(t / "m03_fixed_n_diversity.csv")
    cov = pd.read_csv(t / "m04_coverage_by_continent.csv")
    st = pd.read_csv(t / "r_strict_holdout.csv")
    strict = st.pivot_table(index=["scheme", "fold"], columns="design", values="roc_auc", sort=False).reset_index()
    removed = st[st.design == "strict"].set_index(["scheme", "fold"]).events_removed
    strict["training events removed"] = [int(removed.get((a, b), 0)) if b != "pooled" else "" for a, b in
                                         zip(strict.scheme, strict.fold)]
    strict = strict.rename(columns={"primary country": "ROC-AUC (main)", "strict": "ROC-AUC (strict)"})
    imp = pd.read_csv(t / "r_shap_source_only.csv", index_col=0)
    tgt = imp[[c for c in imp.columns if c.endswith("(target)")]]
    tgt.columns = [c.replace(" (target)", "") for c in tgt.columns]
    shap_src = tgt.loc[tgt.mean(axis=1).sort_values(ascending=False).index[:10]].round(3)
    shap_src.loc["snowmelt target/source"] = [round(imp.loc["snowmelt_30d", f"{k} (target)"]
                                                    / imp.loc["snowmelt_30d", f"{k} (source)"], 2) for k in tgt.columns]
    shap_src = shap_src.reset_index().rename(columns={"index": "predictor"})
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
        "**Table S4.** (a) Pooled out-of-fold ROC-AUC of XGBoost by validation scheme with 95% event-bootstrap "
        "confidence intervals (300 resamples of events), and the mean and s.d. over folds. (b) Paired differences "
        "between schemes.",
        table_md(ci),
        table_md(diff),
        "**Table S5.** Europe under leave-one-continent-out (pooled ROC-AUC) and per-event ROC-AUC under event "
        "hold-out, by flood mechanism, flooded share of the event footprint (terciles) and country.",
        table_md(pd.read_csv(t / "r_europe_decomposition.csv")),
        "**Table S6.** Pooled out-of-fold ROC-AUC of XGBoost when the evaluation is restricted to gentle slopes "
        "(where the GFD slope rule cannot act) and/or to low-lying non-flooded samples (HAND ≤ 10 m).",
        table_md(restricted),
        "**Table S7.** Fixed number of training events (40), drawn from a single source continent or spread over "
        "all source continents: mean ROC-AUC on the held-out continent (five repeats).",
        table_md(fixed_n),
        "**Table S8.** Coverage of marginal and class-conditional (Mondrian) 90% conformal sets on each unseen "
        "continent (XGBoost, Platt-calibrated on source events).",
        table_md(cov),
        "**Table S9.** Mean |SHAP| of XGBoost models trained without the continent they explain: values on "
        "4000 samples of each held-out continent (target) and, for snowmelt, the ratio to the same model's "
        "training samples (source). Ten most important predictors.",
        table_md(shap_src),
        "**Table S10.** XGBoost ROC-AUC under country and continent hold-outs with events assigned to their "
        "DFO primary country (main design) and with every training event that touches the test region removed "
        "(strict). Test sets are identical.",
        table_md(strict),
    ])


FONT = "Times New Roman"
JUSTIFIED_STYLES = ("BodyText", "FirstParagraph", "Compact", "Abstract", "ImageCaption", "TableCaption")


def reference_docx() -> Path:
    """pandoc's default reference.docx restyled: Times New Roman throughout, justified body text,
    centred title, black headings."""
    import zipfile

    default = OUT / "_pandoc_default.docx"
    default.write_bytes(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                                       check=True, capture_output=True).stdout)
    ref = OUT / "reference.docx"
    with zipfile.ZipFile(default) as zin, zipfile.ZipFile(ref, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            xml = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                x = xml.decode()
                # explicit fonts everywhere; theme-font attributes would otherwise override them
                x = re.sub(r'\s*w:(ascii|hAnsi|eastAsia|cs)Theme="[^"]*"', "", x)
                x = re.sub(r"<w:rFonts[^>]*/>", f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" '
                                                 f'w:eastAsia="{FONT}" w:cs="{FONT}"/>', x)
                x = x.replace("<w:rPrDefault><w:rPr>",
                              f'<w:rPrDefault><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" '
                              f'w:eastAsia="{FONT}" w:cs="{FONT}"/>', 1)
                x = re.sub(r'<w:color w:val="[0-9A-Fa-f]{6}"[^>]*/>', '<w:color w:val="000000"/>', x)
                for sid in JUSTIFIED_STYLES:
                    x = _set_jc(x, sid, "both")
                x = _set_jc(x, "Title", "center")
                xml = x.encode()
            elif item.filename == "word/theme/theme1.xml":
                xml = re.sub(rb'<a:latin typeface="[^"]*"', b'<a:latin typeface="' + FONT.encode() + b'"', xml)
            zout.writestr(item, xml)
    default.unlink()
    return ref


def _set_jc(styles_xml: str, style_id: str, value: str) -> str:
    m = re.search(rf'<w:style [^>]*w:styleId="{style_id}"[^>]*>.*?</w:style>', styles_xml, re.S)
    if not m:
        return styles_xml
    block = re.sub(r"<w:jc [^>]*/>", "", m.group(0))
    jc = f'<w:jc w:val="{value}"/>'
    if "<w:pPr>" in block:
        block = block.replace("<w:pPr>", "<w:pPr>" + jc, 1)
    elif "<w:pPr/>" in block:
        block = block.replace("<w:pPr/>", f"<w:pPr>{jc}</w:pPr>", 1)
    else:
        block = re.sub(r"(<w:style [^>]*>(?:\s*<w:(?:name|basedOn|next|uiPriority|qFormat|unhideWhenUsed)[^>]*/>)*)",
                       rf"\1<w:pPr>{jc}</w:pPr>", block, count=1)
    return styles_xml.replace(m.group(0), block)


TABLE_BORDERS = "<w:tblBorders>" + "".join(
    f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
    for side in ("top", "left", "bottom", "right", "insideH", "insideV")) + "</w:tblBorders>"


def style_tables(docx: Path) -> None:
    """Give every table single black borders on all cells, and left-align cell text (justified text in
    narrow cells leaves large gaps between words)."""
    import zipfile

    tmp = docx.with_suffix(".tmp")
    with zipfile.ZipFile(docx) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            xml = zin.read(item.filename)
            if item.filename == "word/document.xml":
                def fix(m):
                    t = re.sub(r"<w:tblBorders>.*?</w:tblBorders>", "", m.group(0), flags=re.S)
                    t = re.sub(r"(<w:tblPr>)", r"\1" + TABLE_BORDERS, t, count=1)
                    t = re.sub(r"<w:jc [^>]*/>", "", t)
                    t = t.replace("<w:pPr/>", "<w:pPr></w:pPr>")
                    t = re.sub(r"<w:p>(?!<w:pPr>)", "<w:p><w:pPr></w:pPr>", t)
                    t = re.sub(r"<w:p( [^>]*)?>(?!<w:pPr>)", r"<w:p\1><w:pPr></w:pPr>", t)
                    return re.sub(r"<w:pPr>((?:<w:pStyle [^>]*/>)?)", r'<w:pPr>\1<w:jc w:val="left"/>', t)
                xml = re.sub(r"<w:tbl>.*?</w:tbl>", fix, xml.decode(), flags=re.S).encode()
            zout.writestr(item, xml)
    tmp.replace(docx)


def main():
    src = (HERE / "manuscript_src.md").read_text()
    body, order = number_citations(src)
    body = label_figures(body)
    refs = sorted(order, key=order.get)
    body += "\n" + "\n".join(f"{order[k]}. {REFS[k]}" for k in refs) + "\n"
    (OUT / "manuscript.md").write_text(body)
    (OUT / "supplementary.md").write_text(supplementary())
    ref = reference_docx()
    for name in ("manuscript", "supplementary"):
        subprocess.run(["pandoc", str(OUT / f"{name}.md"), "-o", str(OUT / f"{name}.docx"),
                        "--reference-doc", str(ref), "--resource-path", str(HERE)], check=True, cwd=HERE)
        style_tables(OUT / f"{name}.docx")
    unused = sorted(set(REFS) - set(order))
    words = len(re.sub(r"[*\[\]]", "", src.split("**Abstract:**")[1].split("**Keywords:**")[0]).split())
    print(f"{len(order)} references cited; unused keys: {unused or 'none'}; abstract {words} words")
    print("written:", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
