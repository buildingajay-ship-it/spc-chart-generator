#!/usr/bin/env python3
"""
SPC + Capability (portrait / landscape)

Features:
- Single-page PDF
- Modes:
    1. Control Chart only  -> LANDSCAPE
    2. Histogram + Capability only -> PORTRAIT
    3. Both charts -> PORTRAIT
- New PolyBond 12-rule logic:
    • Classify as:
        - "In control"
        - "Out of control – Rules: …"
        - "WARNING – Rules: …"
"""

# ───────────── Logo position control ─────────────
# Move the logo horizontally INSIDE the header axis.
# 0.0 = left edge, 0.5 = center, 1.0 = right edge.
LOGO_X_FRACTION = 0.05

import os, warnings, tempfile
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd

# headless matplotlib
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from scipy import stats
import gradio as gr

A4_PORTRAIT  = (8.27, 11.69)  # inches
A4_LANDSCAPE = (11.69, 8.27)  # inches

# ───────────── Input parsing ─────────────

def parse_table(file_obj) -> pd.DataFrame:
    name = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
    suf = Path(name).suffix.lower()

    # Excel (xlsx/xls) + OpenOffice/LibreOffice (ods)
    if suf in (".xlsx", ".xls", ".ods"):
        if suf == ".ods":
            # Requires odfpy; pandas will use the "odf" engine
            df = pd.read_excel(file_obj, engine="odf")
        else:
            # xlsx -> openpyxl; xls -> xlrd (if installed)
            df = pd.read_excel(file_obj)
    else:
        # CSV (delimiter auto-detect fallback)
        try:
            df = pd.read_csv(file_obj)
        except Exception:
            df = pd.read_csv(file_obj, sep=None, engine="python")

    df.columns = [str(c).strip() for c in df.columns]
    return df


def to_datetime_series(s: pd.Series) -> pd.Series:
    """Day-first parser (dd/mm/yyyy or similar)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", dayfirst=True)

# ───────────── SPC helpers ─────────────

def moving_range_sigma(x: np.ndarray) -> float:
    """Short-term sigma via MR-bar/d2 (n=2 -> d2=1.128)."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return np.nan
    mr = np.abs(np.diff(x))
    mrbar = np.nanmean(mr)
    d2 = 1.128
    return mrbar / d2 if d2 else np.nan


def indiv_limits(x: np.ndarray) -> Tuple[float, float, float]:
    """Individuals chart mean + MR-bar limits."""
    mu = float(np.nanmean(x))
    sig_w = moving_range_sigma(x)
    ucl = mu + 3.0 * sig_w
    lcl = mu - 3.0 * sig_w
    return mu, ucl, lcl

# ───────────── New PolyBond 12-rule logic ─────────────
# Returns:
#   out_rules  -> rules considered "Out of control" (2–8)
#   warn_rules -> rules considered "WARNING" (9–12)

def polybond_rules(
    vals: np.ndarray,
    cl: float,
    ucl: float,
    lcl: float,
    usl: float,
    lsl: float
) -> Tuple[List[int], List[int]]:
    """
    Implement PolyBond's 12 rules in a practical way.

    Out-of-control rules (strong action):
      2: UCL > USL AND LCL < LSL
      3: UCL > USL
      4: LCL < LSL
      5: One data point > USL
      6: One data point < LSL
      7: One data point > UCL
      8: One data point < LCL

    Warning rules (early warning):
      9: 3 continuous points moving upwards
     10: 3 continuous points moving downwards
     11: 7 continuous points above center line
     12: 7 continuous points below center line
    """
    vals = np.asarray(vals, dtype=float)
    out_rules = set()
    warn_rules = set()

    # --- Rules 2,3,4: relationships between control limits and spec limits ---
    if np.isfinite(ucl) and np.isfinite(lcl) and np.isfinite(usl) and np.isfinite(lsl):
        if (ucl > usl) and (lcl < lsl):
            out_rules.add(2)
        if ucl > usl:
            out_rules.add(3)
        if lcl < lsl:
            out_rules.add(4)

    # --- Rules 5,6: any point outside spec limits ---
    if np.isfinite(usl):
        try:
            if np.nanmax(vals) > usl:
                out_rules.add(5)
        except ValueError:
            pass
    if np.isfinite(lsl):
        try:
            if np.nanmin(vals) < lsl:
                out_rules.add(6)
        except ValueError:
            pass

    # --- Rules 7,8: any point outside control limits ---
    try:
        if np.nanmax(vals) > ucl:
            out_rules.add(7)
        if np.nanmin(vals) < lcl:
            out_rules.add(8)
    except ValueError:
        pass

    # --- Rule 9: 3 continuous points moving upwards ---
    if len(vals) >= 3:
        inc_run = 1
        for i in range(1, len(vals)):
            if not np.isfinite(vals[i]) or not np.isfinite(vals[i-1]):
                inc_run = 1
                continue
            if vals[i] > vals[i-1]:
                inc_run += 1
                if inc_run >= 3:
                    warn_rules.add(9)
                    break
            else:
                inc_run = 1

    # --- Rule 10: 3 continuous points moving downwards ---
    if len(vals) >= 3:
        dec_run = 1
        for i in range(1, len(vals)):
            if not np.isfinite(vals[i]) or not np.isfinite(vals[i-1]):
                dec_run = 1
                continue
            if vals[i] < vals[i-1]:
                dec_run += 1
                if dec_run >= 3:
                    warn_rules.add(10)
                    break
            else:
                dec_run = 1

    # --- Rules 11,12: 7 continuous points above/below center line ---
    if np.isfinite(cl) and len(vals) >= 7:
        # above
        run_above = 0
        for v in vals:
            if not np.isfinite(v):
                run_above = 0
                continue
            if v > cl:
                run_above += 1
                if run_above >= 7:
                    warn_rules.add(11)
                    break
            else:
                run_above = 0

        # below
        run_below = 0
        for v in vals:
            if not np.isfinite(v):
                run_below = 0
                continue
            if v < cl:
                run_below += 1
                if run_below >= 7:
                    warn_rules.add(12)
                    break
            else:
                run_below = 0

    out_rules = sorted(out_rules)
    warn_rules = sorted(warn_rules)
    return out_rules, warn_rules

# ───────────── Capability (ALWAYS Normal) ─────────────

def calculate_cp_cpk(data: np.ndarray, usl: float, lsl: float) -> Tuple[float, float]:
    """Cp/Cpk using SAMPLE std (ddof=1)."""
    data = np.asarray(data, dtype=float)
    mean = float(np.mean(data))
    std_dev = float(np.std(data, ddof=1))
    if std_dev <= 0 or not np.isfinite(std_dev):
        return np.nan, np.nan
    cp  = (usl - lsl) / (6.0 * std_dev)
    cpu = (usl - mean) / (3.0 * std_dev)
    cpl = (mean - lsl) / (3.0 * std_dev)
    cpk = float(min(cpu, cpl))
    return float(cp), float(cpk)


def calculate_pp_ppk(data: np.ndarray, usl: float, lsl: float) -> Tuple[float, float]:
    """Pp/Ppk using POPULATION std (ddof=0)."""
    data = np.asarray(data, dtype=float)
    mean = float(np.mean(data))
    std_dev = float(np.std(data, ddof=0))
    if std_dev <= 0 or not np.isfinite(std_dev):
        return np.nan, np.nan
    pp  = (usl - lsl) / (6.0 * std_dev)
    ppu = (usl - mean) / (3.0 * std_dev)
    ppl = (mean - lsl) / (3.0 * std_dev)
    ppk = float(min(ppu, ppl))
    return float(pp), float(ppk)


def sigma_level_normal(data: np.ndarray, usl: float, lsl: float) -> float:
    """Sigma level = min distance to spec in σ units (population σ)."""
    data = np.asarray(data, dtype=float)
    mean = float(np.mean(data))
    std_dev = float(np.std(data, ddof=0))
    if std_dev <= 0 or not np.isfinite(std_dev):
        return np.nan
    z_to_usl = (usl - mean) / std_dev if usl is not None else np.inf
    z_to_lsl = (mean - lsl) / std_dev if lsl is not None else np.inf
    return float(min(z_to_usl, z_to_lsl))


def dpm_normal(data: np.ndarray, usl: Optional[float], lsl: Optional[float]) -> float:
    """Total defects per million from Normal tails (population σ)."""
    data = np.asarray(data, dtype=float)
    mean = float(np.mean(data))
    std_dev = float(np.std(data, ddof=0))
    if std_dev <= 0 or not np.isfinite(std_dev):
        return np.nan
    below = stats.norm.cdf((lsl - mean)/std_dev) if lsl is not None else 0.0
    above = 1 - stats.norm.cdf((usl - mean)/std_dev) if usl is not None else 0.0
    return float((below + above) * 1e6)


def diagnose(pp: float, ppk: float, cp: float, cpk: float) -> str:
    """One-line assessment based on common heuristics."""
    if np.isfinite(ppk) and ppk >= 1.33:
        return "Capable"
    if np.isfinite(pp) and np.isfinite(cp) and pp < 0.85*cp:
        return "Special cause present"
    if np.isfinite(ppk) and np.isfinite(pp) and pp > 0 and ((pp - ppk)/pp) > 0.15:
        if np.isfinite(cp) and np.isfinite(cpk) and cp > 1.05*cpk:
            return "Mean shift with excess common cause"
        return "Mean shift (off-center)"
    if np.isfinite(ppk) and np.isfinite(pp) and pp > 0 and abs(pp - ppk) <= 0.05*pp:
        return "Centered with excess common cause"
    return "Not capable"

# ───────────── Logo path resolver ─────────────

def _find_logo_path() -> Optional[str]:
    # Priority: env LOGO_PATH, same folder as app, CWD
    candidates = [
        os.getenv("LOGO_PATH", None),
        str(Path(__file__).resolve().parent / "Logo.png"),
        str(Path.cwd() / "Logo.png"),
    ]
    for p in candidates:
        if p and Path(p).exists():
            return p
    return None

# ───────────── PDF builder ─────────────

def build_pdf(
    part_number: str,
    dt: pd.Series,
    y: pd.Series,
    lsl: float,
    usl: float,
    mode: str = "both",   # "both", "control", "capability"
) -> str:
    """
    Compose the single-page PDF.

    - mode = "both"       -> Portrait, Header + Control Chart + Capability + Table
    - mode = "control"    -> Landscape, Header + Control Chart only
    - mode = "capability" -> Portrait, Header + Capability + Table
    """
    mode = (mode or "both").lower()
    if mode not in {"both", "control", "capability"}:
        mode = "both"

    data = y.values.astype(float)

    # control limits
    mu_i, ucl_i, lcl_i = indiv_limits(data)

    # apply PolyBond rules
    out_rules, warn_rules = polybond_rules(data, mu_i, ucl_i, lcl_i, usl, lsl)

    if not out_rules and not warn_rules:
        header_status = "In control"
    elif out_rules:
        all_rules = out_rules + [r for r in warn_rules if r not in out_rules]
        header_status = "Out of control – Rules: " + ", ".join(str(r) for r in all_rules)
    else:
        header_status = "WARNING – Rules: " + ", ".join(str(r) for r in warn_rules)

    # capability (Normal)
    cp, cpk = calculate_cp_cpk(data, usl, lsl)
    pp, ppk = calculate_pp_ppk(data, usl, lsl)
    sigma_lvl = sigma_level_normal(data, usl, lsl)
    dpm = dpm_normal(data, usl, lsl)
    mean = float(np.mean(data))
    std_pop = float(np.std(data, ddof=0))

    # ───────── layout by mode ─────────
    if mode == "both":
        # Header + I-chart + Capability + Table – PORTRAIT
        fig = plt.figure(figsize=A4_PORTRAIT, constrained_layout=True)
        gs = fig.add_gridspec(nrows=4, ncols=1, height_ratios=[0.14, 0.80, 0.80, 0.72])
        idx_run = 1
        idx_cap = 2
        idx_tab = 3

    elif mode == "control":
        # Header + I-chart only – LANDSCAPE
        fig = plt.figure(figsize=A4_LANDSCAPE, constrained_layout=True)
        gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[0.14, 1.0])
        idx_run = 1
        idx_cap = None
        idx_tab = None

    else:  # mode == "capability"
        # Header + Capability + Table – PORTRAIT
        fig = plt.figure(figsize=A4_PORTRAIT, constrained_layout=True)
        gs = fig.add_gridspec(nrows=3, ncols=1, height_ratios=[0.14, 0.90, 0.60])
        idx_run = None
        idx_cap = 1
        idx_tab = 2

    # ───────── Header ─────────
    axh = fig.add_subplot(gs[0, 0])
    axh.axis("off")
    axh.set_xlim(0, 1)
    axh.set_ylim(0, 1)
    title = f"{str(part_number).strip()} SPC" if part_number else "SPC Report"
    logo_path = _find_logo_path()
    if logo_path:
        try:
            img = plt.imread(logo_path)
            x_loc = float(np.clip(LOGO_X_FRACTION, 0.0, 1.0))
            ab = AnnotationBbox(
                OffsetImage(img, zoom=0.55),
                (x_loc, 0.5),
                xycoords="axes fraction",
                box_alignment=(0.0, 0.5),
                frameon=False
            )
            axh.add_artist(ab)
        except Exception:
            pass
    axh.text(0.50, 0.50, title, ha="center", va="center",
             fontsize=16, weight="bold", transform=axh.transAxes)
    axh.text(0.98, 0.50, header_status, ha="right", va="center",
             fontsize=10, color="#444", transform=axh.transAxes)

    # ───────── Run / Individuals Chart ─────────
    if idx_run is not None:
        axi = fig.add_subplot(gs[idx_run, 0])
        x_idx = np.arange(1, len(data) + 1)
        axi.plot(x_idx, data, marker="o", lw=1.2)
        axi.axhline(mu_i,  color="black", lw=1.0, ls="--", alpha=0.9)
        axi.axhline(ucl_i, color="green", lw=1.0, ls=":",  alpha=0.9)
        axi.axhline(lcl_i, color="green", lw=1.0, ls=":",  alpha=0.9)
        axi.axhline(lsl,   color="red",   lw=1.0)
        axi.axhline(usl,   color="red",   lw=1.0)
        axi.set_xlim(0.5, len(x_idx) + 0.5)
        axi.set_title("Run / Individuals Chart", fontsize=12)
        axi.set_ylabel("Measurement")
        axi.grid(alpha=0.30)
        axi.set_xticklabels([])
        axi.set_xlabel("")

        # Helper axis 1 (closer): Day of month
        DAY_AXIS_OUT = 28
        ax_day = axi.twiny()
        ax_day.xaxis.set_ticks_position('bottom')
        ax_day.xaxis.set_label_position('bottom')
        ax_day.spines['bottom'].set_position(('outward', DAY_AXIS_OUT))
        ax_day.spines['top'].set_visible(False)
        ax_day.set_xlim(0.5, len(x_idx) + 0.5)
        if dt.notna().any():
            dts = pd.to_datetime(dt.values)
            tick_idx, tick_lbl = [1], [str(dts[0].day)]
            for i in range(1, len(dts)):
                if dts[i].date() != dts[i-1].date():
                    tick_idx.append(i + 1)
                    tick_lbl.append(str(dts[i].day))
            ax_day.set_xticks(tick_idx)
            ax_day.set_xticklabels(tick_lbl, fontsize=8)
        ax_day.set_xlabel("")

        # Helper axis 2 (lower): Month name (no year)
        MONTH_AXIS_OUT = 50
        ax_mon = axi.twiny()
        ax_mon.xaxis.set_ticks_position('bottom')
        ax_mon.xaxis.set_label_position('bottom')
        ax_mon.spines['bottom'].set_position(('outward', MONTH_AXIS_OUT))
        ax_mon.spines['top'].set_visible(False)
        ax_mon.set_xlim(0.5, len(x_idx) + 0.5)
        if dt.notna().any():
            dts = pd.to_datetime(dt.values)
            tick_idx_m, tick_lbl_m = [1], [dts[0].strftime("%B")]
            for i in range(1, len(dts)):
                if (dts[i].month != dts[i-1].month) or (dts[i].year != dts[i-1].year):
                    tick_idx_m.append(i + 1)
                    tick_lbl_m.append(dts[i].strftime("%B"))
            ax_mon.set_xticks(tick_idx_m)
            ax_mon.set_xticklabels(tick_lbl_m, fontsize=9)
        ax_mon.set_xlabel("")

    # ───────── Capability: histogram + Normal curve ─────────
    if idx_cap is not None:
        axc = fig.add_subplot(gs[idx_cap, 0])
        axc.set_title("Capability", fontsize=12)
        axc.set_xlabel("Measurement")
        axc.set_ylabel("Density")
        axc.hist(data, bins="fd", density=True, alpha=0.35,
                 edgecolor="black", linewidth=0.7)
        if np.isfinite(std_pop) and std_pop > 0:
            x_min = mean - 5.0 * std_pop
            x_max = mean + 5.0 * std_pop
            if lsl is not None:
                x_min = min(x_min, lsl - 0.5 * std_pop)
            if usl is not None:
                x_max = max(x_max, usl + 0.5 * std_pop)
            xs = np.linspace(x_min, x_max, 1200)
            axc.plot(xs, stats.norm.pdf(xs, loc=mean, scale=std_pop), lw=2.2)
        ylim = axc.get_ylim()
        axc.axvline(lsl, color="red", lw=1.0)
        axc.axvline(usl, color="red", lw=1.0)
        axc.text(lsl, ylim[1] * 0.98, "LSL", ha="left",  va="top",
                 fontsize=9, color="red")
        axc.text(usl, ylim[1] * 0.98, "USL", ha="right", va="top",
                 fontsize=9, color="red")

    # ───────── Summary table ─────────
    if idx_tab is not None:
        axt = fig.add_subplot(gs[idx_tab, 0])
        axt.axis("off")
        axt.set_xlim(0, 1)
        axt.set_ylim(0, 1)

        def f3(v): return "—" if (v is None or not np.isfinite(v)) else f"{v:.3f}"
        def f6(v): return "—" if (v is None or not np.isfinite(v)) else f"{v:.6f}"

        rows = [
            ("Mean",              f6(mean)),
            ("Std dev (overall)", f6(std_pop)),
            ("Pp",                f3(pp)),
            ("Ppk",               f3(ppk)),
            ("Cp",                f3(cp)),
            ("Cpk",               f3(cpk)),
            ("Sigma level",       f3(sigma_lvl)),
            ("DPM (total)",       "—" if not np.isfinite(dpm) else f"{dpm:.0f}"),
            ("Assessment",        diagnose(pp, ppk, cp, cpk)),
        ]

        y0 = 0.88
        axt.text(0.08, y0, "Metric", fontsize=11, weight="bold",
                 transform=axt.transAxes)
        axt.text(0.55, y0, "Value",  fontsize=11, weight="bold",
                 transform=axt.transAxes)
        y = y0 - 0.08
        for k, v in rows:
            axt.text(0.08, y, k, fontsize=11, transform=axt.transAxes)
            axt.text(0.55, y, v, fontsize=11, transform=axt.transAxes)
            y -= 0.07

    pdf_path = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False).name
    with PdfPages(pdf_path) as pp:
        pp.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    return pdf_path

# ───────────── Gradio app ─────────────

def run_analysis(file_obj, part_no, lsl, usl, start_date, end_date, output_mode):
    if file_obj is None:
        raise gr.Error("Please upload a CSV/XLSX (first col Date dd/mm/yyyy, second col Measurement).")
    if lsl is None or usl is None:
        raise gr.Error("Please enter both LSL and USL.")
    try:
        lsl_val = float(lsl)
        usl_val = float(usl)
    except Exception:
        raise gr.Error("LSL/USL must be numbers.")
    if usl_val <= lsl_val:
        raise gr.Error("USL must be greater than LSL.")

    df = parse_table(file_obj)
    if df.shape[1] < 2:
        raise gr.Error("Need at least two columns: first = Date, second = Measurement.")

    dt = to_datetime_series(df.iloc[:, 0])
    y  = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    # date filter (strings from gr.DateTime)
    mask = dt.notna()
    if start_date:
        sd = pd.to_datetime(start_date, format="%Y-%m-%d", errors="coerce")
        if pd.isna(sd):
            raise gr.Error("Invalid start date.")
        mask &= (dt >= sd.normalize())
    if end_date:
        ed = pd.to_datetime(end_date, format="%Y-%m-%d", errors="coerce")
        if pd.isna(ed):
            raise gr.Error("Invalid end date.")
        mask &= (dt < (ed.normalize() + pd.Timedelta(days=1)))

    dt = dt[mask].reset_index(drop=True)
    y  = y[mask].reset_index(drop=True)

    if y.notna().sum() < 3:
        raise gr.Error("Not enough valid numeric points after filtering (need ≥ 3).")

    mode_map = {
        "Control Chart only": "control",
        "Histogram + Capability only": "capability",
        "Both charts": "both",
    }
    mode_key = mode_map.get(str(output_mode).strip(), "both")

    pdf_path = build_pdf(str(part_no or "").strip(), dt, y, lsl_val, usl_val, mode=mode_key)
    return pdf_path


with gr.Blocks(title="SPC + Capability (Portrait / Landscape)") as demo:
    gr.Markdown(
        "## 📈 SPC + Capability (Normal)\n"
        "Assumes **first column = Date (dd/mm/yyyy)** and **second column = Measurement**.\n\n"
        "Output options:\n"
        "1. Control Chart only (landscape)\n"
        "2. Histogram + Capability only (portrait)\n"
        "3. Both charts together (portrait)."
    )

    file_in = gr.File(label="Upload file", file_types=[".csv", ".xlsx", ".xls", ".ods"])
    part_in = gr.Textbox(label="Part number (for the PDF title)")

    with gr.Row():
        lsl_in = gr.Number(label="LSL", value=None)
        usl_in = gr.Number(label="USL", value=None)

    with gr.Row():
        start_d = gr.DateTime(include_time=False, type="string", label="From date (inclusive)")
        end_d   = gr.DateTime(include_time=False, type="string", label="To date (inclusive)")

    output_mode_in = gr.Radio(
        label="Output type",
        choices=["Control Chart only", "Histogram + Capability only", "Both charts"],
        value="Both charts",
    )

    run_btn = gr.Button("▶ Generate PDF")
    out_pdf = gr.File(label="Download PDF")

    run_btn.click(
        fn=run_analysis,
        inputs=[file_in, part_in, lsl_in, usl_in, start_d, end_d, output_mode_in],
        outputs=[out_pdf],
        show_progress="full"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), show_error=True)
