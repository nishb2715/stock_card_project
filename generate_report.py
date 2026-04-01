# coding: utf-8
"""
GENERATE FULL TEST REPORT WITH SCREENSHOTS
==========================================
Produces a single self-contained HTML file with:
  - Summary stats
  - Per company metrics table
  - Daily breakdown table
  - All screenshots embedded directly in the HTML
  - Error trend charts per company

Run:
    python generate_report.py
"""

import sys
import json
import base64
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent

OUTPUT_DIR = ROOT / "results" / "auto_test"
SHOTS_DIR  = OUTPUT_DIR / "screenshots"
CSV_PATH   = OUTPUT_DIR / "predictions_log.csv"
ERR_PATH   = OUTPUT_DIR / "errors_log.csv"
LOGS_DIR   = ROOT / "logs"


def load_data():
    preds  = pd.read_csv(CSV_PATH) if CSV_PATH.exists() else pd.DataFrame()
    errors = pd.read_csv(ERR_PATH) if ERR_PATH.exists() else pd.DataFrame()
    return preds, errors


def company_summary(errors):
    if errors.empty:
        return pd.DataFrame()
    return (
        errors.groupby("company")
        .agg(
            days       = ("date",          "nunique"),
            snapshots  = ("snapshot_time", "count"),
            mean_mae   = ("abs_error",     "mean"),
            median_mae = ("abs_error",     "median"),
            rmse       = ("error",         lambda x: np.sqrt((x**2).mean())),
            mean_pct   = ("pct_error",     "mean"),
            best_mae   = ("abs_error",     "min"),
            worst_mae  = ("abs_error",     "max"),
        )
        .round(4)
        .reset_index()
        .sort_values("mean_mae")
    )


def daily_summary(errors):
    if errors.empty:
        return pd.DataFrame()
    return (
        errors.groupby(["company", "date"])
        .agg(
            snapshots = ("snapshot_time", "count"),
            mean_mae  = ("abs_error",     "mean"),
            rmse      = ("error",         lambda x: np.sqrt((x**2).mean())),
            mean_pct  = ("pct_error",     "mean"),
        )
        .round(4)
        .reset_index()
        .sort_values(["company", "date"])
    )


def img_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_screenshots_for_company(company):
    if not SHOTS_DIR.exists():
        return []
    return sorted(SHOTS_DIR.glob(company + "_*.png"))


def load_result(company):
    p = LOGS_DIR / (company + "_result.json")
    return json.load(open(p)) if p.exists() else {}


def generate_company_chart(company, errors_df):
    try:
        import plotly.graph_objects as go
        comp_errors = errors_df[errors_df["company"] == company].copy()
        if comp_errors.empty:
            return None
        comp_errors["datetime"] = comp_errors["date"] + " " + comp_errors["snapshot_time"]
        comp_errors = comp_errors.sort_values("datetime")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=comp_errors["datetime"], y=comp_errors["abs_error"],
            name="Abs Error", line=dict(color="#89b4fa", width=1.5),
            mode="lines+markers", marker=dict(size=4),
        ))
        fig.add_trace(go.Scatter(
            x=comp_errors["datetime"],
            y=pd.Series(comp_errors["abs_error"].values).expanding().mean().values,
            name="Running MAE", line=dict(color="#f9e2af", width=2, dash="dot"),
            mode="lines",
        ))
        fig.update_layout(
            title=company + " - Error over time",
            plot_bgcolor="#1e1e2e", paper_bgcolor="#181825",
            font=dict(color="#cdd6f4", size=11),
            height=260, width=880,
            margin=dict(l=50, r=20, t=40, b=60),
            legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(showgrid=True, gridcolor="#313244", tickangle=45),
            yaxis=dict(title="|Error| Rs", showgrid=True, gridcolor="#313244"),
        )
        img_bytes = fig.to_image(format="png", scale=1.5)
        return base64.b64encode(img_bytes).decode("utf-8")
    except Exception as e:
        print("  Chart skipped (" + company + "): " + str(e))
        return None


def generate_html(company_sum, daily_sum, errors):
    now          = datetime.now().strftime("%Y-%m-%d %H:%M")
    overall_mae  = round(errors["abs_error"].mean(), 4) if not errors.empty else 0
    overall_rmse = round(np.sqrt((errors["error"]**2).mean()), 4) if not errors.empty else 0
    n_companies  = errors["company"].nunique() if not errors.empty else 0
    n_days       = errors["date"].nunique()    if not errors.empty else 0
    n_snapshots  = len(errors)
    dates        = sorted(errors["date"].unique()) if not errors.empty else []
    date_range   = (dates[0] + " to " + dates[-1]) if dates else ""

    css = """
*{box-sizing:border-box;margin:0;padding:0}
body{background:#181825;color:#cdd6f4;font-family:'Courier New',monospace;padding:30px;line-height:1.5}
h1{color:#89b4fa;font-size:26px;margin-bottom:6px}
h2{color:#cba6f7;font-size:17px;margin:36px 0 14px;border-bottom:1px solid #313244;padding-bottom:8px}
h3{color:#89b4fa;font-size:14px;margin:16px 0 8px}
.sub{color:#6c7086;font-size:13px;margin-bottom:22px}
.sg{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:18px 0 28px}
.s{background:#1e1e2e;border:1px solid #313244;border-radius:8px;padding:14px}
.sl{color:#a6adc8;font-size:10px;text-transform:uppercase;letter-spacing:.5px}
.sv{font-size:19px;font-weight:700;margin-top:5px}
.green{color:#a6e3a1!important}.red{color:#f38ba8!important}.yellow{color:#f9e2af!important}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}
th{background:#313244;padding:9px 12px;text-align:left;color:#89b4fa;font-size:10px;text-transform:uppercase}
td{padding:7px 12px;border-bottom:1px solid #1e1e2e}
tr:hover td{background:#1e1e2e}
.cs{background:#1e1e2e;border:1px solid #313244;border-radius:10px;padding:20px;margin-bottom:20px}
.ch{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}
.cn{color:#cba6f7;font-size:15px;font-weight:700}
.bdg{display:flex;gap:8px}
.b{background:#313244;border-radius:4px;padding:2px 9px;font-size:11px}
.mr{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:14px}
.ms{background:#181825;border-radius:6px;padding:10px 12px}
.ml{color:#6c7086;font-size:10px;text-transform:uppercase}
.mv{font-size:15px;font-weight:700;margin-top:3px}
.sg2{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:12px}
.sc{background:#181825;border-radius:6px;overflow:hidden}
.sl2{color:#6c7086;font-size:10px;padding:4px 8px}
.sc img{width:100%;display:block}
.ci{width:100%;border-radius:6px;margin-top:10px}
.ns{color:#6c7086;font-size:12px;font-style:italic;padding:8px 0}
.toc{background:#1e1e2e;border:1px solid #313244;border-radius:8px;padding:14px 18px;margin-bottom:28px}
.tg{display:grid;grid-template-columns:repeat(5,1fr);gap:4px;margin-top:8px}
.toc a{color:#89b4fa;text-decoration:none;font-size:12px}
.toc a:hover{color:#cba6f7}
.footer{color:#6c7086;font-size:11px;margin-top:40px;padding-top:18px;border-top:1px solid #313244}
"""

    # Stats
    sh = "<div class='sg'>"
    sh += "<div class='s'><div class='sl'>Overall MAE</div><div class='sv green'>Rs." + str(overall_mae) + "</div></div>"
    sh += "<div class='s'><div class='sl'>Overall RMSE</div><div class='sv'>Rs." + str(overall_rmse) + "</div></div>"
    sh += "<div class='s'><div class='sl'>Companies</div><div class='sv'>" + str(n_companies) + "</div></div>"
    sh += "<div class='s'><div class='sl'>Trading Days</div><div class='sv'>" + str(n_days) + "</div></div>"
    sh += "<div class='s'><div class='sl'>Total Snapshots</div><div class='sv'>" + str(n_snapshots) + "</div></div>"
    sh += "<div class='s'><div class='sl'>Date Range</div><div class='sv yellow' style='font-size:12px'>" + date_range + "</div></div>"
    sh += "</div>"

    # Summary table
    st = "<table><tr><th>#</th><th>Company</th><th>Days</th><th>Snaps</th><th>Mean MAE</th><th>Median MAE</th><th>RMSE</th><th>% Err</th><th>Best MAE</th><th>Worst MAE</th></tr>"
    for i, (_, r) in enumerate(company_sum.iterrows()):
        mc = "green" if r["mean_mae"] < overall_mae else "red"
        st += "<tr><td>" + str(i+1) + "</td><td><b>" + str(r["company"]) + "</b></td>"
        st += "<td>" + str(r["days"]) + "</td><td>" + str(r["snapshots"]) + "</td>"
        st += "<td class='" + mc + "'><b>Rs." + str(r["mean_mae"]) + "</b></td>"
        st += "<td>Rs." + str(r["median_mae"]) + "</td><td>Rs." + str(r["rmse"]) + "</td>"
        st += "<td>" + str(r["mean_pct"]) + "%</td>"
        st += "<td class='green'>Rs." + str(r["best_mae"]) + "</td>"
        st += "<td class='red'>Rs." + str(r["worst_mae"]) + "</td></tr>"
    st += "</table>"

    # TOC
    toc = "<div class='toc'><b style='color:#cba6f7'>Jump to company:</b><div class='tg'>"
    for _, r in company_sum.iterrows():
        anc = str(r["company"]).replace("_", "-")
        toc += "<div><a href='#" + anc + "'>" + str(r["company"]) + "</a></div>"
    toc += "</div></div>"

    # Per company
    print("  Building company sections...")
    comp_html = ""
    for _, r in company_sum.iterrows():
        company = str(r["company"])
        anc     = company.replace("_", "-")
        result  = load_result(company)
        comp_daily = daily_sum[daily_sum["company"] == company]
        mc = "green" if r["mean_mae"] < overall_mae else "red"

        # Mini metrics
        mm  = "<div class='mr'>"
        mm += "<div class='ms'><div class='ml'>Live MAE (5 days)</div><div class='mv " + mc + "'>Rs." + str(r["mean_mae"]) + "</div></div>"
        mm += "<div class='ms'><div class='ml'>Live RMSE</div><div class='mv'>Rs." + str(r["rmse"]) + "</div></div>"
        mm += "<div class='ms'><div class='ml'>Avg % Error</div><div class='mv'>" + str(r["mean_pct"]) + "%</div></div>"
        mm += "<div class='ms'><div class='ml'>Test MAE (training)</div><div class='mv green'>Rs." + str(result.get("test_mae","N/A")) + "</div></div>"
        mm += "<div class='ms'><div class='ml'>Best Epoch</div><div class='mv'>" + str(result.get("best_epoch","N/A")) + "</div></div>"
        mm += "</div>"

        # Error chart
        cb64 = generate_company_chart(company, errors)
        ch = "<img class='ci' src='data:image/png;base64," + cb64 + "'/>" if cb64 else "<p class='ns'>Install kaleido for charts: pip install kaleido</p>"

        # Daily table
        dt  = "<table><tr><th>Date</th><th>Snapshots</th><th>Mean MAE</th><th>RMSE</th><th>% Error</th></tr>"
        for _, dr in comp_daily.iterrows():
            dt += "<tr><td>" + str(dr["date"]) + "</td><td>" + str(dr["snapshots"]) + "</td>"
            dt += "<td>Rs." + str(dr["mean_mae"]) + "</td><td>Rs." + str(dr["rmse"]) + "</td>"
            dt += "<td>" + str(dr["mean_pct"]) + "%</td></tr>"
        dt += "</table>"

        # Screenshots
        shots = get_screenshots_for_company(company)
        if shots:
            sh2 = "<h3>Screenshots (" + str(len(shots)) + " saved)</h3><div class='sg2'>"
            for shot in shots[-9:]:
                try:
                    b64 = img_to_base64(shot)
                    lbl = shot.stem.replace(company + "_", "")
                    sh2 += "<div class='sc'><div class='sl2'>" + lbl + "</div>"
                    sh2 += "<img src='data:image/png;base64," + b64 + "'/></div>"
                except Exception:
                    pass
            sh2 += "</div>"
        else:
            sh2 = "<p class='ns'>No screenshots found. Make sure kaleido is installed before running auto_test.py</p>"

        comp_html += "<div class='cs' id='" + anc + "'>"
        comp_html += "<div class='ch'><div class='cn'>" + company + "</div>"
        comp_html += "<div class='bdg'><div class='b'>" + str(r["days"]) + " days</div>"
        comp_html += "<div class='b'>" + str(r["snapshots"]) + " snapshots</div></div></div>"
        comp_html += mm + ch
        comp_html += "<h3>Daily Breakdown</h3>" + dt
        comp_html += sh2 + "</div>"
        print("    " + company)

    html  = "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
    html += "<title>CARD Model Test Report</title><style>" + css + "</style></head><body>"
    html += "<h1>CARD Model - Automated Test Report</h1>"
    html += "<p class='sub'>Generated: " + now + " | CARD (ICLR 2024) | Nifty 100 | 15-min ahead forecasting</p>"
    html += sh
    html += "<h2>All Companies Summary (sorted by MAE)</h2>" + st
    html += "<h2>Per Company Detail</h2>" + toc + comp_html
    html += "<div class='footer'>Model: CARD | Input: 15 min OHLCV | Output: next 15 min close prices | RevIN normalization | Signal Decay Loss</div>"
    html += "</body></html>"
    return html


def main():
    print("=" * 55)
    print("  GENERATING FULL TEST REPORT")
    print("=" * 55)

    preds, errors = load_data()

    if errors.empty:
        print("[!] No error data yet. Run auto_test.py first.")
        return

    print("  Errors    : " + str(len(errors)))
    print("  Companies : " + str(errors["company"].nunique()))
    print("  Days      : " + str(errors["date"].nunique()))

    company_sum = company_summary(errors)
    daily_sum   = daily_summary(errors)

    company_sum.to_csv(OUTPUT_DIR / "summary_report.csv", index=False)
    daily_sum.to_csv(OUTPUT_DIR  / "daily_report.csv",   index=False)
    print("  Saved: summary_report.csv")
    print("  Saved: daily_report.csv")

    print("  Building HTML (may take 1-2 mins if kaleido installed)...")
    html      = generate_html(company_sum, daily_sum, errors)
    html_path = OUTPUT_DIR / "report.html"
    html_path.write_text(html, encoding="utf-8")
    size_mb   = round(html_path.stat().st_size / 1024 / 1024, 1)
    print("  Saved: report.html (" + str(size_mb) + " MB)")
    print("")
    print("  >> Double-click results/auto_test/report.html to open in browser")
    print("")
    print("  Top 5 most accurate:")
    for _, r in company_sum.head(5).iterrows():
        print("    " + str(r["company"]).ljust(30) + " MAE=Rs." + str(r["mean_mae"]))
    print("=" * 55)


if __name__ == "__main__":
    main()