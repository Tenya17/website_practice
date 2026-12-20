"""Module 07: Results Notebook (結果簿) management & standalone HTML report exporter."""

from __future__ import annotations

import base64
from datetime import datetime
import html
from typing import Any, Dict, List, Optional
import uuid

import pandas as pd


def create_notebook_entry(
    title: str,
    test_type: str,
    dataset_name: str,
    included_n: int,
    sig_headline: str,
    is_significant: Optional[bool],
    tables: List[Dict[str, Any]],
    png_bytes: Optional[bytes] = None,
    svg_bytes: Optional[bytes] = None,
    figure_meta: str = "",
    note: str = "",
) -> Dict[str, Any]:
    """Create a structured entry for the Results Notebook (結果簿)."""
    return {
        "id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "title": title,
        "test_type": test_type,
        "dataset_name": dataset_name,
        "included_n": included_n,
        "sig_headline": sig_headline,
        "is_significant": is_significant,
        "tables": [
            {
                "caption": t["caption"],
                "df": t["df"].copy(),
                "show_index": bool(t.get("show_index", False)),
            }
            for t in tables
            if isinstance(t.get("df"), pd.DataFrame)
        ],
        "png_bytes": png_bytes,
        "svg_bytes": svg_bytes,
        "figure_meta": figure_meta,
        "note": note,
    }


def _df_to_clean_html_table(df: pd.DataFrame, show_index: bool = False) -> str:
    """Convert DataFrame to a clean printable HTML table for exported reports."""
    tbl = df.reset_index() if show_index else df.copy()
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in tbl.columns)
    rows_html: List[str] = []
    for _, row in tbl.iterrows():
        cells: List[str] = []
        for col in tbl.columns:
            val = row[col]
            if pd.isna(val):
                txt = "—"
            elif isinstance(val, float):
                txt = f"{val:.4f}"
            else:
                txt = str(val)
            cells.append(f"<td>{html.escape(txt)}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"


def export_notebook_html(entries: List[Dict[str, Any]]) -> bytes:
    """Export the entire Results Notebook as a self-contained printable HTML research report."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sections: List[str] = []

    for idx, entry in enumerate(entries, start=1):
        badge_cls = "badge-sig" if entry.get("is_significant") is True else "badge-neutral"
        tables_html = []
        for t in entry.get("tables", []):
            tables_html.append(
                f"<h4>{html.escape(t['caption'])}</h4>"
                + _df_to_clean_html_table(t["df"], show_index=t.get("show_index", False))
            )

        fig_html = ""
        if entry.get("png_bytes"):
            b64 = base64.b64encode(entry["png_bytes"]).decode("ascii")
            meta_txt = html.escape(entry.get("figure_meta", ""))
            fig_html = (
                '<div class="figure-box">'
                f'<img src="data:image/png;base64,{b64}" alt="Publication Figure" />'
                f'<div class="fig-caption">{meta_txt}</div>'
                "</div>"
            )

        note_html = ""
        if entry.get("note", "").strip():
            note_html = f'<div class="note-box"><strong>研究備註：</strong>{html.escape(entry["note"])}</div>'

        sections.append(
            f"""
            <section class="entry-card">
                <div class="entry-head">
                    <div>
                        <span class="entry-num">#{idx:02d}</span>
                        <span class="entry-title">{html.escape(entry['title'])}</span>
                    </div>
                    <span class="{badge_cls}">{html.escape(entry['sig_headline'])}</span>
                </div>
                <div class="entry-meta">
                    紀錄時間：{html.escape(entry['timestamp'])} ｜ 資料集：{html.escape(entry['dataset_name'])} ｜ 納入樣本數 N = {entry['included_n']}
                </div>
                {note_html}
                {fig_html}
                {"".join(tables_html)}
            </section>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<title>ClarityBio Studio — 生物統計結果簿報告</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Noto Sans TC", "PingFang TC", sans-serif;
    background: #F8FAFC;
    color: #111827;
    max-width: 1020px;
    margin: 0 auto;
    padding: 36px 28px;
    line-height: 1.6;
  }}
  header {{
    border-bottom: 2px solid #111827;
    padding-bottom: 14px;
    margin-bottom: 28px;
  }}
  header h1 {{ margin: 0; font-size: 24px; }}
  header p {{ margin: 4px 0 0 0; color: #4B5563; font-size: 13px; }}
  .entry-card {{
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 24px;
    page-break-inside: avoid;
  }}
  .entry-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .entry-num {{
    font-family: ui-monospace, Menlo, monospace;
    font-weight: 700;
    color: #6B7280;
    margin-right: 8px;
  }}
  .entry-title {{ font-size: 18px; font-weight: 700; }}
  .badge-sig {{
    background: #ECFDF5;
    border: 1px solid #34D399;
    color: #047857;
    padding: 3px 12px;
    border-radius: 999px;
    font-family: ui-monospace, Menlo, monospace;
    font-size: 12px;
    font-weight: 700;
  }}
  .badge-neutral {{
    background: #F3F4F6;
    border: 1px solid #D1D5DB;
    color: #374151;
    padding: 3px 12px;
    border-radius: 999px;
    font-family: ui-monospace, Menlo, monospace;
    font-size: 12px;
    font-weight: 600;
  }}
  .entry-meta {{
    font-size: 12px;
    color: #6B7280;
    margin: 8px 0 14px 0;
  }}
  .note-box {{
    background: #F9FAFB;
    border-left: 3px solid #111827;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 13px;
  }}
  .figure-box {{
    text-align: center;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    padding: 14px;
    margin: 14px 0;
    background: #FFFFFF;
  }}
  .figure-box img {{ max-width: 100%; height: auto; }}
  .fig-caption {{ font-family: ui-monospace, Menlo, monospace; font-size: 11px; color: #6B7280; margin-top: 8px; }}
  h4 {{ margin: 14px 0 6px 0; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 12px; }}
  th, td {{ border: 1px solid #E5E7EB; padding: 7px 10px; text-align: left; }}
  th {{ background: #F3F4F6; font-weight: 600; }}
</style>
</head>
<body>
  <header>
    <h1>ClarityBio Studio — 生物統計分析結果簿</h1>
    <p>匯出時間：{generated_at} ｜ 共收錄 {len(entries)} 筆分析與圖表紀錄（可於瀏覽器列印為 PDF 保存）</p>
  </header>
  {"".join(sections)}
</body>
</html>
"""
    return doc.encode("utf-8")
