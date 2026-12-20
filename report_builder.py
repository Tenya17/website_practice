"""Module 08: Publication-Grade Report Builder (HTML / Word .docx / Markdown)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime
import html
import io
from typing import Any, Dict, List, Optional

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor
    HAS_DOCX = True
except ImportError:  # pragma: no cover
    HAS_DOCX = False
import pandas as pd


REPORT_TEMPLATES: Dict[str, str] = {
    "academic_classic": "學術期刊經典三線表版（Nature / APA 風格，白底最適合印 PDF）",
    "luxury_dark": "暗奢展示簡報版（深炭黑毛玻璃展示風格，適合組會 / 簡報）",
    "clinical_clean": "臨床生醫簡明版（清透岩灰藍重點標示，適合臨床研究彙報）",
}


@dataclass
class ReportConfig:
    """User-configurable metadata & content options for the generated report."""

    title: str = "生物統計分析與視覺化研究報告"
    subtitle: str = "Biostatistics Analysis & Publication-Ready Visual Report"
    author: str = "Tenya"
    affiliation: str = "Tenya's BioLab · ClarityBio Studio"
    report_date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    template: str = "academic_classic"
    language: str = "zh"  # "zh", "en", "bilingual"
    include_data_prep: bool = True
    include_methods: bool = True
    include_results_narrative: bool = True
    include_tables: bool = True
    include_figures: bool = True
    methods_text: str = ""
    results_text: str = ""
    discussion_text: str = ""
    dataset_summary: Dict[str, Any] = field(default_factory=dict)
    cleaning_history: List[str] = field(default_factory=list)


def generate_auto_methods_text(
    entries: List[Dict[str, Any]],
    cleaning_history: List[str],
    lang: str = "zh",
) -> str:
    """Draft a publication-ready Statistical Methods paragraph based on included analyses."""
    test_names = list(dict.fromkeys(e.get("test_type", "") for e in entries if e.get("test_type")))
    tests_str = "、".join(test_names) if test_names else "描述性統計與推論性假設檢定"
    tests_en = ", ".join(test_names) if test_names else "descriptive and inferential statistical analyses"

    zh_parts = [
        f"本研究所有統計分析與可投稿圖表均透過 ClarityBio Studio（Python / SciPy / Statsmodels / Pingouin / Seaborn）完成，計算標準與 SPSS 及 GraphPad Prism 一致。",
        f"連續型變數以樣本數（N）、平均數 ± 無偏樣本標準差（Mean ± SD, ddof=1）、標準誤（SEM）、95% 信賴區間（95% CI）及中位數與四分位距（Median, IQR）呈現；類別變數則以次數與百分比描述。",
        f"推論統計方法包含：{tests_str}。兩組獨立比較同時檢驗 Levene 變異數同質性（以平均數為中心），並報告 Student's 與 Welch's t 檢定及 Cohen's d 效果量；多組比較採用單因子變異數分析（One-way ANOVA, η²）並以 Tukey HSD 進行事後兩兩比較；類別關聯採用 Pearson 卡方檢定（2×2 列聯表輔以 Yates 連續性校正與 Fisher 精確檢定及勝算比 95% CI）。所有統計檢定均採雙尾檢定，以 p < 0.05 作為達統計顯著水準（* p < 0.05, ** p < 0.01, *** p < 0.001）。",
    ]
    if cleaning_history:
        zh_parts.append(f"資料前處理與缺失值清理歷程包含：{'; '.join(cleaning_history[:5])}。")

    en_parts = [
        f"All statistical analyses and publication-ready visualizations were performed using ClarityBio Studio (Python, SciPy, Statsmodels, Pingouin, and Seaborn), adhering to SPSS and GraphPad Prism computation standards.",
        f"Continuous variables are summarized as mean ± sample standard deviation (SD, ddof=1), standard error of the mean (SEM), 95% confidence interval (95% CI), and median with interquartile range (IQR). Categorical variables are presented as counts and percentages.",
        f"Inferential procedures included {tests_en}. Homogeneity of variance was assessed via mean-centered Levene's test; multi-group comparisons used One-way ANOVA (η²) followed by Tukey's HSD post-hoc test; contingency tables were evaluated with Pearson's chi-square test (supplemented with Yates' continuity correction and Fisher's exact test with odds ratio 95% CI for 2×2 tables). All tests were two-tailed, with statistical significance set at α = 0.05 (* p < 0.05, ** p < 0.01, *** p < 0.001).",
    ]

    if lang == "en":
        return "\n\n".join(en_parts)
    if lang == "bilingual":
        return "\n\n".join(zh_parts) + "\n\n---\n\n" + "\n\n".join(en_parts)
    return "\n\n".join(zh_parts)


def generate_auto_results_text(
    entries: List[Dict[str, Any]],
    lang: str = "zh",
) -> str:
    """Draft structured Results interpretation bullet points from saved entries."""
    if not entries:
        return "（尚未選取統計結果，請先於「4. 統計分析」或「5. 圖表工作室」將分析結果加入「7. 結果簿」。）"

    zh_lines: List[str] = []
    en_lines: List[str] = []
    for idx, e in enumerate(entries, start=1):
        title = e.get("title", f"Analysis {idx}")
        t_type = e.get("test_type", "")
        n_val = e.get("included_n", "N/A")
        sig = e.get("sig_headline", "")
        is_sig = e.get("is_significant")
        note = e.get("note", "").strip()

        if is_sig is True:
            zh_status = "結果達統計顯著差異"
            en_status = "demonstrated a statistically significant effect"
        elif is_sig is False:
            zh_status = "結果未達統計顯著水準"
            en_status = "did not reach statistical significance"
        else:
            zh_status = "完成描述性分布彙整"
            en_status = "completed descriptive distribution profiling"

        zh_line = f"{idx}. 【{title}】（{t_type}，納入樣本數 N = {n_val}）：{zh_status}（{sig}）。"
        if note:
            zh_line += f"補充說明：{note}"
        zh_lines.append(zh_line)

        en_line = f"{idx}. {title} ({t_type}, N = {n_val}) {en_status} ({sig})."
        en_lines.append(en_line)

    if lang == "en":
        return "\n".join(en_lines)
    if lang == "bilingual":
        return "\n".join(zh_lines) + "\n\n" + "\n".join(en_lines)
    return "\n".join(zh_lines)


def _df_to_apa_html(df: pd.DataFrame, show_index: bool = False) -> str:
    """Render DataFrame as an APA / Nature-style three-line HTML table."""
    tbl = df.reset_index() if show_index else df.copy()
    headers = []
    for col in tbl.columns:
        is_num = pd.api.types.is_numeric_dtype(tbl[col])
        cls = ' class="num"' if is_num else ""
        headers.append(f"<th{cls}>{html.escape(str(col))}</th>")

    rows_html: List[str] = []
    for _, row in tbl.iterrows():
        cells: List[str] = []
        for col in tbl.columns:
            val = row[col]
            is_num = pd.api.types.is_numeric_dtype(tbl[col])
            cls = ' class="num"' if is_num else ""
            if pd.isna(val):
                txt = "—"
            elif isinstance(val, float):
                txt = f"{val:.4f}"
            else:
                txt = str(val)
            cells.append(f"<td{cls}>{html.escape(txt)}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    return (
        '<table class="apa-table">'
        f"<thead><tr>{''.join(headers)}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )


def build_report_html(config: ReportConfig, entries: List[Dict[str, Any]]) -> bytes:
    """Generate a self-contained publication-grade HTML report (printable to PDF)."""
    if config.template == "luxury_dark":
        theme_css = """
          body { background: #0B0D13; color: #F4F4F5; }
          .sheet { background: #141720; border: 1px solid rgba(255,255,255,0.12); box-shadow: 0 24px 60px rgba(0,0,0,0.55); }
          .cover-meta { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.1); }
          h1, h2, h3 { color: #FAFAFA; }
          .sub, .meta-item, .fig-cap { color: #A1A1AA; }
          .section-bar { border-bottom: 1px solid rgba(255,255,255,0.14); }
          .apa-table thead th { border-top: 2px solid #E4E4E7; border-bottom: 1px solid rgba(255,255,255,0.3); color: #F4F4F5; }
          .apa-table tbody tr:last-child td { border-bottom: 2px solid #E4E4E7; }
          .apa-table td { color: #E4E4E7; border-bottom: 1px solid rgba(255,255,255,0.06); }
          .sig-badge { background: rgba(16,185,129,0.18); color: #34D399; border: 1px solid rgba(52,211,153,0.5); }
          .ns-badge { background: rgba(255,255,255,0.07); color: #D4D4D8; border: 1px solid rgba(255,255,255,0.15); }
          .prose-box { background: rgba(255,255,255,0.03); border-left: 3px solid #38BDF8; }
        """
    elif config.template == "clinical_clean":
        theme_css = """
          body { background: #F1F5F9; color: #0F172A; }
          .sheet { background: #FFFFFF; border: 1px solid #CBD5E1; box-shadow: 0 14px 38px rgba(15,23,42,0.08); }
          .cover-meta { background: #F8FAFC; border: 1px solid #E2E8F0; }
          h1, h2, h3 { color: #0F2942; }
          .sub, .meta-item, .fig-cap { color: #475569; }
          .section-bar { border-bottom: 2px solid #1D4E78; }
          .apa-table thead th { border-top: 2px solid #0F2942; border-bottom: 1px solid #94A3B8; color: #0F2942; background: #F8FAFC; }
          .apa-table tbody tr:last-child td { border-bottom: 2px solid #0F2942; }
          .apa-table td { color: #1E293B; border-bottom: 1px solid #E2E8F0; }
          .sig-badge { background: #ECFDF5; color: #047857; border: 1px solid #34D399; }
          .ns-badge { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }
          .prose-box { background: #F8FAFC; border-left: 3px solid #1D4E78; }
        """
    else:  # academic_classic (Nature / APA)
        theme_css = """
          body { background: #F4F4F2; color: #111827; }
          .sheet { background: #FFFFFF; border: 1px solid #E5E7EB; box-shadow: 0 16px 42px rgba(0,0,0,0.06); }
          .cover-meta { background: #FAFAFA; border: 1px solid #E5E7EB; }
          h1, h2, h3 { color: #111827; }
          .sub, .meta-item, .fig-cap { color: #4B5563; }
          .section-bar { border-bottom: 1.5px solid #111827; }
          .apa-table thead th { border-top: 2px solid #111827; border-bottom: 1px solid #111827; color: #111827; }
          .apa-table tbody tr:last-child td { border-bottom: 2px solid #111827; }
          .apa-table td { color: #111827; border-bottom: 1px solid #F3F4F6; }
          .sig-badge { background: #ECFDF5; color: #065F46; border: 1px solid #10B981; }
          .ns-badge { background: #F3F4F6; color: #374151; border: 1px solid #D1D5DB; }
          .prose-box { background: #FAFAFA; border-left: 3px solid #111827; }
        """

    blocks: List[str] = []

    # Section 1: Data Prep Summary
    if config.include_data_prep:
        ds = config.dataset_summary
        ds_html = ""
        if ds:
            ds_html = (
                f"<p>原始資料檔：<strong>{html.escape(str(ds.get('name', 'N/A')))}</strong>，"
                f"原始維度 <code>{ds.get('orig_rows', 0)} 列 × {ds.get('orig_cols', 0)} 欄</code>，"
                f"清理後工作資料維度 <code>{ds.get('work_rows', 0)} 列 × {ds.get('work_cols', 0)} 欄</code>"
                f"（剩餘缺失儲存格：{ds.get('remaining_na', 0)}）。</p>"
            )
        hist_html = ""
        if config.cleaning_history:
            items = "".join(f"<li>{html.escape(x)}</li>" for x in config.cleaning_history)
            hist_html = f"<ul>{items}</ul>"
        else:
            hist_html = "<p class='sub'>資料維持原始上傳狀態，未執行額外整表覆寫清理。</p>"
        blocks.append(
            f"""
            <section class="block">
                <h2 class="section-bar">1. 資料來源與前處理摘要 (Data Overview &amp; Preprocessing)</h2>
                {ds_html}
                {hist_html}
            </section>
            """
        )

    # Section 2: Statistical Methods
    if config.include_methods and config.methods_text.strip():
        paras = "".join(
            f"<p>{html.escape(p.strip())}</p>"
            for p in config.methods_text.strip().split("\n\n")
            if p.strip()
        )
        blocks.append(
            f"""
            <section class="block">
                <h2 class="section-bar">2. 統計方法學 (Statistical Methods)</h2>
                <div class="prose-box">{paras}</div>
            </section>
            """
        )

    # Section 3: Key Results Narrative
    if config.include_results_narrative and config.results_text.strip():
        lines = "".join(
            f"<p>{html.escape(line.strip())}</p>"
            for line in config.results_text.strip().splitlines()
            if line.strip()
        )
        blocks.append(
            f"""
            <section class="block">
                <h2 class="section-bar">3. 主要統計結果摘要 (Key Findings)</h2>
                <div class="prose-box">{lines}</div>
            </section>
            """
        )

    # Section 4: Detailed Tables & Figures
    if entries and (config.include_tables or config.include_figures):
        entry_blocks: List[str] = []
        fig_counter = 0
        tbl_counter = 0
        for idx, e in enumerate(entries, start=1):
            badge_cls = "sig-badge" if e.get("is_significant") is True else "ns-badge"
            fig_part = ""
            if config.include_figures and e.get("png_bytes"):
                fig_counter += 1
                b64 = base64.b64encode(e["png_bytes"]).decode("ascii")
                fig_part = (
                    '<div class="fig-frame">'
                    f'<img src="data:image/png;base64,{b64}" alt="Figure {fig_counter}" />'
                    f'<div class="fig-cap"><strong>Figure {fig_counter}.</strong> {html.escape(e["title"])}'
                    + (f" ({html.escape(e.get('figure_meta', ''))})" if e.get("figure_meta") else "")
                    + "</div></div>"
                )
            tbl_parts: List[str] = []
            if config.include_tables:
                for t in e.get("tables", []):
                    tbl_counter += 1
                    tbl_parts.append(
                        f'<div class="tbl-title"><strong>Table {tbl_counter}.</strong> {html.escape(t["caption"])}</div>'
                        + _df_to_apa_html(t["df"], show_index=t.get("show_index", False))
                    )
            note_part = ""
            if e.get("note", "").strip():
                note_part = f'<p class="sub"><strong>研究備註：</strong>{html.escape(e["note"])}</p>'

            entry_blocks.append(
                f"""
                <article class="result-item">
                    <div class="result-head">
                        <h3>4.{idx} {html.escape(e['title'])}</h3>
                        <span class="{badge_cls}">{html.escape(e['sig_headline'])}</span>
                    </div>
                    <div class="meta-item">檢定方法：{html.escape(e['test_type'])} ｜ 納入樣本數 N = {e['included_n']} ｜ 紀錄時間：{html.escape(e['timestamp'])}</div>
                    {note_part}
                    {fig_part}
                    {"".join(tbl_parts)}
                </article>
                """
            )
        blocks.append(
            f"""
            <section class="block">
                <h2 class="section-bar">4. 統計報表與期刊級圖表 (Tables &amp; Publication Figures)</h2>
                {"".join(entry_blocks)}
            </section>
            """
        )

    # Section 5: Discussion / Conclusion
    if config.discussion_text.strip():
        disc_paras = "".join(
            f"<p>{html.escape(p.strip())}</p>"
            for p in config.discussion_text.strip().splitlines()
            if p.strip()
        )
        blocks.append(
            f"""
            <section class="block">
                <h2 class="section-bar">5. 討論與結論 (Discussion &amp; Conclusion)</h2>
                <div class="prose-box">{disc_paras}</div>
            </section>
            """
        )

    full_html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<title>{html.escape(config.title)}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+TC:wght@400;500;600;700&display=swap');
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Inter', 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif;
    margin: 0;
    padding: 36px 20px;
    line-height: 1.72;
    font-size: 14px;
  }}
  .sheet {{
    max-width: 980px;
    margin: 0 auto;
    border-radius: 18px;
    padding: 46px 52px;
  }}
  .cover h1 {{ margin: 0 0 6px 0; font-size: 28px; letter-spacing: -0.02em; }}
  .cover .sub {{ margin: 0 0 20px 0; font-size: 14px; }}
  .cover-meta {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    padding: 14px 18px;
    border-radius: 12px;
    font-size: 12.5px;
    margin-bottom: 28px;
  }}
  .section-bar {{
    font-size: 17px;
    margin: 28px 0 14px 0;
    padding-bottom: 6px;
  }}
  .prose-box {{
    padding: 14px 18px;
    border-radius: 8px;
    margin-bottom: 12px;
  }}
  .prose-box p {{ margin: 0 0 8px 0; }}
  .prose-box p:last-child {{ margin-bottom: 0; }}
  .result-item {{ margin-bottom: 30px; page-break-inside: avoid; }}
  .result-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
  .result-head h3 {{ margin: 0; font-size: 15.5px; }}
  .meta-item {{ font-size: 12px; margin: 4px 0 12px 0; font-family: 'JetBrains Mono', monospace; }}
  .sig-badge, .ns-badge {{
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
  }}
  .fig-frame {{
    background: #FFFFFF;
    color: #111827;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 16px;
    margin: 14px 0 18px 0;
    text-align: center;
  }}
  .fig-frame img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .fig-cap {{ margin-top: 10px; font-size: 12px; color: #4B5563 !important; text-align: left; }}
  .tbl-title {{ font-size: 13px; margin: 14px 0 6px 0; }}
  .apa-table {{ width: 100%; border-collapse: collapse; margin-bottom: 16px; font-size: 12.5px; }}
  .apa-table th, .apa-table td {{ padding: 7px 9px; text-align: left; }}
  .apa-table th.num, .apa-table td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }}
  code {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
  @media print {{
    body {{ background: #FFFFFF !important; padding: 0 !important; }}
    .sheet {{ box-shadow: none !important; border: none !important; padding: 12px !important; }}
  }}
  {theme_css}
</style>
</head>
<body>
  <div class="sheet">
    <div class="cover">
      <h1>{html.escape(config.title)}</h1>
      <p class="sub">{html.escape(config.subtitle)}</p>
      <div class="cover-meta">
        <div><strong>作者 Author</strong><br/>{html.escape(config.author)}</div>
        <div><strong>單位 Affiliation</strong><br/>{html.escape(config.affiliation)}</div>
        <div><strong>報告日期 Date</strong><br/>{html.escape(config.report_date)}</div>
      </div>
    </div>
    {"".join(blocks)}
  </div>
</body>
</html>
"""
    return full_html.encode("utf-8")


def build_report_docx(config: ReportConfig, entries: List[Dict[str, Any]]) -> Optional[bytes]:
    """Generate an editable Word (.docx) publication report with real tables & embedded figures."""
    if not HAS_DOCX:
        return None
    doc = Document()

    # Title & Cover Metadata
    title_p = doc.add_heading(config.title, level=0)
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    sub_p = doc.add_paragraph(config.subtitle)
    sub_run = sub_p.runs[0]
    sub_run.font.size = Pt(11)
    sub_run.font.color.rgb = RGBColor(100, 116, 139)

    meta_p = doc.add_paragraph(
        f"作者：{config.author}  ｜  單位：{config.affiliation}  ｜  日期：{config.report_date}"
    )
    meta_p.runs[0].font.size = Pt(10)

    # 1. Data Prep
    if config.include_data_prep:
        doc.add_heading("1. 資料來源與前處理摘要 (Data Overview & Preprocessing)", level=1)
        ds = config.dataset_summary
        if ds:
            doc.add_paragraph(
                f"原始資料檔：{ds.get('name', 'N/A')}，原始維度 {ds.get('orig_rows', 0)} 列 × {ds.get('orig_cols', 0)} 欄，"
                f"清理後維度 {ds.get('work_rows', 0)} 列 × {ds.get('work_cols', 0)} 欄（剩餘缺失儲存格：{ds.get('remaining_na', 0)}）。"
            )
        for item in config.cleaning_history:
            doc.add_paragraph(item, style="List Bullet")

    # 2. Methods
    if config.include_methods and config.methods_text.strip():
        doc.add_heading("2. 統計方法學 (Statistical Methods)", level=1)
        for para in config.methods_text.strip().split("\n\n"):
            if para.strip():
                doc.add_paragraph(para.strip())

    # 3. Results Narrative
    if config.include_results_narrative and config.results_text.strip():
        doc.add_heading("3. 主要統計結果摘要 (Key Findings)", level=1)
        for line in config.results_text.strip().splitlines():
            if line.strip():
                doc.add_paragraph(line.strip())

    # 4. Tables & Figures
    if entries and (config.include_tables or config.include_figures):
        doc.add_heading("4. 統計報表與期刊級圖表 (Tables & Figures)", level=1)
        fig_num = 0
        tbl_num = 0
        for idx, e in enumerate(entries, start=1):
            doc.add_heading(f"4.{idx} {e['title']}", level=2)
            doc.add_paragraph(
                f"檢定方法：{e['test_type']} ｜ 納入樣本數 N = {e['included_n']} ｜ 結果：{e['sig_headline']}"
            )
            if e.get("note", "").strip():
                doc.add_paragraph(f"研究備註：{e['note'].strip()}")

            if config.include_figures and e.get("png_bytes"):
                fig_num += 1
                img_stream = io.BytesIO(e["png_bytes"])
                doc.add_picture(img_stream, width=Inches(5.8))
                cap_p = doc.add_paragraph(
                    f"Figure {fig_num}. {e['title']}"
                    + (f" ({e.get('figure_meta', '')})" if e.get("figure_meta") else "")
                )
                cap_p.runs[0].font.size = Pt(9.5)
                cap_p.runs[0].font.italic = True

            if config.include_tables:
                for t in e.get("tables", []):
                    tbl_num += 1
                    t_cap = doc.add_paragraph(f"Table {tbl_num}. {t['caption']}")
                    t_cap.runs[0].bold = True
                    df_src: pd.DataFrame = t["df"].reset_index() if t.get("show_index") else t["df"]
                    word_tbl = doc.add_table(rows=1 + len(df_src), cols=len(df_src.columns))
                    word_tbl.style = "Light Grid"
                    for c_idx, col_name in enumerate(df_src.columns):
                        word_tbl.rows[0].cells[c_idx].text = str(col_name)
                    for r_idx, (_, row) in enumerate(df_src.iterrows(), start=1):
                        for c_idx, col_name in enumerate(df_src.columns):
                            val = row[col_name]
                            if pd.isna(val):
                                txt = "—"
                            elif isinstance(val, float):
                                txt = f"{val:.4f}"
                            else:
                                txt = str(val)
                            word_tbl.rows[r_idx].cells[c_idx].text = txt
                    doc.add_paragraph("")

    # 5. Discussion
    if config.discussion_text.strip():
        doc.add_heading("5. 討論與結論 (Discussion & Conclusion)", level=1)
        for line in config.discussion_text.strip().splitlines():
            if line.strip():
                doc.add_paragraph(line.strip())

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def build_report_markdown(config: ReportConfig, entries: List[Dict[str, Any]]) -> bytes:
    """Generate a clean Markdown (.md) research report suitable for Notion / HackMD / Overleaf."""
    lines: List[str] = [
        f"# {config.title}",
        f"*{config.subtitle}*",
        "",
        f"- **作者**：{config.author}",
        f"- **單位**：{config.affiliation}",
        f"- **日期**：{config.report_date}",
        "",
        "---",
        "",
    ]

    if config.include_data_prep:
        lines.append("## 1. 資料來源與前處理摘要")
        ds = config.dataset_summary
        if ds:
            lines.append(
                f"原始檔案：`{ds.get('name', 'N/A')}`（{ds.get('orig_rows', 0)} 列 × {ds.get('orig_cols', 0)} 欄）→ "
                f"清理後工作資料：{ds.get('work_rows', 0)} 列 × {ds.get('work_cols', 0)} 欄。"
            )
        for item in config.cleaning_history:
            lines.append(f"- {item}")
        lines.append("")

    if config.include_methods and config.methods_text.strip():
        lines.extend(["## 2. 統計方法學 (Statistical Methods)", "", config.methods_text.strip(), ""])

    if config.include_results_narrative and config.results_text.strip():
        lines.extend(["## 3. 主要統計結果摘要 (Key Findings)", "", config.results_text.strip(), ""])

    if entries and config.include_tables:
        lines.append("## 4. 統計報表")
        for idx, e in enumerate(entries, start=1):
            lines.append(f"### 4.{idx} {e['title']}")
            lines.append(f"> {e['test_type']} ｜ N = {e['included_n']} ｜ **{e['sig_headline']}**")
            if e.get("note", "").strip():
                lines.append(f"\n**研究備註**：{e['note'].strip()}")
            lines.append("")
            for t in e.get("tables", []):
                lines.append(f"**{t['caption']}**\n")
                df_src = t["df"].reset_index() if t.get("show_index") else t["df"]
                headers = "| " + " | ".join(str(c) for c in df_src.columns) + " |"
                sep = "| " + " | ".join("---" for _ in df_src.columns) + " |"
                lines.append(headers)
                lines.append(sep)
                for _, row in df_src.iterrows():
                    vals = [
                        "—" if pd.isna(row[c]) else (f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]))
                        for c in df_src.columns
                    ]
                    lines.append("| " + " | ".join(vals) + " |")
                lines.append("")

    if config.discussion_text.strip():
        lines.extend(["## 5. 討論與結論", "", config.discussion_text.strip(), ""])

    return "\n".join(lines).encode("utf-8")
