# ClarityBio Studio｜生統視覺化工作站

> **Interactive Biostatistics & Publication-Ready Plotting Workstation**  
> 線上直接開啟網址（GitHub Pages 免安裝伺服器版）：**https://tenya17.github.io/website_practice/**

透過 `index.html`（`@stlite/browser` WebAssembly 技術），打開 GitHub Pages 網址即可直接在瀏覽器內執行完整的 Python / Streamlit 八大生物統計與期刊級繪圖工作站！

---

## 八大核心功能模組

1. **上傳資料**：支援 `.csv`（自動偵測 UTF-8 / Big5 編碼）與 `.xlsx` / `.xls`（支援多工作表下拉切換），自動辨識連續數值（`Numeric`）或類別變數（`Categorical`）並允許手動修正。
2. **資料健檢**：自動偵測 14 類數據與格式異常（Excel 錯誤碼、偽缺失字串、數值夾雜單位、千分位逗號、類別空白與大小寫不一致、重複列、疑似缺失編碼、極端離群值等），提供一鍵自動格式清理。
3. **缺失值清理**：提供「自動模式」與「自訂模式」，可自由勾選要去除缺失值（Drop NA）的欄位，或依欄位套用平均數、中位數、眾數與自訂值填補。
4. **統計分析（與 SPSS / GraphPad Prism 一致）**：
   - 描述性統計（`ddof=1` 無偏標準差 SD、SEM、95% CI、Median、IQR）
   - 單一樣本 / 獨立樣本（含 `center='mean'` Levene 檢定、Student's & Welch's t、Cohen's $d$）/ 成對樣本 t 檢定
   - 單因子變異數分析（One-way ANOVA、$\eta^2$ 與 Tukey HSD 事後比較）
   - 卡方檢定（2×2 列聯表含 Yates 連續性校正與 Fisher 精確檢定及 Odds Ratio 95% CI）
   - Pearson ($r$) 與 Spearman ($\rho$) 相關分析（含 95% CI）
5. **圖表工作室**：內建純白紙張質感保護畫框（`#FFFFFF`），提供字型、四項獨立字級、座標軸範圍與刻度間距、學術調色盤、英吋尺寸、`sns.despine()` 與 150–600 DPI 即時微調，支援高解析 **PNG** 與向量 **SVG** 下載。
6. **資料檢視**：清理前後資料對照、條件篩選與乾淨 CSV / Excel 匯出。
7. **結果簿**：收藏多組統計表格與圖表、撰寫研究備註並匯出獨立 HTML 紀錄簿。
8. **製作報告**：自動起草中／英／雙語統計方法學與結果摘要，支援三種版型即時預覽與 **Word (`.docx`)**、**HTML（可列印 PDF）**、**Markdown (`.md`)** 匯出。

---

## 本機開發啟動方式（選用）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
