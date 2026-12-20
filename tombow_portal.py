"""Authentic Tombow Kids-inspired (tombow.com/sp/kids) Portal Home Screen for ClarityBio Studio."""

from __future__ import annotations

import streamlit.components.v1 as components


TOMBOW_PORTAL_HTML = """
<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=M+PLUS+Rounded+1c:wght@500;700;800&family=Noto+Sans+TC:wght@500;700&display=swap');

  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  html, body {
    width: 100%;
    min-height: 100vh;
    background-color: #66CCFF;
    font-family: 'M PLUS Rounded 1c', 'Noto Sans TC', 'Hiragino Maru Gothic Pro', -apple-system, sans-serif;
    color: #1A1A1A;
    overflow-x: hidden;
  }

  /* ===== Top White Wavy Header (Tombow Kids Signature) ===== */
  .tb-header-wrap {
    position: relative;
    background: #FFFFFF;
    padding: 26px 24px 12px 24px;
    text-align: center;
  }

  .tb-header-inner {
    max-width: 960px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }

  .tb-logo-box {
    display: inline-flex;
    align-items: center;
    gap: 12px;
    text-align: left;
  }

  .tb-logo-title {
    font-size: 26px;
    font-weight: 800;
    color: #005DCF;
    letter-spacing: -0.01em;
    line-height: 1.15;
  }

  .tb-logo-title span {
    color: #FF673E;
  }

  .tb-logo-sub {
    font-size: 12.5px;
    font-weight: 700;
    color: #767475;
    margin-top: 3px;
  }

  .tb-header-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 16px;
    border-radius: 999px;
    background: #FFF9DB;
    border: 2px solid #FFD43B;
    color: #7C4A03;
    font-size: 13px;
    font-weight: 700;
  }

  .tb-wave-top {
    display: block;
    width: 100%;
    height: 54px;
    background: #66CCFF;
  }

  /* ===== Main Sky-Blue Playground Stage ===== */
  .tb-stage {
    position: relative;
    background:
      radial-gradient(circle at 14px 14px, rgba(255, 255, 255, 0.22) 2.5px, transparent 0) 0 0 / 36px 36px,
      #66CCFF;
    padding: 12px 24px 54px 24px;
  }

  .tb-inner {
    position: relative;
    max-width: 980px;
    margin: 0 auto;
  }

  /* Floating Cute Mascots + Speech Bubbles */
  .tb-mascot-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    margin-bottom: 22px;
    flex-wrap: wrap;
  }

  .tb-mascot-unit {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  .tb-float-a { animation: tbFloat 3.4s ease-in-out infinite; }
  .tb-float-b { animation: tbFloat 3.9s ease-in-out infinite 0.5s; }

  @keyframes tbFloat {
    0%, 100% { transform: translateY(0px) rotate(-2deg); }
    50%      { transform: translateY(-8px) rotate(2deg); }
  }

  .tb-bubble {
    position: relative;
    background: #FFFFFF;
    color: #1A1A1A;
    padding: 12px 18px;
    border-radius: 20px;
    font-size: 13.5px;
    font-weight: 700;
    line-height: 1.55;
    box-shadow: 0 5px 0 rgba(0, 93, 207, 0.16);
    max-width: 310px;
  }

  .tb-bubble::before {
    content: "";
    position: absolute;
    left: -9px;
    top: 50%;
    transform: translateY(-50%);
    border-width: 8px 10px 8px 0;
    border-style: solid;
    border-color: transparent #FFFFFF transparent transparent;
  }

  .tb-bubble-right::before {
    left: auto;
    right: -9px;
    border-width: 8px 0 8px 10px;
    border-color: transparent transparent transparent #FFFFFF;
  }

  /* ===== Tombow Signature Category Buttons (main_group + circle-btn-list) ===== */
  .tb-controls {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 14px;
    margin-bottom: 28px;
  }

  .tb-cat-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 12px;
  }

  .tb-cat-btn {
    border: 3px solid #FFFFFF;
    border-radius: 999px;
    padding: 11px 26px;
    font-family: inherit;
    font-size: 15px;
    font-weight: 800;
    color: #FFFFFF;
    cursor: pointer;
    box-shadow: 0 5px 0 rgba(0, 0, 0, 0.16);
    transition: transform 0.14s ease, box-shadow 0.14s ease, opacity 0.14s ease;
  }

  .tb-cat-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 7px 0 rgba(0, 0, 0, 0.18);
  }

  .tb-cat-btn:active {
    transform: translateY(2px);
    box-shadow: 0 2px 0 rgba(0, 0, 0, 0.16);
  }

  .tb-cat-btn.is-active {
    outline: 3.5px solid #FFD43B;
    outline-offset: 2px;
  }

  .tb-cat-prep   { background: #FF673E; }
  .tb-cat-stats  { background: #005DCF; }
  .tb-cat-report { background: #16A34A; }

  .tb-circle-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 14px;
  }

  .tb-circle-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 18px;
    border-radius: 999px;
    background: #FFFFFF;
    border: 2.5px solid #E0F4FF;
    color: #005DCF;
    font-family: inherit;
    font-size: 13px;
    font-weight: 800;
    cursor: pointer;
    box-shadow: 0 4px 0 rgba(0, 93, 207, 0.16);
    transition: transform 0.14s ease, background 0.14s ease;
  }

  .tb-circle-btn:hover {
    background: #FFF9DB;
    border-color: #FFD43B;
    color: #1A1A1A;
    transform: translateY(-2px);
  }

  .tb-circle-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
  }

  /* ===== 8 Illustrated Tombow White Cards Grid ===== */
  .tb-card-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 18px;
  }

  @media (max-width: 900px) {
    .tb-card-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }

  @media (max-width: 520px) {
    .tb-card-grid { grid-template-columns: 1fr; }
  }

  .tb-card {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    background: #FFFFFF;
    border-radius: 24px;
    padding: 18px 16px 20px 16px;
    border: 3px solid #FFFFFF;
    box-shadow: 0 7px 0 rgba(0, 93, 207, 0.18), 0 12px 24px rgba(0, 93, 207, 0.10);
    cursor: pointer;
    transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.18s ease, border-color 0.18s ease;
  }

  .tb-card:hover {
    transform: translateY(-6px);
    border-color: #FFD43B;
    box-shadow: 0 11px 0 rgba(0, 93, 207, 0.22), 0 18px 30px rgba(0, 93, 207, 0.14);
  }

  .tb-card:active {
    transform: translateY(1px);
    box-shadow: 0 3px 0 rgba(0, 93, 207, 0.18);
  }

  .tb-card.hidden {
    display: none;
  }

  .tb-card-tag {
    position: absolute;
    top: 12px;
    left: 12px;
    padding: 3px 10px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    color: #FFFFFF;
  }

  .tb-card-illust {
    width: 100%;
    height: 112px;
    border-radius: 16px;
    background: #F4FBFF;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 13px;
  }

  .tb-card-title {
    font-size: 16.5px;
    font-weight: 800;
    color: #1A1A1A;
    margin-bottom: 6px;
    line-height: 1.3;
  }

  .tb-card-desc {
    font-size: 12.2px;
    font-weight: 500;
    color: #5C6370;
    line-height: 1.5;
    margin-bottom: 12px;
    flex-grow: 1;
  }

  .tb-card-go {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    font-weight: 800;
    padding: 5px 14px;
    border-radius: 999px;
    background: #E8F7FF;
    color: #005DCF;
    transition: background 0.15s ease, color 0.15s ease;
  }

  .tb-card:hover .tb-card-go {
    background: #FF673E;
    color: #FFFFFF;
  }

  /* ===== Bottom White Wave Footer ===== */
  .tb-wave-bottom {
    display: block;
    width: 100%;
    height: 50px;
    background: #66CCFF;
  }

  .tb-footer {
    background: #FFFFFF;
    text-align: center;
    padding: 18px 20px 26px 20px;
    color: #767475;
    font-size: 12.5px;
    font-weight: 700;
  }

  .tb-footer strong {
    color: #005DCF;
  }
</style>
</head>
<body>
  <!-- Pure White Top Header -->
  <header class="tb-header-wrap">
    <div class="tb-header-inner">
      <div class="tb-logo-box">
        <svg width="50" height="50" viewBox="0 0 56 56" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="2" y="2" width="52" height="52" rx="16" fill="#E8F7FF" stroke="#005DCF" stroke-width="2.5"/>
          <path d="M23 13H33V21L41 36C42.2 38.2 40.6 41 38 41H18C15.4 41 13.8 38.2 15 36L23 21V13Z" fill="#FFFFFF" stroke="#1A1A1A" stroke-width="2.2" stroke-linejoin="round"/>
          <path d="M17.5 32.5C21 30.5 25 34.5 29 32.5C33 30.5 36.5 32.5 38.5 33.5L39.5 36.5C40.1 38 39 39.8 37.3 39.8H18.7C17 39.8 15.9 38 16.5 36.5L17.5 32.5Z" fill="#66CCFF"/>
          <rect x="21.5" y="33" width="3.2" height="5.5" rx="1.2" fill="#FF673E"/>
          <rect x="26.4" y="29.5" width="3.2" height="9" rx="1.2" fill="#FFD43B"/>
          <rect x="31.3" y="31.5" width="3.2" height="7" rx="1.2" fill="#005DCF"/>
          <rect x="20.5" y="10.5" width="15" height="3.6" rx="1.8" fill="#FF673E" stroke="#1A1A1A" stroke-width="1.8"/>
          <circle cx="43.5" cy="14.5" r="3" fill="#FFD43B"/>
        </svg>
        <div>
          <div class="tb-logo-title">ClarityBio <span>Studio</span></div>
          <div class="tb-logo-sub">生統視覺化與可投稿繪圖工作站 · Biostatistics Lab</div>
        </div>
      </div>
      <div class="tb-header-badge">
        <span>★</span>
        <span>SPSS / GraphPad Prism 一致邏輯 · 8 大模組</span>
      </div>
    </div>
  </header>

  <!-- White-to-Sky-Blue Organic Wave Divider -->
  <svg class="tb-wave-top" viewBox="0 0 1440 70" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M0,0 L1440,0 L1440,26 Q1320,66 1200,26 Q1080,-10 960,26 Q840,66 720,26 Q600,-10 480,26 Q360,66 240,26 Q120,-10 0,26 Z" fill="#FFFFFF"/>
  </svg>

  <!-- Bright #66CCFF Sky-Blue Interactive Playground -->
  <main class="tb-stage">
    <div class="tb-inner">
      <!-- Floating Pencil & MONO Eraser Mascots with Speech Bubbles -->
      <div class="tb-mascot-row">
        <div class="tb-mascot-unit">
          <div class="tb-float-a">
            <svg width="68" height="68" viewBox="0 0 72 72" fill="none" xmlns="http://www.w3.org/2000/svg">
              <circle cx="36" cy="36" r="32" fill="#FFF9DB" stroke="#FFFFFF" stroke-width="3"/>
              <g transform="rotate(-24 36 36)">
                <rect x="29" y="14" width="14" height="31" rx="3" fill="#FFD43B" stroke="#1A1A1A" stroke-width="2.2"/>
                <rect x="29" y="14" width="14" height="8" rx="2.5" fill="#FF673E" stroke="#1A1A1A" stroke-width="2.2"/>
                <polygon points="29,45 43,45 36,57" fill="#FDE68A" stroke="#1A1A1A" stroke-width="2.2" stroke-linejoin="round"/>
                <polygon points="33.5,53 38.5,53 36,57" fill="#1A1A1A"/>
                <circle cx="33" cy="31" r="1.6" fill="#1A1A1A"/>
                <circle cx="39" cy="31" r="1.6" fill="#1A1A1A"/>
                <path d="M33.5 35C34.8 36.4 37.2 36.4 38.5 35" stroke="#1A1A1A" stroke-width="1.8" stroke-linecap="round"/>
              </g>
            </svg>
          </div>
          <div class="tb-bubble">
            歡迎來到 ClarityBio 生統工作站！<br/>點選下面任一張卡片就能開始分析喔！
          </div>
        </div>

        <div class="tb-mascot-unit">
          <div class="tb-bubble tb-bubble-right">
            還沒有資料檔嗎？點「載入範例直接玩」<br/>馬上體驗統計檢定、繪圖與 Word 報告！
          </div>
          <div class="tb-float-b">
            <svg width="68" height="68" viewBox="0 0 72 72" fill="none" xmlns="http://www.w3.org/2000/svg">
              <circle cx="36" cy="36" r="32" fill="#E8F7FF" stroke="#FFFFFF" stroke-width="3"/>
              <g transform="rotate(14 36 36)">
                <rect x="22" y="15" width="28" height="42" rx="6" fill="#FFFFFF" stroke="#1A1A1A" stroke-width="2.2"/>
                <rect x="23" y="30" width="26" height="9" fill="#005DCF"/>
                <rect x="23" y="39" width="26" height="7" fill="#FFFFFF"/>
                <rect x="23" y="46" width="26" height="10" fill="#1A1A1A"/>
                <circle cx="31.5" cy="22.5" r="1.6" fill="#1A1A1A"/>
                <circle cx="40.5" cy="22.5" r="1.6" fill="#1A1A1A"/>
                <path d="M33.5 25.5C34.8 26.8 37.2 26.8 38.5 25.5" stroke="#1A1A1A" stroke-width="1.8" stroke-linecap="round"/>
              </g>
            </svg>
          </div>
        </div>
      </div>

      <!-- Tombow Category Filter Buttons + Circular Quick Actions -->
      <div class="tb-controls">
        <div class="tb-cat-row">
          <button type="button" class="tb-cat-btn tb-cat-prep" data-filter="prep">資料前處理 (01–03)</button>
          <button type="button" class="tb-cat-btn tb-cat-stats" data-filter="stats">統計與繪圖 (04–05)</button>
          <button type="button" class="tb-cat-btn tb-cat-report" data-filter="report">檢視與報告 (06–08)</button>
        </div>
        <div class="tb-circle-row">
          <button type="button" class="tb-circle-btn" id="btnShowAll">
            <span class="tb-circle-dot" style="background:#005DCF;"></span>
            <span>全部顯示（8 大功能）</span>
          </button>
          <button type="button" class="tb-circle-btn" id="btnQuickSample">
            <span class="tb-circle-dot" style="background:#FF673E;"></span>
            <span>載入範例直接玩</span>
          </button>
          <button type="button" class="tb-circle-btn" id="btnQuickUpload">
            <span class="tb-circle-dot" style="background:#16A34A;"></span>
            <span>立即上傳我的資料</span>
          </button>
        </div>
      </div>

      <!-- 8 Pure-White Illustrated Stationery Module Cards -->
      <div class="tb-card-grid" id="cardGrid">
        <!-- 01 上傳資料 -->
        <div class="tb-card" data-group="prep" data-nav="upload">
          <span class="tb-card-tag" style="background:#FF673E;">01</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <rect x="14" y="22" width="60" height="46" rx="10" fill="#FFE8DF" stroke="#1A1A1A" stroke-width="2.4"/>
              <path d="M14 30C14 25.6 17.6 22 22 22H36L42 29H66C70.4 29 74 32.6 74 37V58C74 63.5 69.5 68 64 68H24C18.5 68 14 63.5 14 58V30Z" fill="#FF673E" fill-opacity="0.18" stroke="#1A1A1A" stroke-width="2.4"/>
              <path d="M44 56V37M44 37L36 45M44 37L52 45" stroke="#FF673E" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
          <div class="tb-card-title">1. 上傳資料</div>
          <div class="tb-card-desc">支援 CSV / 多工作表 Excel，自動辨識數值與類別型態。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>

        <!-- 02 資料健檢 -->
        <div class="tb-card" data-group="prep" data-nav="health">
          <span class="tb-card-tag" style="background:#005DCF;">02</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <rect x="18" y="14" width="46" height="58" rx="9" fill="#FFFFFF" stroke="#1A1A1A" stroke-width="2.4"/>
              <rect x="30" y="10" width="22" height="9" rx="4.5" fill="#005DCF" stroke="#1A1A1A" stroke-width="2.2"/>
              <path d="M27 33H55M27 44H47M27 55H43" stroke="#99DDFF" stroke-width="3.5" stroke-linecap="round"/>
              <circle cx="59" cy="56" r="14" fill="#DCFCE7" stroke="#16A34A" stroke-width="2.6"/>
              <path d="M53 56L57.5 60.5L65.5 51.5" stroke="#16A34A" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
          <div class="tb-card-title">2. 資料健檢</div>
          <div class="tb-card-desc">自動抓出 14 類公式錯誤、文字混雜、異常值並一鍵修復。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>

        <!-- 03 缺失值清理 -->
        <div class="tb-card" data-group="prep" data-nav="missing">
          <span class="tb-card-tag" style="background:#F59E0B;">03</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <!-- Cute MONO eraser cleaning missing cells -->
              <g transform="rotate(-14 44 44)">
                <rect x="22" y="24" width="44" height="34" rx="7" fill="#FFFFFF" stroke="#1A1A1A" stroke-width="2.4"/>
                <rect x="36" y="25" width="12" height="32" fill="#005DCF"/>
                <rect x="48" y="25" width="7" height="32" fill="#FFFFFF"/>
                <rect x="55" y="25" width="10" height="32" fill="#1A1A1A"/>
              </g>
              <circle cx="20" cy="64" r="4" fill="#FFD43B"/>
              <circle cx="31" cy="67" r="3" fill="#FF673E"/>
              <circle cx="67" cy="22" r="4" fill="#66CCFF"/>
            </svg>
          </div>
          <div class="tb-card-title">3. 缺失值清理</div>
          <div class="tb-card-desc">提供自動智慧填補與自訂模式，自由勾選去除缺失值欄位。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>

        <!-- 04 統計分析 -->
        <div class="tb-card" data-group="stats" data-nav="stats">
          <span class="tb-card-tag" style="background:#16A34A;">04</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <path d="M12 62C24 62 28 24 44 24C60 24 64 62 76 62Z" fill="#DCFCE7" stroke="#16A34A" stroke-width="2.6" stroke-linejoin="round"/>
              <line x1="10" y1="62" x2="78" y2="62" stroke="#1A1A1A" stroke-width="2.4" stroke-linecap="round"/>
              <line x1="44" y1="24" x2="44" y2="62" stroke="#16A34A" stroke-width="2" stroke-dasharray="4 3"/>
              <rect x="50" y="14" width="28" height="16" rx="8" fill="#FF673E"/>
              <text x="64" y="25" text-anchor="middle" fill="#FFFFFF" font-size="9" font-weight="800" font-family="JetBrains Mono">p&lt;.05</text>
            </svg>
          </div>
          <div class="tb-card-title">4. 統計分析</div>
          <div class="tb-card-desc">描述統計、t 檢定、ANOVA＋Tukey、卡方與相關分析。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>

        <!-- 05 圖表工作室 -->
        <div class="tb-card" data-group="stats" data-nav="plot">
          <span class="tb-card-tag" style="background:#8867A8;">05</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <line x1="16" y1="66" x2="72" y2="66" stroke="#1A1A1A" stroke-width="2.4" stroke-linecap="round"/>
              <line x1="16" y1="20" x2="16" y2="66" stroke="#1A1A1A" stroke-width="2.4" stroke-linecap="round"/>
              <rect x="23" y="42" width="12" height="24" rx="3" fill="#66CCFF" stroke="#1A1A1A" stroke-width="2"/>
              <rect x="40" y="30" width="12" height="36" rx="3" fill="#FFD43B" stroke="#1A1A1A" stroke-width="2"/>
              <rect x="57" y="22" width="12" height="44" rx="3" fill="#FF673E" stroke="#1A1A1A" stroke-width="2"/>
              <path d="M29 36V42M25 36H33M46 24V30M42 24H50M63 16V22M59 16H67" stroke="#1A1A1A" stroke-width="2" stroke-linecap="round"/>
            </svg>
          </div>
          <div class="tb-card-title">5. 圖表工作室</div>
          <div class="tb-card-desc">即時微調 Seaborn 期刊級圖表，匯出 300–600 DPI PNG / SVG。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>

        <!-- 06 資料檢視 -->
        <div class="tb-card" data-group="report" data-nav="viewer">
          <span class="tb-card-tag" style="background:#0284C7;">06</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <rect x="14" y="20" width="60" height="48" rx="9" fill="#FFFFFF" stroke="#1A1A1A" stroke-width="2.4"/>
              <rect x="15" y="21" width="58" height="13" rx="6" fill="#66CCFF"/>
              <line x1="14" y1="34" x2="74" y2="34" stroke="#1A1A1A" stroke-width="2"/>
              <line x1="14" y1="46" x2="74" y2="46" stroke="#CBEBFF" stroke-width="2"/>
              <line x1="14" y1="57" x2="74" y2="57" stroke="#CBEBFF" stroke-width="2"/>
              <line x1="36" y1="34" x2="36" y2="68" stroke="#CBEBFF" stroke-width="2"/>
              <line x1="55" y1="34" x2="55" y2="68" stroke="#CBEBFF" stroke-width="2"/>
            </svg>
          </div>
          <div class="tb-card-title">6. 資料檢視</div>
          <div class="tb-card-desc">對照清理前後資料、快速篩選並匯出乾淨 CSV / Excel。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>

        <!-- 07 結果簿 -->
        <div class="tb-card" data-group="report" data-nav="notebook">
          <span class="tb-card-tag" style="background:#E11D48;">07</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <rect x="20" y="15" width="50" height="58" rx="9" fill="#FFF1F2" stroke="#1A1A1A" stroke-width="2.4"/>
              <rect x="14" y="24" width="10" height="5" rx="2.5" fill="#E11D48"/>
              <rect x="14" y="38" width="10" height="5" rx="2.5" fill="#FFD43B"/>
              <rect x="14" y="52" width="10" height="5" rx="2.5" fill="#005DCF"/>
              <path d="M45 28L48.4 35L56 36.1L50.5 41.5L51.8 49L45 45.4L38.2 49L39.5 41.5L34 36.1L41.6 35L45 28Z" fill="#FFD43B" stroke="#1A1A1A" stroke-width="2" stroke-linejoin="round"/>
              <line x1="31" y1="59" x2="59" y2="59" stroke="#E11D48" stroke-width="3" stroke-linecap="round"/>
            </svg>
          </div>
          <div class="tb-card-title">7. 結果簿</div>
          <div class="tb-card-desc">收藏所有統計表與圖表、撰寫備註，隨時回顧比較。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>

        <!-- 08 製作報告 -->
        <div class="tb-card" data-group="report" data-nav="report">
          <span class="tb-card-tag" style="background:#1E40AF;">08</span>
          <div class="tb-card-illust">
            <svg width="86" height="86" viewBox="0 0 88 88" fill="none">
              <path d="M22 14H54L66 26V72H22V14Z" fill="#FFFFFF" stroke="#1A1A1A" stroke-width="2.4" stroke-linejoin="round"/>
              <path d="M54 14V26H66" fill="#E8F7FF" stroke="#1A1A1A" stroke-width="2.2" stroke-linejoin="round"/>
              <rect x="30" y="32" width="28" height="10" rx="3" fill="#005DCF"/>
              <line x1="30" y1="50" x2="58" y2="50" stroke="#99DDFF" stroke-width="3" stroke-linecap="round"/>
              <line x1="30" y1="59" x2="50" y2="59" stroke="#99DDFF" stroke-width="3" stroke-linecap="round"/>
              <circle cx="62" cy="62" r="10" fill="#FF673E" stroke="#FFFFFF" stroke-width="2"/>
              <text x="62" y="65" text-anchor="middle" fill="#FFFFFF" font-size="7.5" font-weight="800" font-family="JetBrains Mono">DOC</text>
            </svg>
          </div>
          <div class="tb-card-title">8. 製作報告</div>
          <div class="tb-card-desc">自動草擬中英文統計段落，匯出 Word / HTML / Markdown。</div>
          <span class="tb-card-go">打開這個功能 →</span>
        </div>
      </div>
    </div>
  </main>

  <!-- Sky-Blue-to-White Bottom Wave Footer -->
  <svg class="tb-wave-bottom" viewBox="0 0 1440 60" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M0,34 Q120,0 240,34 Q360,64 480,34 Q600,0 720,34 Q840,64 960,34 Q1080,0 1200,34 Q1320,64 1440,34 L1440,60 L0,60 Z" fill="#FFFFFF"/>
  </svg>
  <footer class="tb-footer">
    <strong>ClarityBio Studio｜生統視覺化工作站</strong> · Interactive Biostatistics &amp; Publication-Ready Plotting
  </footer>

<script>
(() => {
  function navigateTo(targetKey) {
    try {
      const parentDoc = window.parent && window.parent.document;
      if (!parentDoc) return;
      const btn = parentDoc.querySelector(`.st-key-portal_nav_${targetKey} button`);
      if (btn) {
        btn.click();
        return;
      }
      const fallback = `PORTAL_NAV_${targetKey.toUpperCase()}`;
      for (const b of parentDoc.querySelectorAll('button')) {
        if ((b.textContent || '').trim() === fallback) {
          b.click();
          return;
        }
      }
    } catch (e) {
      console.error('Portal nav error:', e);
    }
  }

  // Filter buttons
  const catBtns = document.querySelectorAll('.tb-cat-btn');
  const cards = document.querySelectorAll('.tb-card');

  function applyFilter(group) {
    catBtns.forEach(b => b.classList.toggle('is-active', b.dataset.filter === group));
    cards.forEach(c => {
      if (!group || c.dataset.group === group) {
        c.classList.remove('hidden');
      } else {
        c.classList.add('hidden');
      }
    });
  }

  catBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const isAlready = btn.classList.contains('is-active');
      applyFilter(isAlready ? null : btn.dataset.filter);
    });
  });

  document.getElementById('btnShowAll').addEventListener('click', () => applyFilter(null));
  document.getElementById('btnQuickSample').addEventListener('click', () => navigateTo('sample'));
  document.getElementById('btnQuickUpload').addEventListener('click', () => navigateTo('upload'));

  cards.forEach(card => {
    card.addEventListener('click', () => navigateTo(card.dataset.nav));
  });
})();
</script>
</body>
</html>
""".strip()


def render_tombow_portal() -> None:
    """Render the authentic Tombow Kids-style full-page sky-blue & white interactive portal."""
    components.html(TOMBOW_PORTAL_HTML, height=960, scrolling=True)
