import json
from pathlib import Path
from typing import Any


def build_predictive_html_dashboard(
    warehouse_data: dict[str, Any],
    ml_results: dict[str, Any],
    chart_paths: list[Path],
    output_path: Path,
) -> Path:
    rep = warehouse_data["report"]
    total_gmv = float(warehouse_data["monthly_kpis"]["total_gmv"].sum())

    lb_html = ml_results["leaderboard"].to_html(index=False, classes="data-table")
    seg_html = ml_results["segment_summary"].to_html(index=False, classes="data-table")
    risk_html = ml_results["risk_summary"].to_html(index=False, classes="data-table")
    watchlist_html = ml_results["watchlist"].to_html(index=False, classes="data-table", table_id="watchlist-table")
    cat_reg_html = warehouse_data["category_region_kpis"].to_html(index=False, classes="data-table")

    chart_cards = "\n".join(
        f"""
        <figure class="chart-card" onclick="openLightbox('../outputs/charts/{p.name}', '{p.stem.replace('_', ' ').title()}')">
            <img src="../outputs/charts/{p.name}" alt="{p.stem.replace('_', ' ').title()}" loading="lazy">
            <figcaption>{p.stem.replace('_', ' ').title()}</figcaption>
        </figure>
        """
        for p in chart_paths
    )

    bi_payload = {
        "monthly": warehouse_data["monthly_kpis"].to_dict(orient="records"),
        "regions": warehouse_data["region_summary"].to_dict(orient="records"),
        "categories": warehouse_data["category_summary"].to_dict(orient="records"),
        "payments": warehouse_data["payment_summary"].to_dict(orient="records"),
        "cat_reg": warehouse_data["category_region_kpis"].to_dict(orient="records"),
        "segments": ml_results["segment_summary"].to_dict(orient="records"),
        "risk": ml_results["risk_summary"].to_dict(orient="records"),
        "importance": ml_results["feature_importance"].to_dict(orient="records"),
        "ml_params": ml_results["live_predictor_params"],
    }
    bi_json = json.dumps(bi_payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Big Data BI Suite (5 Interactive Dashboards) — Aniket Dhoke</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --primary: #533afd;
      --primary-deep: #4434d4;
      --primary-soft: #edecfb;
      --ink: #0d253d;
      --ink-secondary: #273951;
      --ink-mute: #64748d;
      --canvas: #ffffff;
      --canvas-soft: #f6f9fc;
      --hairline: #e3e8ee;
      --hairline-input: #a8c3de;
      --ruby: #ea2261;
      --emerald: #0e9f6e;
      --amber: #d97706;
      --shadow-blue: rgba(0, 55, 112, 0.07);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
      background: var(--canvas-soft);
      color: var(--ink);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    .tnum {{ font-variant-numeric: tabular-nums; }}

    .topbar {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: var(--ink);
      color: #fff;
      border-bottom: 1px solid rgba(255,255,255,0.08);
    }}
    .topbar-inner {{
      max-width: 1260px;
      margin: 0 auto;
      padding: 0 1.5rem;
      min-height: 64px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 0.75rem;
    }}
    .brand {{ display: flex; align-items: center; gap: 0.75rem; font-weight: 600; }}
    .badge {{
      background: rgba(83, 58, 253, 0.25);
      border: 1px solid rgba(185, 185, 249, 0.35);
      color: #e6e4ff;
      padding: 0.2rem 0.65rem;
      border-radius: 9999px;
      font-size: 0.75rem;
      font-weight: 500;
    }}
    .dash-nav {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      padding: 0.4rem 0;
    }}
    .dash-btn {{
      padding: 0.42rem 0.9rem;
      border-radius: 9999px;
      border: 1px solid rgba(255,255,255,0.16);
      background: transparent;
      color: #cbd5e1;
      font-size: 0.82rem;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s;
    }}
    .dash-btn:hover {{ color: #fff; border-color: rgba(255,255,255,0.4); }}
    .dash-btn.active {{
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }}

    .hero {{
      background: linear-gradient(135deg, #0d253d 0%, #1c1e54 55%, #533afd 100%);
      color: #fff;
      padding: 2.2rem 1.5rem 3.2rem;
    }}
    .hero-inner {{ max-width: 1260px; margin: 0 auto; }}
    .hero h1 {{ margin: 0 0 0.4rem; font-size: 1.9rem; font-weight: 600; letter-spacing: -0.64px; }}
    .hero p {{ margin: 0; color: #dbeafe; font-size: 0.95rem; }}

    .container {{ max-width: 1260px; margin: -2rem auto 0; padding: 0 1.5rem 3rem; }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }}
    .kpi-card {{
      background: var(--canvas);
      border: 1px solid var(--hairline);
      border-radius: 12px;
      padding: 1.2rem 1.35rem;
      box-shadow: 0 4px 16px var(--shadow-blue);
    }}
    .kpi-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem; }}
    .kpi-label {{ font-size: 0.82rem; font-weight: 500; color: var(--ink-mute); }}
    .pill-tag {{
      font-size: 0.72rem;
      font-weight: 600;
      padding: 0.15rem 0.55rem;
      border-radius: 9999px;
      background: var(--primary-soft);
      color: var(--primary);
    }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 600; letter-spacing: -0.4px; color: var(--ink); }}

    .dash-page {{ display: none; }}
    .dash-page.active {{ display: block; }}

    .panel {{
      background: var(--canvas);
      border: 1px solid var(--hairline);
      border-radius: 12px;
      padding: 1.4rem 1.5rem;
      margin-bottom: 1.35rem;
      box-shadow: 0 2px 10px var(--shadow-blue);
    }}
    .panel-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 1.1rem;
      padding-bottom: 0.8rem;
      border-bottom: 1px solid var(--hairline);
    }}
    .panel-header h2 {{ margin: 0; font-size: 1.12rem; font-weight: 600; color: var(--ink); }}
    .panel-sub {{ font-size: 0.84rem; color: var(--ink-mute); }}

    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 1.25rem;
    }}
    .chart-box {{ position: relative; height: 320px; width: 100%; }}

    .slicers {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.9rem;
      align-items: flex-end;
    }}
    .field {{ display: flex; flex-direction: column; gap: 0.3rem; min-width: 170px; }}
    .field label {{
      font-size: 0.75rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.35px;
      color: var(--ink-mute);
    }}
    .field select, .field input {{
      padding: 0.52rem 0.75rem;
      border: 1px solid var(--hairline-input);
      border-radius: 8px;
      font-size: 0.9rem;
      color: var(--ink);
      background: var(--canvas);
    }}
    .sim-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.2rem;
    }}
    .sim-results {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
      background: var(--canvas-soft);
      border: 1px solid var(--hairline);
      border-radius: 10px;
      padding: 1.1rem 1.25rem;
    }}
    .pred-label {{ font-size: 0.8rem; color: var(--ink-mute); }}
    .pred-val {{ font-size: 1.45rem; font-weight: 600; margin-top: 0.2rem; color: var(--primary); }}
    .pred-action {{ font-size: 0.92rem; font-weight: 500; margin-top: 0.25rem; color: var(--ink-secondary); }}

    .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; font-variant-numeric: tabular-nums; }}
    .data-table th, .data-table td {{ padding: 0.6rem 0.8rem; border-bottom: 1px solid var(--hairline); text-align: left; }}
    .data-table th {{
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.35px;
      color: var(--ink-mute);
      background: var(--canvas-soft);
      font-weight: 600;
    }}
    .table-wrap {{ overflow-x: auto; }}

    pre.sql-box {{
      background: #0d253d;
      color: #e2e8f0;
      padding: 1rem 1.25rem;
      border-radius: 10px;
      overflow-x: auto;
      font-size: 0.84rem;
      line-height: 1.5;
    }}

    .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1.25rem; }}
    .chart-card {{
      margin: 0;
      border: 1px solid var(--hairline);
      border-radius: 10px;
      padding: 0.85rem;
      background: var(--canvas);
      cursor: zoom-in;
      transition: transform 0.15s, box-shadow 0.15s;
    }}
    .chart-card:hover {{ transform: translateY(-2px); box-shadow: 0 8px 22px var(--shadow-blue); }}
    .chart-card img {{ width: 100%; height: auto; display: block; border-radius: 6px; }}
    .chart-card figcaption {{ margin-top: 0.6rem; font-size: 0.86rem; color: var(--ink-mute); font-weight: 500; text-align: center; }}

    .lightbox {{
      display: none;
      position: fixed;
      inset: 0;
      z-index: 100;
      background: rgba(13, 37, 61, 0.82);
      align-items: center;
      justify-content: center;
      padding: 2rem;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox-content {{ max-width: 1000px; width: 100%; background: #fff; border-radius: 12px; padding: 1rem; text-align: center; }}
    .lightbox-content img {{ max-width: 100%; max-height: 78vh; border-radius: 6px; }}
    .lightbox-caption {{ margin-top: 0.6rem; font-weight: 600; color: var(--ink); }}

    footer {{ text-align: center; color: var(--ink-mute); font-size: 0.86rem; padding: 1.5rem 0 2.5rem; }}
    @media (max-width: 640px) {{ .two-col, .charts-grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <nav class="topbar">
    <div class="topbar-inner">
      <div class="brand"><span>BI &amp; Predictive Suite</span><span class="badge">5 Interactive Dashboards</span></div>
      <div class="dash-nav">
        <button class="dash-btn active" onclick="switchDashboard(event, 'dash-1')">1. Executive Overview</button>
        <button class="dash-btn" onclick="switchDashboard(event, 'dash-2')">2. Churn &amp; Risk AI</button>
        <button class="dash-btn" onclick="switchDashboard(event, 'dash-3')">3. RFM &amp; Watchlist</button>
        <button class="dash-btn" onclick="switchDashboard(event, 'dash-4')">4. Category &amp; Payments</button>
        <button class="dash-btn" onclick="switchDashboard(event, 'dash-5')">5. SQL &amp; BI Exports</button>
      </div>
    </div>
  </nav>

  <header class="hero">
    <div class="hero-inner">
      <h1>Big Data Analytics &amp; Predictive Intelligence</h1>
      <p>Cognevance Technologies &bull; Power BI / Tableau-Style Interactive Suite &bull; DuckDB + Parquet + ML &bull; Prepared by Aniket Dhoke</p>
    </div>
  </header>

  <main class="container">
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Clean Transactions</span><span class="pill-tag">DuckDB OLAP</span></div>
        <div class="kpi-value tnum">{rep.clean_rows:,}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Total E-Commerce GMV</span><span class="pill-tag">{rep.unique_customers:,} Customers</span></div>
        <div class="kpi-value tnum">${total_gmv:,.0f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Best Churn Model</span><span class="pill-tag">AUC {ml_results['best_roc_auc']}</span></div>
        <div class="kpi-value">{ml_results['best_model_name']}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Expected Annual Risk</span><span class="pill-tag">CLV R² {ml_results['clv_metrics']['r2']}</span></div>
        <div class="kpi-value tnum" style="color: var(--ruby);">${ml_results['total_expected_annual_risk']:,.0f}</div>
      </div>
    </div>

    <!-- DASHBOARD 1: EXECUTIVE OVERVIEW -->
    <div id="dash-1" class="dash-page active">
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2>Dashboard 1: Executive Revenue &amp; Regional Slicer View</h2>
            <div class="panel-sub">Filter Region × Category metrics interactively (Power BI style cross-filtering)</div>
          </div>
          <div class="slicers">
            <div class="field">
              <label for="slicer-region">Region Slicer</label>
              <select id="slicer-region" onchange="updateExecSlicers()">
                <option value="ALL" selected>All Regions</option>
              </select>
            </div>
            <div class="field">
              <label for="slicer-category">Category Slicer</label>
              <select id="slicer-category" onchange="updateExecSlicers()">
                <option value="ALL" selected>All Categories</option>
              </select>
            </div>
          </div>
        </div>
        <div class="sim-results" style="margin-bottom: 1.25rem;">
          <div><div class="pred-label">Filtered GMV</div><div class="pred-val tnum" id="flt-gmv">—</div></div>
          <div><div class="pred-label">Filtered Orders</div><div class="pred-val tnum" id="flt-orders">—</div></div>
          <div><div class="pred-label">Filtered Avg Order Value</div><div class="pred-val tnum" id="flt-aov">—</div></div>
          <div><div class="pred-label">Filtered Return Rate</div><div class="pred-val tnum" id="flt-ret">—</div></div>
        </div>
        <div class="two-col">
          <div class="panel" style="margin:0;">
            <div class="panel-header"><h2>Monthly GMV &amp; Order Trend</h2></div>
            <div class="chart-box"><canvas id="chart-monthly"></canvas></div>
          </div>
          <div class="panel" style="margin:0;">
            <div class="panel-header"><h2>GMV by Region (Interactive)</h2></div>
            <div class="chart-box"><canvas id="chart-regions"></canvas></div>
          </div>
        </div>
      </div>
    </div>

    <!-- DASHBOARD 2: CHURN & RISK AI -->
    <div id="dash-2" class="dash-page">
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2>Dashboard 2: Live ML Churn Predictor &amp; Risk Intelligence</h2>
            <div class="panel-sub">Real-time customer scoring using exported StandardScaler + Logistic Regression ML weights</div>
          </div>
        </div>
        <div class="sim-grid">
          <div class="field"><label for="f-recency">Recency (Days)</label><input id="f-recency" type="number" value="95" min="1" max="730"></div>
          <div class="field"><label for="f-freq">Order Frequency</label><input id="f-freq" type="number" value="4" min="1" max="100"></div>
          <div class="field"><label for="f-monetary">Lifetime Spend ($)</label><input id="f-monetary" type="number" value="620" min="10" max="50000"></div>
          <div class="field"><label for="f-aov">Avg Order Value ($)</label><input id="f-aov" type="number" value="155" min="10" max="5000"></div>
          <div class="field"><label for="f-tenure">Tenure (Months)</label><input id="f-tenure" type="number" value="10" min="1" max="60"></div>
          <div class="field"><label for="f-tickets">Support Tickets</label><input id="f-tickets" type="number" value="3" min="0" max="20"></div>
          <div class="field"><label for="f-session">Avg Session (Min)</label><input id="f-session" type="number" value="8.5" step="0.5" min="1" max="60"></div>
          <div class="field"><label for="f-return">Return Rate (0–1)</label><input id="f-return" type="number" value="0.20" step="0.05" min="0" max="1"></div>
          <div class="field"><label for="f-discount">Avg Discount (%)</label><input id="f-discount" type="number" value="12" step="1" min="0" max="50"></div>
        </div>
        <div class="sim-results">
          <div><div class="pred-label">Predicted Churn Probability</div><div class="pred-val tnum" id="sim-prob">—</div></div>
          <div><div class="pred-label">Risk Tier</div><div class="pred-val" id="sim-tier">—</div></div>
          <div><div class="pred-label">Recommended Retention Playbook</div><div class="pred-action" id="sim-action">—</div></div>
        </div>
      </div>
      <div class="two-col">
        <div class="panel">
          <div class="panel-header"><h2>Behavioral Drivers (Feature Importance)</h2></div>
          <div class="chart-box"><canvas id="chart-importance"></canvas></div>
        </div>
        <div class="panel">
          <div class="panel-header"><h2>Revenue Exposure by Churn Risk Tier</h2></div>
          <div class="chart-box"><canvas id="chart-risk"></canvas></div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header"><h2>5-Fold Cross-Validated Model Leaderboard</h2></div>
        <div class="table-wrap">{lb_html}</div>
      </div>
    </div>

    <!-- DASHBOARD 3: RFM & WATCHLIST -->
    <div id="dash-3" class="dash-page">
      <div class="two-col">
        <div class="panel">
          <div class="panel-header"><h2>K-Means Customer Segments (Total Revenue)</h2></div>
          <div class="chart-box"><canvas id="chart-segments"></canvas></div>
        </div>
        <div class="panel">
          <div class="panel-header"><h2>Segment Churn Rate (%)</h2></div>
          <div class="chart-box"><canvas id="chart-seg-churn"></canvas></div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header"><h2>Customer Personas &amp; Risk Summary</h2></div>
        <div class="table-wrap">{seg_html}</div>
        <div class="table-wrap" style="margin-top:1rem;">{risk_html}</div>
      </div>
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2>Top 25 Watchlist (Highest Expected Annual Revenue-at-Risk)</h2>
            <div class="panel-sub">Live search by customer ID, region, segment, or risk tier</div>
          </div>
          <input id="watchlist-search" type="text" placeholder="Filter watchlist..." oninput="filterWatchlist()" style="width:280px; padding:0.5rem 0.75rem; border:1px solid var(--hairline-input); border-radius:8px; font-size:0.88rem;">
        </div>
        <div class="table-wrap">{watchlist_html}</div>
      </div>
    </div>

    <!-- DASHBOARD 4: CATEGORY & PAYMENTS -->
    <div id="dash-4" class="dash-page">
      <div class="two-col">
        <div class="panel">
          <div class="panel-header"><h2>Category GMV &amp; Return Rate</h2></div>
          <div class="chart-box"><canvas id="chart-categories"></canvas></div>
        </div>
        <div class="panel">
          <div class="panel-header"><h2>Payment Method GMV Share</h2></div>
          <div class="chart-box"><canvas id="chart-payments"></canvas></div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header"><h2>Region × Category Granular Matrix</h2></div>
        <div class="table-wrap">{cat_reg_html}</div>
      </div>
    </div>

    <!-- DASHBOARD 5: SQL, BI EXPORTS & GALLERY -->
    <div id="dash-5" class="dash-page">
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2>Dashboard 5: DuckDB OLAP SQL &amp; Power BI / Tableau Connector Exports</h2>
            <div class="panel-sub">Pre-aggregated star-schema CSVs ready in outputs/bi_exports/ for Power BI Desktop &amp; Tableau</div>
          </div>
        </div>
        <pre class="sql-box">WITH tx_agg AS (
    SELECT
        customer_id,
        ANY_VALUE(region) AS region,
        MAX(tenure_months) AS tenure_months,
        MAX(support_tickets) AS support_tickets,
        ROUND(AVG(session_minutes), 1) AS avg_session_minutes,
        COUNT(*) AS frequency,
        ROUND(SUM(net_amount), 2) AS monetary_value,
        DATEDIFF('day', MAX(order_date), DATE '2026-01-01') AS recency_days,
        MAX(churned) AS churned
    FROM clean_transactions
    GROUP BY customer_id
)
SELECT *, ROUND(monetary_value / GREATEST(tenure_months, 1), 2) AS monthly_spend_velocity
FROM tx_agg;</pre>
      </div>
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2>Static Publication Charts (Click to Zoom)</h2>
            <div class="panel-sub">All 8 Matplotlib/Seaborn PNG exports from outputs/charts/</div>
          </div>
        </div>
        <div class="charts-grid">{chart_cards}</div>
      </div>
    </div>
  </main>

  <div id="lightbox" class="lightbox" onclick="this.classList.remove('open')">
    <div class="lightbox-content" onclick="event.stopPropagation()">
      <img id="lightbox-img" src="" alt="">
      <div id="lightbox-caption" class="lightbox-caption"></div>
    </div>
  </div>

  <footer>Cognevance Technologies &bull; Level 3 Big Data &amp; Predictive Intelligence Suite &bull; Aniket Dhoke</footer>

  <script>
    const BI = {bi_json};
    const ML_PARAMS = BI.ml_params;
    const INPUT_IDS = ["f-recency", "f-freq", "f-monetary", "f-aov", "f-tenure", "f-tickets", "f-session", "f-return", "f-discount"];

    function switchDashboard(evt, pageId) {{
      document.querySelectorAll(".dash-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".dash-page").forEach(p => p.classList.remove("active"));
      evt.currentTarget.classList.add("active");
      document.getElementById(pageId).classList.add("active");
    }}

    function initSlicers() {{
      const regSel = document.getElementById("slicer-region");
      const catSel = document.getElementById("slicer-category");
      [...new Set(BI.cat_reg.map(r => r.region))].sort().forEach(r => {{
        const opt = document.createElement("option"); opt.value = r; opt.textContent = r; regSel.appendChild(opt);
      }});
      [...new Set(BI.cat_reg.map(r => r.category))].sort().forEach(c => {{
        const opt = document.createElement("option"); opt.value = c; opt.textContent = c; catSel.appendChild(opt);
      }});
      updateExecSlicers();
    }}

    function updateExecSlicers() {{
      const reg = document.getElementById("slicer-region").value;
      const cat = document.getElementById("slicer-category").value;
      const rows = BI.cat_reg.filter(r => (reg === "ALL" || r.region === reg) && (cat === "ALL" || r.category === cat));
      const gmv = rows.reduce((s, r) => s + r.total_gmv, 0);
      const orders = rows.reduce((s, r) => s + r.order_count, 0);
      const aov = orders > 0 ? gmv / orders : 0;
      const avgRet = rows.length > 0 ? rows.reduce((s, r) => s + r.return_rate_pct * r.order_count, 0) / Math.max(orders, 1) : 0;

      document.getElementById("flt-gmv").textContent = "$" + gmv.toLocaleString("en-US", {{ maximumFractionDigits: 0 }});
      document.getElementById("flt-orders").textContent = orders.toLocaleString("en-US");
      document.getElementById("flt-aov").textContent = "$" + aov.toFixed(2);
      document.getElementById("flt-ret").textContent = avgRet.toFixed(2) + "%";
    }}

    function scoreChurn() {{
      const vals = INPUT_IDS.map(id => parseFloat(document.getElementById(id).value) || 0);
      let z = ML_PARAMS.intercept;
      for (let i = 0; i < vals.length; i++) {{
        const scaled = (vals[i] - ML_PARAMS.scaler_mean[i]) / ML_PARAMS.scaler_scale[i];
        z += scaled * ML_PARAMS.coefficients[i];
      }}
      const prob = 1.0 / (1.0 + Math.exp(-z));
      const probEl = document.getElementById("sim-prob");
      const tierEl = document.getElementById("sim-tier");
      const actionEl = document.getElementById("sim-action");
      probEl.textContent = (prob * 100).toFixed(1) + "%";

      if (prob >= 0.65) {{
        probEl.style.color = "var(--ruby)"; tierEl.style.color = "var(--ruby)"; tierEl.textContent = "High Risk";
        actionEl.textContent = "Trigger priority concierge outreach + 15% win-back voucher & resolve open support tickets.";
      }} else if (prob >= 0.30) {{
        probEl.style.color = "var(--amber)"; tierEl.style.color = "var(--amber)"; tierEl.textContent = "Medium Risk";
        actionEl.textContent = "Enroll in personalized re-engagement email series with category-matched bundle offer.";
      }} else {{
        probEl.style.color = "var(--emerald)"; tierEl.style.color = "var(--emerald)"; tierEl.textContent = "Low Risk";
        actionEl.textContent = "Maintain loyalty cadence; cross-sell complementary categories or VIP early access.";
      }}
    }}

    function filterWatchlist() {{
      const q = document.getElementById("watchlist-search").value.toLowerCase();
      document.querySelectorAll("#watchlist-table tbody tr").forEach(tr => {{
        tr.style.display = tr.textContent.toLowerCase().includes(q) ? "" : "none";
      }});
    }}

    function openLightbox(src, title) {{
      document.getElementById("lightbox-img").src = src;
      document.getElementById("lightbox-caption").textContent = title;
      document.getElementById("lightbox").classList.add("open");
    }}

    function initCharts() {{
      if (typeof Chart === "undefined") return;
      new Chart(document.getElementById("chart-monthly"), {{
        type: "line",
        data: {{
          labels: BI.monthly.map(d => d.year_month),
          datasets: [{{ label: "Monthly GMV ($)", data: BI.monthly.map(d => d.total_gmv), borderColor: "#533afd", backgroundColor: "rgba(83,58,253,0.12)", fill: true, tension: 0.3 }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false }}
      }});
      new Chart(document.getElementById("chart-regions"), {{
        type: "bar",
        data: {{
          labels: BI.regions.map(d => d.region),
          datasets: [{{ label: "Total GMV ($)", data: BI.regions.map(d => d.total_gmv), backgroundColor: ["#0d253d", "#533afd", "#2e75b6", "#4bacc6", "#8064a2"] }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false }}
      }});
      new Chart(document.getElementById("chart-importance"), {{
        type: "bar",
        data: {{
          labels: BI.importance.map(d => d.feature),
          datasets: [{{ label: "Importance", data: BI.importance.map(d => d.importance), backgroundColor: "#533afd" }}]
        }},
        options: {{ indexAxis: "y", responsive: true, maintainAspectRatio: false }}
      }});
      new Chart(document.getElementById("chart-risk"), {{
        type: "bar",
        data: {{
          labels: BI.risk.map(d => d.risk_tier),
          datasets: [{{ label: "Expected Annual Loss ($)", data: BI.risk.map(d => d.expected_annual_loss), backgroundColor: ["#ea2261", "#d97706", "#2e75b6"] }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false }}
      }});
      new Chart(document.getElementById("chart-segments"), {{
        type: "bar",
        data: {{
          labels: BI.segments.map(d => d.segment),
          datasets: [{{ label: "Total Revenue ($)", data: BI.segments.map(d => d.total_revenue), backgroundColor: "#0d253d" }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false }}
      }});
      new Chart(document.getElementById("chart-seg-churn"), {{
        type: "bar",
        data: {{
          labels: BI.segments.map(d => d.segment),
          datasets: [{{ label: "Churn Rate (%)", data: BI.segments.map(d => d.churn_rate_pct), backgroundColor: "#ea2261" }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false }}
      }});
      new Chart(document.getElementById("chart-categories"), {{
        type: "bar",
        data: {{
          labels: BI.categories.map(d => d.category),
          datasets: [{{ label: "Total GMV ($)", data: BI.categories.map(d => d.total_gmv), backgroundColor: "#533afd" }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false }}
      }});
      new Chart(document.getElementById("chart-payments"), {{
        type: "doughnut",
        data: {{
          labels: BI.payments.map(d => d.payment_method),
          datasets: [{{ data: BI.payments.map(d => d.total_gmv), backgroundColor: ["#0d253d", "#533afd", "#4bacc6", "#ea2261"] }}]
        }},
        options: {{ responsive: true, maintainAspectRatio: false }}
      }});
    }}

    INPUT_IDS.forEach(id => document.getElementById(id).addEventListener("input", scoreChurn));
    initSlicers();
    scoreChurn();
    initCharts();
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
