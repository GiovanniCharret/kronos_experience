"""
Kronos next-day forecast for Brazilian B3 stocks using yfinance.
Runs the model with multiple lookback windows to compare how context length
affects the forecast. Results are exported to a self-contained HTML report.
More information: https://github.com/shiyu-coder/Kronos?tab=readme-ov-file
"""

import base64
import io
import os
import webbrowser
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no display required
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import Kronos, KronosTokenizer, KronosPredictor


# ── helpers ──────────────────────────────────────────────────────────────────

def download_full(ticker):
    """
    Download 5 years of daily K-line data from yfinance for a ticker.
    Returns a cleaned DataFrame with columns:
        timestamps, open, high, low, close, volume, amount
    """
    import yfinance as yf

    raw = yf.download(ticker, period="5y", auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })
    raw["amount"] = raw["volume"] * raw["close"]
    raw = raw.reset_index().rename(columns={"Date": "timestamps"})
    raw["timestamps"] = pd.to_datetime(raw["timestamps"])
    # drop incomplete intraday bars (open/high/low all 0 before market close)
    raw = raw[~((raw["open"] == 0) & (raw["high"] == 0) & (raw["low"] == 0))]
    raw = raw.dropna().reset_index(drop=True)
    return raw


def slice_for_lookback(raw, lookback, pred_len=1):
    """
    Slice a full raw DataFrame to the desired lookback window and
    build the timestamp arrays required by KronosPredictor.predict().

    Returns:
        x_df         — OHLCV + amount for predictor input
        x_timestamp  — timestamps of historical bars
        y_timestamp  — timestamps of future bars to predict
        context_df   — historical bars (with timestamps) for plotting
    """
    from pandas.tseries.offsets import BDay

    context_df = raw.tail(lookback).reset_index(drop=True)
    x_df = context_df[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    x_timestamp = context_df["timestamps"].reset_index(drop=True)

    last_date = x_timestamp.iloc[-1]
    y_timestamp = pd.Series([last_date + BDay(i) for i in range(1, pred_len + 1)])

    return x_df, x_timestamp, y_timestamp, context_df


def plot_to_base64(context_df, pred_df, ticker, lookback):
    """Render a price+volume chart to a base64-encoded PNG string."""
    tail = min(lookback, len(context_df))
    hist = context_df.tail(tail).copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=False)

    ax1.plot(hist["timestamps"], hist["close"], color="#2563eb", linewidth=1.5, label="Historical")
    ax1.scatter(pred_df.index, pred_df["close"], color="#dc2626", zorder=5, label="Forecast", s=80)
    ax1.set_ylabel("Close Price", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax1.tick_params(axis="x", rotation=30)

    ax2.bar(hist["timestamps"], hist["volume"], color="#93c5fd", label="Historical")
    ax2.bar(pred_df.index, pred_df["volume"], color="#fca5a5", label="Forecast")
    ax2.set_ylabel("Volume", fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax2.tick_params(axis="x", rotation=30)

    plt.suptitle(
        f"{ticker} — Lookback {lookback} dias — Forecast {pred_df.index[0].strftime('%Y-%m-%d')}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def build_html(results_by_lb, charts_by_lb, lookbacks, forecast_date, generated_at):
    """Build a self-contained HTML report with one section per lookback window."""

    def direction(row):
        diff = row["close"] - row["prev_close"]
        pct = diff / row["prev_close"] * 100
        color = "#16a34a" if diff >= 0 else "#dc2626"
        arrow = "▲" if diff >= 0 else "▼"
        return f'<span style="color:{color}">{arrow} {abs(pct):.2f}%</span>'

    # nav tabs
    nav_items = "".join(
        f'<a href="#lb{lb}" class="nav-tab">{lb} dias</a>' for lb in lookbacks
    )

    sections_html = ""
    for lb in lookbacks:
        df = results_by_lb[lb]
        rows_html = ""
        for _, row in df.iterrows():
            dir_html = direction(row)
            rows_html += f"""
        <tr>
          <td><strong>{row['ticker']}</strong></td>
          <td>{row['prev_close']:.2f}</td>
          <td>{row['open']:.2f}</td>
          <td>{row['high']:.2f}</td>
          <td>{row['low']:.2f}</td>
          <td><strong>{row['close']:.2f}</strong></td>
          <td>{dir_html}</td>
          <td>{int(row['volume']):,}</td>
        </tr>"""

        charts_html = ""
        for ticker, b64 in charts_by_lb[lb].items():
            charts_html += f"""
        <div class="chart-card">
          <img src="data:image/png;base64,{b64}" alt="{ticker} lb{lb}">
        </div>"""

        sections_html += f"""
    <section id="lb{lb}">
      <div class="section-header">
        <span class="lb-badge">{lb} dias</span>
        <h2>Previsão — Lookback {lb} barras diárias</h2>
      </div>
      <div class="summary-card">
        <table>
          <thead>
            <tr>
              <th>Ticker</th>
              <th>Prev Close</th>
              <th>Open</th>
              <th>High</th>
              <th>Low</th>
              <th>Close</th>
              <th>Variação</th>
              <th>Volume</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
      </div>
      <div class="charts-grid">{charts_html}</div>
    </section>"""

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Kronos B3 — Análise de Lookback — {forecast_date}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', sans-serif; background: #f8fafc; color: #1e293b; }}
    header {{ background: #1e3a5f; color: white; padding: 24px 40px; }}
    header h1 {{ font-size: 1.6rem; font-weight: 700; }}
    header p {{ font-size: 0.9rem; opacity: 0.8; margin-top: 4px; }}
    nav {{ background: #0f2340; padding: 0 40px; display: flex; gap: 4px; overflow-x: auto; }}
    .nav-tab {{ color: #94a3b8; text-decoration: none; padding: 12px 18px; font-size: 0.88rem;
                font-weight: 600; border-bottom: 3px solid transparent; white-space: nowrap;
                transition: color .15s, border-color .15s; }}
    .nav-tab:hover {{ color: white; border-color: #3b82f6; }}
    main {{ max-width: 1200px; margin: 32px auto; padding: 0 24px; }}
    section {{ margin-bottom: 56px; }}
    .section-header {{ display: flex; align-items: center; gap: 14px; margin-bottom: 16px; }}
    .lb-badge {{ background: #1e3a5f; color: white; border-radius: 20px;
                 padding: 4px 14px; font-size: 0.82rem; font-weight: 700; white-space: nowrap; }}
    h2 {{ font-size: 1.05rem; font-weight: 600; color: #1e3a5f; }}
    .summary-card {{ background: white; border-radius: 12px; box-shadow: 0 1px 6px rgba(0,0,0,.08);
                     padding: 20px; margin-bottom: 24px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    thead th {{ background: #1e3a5f; color: white; padding: 9px 13px; text-align: right; font-weight: 600; }}
    thead th:first-child {{ text-align: left; }}
    tbody tr:nth-child(even) {{ background: #f1f5f9; }}
    tbody td {{ padding: 9px 13px; text-align: right; border-bottom: 1px solid #e2e8f0; }}
    tbody td:first-child {{ text-align: left; }}
    .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }}
    .chart-card {{ background: white; border-radius: 12px; box-shadow: 0 1px 6px rgba(0,0,0,.08); padding: 14px; }}
    .chart-card img {{ width: 100%; border-radius: 6px; }}
    footer {{ text-align: center; font-size: 0.78rem; color: #94a3b8; padding: 32px; }}
  </style>
</head>
<body>
  <header>
    <h1>Kronos — B3 Análise de Lookback</h1>
    <p>Forecast: <strong>{forecast_date}</strong> &nbsp;|&nbsp; Gerado em: {generated_at}</p>
  </header>
  <nav>{nav_items}</nav>
  <main>{sections_html}</main>
  <footer>Powered by <strong>Kronos</strong> (NeoQuasar/Kronos-small) &nbsp;|&nbsp; Dados via yfinance</footer>
</body>
</html>"""


# ── 1. Load model & tokenizer ────────────────────────────────────────────────
print("Loading model...")
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
model.eval()      # disable dropout — required for deterministic inference
tokenizer.eval()  # same for the tokenizer encoder/decoder

# ── 2. Instantiate predictor ─────────────────────────────────────────────────
predictor = KronosPredictor(model, tokenizer, max_context=512)

# ── 3. Settings ──────────────────────────────────────────────────────────────
TICKERS  = ["LREN3.SA", "ASAI3.SA", "PRIO3.SA", "GOAU4.SA", "KLBN11.SA", "POMO4.SA"]
LOOKBACKS = [10, 50, 60, 90, 200]
PRED_LEN = 1

# ── 4. Download once per ticker ───────────────────────────────────────────────
raw_data = {}
for ticker in TICKERS:
    print(f"[{ticker}] downloading...")
    raw_data[ticker] = download_full(ticker)

# ── 5. Run forecasts for each (lookback × ticker) ─────────────────────────────
results_by_lb = {}
charts_by_lb  = {}
y_timestamp_last = None  # will hold the last y_timestamp for forecast_date

for lb in LOOKBACKS:
    print(f"\n{'═'*55}  LOOKBACK = {lb}")
    rows   = []
    charts = {}

    for ticker in TICKERS:
        raw = raw_data[ticker]

        # guard: some tickers have fewer bars than the requested lookback
        actual_lb = min(lb, len(raw))
        x_df, x_timestamp, y_timestamp, context_df = slice_for_lookback(
            raw, lookback=actual_lb, pred_len=PRED_LEN,
        )
        y_timestamp_last = y_timestamp
        print(f"  [{ticker}] {x_timestamp.iloc[0].date()} → {x_timestamp.iloc[-1].date()} "
              f"({actual_lb} bars) → forecast {y_timestamp.iloc[0].date()}")

        pred_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=PRED_LEN,
            T=1.0,
            top_k=1,    # greedy — deterministic
            top_p=1.0,
            sample_count=1,
            verbose=False,
        )

        row = pred_df[["open", "high", "low", "close", "volume"]].iloc[0].copy()
        row["ticker"]     = ticker
        row["prev_close"] = context_df["close"].iloc[-1]
        rows.append(row)

        charts[ticker] = plot_to_base64(context_df, pred_df, ticker=ticker, lookback=actual_lb)
        print(f"    → close forecast: {row['close']:.2f}  "
              f"({(row['close']-row['prev_close'])/row['prev_close']*100:+.1f}%)")

    df = pd.DataFrame(rows)[["ticker", "prev_close", "open", "high", "low", "close", "volume"]]
    results_by_lb[lb] = df.reset_index(drop=True)
    charts_by_lb[lb]  = charts

# ── 6. Build & open HTML report ───────────────────────────────────────────────
forecast_date = y_timestamp_last.iloc[0].strftime("%Y-%m-%d")
generated_at  = datetime.now().strftime("%Y-%m-%d %H:%M")

html = build_html(results_by_lb, charts_by_lb, LOOKBACKS, forecast_date, generated_at)

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kronos_forecast.html")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html)

print(f"\nReport saved → {out_path}")
webbrowser.open(f"file:///{out_path.replace(os.sep, '/')}")
