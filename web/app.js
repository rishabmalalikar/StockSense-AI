const state = { data: null, horizon: "20", selectedSymbol: null, chartCache: new Map(), chartRequest: 0 };
const ui = {
  refresh: document.querySelector("#refresh-button"), theme: document.querySelector("#theme-toggle"),
  themeIcon: document.querySelector("#theme-icon"), themeLabel: document.querySelector("#theme-label"),
  asOf: document.querySelector("#as-of-date"), periodTitle: document.querySelector("#period-title"),
  periodDetail: document.querySelector("#period-detail"), rows: document.querySelector("#stock-rows"),
  table: document.querySelector("#table-wrap"), loading: document.querySelector("#loading-state"),
  error: document.querySelector("#error-state"), training: document.querySelector("#training-meta"),
  updated: document.querySelector("#updated-time"), chartTitle: document.querySelector("#chart-title"),
  chartSubtitle: document.querySelector("#chart-subtitle"), chartRange: document.querySelector("#chart-range"),
  stockStatLabel: document.querySelector("#stock-stat-label"), stockReturn: document.querySelector("#stock-return"),
  benchmarkReturn: document.querySelector("#benchmark-return"), chartLoading: document.querySelector("#chart-loading"),
  chartError: document.querySelector("#chart-error"), chartCanvas: document.querySelector("#performance-chart"),
};

const horizonLabels = {
  "20": ["Short term", "Around 20 trading sessions"],
  "126": ["Mid term", "Around 126 trading sessions"],
  "252": ["Long term", "Around 252 trading sessions"],
};

function formatDate(value, options = {}) {
  return new Intl.DateTimeFormat("en-IN", {
    day: "2-digit", month: "short", year: "numeric", timeZone: "UTC", ...options,
  }).format(new Date(`${value}T00:00:00Z`));
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.dataset.theme = theme;
  ui.themeIcon.textContent = isDark ? "☀" : "☾";
  ui.themeLabel.textContent = isDark ? "Light" : "Dark";
  ui.theme.setAttribute("aria-label", `Switch to ${isDark ? "light" : "dark"} mode`);
  document.querySelector('meta[name="theme-color"]').content = isDark ? "#0e1523" : "#f4f7fb";
  try { localStorage.setItem("stocksense-theme", theme); } catch (error) { /* Theme still works for this page. */ }
  if (state.chartCache.size) drawCachedChart();
}

function render() {
  if (!state.data) return;
  const horizonData = state.data.horizons[state.horizon];
  if (!horizonData) return;
  const [label, detail] = horizonLabels[state.horizon];
  ui.periodTitle.textContent = label;
  ui.periodDetail.textContent = detail;
  ui.asOf.textContent = formatDate(state.data.as_of_date);
  ui.rows.replaceChildren();

  for (const stock of horizonData.stocks) {
    const row = document.createElement("tr");
    row.dataset.symbol = stock.symbol;
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.setAttribute("aria-label", `Compare ${stock.company_name} with NIFTY 50`);
    row.classList.toggle("selected", stock.symbol === state.selectedSymbol);
    const returnClass = stock.momentum_excess_pct >= 0 ? "positive" : "negative";
    const returnPrefix = stock.momentum_excess_pct > 0 ? "+" : "";
    const scoreWidth = Math.max(5, Math.min(100, stock.model_score * 100));
    row.innerHTML = `
      <td><span class="rank-pill">${String(stock.rank).padStart(2, "0")}</span></td>
      <td><div class="company-cell"><span class="ticker-avatar">${escapeHtml(stock.symbol.slice(0, 2))}</span>
        <span><span class="company-name">${escapeHtml(stock.company_name)}</span><span class="company-symbol">${escapeHtml(stock.symbol)} · ${escapeHtml(stock.sector)}</span></span></div></td>
      <td><div class="score-cell"><span class="score-track"><span class="score-fill" style="width:${scoreWidth}%"></span></span><span class="score-value">${stock.model_score.toFixed(3)}</span></div></td>
      <td><span class="momentum-rank">#${stock.momentum_rank} <em>/ 50</em></span></td>
      <td><span class="return-value ${returnClass}">${returnPrefix}${stock.momentum_excess_pct.toFixed(2)}%</span></td>`;
    row.addEventListener("click", () => selectStock(stock.symbol));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); selectStock(stock.symbol); }
    });
    ui.rows.append(row);
  }

  const training = horizonData.training;
  ui.training.innerHTML = `<strong>Training context:</strong> ${training.rows.toLocaleString("en-IN")} PIT stock-date rows · labels through ${formatDate(training.last_matured_label_date)} · ${training.outperformed_pct.toFixed(1)}% of training labels beat NIFTY 50`;
  ui.training.hidden = false;
  ui.table.hidden = false;
  ui.updated.textContent = `Generated ${new Intl.DateTimeFormat("en-IN", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" }).format(new Date(state.data.generated_at_utc))} UTC`;
  const selectedStillVisible = horizonData.stocks.some((stock) => stock.symbol === state.selectedSymbol);
  if (!selectedStillVisible) selectStock(horizonData.stocks[0]?.symbol);
  else {
    const chartKey = `${state.selectedSymbol}:${state.horizon}:${state.data.as_of_date}`;
    if (state.chartCache.has(chartKey)) drawCachedChart();
    else loadPerformance(state.selectedSymbol);
  }
}

function selectStock(symbol) {
  if (!symbol || !state.data) return;
  state.selectedSymbol = symbol;
  ui.rows.querySelectorAll("tr").forEach((row) => row.classList.toggle("selected", row.dataset.symbol === symbol));
  loadPerformance(symbol);
}

async function loadPerformance(symbol) {
  const requestId = ++state.chartRequest;
  const asOf = state.data.as_of_date;
  const key = `${symbol}:${state.horizon}:${asOf}`;
  ui.chartError.hidden = true;
  ui.chartLoading.hidden = false;
  ui.chartCanvas.hidden = true;
  ui.chartTitle.textContent = `${symbol} vs NIFTY 50`;
  const stock = state.data.horizons[state.horizon].stocks.find((item) => item.symbol === symbol);
  ui.chartSubtitle.textContent = stock ? `${stock.company_name} · both series rebased to 100` : "Both series rebased to 100";
  try {
    let chartData = state.chartCache.get(key);
    if (!chartData) {
      const query = new URLSearchParams({ symbol, horizon: state.horizon, as_of_date: asOf });
      const response = await fetch(`/api/performance?${query}`, { cache: "no-store" });
      if (!response.ok) throw new Error("Comparison endpoint returned an error");
      chartData = await response.json();
      state.chartCache.set(key, chartData);
    }
    if (requestId !== state.chartRequest) return;
    ui.chartLoading.hidden = true;
    ui.chartCanvas.hidden = false;
    drawChart(chartData);
  } catch (error) {
    if (requestId !== state.chartRequest) return;
    ui.chartLoading.hidden = true;
    ui.chartError.hidden = false;
    ui.chartRange.textContent = "";
  }
}

function drawCachedChart() {
  const key = `${state.selectedSymbol}:${state.horizon}:${state.data?.as_of_date}`;
  const chartData = state.chartCache.get(key);
  if (chartData && !ui.chartCanvas.hidden) drawChart(chartData);
}

function drawChart(data) {
  const canvas = ui.chartCanvas;
  const bounds = canvas.getBoundingClientRect();
  if (!bounds.width || !bounds.height || data.points.length < 2) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * scale);
  canvas.height = Math.round(bounds.height * scale);
  const context = canvas.getContext("2d");
  context.setTransform(scale, 0, 0, scale, 0, 0);

  const width = bounds.width;
  const height = bounds.height;
  const margin = { top: 13, right: 16, bottom: 28, left: 43 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const values = data.points.flatMap((point) => [point.stock_index, point.benchmark_index]);
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const padding = Math.max(2, (rawMax - rawMin) * .12);
  const min = Math.floor((rawMin - padding) / 5) * 5;
  const max = Math.ceil((rawMax + padding) / 5) * 5;
  const x = (index) => margin.left + index / (data.points.length - 1) * plotWidth;
  const y = (value) => margin.top + (max - value) / (max - min || 1) * plotHeight;
  const dark = document.documentElement.dataset.theme === "dark";
  const grid = dark ? "#2b394e" : "#e9eef5";
  const label = dark ? "#9aabc2" : "#8591a5";
  const stockColor = dark ? "#83a7ff" : "#4e78e9";
  const benchmarkColor = dark ? "#64d3af" : "#2eb38d";

  context.clearRect(0, 0, width, height);
  context.font = "10px Segoe UI, sans-serif";
  context.textBaseline = "middle";
  context.lineWidth = 1;
  for (let line = 0; line <= 4; line += 1) {
    const value = min + (max - min) * line / 4;
    const lineY = y(value);
    context.strokeStyle = grid;
    context.beginPath(); context.moveTo(margin.left, lineY); context.lineTo(width - margin.right, lineY); context.stroke();
    context.fillStyle = label;
    context.textAlign = "right";
    context.fillText(value.toFixed(0), margin.left - 8, lineY);
  }

  function drawSeries(field, color, lineWidth) {
    context.beginPath();
    data.points.forEach((point, index) => {
      const px = x(index); const py = y(point[field]);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    });
    context.strokeStyle = color;
    context.lineWidth = lineWidth;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.stroke();
  }
  drawSeries("benchmark_index", benchmarkColor, 2.3);
  drawSeries("stock_index", stockColor, 2.7);

  const tickIndices = [...new Set([0, Math.round((data.points.length - 1) / 3), Math.round(2 * (data.points.length - 1) / 3), data.points.length - 1])];
  context.fillStyle = label;
  context.textAlign = "center";
  context.textBaseline = "top";
  tickIndices.forEach((index) => context.fillText(formatDate(data.points[index].date, { month: "short", year: "2-digit" }), x(index), height - margin.bottom + 10));

  ui.chartRange.textContent = `${formatDate(data.start_date, { month: "short", year: "numeric" })} – ${formatDate(data.end_date, { month: "short", year: "numeric" })}`;
  ui.stockStatLabel.textContent = data.symbol;
  setReturn(ui.stockReturn, data.stock_return_pct);
  setReturn(ui.benchmarkReturn, data.benchmark_return_pct);
}

function setReturn(element, value) {
  const prefix = value > 0 ? "+" : "";
  element.textContent = `${prefix}${value.toFixed(2)}%`;
  element.classList.toggle("positive", value >= 0);
  element.classList.toggle("negative", value < 0);
}

async function loadRecommendations() {
  ui.refresh.disabled = true;
  ui.loading.hidden = false;
  ui.table.hidden = true;
  ui.training.hidden = true;
  ui.error.hidden = true;
  try {
    const response = await fetch("/api/recommendations", { cache: "no-store" });
    if (!response.ok) throw new Error("Rankings API returned an error");
    state.data = await response.json();
    ui.loading.hidden = true;
    render();
  } catch (error) {
    ui.loading.hidden = true;
    ui.error.hidden = false;
  } finally {
    ui.refresh.disabled = false;
  }
}

document.querySelectorAll(".horizon-tab").forEach((button) => button.addEventListener("click", () => {
  state.horizon = button.dataset.horizon;
  document.querySelectorAll(".horizon-tab").forEach((tab) => {
    const selected = tab === button;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-selected", String(selected));
  });
  render();
}));
ui.refresh.addEventListener("click", loadRecommendations);
ui.theme.addEventListener("click", () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
window.addEventListener("resize", () => drawCachedChart());
let initialTheme = "light";
try { initialTheme = localStorage.getItem("stocksense-theme") || "light"; } catch (error) { /* Use light mode when storage is blocked. */ }
applyTheme(initialTheme);
loadRecommendations();
