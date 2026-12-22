const state = { data: null, horizon: "20" };
const ui = {
  refresh: document.querySelector("#refresh-button"), asOf: document.querySelector("#as-of-date"),
  title: document.querySelector("#period-title"), detail: document.querySelector("#period-detail"),
  rows: document.querySelector("#stock-rows"), table: document.querySelector("#table-wrap"),
  loading: document.querySelector("#loading-state"), error: document.querySelector("#error-state"),
  training: document.querySelector("#training-meta"), updated: document.querySelector("#updated-time"),
};
const horizonLabels = { "20": ["Short term", "Around 20 trading sessions"], "126": ["Mid term", "Around 126 trading sessions"], "252": ["Long term", "Around 252 trading sessions"] };

function formatDate(value) {
  return new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", year: "numeric", timeZone: "UTC" }).format(new Date(`${value}T00:00:00Z`));
}

function render() {
  if (!state.data) return;
  const horizonData = state.data.horizons[state.horizon];
  const [label, detail] = horizonLabels[state.horizon];
  ui.title.textContent = label;
  ui.detail.textContent = detail;
  ui.asOf.textContent = formatDate(state.data.as_of_date);
  ui.rows.replaceChildren();
  for (const stock of horizonData.stocks) {
    const row = document.createElement("tr");
    const returnClass = stock.momentum_excess_pct >= 0 ? "positive" : "negative";
    const returnPrefix = stock.momentum_excess_pct > 0 ? "+" : "";
    const scoreWidth = Math.max(5, Math.min(100, stock.model_score * 100));
    row.innerHTML = `<td><span class="rank-pill">${stock.rank.toString().padStart(2, "0")}</span></td><td><div class="company-cell"><span class="ticker-avatar">${stock.symbol.slice(0, 2)}</span><span><span class="company-name">${stock.company_name}</span><span class="company-symbol">${stock.symbol} · ${stock.sector}</span></span></div></td><td><div class="score-cell"><span class="score-track"><span class="score-fill" style="width:${scoreWidth}%"></span></span><span class="score-value">${stock.model_score.toFixed(3)}</span></div></td><td><span class="momentum-rank">#${stock.momentum_rank} <em>/ 50</em></span></td><td><span class="return-value ${returnClass}">${returnPrefix}${stock.momentum_excess_pct.toFixed(2)}%</span></td>`;
    ui.rows.append(row);
  }
  const training = horizonData.training;
  ui.training.innerHTML = `<strong>Training context:</strong> ${training.rows.toLocaleString("en-IN")} PIT stock-date rows · labels through ${formatDate(training.last_matured_label_date)} · ${training.outperformed_pct.toFixed(1)}% of training labels beat NIFTY 50`;
  ui.training.hidden = false;
  ui.table.hidden = false;
  ui.updated.textContent = `Generated ${new Intl.DateTimeFormat("en-IN", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" }).format(new Date(state.data.generated_at_utc))} UTC`;
}

async function loadRecommendations() {
  ui.refresh.disabled = true;
  ui.loading.hidden = false;
  ui.table.hidden = true;
  ui.training.hidden = true;
  ui.error.hidden = true;
  try {
    const response = await fetch("/api/recommendations", { cache: "no-store" });
    if (!response.ok) throw new Error("API returned an error");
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
loadRecommendations();
