// The whole app. Forecasts come from the branch `live` on GitHub, everything else from data.json.

const FORECAST_LIST =
  "https://api.github.com/repos/egesural/grid-weather-stress/contents/forecasts?ref=live";
const HOUR = 3600 * 1000;
const COLORS = { ink: "#191919", muted: "#666666", grid: "#e4e4e4", blue: "#257de0",
                 orange: "#f47230", band: "rgba(37, 125, 224, 0.18)" };
const byId = (id) => document.getElementById(id);
const gw = (mw) => (mw / 1000).toFixed(1);

// ---------- time: ERCOT hours are saved by their end, people read them by their start ----------

function centralStart(validTime) {
  // "2026-12-26T17:00" in Texas, whatever the visitor's own time zone is.
  const start = new Date(new Date(validTime.replace(" ", "T")) - HOUR);
  return start.toLocaleString("sv-SE", { timeZone: "America/Chicago" }).slice(0, 16).replace(" ", "T");
}
const hourOf = (validTime) => centralStart(validTime).slice(11);
const todayInTexas = () => new Date().toLocaleDateString("sv-SE", { timeZone: "America/Chicago" });

function longDate(day) {
  return new Date(`${day}T12:00Z`).toLocaleDateString("en-GB",
    { weekday: "long", day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}

// ---------- charts ----------

function drawChart(id, hours, extraLines) {
  const time = hours.valid_time.map(centralStart);
  const inGw = (name) => hours[name].map((mw) => mw / 1000);
  const line = (name, label, style) =>
    ({ x: time, y: inGw(name), name: label, line: style, mode: "lines", hovertemplate: "%{y:.1f} GW" });
  const traces = [
    { ...line("p90", "High end (P90)", { width: 0 }), showlegend: false },
    { ...line("p10", "Low end (P10)", { width: 0 }), showlegend: false, fill: "tonexty",
      fillcolor: COLORS.band },
    { x: [null], y: [null], name: "Likely range", mode: "markers",
      marker: { color: COLORS.band, size: 14, symbol: "square" } },
    line("p50", "Our forecast", { color: COLORS.blue, width: 2 }),
    ...extraLines.map(([name, label, style]) => line(name, label, style)),
    line("stress_threshold_mw", "Stress level", { color: COLORS.muted, width: 1, dash: "dot" }),
  ];
  const layout = {
    margin: { l: 48, r: 12, t: 12, b: 36 }, hovermode: "x unified",
    font: { family: "system-ui, sans-serif", size: 13, color: COLORS.ink },
    legend: { orientation: "h", y: -0.18, yanchor: "top", x: 0 },
    xaxis: { showgrid: false, linecolor: COLORS.grid, fixedrange: true },
    yaxis: { title: { text: "Net load (GW)" }, gridcolor: COLORS.grid, fixedrange: true },
  };
  Plotly.react(id, traces, layout, { displayModeBar: false, responsive: true });
}

// ---------- forecast page ----------

function parseCsv(text) {
  // One array per column. The files hold no quotes or commas inside values.
  const [names, ...rows] = text.trim().split(/\r?\n/).map((row) => row.split(","));
  const columns = Object.fromEntries(names.map((name, i) => [name, rows.map((row) => row[i])]));
  for (const name of ["p10", "p50", "p90", "stress_threshold_mw"]) columns[name] = columns[name].map(Number);
  return columns;
}

function levelsOf(hours) {
  // Warning: our middle forecast passes the stress level. Watch: only the high end does.
  return hours.valid_time.map((_, i) => {
    if (hours.p50[i] > hours.stress_threshold_mw[i]) return "Warning";
    return hours.p90[i] > hours.stress_threshold_mw[i] ? "Watch" : "–";
  });
}

function countText(hours, levels, level) {
  const count = levels.filter((value) => value === level).length;
  const first = hourOf(hours.valid_time[levels.indexOf(level)]);
  return `${count} ${count === 1 ? "hour" : "hours"}, first at ${first}`;
}

function verdictText(hours, levels) {
  if (levels.includes("Warning")) return `stress warning for ${countText(hours, levels, "Warning")}`;
  if (levels.includes("Watch")) return `stress watch for ${countText(hours, levels, "Watch")}`;
  return "no stress expected";
}

function meaningText(hours, levels, numbers) {
  const parts = [];
  if (levels.includes("Warning"))
    parts.push(`A warning means stress is likely: past ones were right ${numbers.warning_right} of the time.`);
  if (levels.includes("Warning") && levels.includes("Watch"))
    parts.push(`There is also a watch for ${countText(hours, levels, "Watch")}.`);
  if (levels.includes("Watch"))
    parts.push(`A watch means stress is possible, not likely: past ones were right ${numbers.watch_right} of the time.`);
  return parts.join(" ");
}

function noteText(day, newest, firstLiveDay) {
  const notes = [];
  if (day < firstLiveDay) notes.push("This was a test. It does not count in the live score.");
  if (day === newest && day < todayInTexas())
    notes.push("This is an old forecast: there is no newer one. The daily job may have failed.");
  if (day === newest && day === todayInTexas())
    notes.push("Tomorrow's forecast is usually saved between 10:20 and 16:00 Central.");
  return notes.join(" ");
}

function fillTable(hours, levels) {
  const table = byId("hours");
  table.innerHTML = "<tr><th>Hour starting</th><th>Low (GW)</th><th>Forecast (GW)</th><th>High (GW)</th>" +
    "<th>Alert</th></tr>";
  hours.valid_time.forEach((time, i) => {
    const row = table.insertRow();
    const cells = [hourOf(time), gw(hours.p10[i]), gw(hours.p50[i]), gw(hours.p90[i]), levels[i]];
    cells.forEach((cell) => { row.insertCell().textContent = cell; });
  });
}

function fillTiles(hours) {
  const peak = hours.p50.indexOf(Math.max(...hours.p50));
  const tiles = [
    [hourOf(hours.valid_time[peak]), "hour with the highest forecast"],
    [`${gw(hours.p50[peak])} GW`, "forecast for that hour"],
    [`${gw(hours.p10[peak])}–${gw(hours.p90[peak])} GW`, "likely range for that hour"],
    [`${gw(hours.stress_threshold_mw[0])} GW`, "stress level"],
  ];
  byId("tiles").replaceChildren(...tiles.map(([value, label]) => {
    const tile = document.createElement("div"), number = document.createElement("b");
    const text = document.createElement("span");
    number.textContent = value;
    text.textContent = label;
    tile.append(number, text);
    return tile;
  }));
}

async function showDay(file, newest, data) {
  const response = await fetch(file.url);
  if (!response.ok) throw new Error(`GitHub answered ${response.status}`);
  const hours = parseCsv(await response.text());
  if (byId("day").value !== file.day) return; // another day was picked while this one loaded
  const levels = levelsOf(hours);
  byId("verdict").textContent = `${longDate(file.day)}: ${verdictText(hours, levels)}`;
  byId("verdict").className = levels.includes("Warning") ? "warning" : levels.includes("Watch") ? "watch" : "";
  byId("meaning").textContent = meaningText(hours, levels, data.numbers);
  byId("note").textContent = noteText(file.day, newest, data.first_live_day);
  fillTiles(hours);
  fillTable(hours, levels);
  drawChart("forecast-chart", hours, []);
  byId("why").replaceChildren();
  await showWhy(file).catch(console.error); // the forecast is useful without its reasons
}

function forecastFailed(error) {
  console.error(error);
  byId("verdict").textContent = "The forecast could not be loaded";
  byId("verdict").className = "";
  byId("meaning").textContent = "";
  byId("note").textContent = "GitHub did not answer as expected. Please try again in a few minutes.";
  byId("tiles").replaceChildren();
  byId("why").replaceChildren();
  byId("hours").replaceChildren();
  Plotly.purge("forecast-chart");
}

async function startForecast(data) {
  const response = await fetch(FORECAST_LIST);
  if (!response.ok) throw new Error(`GitHub answered ${response.status}`);
  const files = (await response.json())
    .filter((file) => file.name.endsWith(".csv"))
    .map((file) => ({ day: file.name.replace(".csv", ""), url: file.download_url }))
    .sort((a, b) => b.day.localeCompare(a.day));
  const pick = byId("day");
  pick.replaceChildren(...files.map((file) => new Option(longDate(file.day), file.day)));
  pick.disabled = false;
  const show = () => showDay(files[pick.selectedIndex], files[0].day, data).catch(forecastFailed);
  pick.addEventListener("change", show);
  await show();
}

async function showWhy(file) {
  // The reasons are saved next to the forecasts. Days before this existed have none.
  const response = await fetch(file.url.replace("/forecasts/", "/reasons/").replace(".csv", ".json"));
  if (!response.ok || byId("day").value !== file.day) return;
  const { valid_time, average_mw, reasons } = await response.json();
  const top = reasons.slice(0, 3).map((reason) => ({ text: reason.text, gw: reason.mw / 1000 }));
  byId("why").append(heading(`What shapes the highest hour (${hourOf(valid_time)})`),
    paragraph(`An average hour is ${gw(average_mw)} GW. The main reasons this one is different:`),
    reasonList(top));
}

// ---------- small page parts ----------

function element(tag, text) {
  const made = document.createElement(tag);
  made.textContent = text;
  return made;
}
const heading = (text) => element("h3", text);
const paragraph = (text) => element("p", text);

function reasonList(reasons) {
  const list = document.createElement("ul");
  for (const { text, gw } of reasons) {
    const item = element("li", `${text}: `);
    item.append(element("b", `${gw > 0 ? "+" : ""}${gw.toFixed(1)} GW`));
    list.append(item);
  }
  return list;
}

// ---------- past events page ----------

function showEvent(event) {
  byId("event-text").textContent = `${event.note} ${event.facts}`;
  drawChart("event-chart", event.hours, [
    ["ercot", "ERCOT forecast", { color: COLORS.orange, width: 2, dash: "dash" }],
    ["net_load_mw", "Measured", { color: COLORS.ink, width: 2 }],
  ]);
  byId("reasons").replaceChildren(...(event.reasons.length
    ? [heading("Why the forecast was high at the peak hour"), reasonList(event.reasons)] : []));
}

function startEvents(events) {
  const pick = byId("event");
  pick.replaceChildren(...events.map((event) => new Option(event.name)));
  pick.addEventListener("change", () => showEvent(events[pick.selectedIndex]));
}

// ---------- results page ----------

function showResults({ numbers: n, accuracy_table, live_test, first_live_day }) {
  const live = live_test || `<p>Every forecast since ${longDate(first_live_day)} is saved before its day begins,
    then compared with what happened. No day is scored yet.</p>`;
  byId("results").innerHTML = `
<h2>Good at seeing stress coming. Not proven to make money.</h2>
<p>We replayed ${n.days} days, from ${n.first_day} to ${n.last_day}. A stressed hour is one with net load above 95% of
earlier hours.</p>
<div class="tiles">
  <div><b>${n.recall}</b><span>of stressed hours had a warning or a watch</span></div>
  <div><b>${n.warning_right}</b><span>of our warnings were right</span></div>
  <div><b>${n.blend_gain}</b><span>smaller error than ERCOT when both forecasts are averaged</span></div>
  <div><b>${n.coverage}</b><span>of hours fell inside our likely range (goal: 80%)</span></div>
</div>
<h3>What the two alerts mean</h3>
<div class="scroll"><table>
<tr><th>Alert</th><th>How often it was right</th><th>Stressed hours that had it</th></tr>
<tr><td><b>Warning:</b> stress is likely. Our forecast is above the stress level.</td>
<td>${n.warning_right}</td><td>${n.warning_caught}</td></tr>
<tr><td><b>Watch:</b> stress is possible. Only the high end of our range is above it.</td>
<td>${n.watch_right}</td><td>${n.watch_caught}</td></tr>
<tr><td>For comparison: ERCOT's forecast is above it</td><td>${n.precision_ercot}</td><td>${n.recall_ercot}</td></tr>
</table></div>
<h3>Average error</h3>
<div class="scroll"><table><tr><th>MW, lower is better</th><th>All hours</th><th>Stressed hours</th></tr>
${accuracy_table}</table></div>
<h3>Could it earn money?</h3>
<p>We tested three simple rules on past prices. None of them beat plans that need no forecast from us.</p>
<ul>
<li><b>Wind farm, sell less on any alert:</b> ${n.value_total} over the whole period.</li>
<li><b>Wind farm, act when we disagree with ERCOT:</b> ${n.rule_late} in the test period. Always selling more, without a
forecast, earned ${n.always_more}.</li>
<li><b>Battery:</b> ${n.battery_extra} compared with simply trading a day ahead.</li>
</ul>
<h3>The live test</h3>
<p>Its rules were fixed before the first day and count a watch as a warning too.</p>
${live}`;
}

// ---------- start ----------

function showPage(name) {
  document.querySelectorAll("main").forEach((page) => { page.hidden = page.id !== name; });
  document.querySelectorAll("nav button").forEach((button) =>
    button.setAttribute("aria-selected", button.dataset.page === name));
}

async function start() {
  const data = await (await fetch("data.json")).json();
  startEvents(data.events);
  showResults(data);
  document.querySelectorAll("nav button").forEach((button) => button.addEventListener("click", () => {
    showPage(button.dataset.page);
    // A chart needs a visible page to know its width, so it is drawn when the page opens.
    if (button.dataset.page === "events") showEvent(data.events[byId("event").selectedIndex]);
  }));
  await startForecast(data);
}

start().catch(forecastFailed);
