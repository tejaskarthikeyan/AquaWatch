/* ═══════════════════════════════════════════════════════════
   AquaWatch — Frontend Application
   ═══════════════════════════════════════════════════════════ */

// ── Globals ───────────────────────────────────────────────────
let map, heatLayer, baseTile, labelTile;
let gradientLayers = [];
let showHeatmap    = false;
let showIndustry   = true;
let currentRiver   = 'danube';   // 'danube' | 'mississippi'
let STATIONS_DATA  = [];

// River view configs
const RIVER_VIEWS = {
  danube:      { center: [46.5, 18.5],  zoom: 5 },
  mississippi: { center: [38.0, -91.0], zoom: 4 },
};

// ── Colour helpers ────────────────────────────────────────────
const PI_STOPS = [
  { at: 0,   r: 90,  g: 158, b: 87  },
  { at: 30,  r: 61,  g: 143, b: 132 },
  { at: 50,  r: 196, g: 137, b: 58  },
  { at: 65,  r: 192, g: 80,  b: 40  },
  { at: 100, r: 184, g: 69,  b: 69  },
];

function piToRgb(pi) {
  const v = Math.max(0, Math.min(100, pi));
  let lo = PI_STOPS[0], hi = PI_STOPS[PI_STOPS.length - 1];
  for (let i = 0; i < PI_STOPS.length - 1; i++) {
    if (v >= PI_STOPS[i].at && v <= PI_STOPS[i + 1].at) {
      lo = PI_STOPS[i]; hi = PI_STOPS[i + 1]; break;
    }
  }
  const t = lo.at === hi.at ? 0 : (v - lo.at) / (hi.at - lo.at);
  return {
    r: Math.round(lo.r + (hi.r - lo.r) * t),
    g: Math.round(lo.g + (hi.g - lo.g) * t),
    b: Math.round(lo.b + (hi.b - lo.b) * t),
  };
}

function piToHex(pi) {
  const { r, g, b } = piToRgb(pi);
  return '#' + [r, g, b].map(x => x.toString(16).padStart(2, '0')).join('');
}

let chartInstances = {};

const PARAM_META = {
  pollution_index:        { label: 'Pollution Index',          unit: '',       color: '#b84545', min: 0,   max: 100 },
  wqi:                    { label: 'Water Quality Index',      unit: '',       color: '#5a9e57', min: 0,   max: 100 },
  ph:                     { label: 'pH',                       unit: '',       color: '#3d8f84', min: 6,   max: 10  },
  dissolved_oxygen:       { label: 'Dissolved Oxygen',         unit: 'mg/L',   color: '#3d8f84', min: 0,   max: 16  },
  turbidity:              { label: 'Turbidity',                unit: 'NTU',    color: '#b8a030', min: 0,   max: 250 },
  nitrate_n:              { label: 'Nitrate-N (NO\u2083-N)',   unit: 'mg/L',   color: '#5a9e57', min: 0,   max: 8   },
  total_phosphorus:       { label: 'Total Phosphorus',         unit: 'mg/L',   color: '#9a7ac0', min: 0,   max: 0.5 },
  oxygen_demand:          { label: 'Oxygen Demand (BOD)',      unit: 'mg/L',   color: '#c4893a', min: 0,   max: 12  },
  electrical_conductance: { label: 'Electrical Conductance',   unit: '\u03bcS/cm', color: '#5a9e57', min: 200, max: 700 },
  chlorophyll_a:          { label: 'Chlorophyll-a',            unit: 'mg/L',   color: '#3d8f84', min: 0,   max: 0.1 },
  temperature:            { label: 'Temperature',              unit: '\u00b0C',color: '#c4893a', min: 0,   max: 32  },
};

const WQI_COLOR = v => v >= 70 ? '#5a9e57' : v >= 55 ? '#3d8f84' : v >= 40 ? '#c4893a' : v >= 25 ? '#c07030' : '#b84545';
const WQI_LABEL = v => v >= 70 ? 'Good' : v >= 55 ? 'Moderate' : v >= 40 ? 'Poor' : 'Critical';

// ── Loading Screen ────────────────────────────────────────────
function runLoadingScreen() {
  const bar    = document.getElementById('ls-bar');
  const status = document.getElementById('ls-status');
  const msgs   = [
    'Connecting to ICPDR sensor network\u2026',
    'Loading Danube basin shapefile\u2026',
    'Fetching real-time readings\u2026',
    'Running pollution ML models\u2026',
    'Rendering hydrological data\u2026',
    'Launching AquaWatch\u2026',
  ];

  const debrisEl = document.querySelector('.debris');
  for (let i = 0; i < 22; i++) {
    const s = document.createElement('span');
    s.style.cssText = `
      left:${Math.random()*100}%;top:${-30+Math.random()*-60}px;
      width:${5+Math.random()*10}px;height:${4+Math.random()*8}px;
      border-radius:${Math.random()>.5?'50%':'2px'};
      animation-duration:${2+Math.random()*4}s;
      animation-delay:${Math.random()*3}s;
      opacity:${0.3+Math.random()*0.5};`;
    debrisEl.appendChild(s);
  }

  let pct = 0, step = 0;
  const tick = setInterval(() => {
    pct = Math.min(pct + (3 + Math.random() * 8), 100);
    bar.style.width = pct + '%';
    if (step < msgs.length && pct > (step + 1) * (100 / msgs.length)) {
      status.textContent = msgs[step++];
    }
    if (pct >= 100) {
      clearInterval(tick);
      status.textContent = 'Ready';
      setTimeout(showApp, 500);
    }
  }, 80);
}

function showApp() {
  document.getElementById('loading-screen').style.opacity = '0';
  document.getElementById('loading-screen').style.transition = 'opacity .8s ease';
  setTimeout(() => {
    document.getElementById('loading-screen').style.display = 'none';
    document.getElementById('app').classList.add('visible');
    initApp();
  }, 800);
}

// ── Clock ─────────────────────────────────────────────────────
function startClock() {
  const el = document.getElementById('header-clock');
  function tick() {
    el.textContent = new Date().toLocaleString('en-GB', {
      day:'2-digit',month:'short',year:'numeric',
      hour:'2-digit',minute:'2-digit',second:'2-digit',
    });
  }
  tick();
  setInterval(tick, 1000);
}

// ── Navigation ────────────────────────────────────────────────
function navigate(viewId) {
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));

  const item = document.querySelector(`.nav-item[data-view="${viewId}"]`);
  if (item) item.classList.add('active');
  const view = document.getElementById(`${viewId}-view`);
  if (view) view.classList.add('active');

  if (viewId === 'map')        loadMapView();
  if (viewId === 'charts')     loadChartsView();
  if (viewId === 'statistics') loadStatisticsView();
  if (viewId === 'predictions')loadPredictionsView();
  if (viewId === 'industries') loadIndustriesView();
}

// ── MAP ───────────────────────────────────────────────────────
function initMap() {
  map = L.map('leaflet-map', {
    center: [46.5, 18.5], zoom: 5,
    zoomControl: false, preferCanvas: true,
  });

  const isLight = document.documentElement.getAttribute('data-theme') === 'light';

  baseTile = L.tileLayer(
    isLight
      ? 'https://{s}.basemaps.cartocdn.com/light_nolabels/{z}/{x}/{y}{r}.png'
      : 'https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png',
    { attribution: '&copy;OpenStreetMap &copy;CARTO', subdomains: 'abcd', maxZoom: 19 }
  ).addTo(map);

  labelTile = L.tileLayer(
    isLight
      ? 'https://cartodb-basemaps-{s}.global.ssl.fastly.net/light_only_labels/{z}/{x}/{y}.png'
      : 'https://cartodb-basemaps-{s}.global.ssl.fastly.net/dark_only_labels/{z}/{x}/{y}.png',
    { attribution: '', subdomains: 'abcd', maxZoom: 19, opacity: 0.75 }
  ).addTo(map);

  L.control.zoom({ position: 'topright' }).addTo(map);

  loadMapView();
}

function setMapTheme(theme) {
  if (!map || !baseTile || !labelTile) return;
  const light = theme === 'light';
  baseTile.setUrl(
    light
      ? 'https://{s}.basemaps.cartocdn.com/light_nolabels/{z}/{x}/{y}{r}.png'
      : 'https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png'
  );
  labelTile.setUrl(
    light
      ? 'https://cartodb-basemaps-{s}.global.ssl.fastly.net/light_only_labels/{z}/{x}/{y}.png'
      : 'https://cartodb-basemaps-{s}.global.ssl.fastly.net/dark_only_labels/{z}/{x}/{y}.png'
  );
}

async function loadMapView() {
  if (!map) return;
  const dateVal = document.getElementById('map-date-input').value || todayISO();
  await refreshDanubeLayer(dateVal);
  await refreshStationMarkers(dateVal);
  if (showHeatmap)  await refreshHeatmap(dateVal);
  if (showIndustry) renderIndustryMarkers();
}

async function switchRiver(river) {
  currentRiver = river;
  STATIONS_DATA = await fetchJSON(`/api/stations?river=${river}`);
  const v = RIVER_VIEWS[river] || RIVER_VIEWS.danube;
  map.flyTo(v.center, v.zoom, { duration: 1.2 });
  await loadMapView();
}

async function refreshDanubeLayer(dateStr) {
  gradientLayers.forEach(l => map.removeLayer(l));
  gradientLayers = [];

  const data = await fetchJSON(`/api/danube_geojson?date=${dateStr}&river=${currentRiver}`);
  if (!data) return;

  data.features.forEach(feature => {
    const p      = feature.properties;
    const coords = feature.geometry.coordinates;
    const n      = coords.length;
    if (n < 2) return;

    const piStart = p.pi_start ?? p.pollution_index;
    const piEnd   = p.pi_end   ?? p.pollution_index;

    for (let i = 0; i < n - 1; i++) {
      const t0    = i / (n - 1);
      const t1    = (i + 1) / (n - 1);
      const piMid = piStart + (piEnd - piStart) * (t0 + t1) / 2;
      const color = piToHex(piMid);

      const shadow = L.polyline(
        [[coords[i][1], coords[i][0]], [coords[i+1][1], coords[i+1][0]]],
        { color: '#000', weight: 9, opacity: 0.18, lineJoin: 'round', lineCap: 'round' }
      ).addTo(map);
      gradientLayers.push(shadow);

      const seg = L.polyline(
        [[coords[i][1], coords[i][0]], [coords[i+1][1], coords[i+1][0]]],
        { color, weight: 6, opacity: 0.88, lineJoin: 'round', lineCap: 'round' }
      ).addTo(map);

      seg.bindPopup(`
        <div class="popup-body">
          <h4>${p.name}</h4>
          <div class="popup-param"><span>Segment PI</span><span style="color:${color};font-weight:700">${piMid.toFixed(1)}</span></div>
          <div class="popup-param"><span>Upstream PI</span><span>${piStart.toFixed(1)}</span></div>
          <div class="popup-param"><span>Downstream PI</span><span>${piEnd.toFixed(1)}</span></div>
        </div>
      `);
      gradientLayers.push(seg);
    }
  });
}

async function refreshStationMarkers(dateStr) {
  map.eachLayer(l => { if (l._stationMarker) map.removeLayer(l); });
  const snap = await fetchJSON(`/api/all_stations_snapshot?date=${dateStr}&river=${currentRiver}`);
  if (!snap) return;

  snap.forEach(r => {
    const wqi = r.wqi;
    const col = WQI_COLOR(wqi);
    const lbl = WQI_LABEL(wqi);
    const icon = L.divIcon({
      className: '',
      html: `<div style="width:14px;height:14px;border-radius:50%;background:${col};border:2px solid rgba(255,255,255,.6);box-shadow:0 0 10px ${col};"></div>`,
      iconSize: [14,14], iconAnchor: [7,7],
    });
    const st = STATIONS_DATA.find(s => s.id === r.station_id);
    if (!st) return;

    const marker = L.marker([st.lat, st.lon], { icon });
    marker._stationMarker = true;
    marker.bindPopup(`
      <div class="popup-body">
        <h4>${r.station_name}</h4>
        <div class="popup-param"><span>WQI</span><span style="color:${col}">${wqi} \u2014 ${lbl}</span></div>
        <div class="popup-param"><span>Pollution Index</span><span>${r.pollution_index}</span></div>
        <div class="popup-param"><span>pH</span><span>${r.ph}</span></div>
        <div class="popup-param"><span>Dissolved O\u2082</span><span>${r.dissolved_oxygen} mg/L</span></div>
        <div class="popup-param"><span>Turbidity</span><span>${r.turbidity} NTU</span></div>
        <div class="popup-param"><span>Temperature</span><span>${r.temperature} \u00b0C</span></div>
        <div class="popup-param"><span>Nitrate-N</span><span>${r.nitrate_n} mg/L</span></div>
        <div class="popup-param"><span>Conductance</span><span>${r.electrical_conductance} \u03bcS/cm</span></div>
        <div style="margin-top:6px;font-size:.72rem;color:#7a8fa8">${st.description}</div>
      </div>
    `);
    marker.addTo(map);
  });

  renderSidebarWQI(snap);
  checkPollutionAlerts(snap);
}

let industryMarkers = [];
async function renderIndustryMarkers() {
  industryMarkers.forEach(m => map.removeLayer(m));
  industryMarkers = [];
  const industries = await fetchJSON(`/api/industries?river=${currentRiver}`);
  if (!industries) return;

  industries.forEach(ind => {
    const svgColor = ind.severity === 'critical' ? '#ff453a' : ind.severity === 'high' ? '#ff9f0a' : '#ffd60a';
    const icon = L.divIcon({
      className: '',
      html: `<div style="width:11px;height:11px;background:${svgColor};border:2px solid rgba(255,255,255,.5);border-radius:2px;box-shadow:0 0 8px ${svgColor};transform:rotate(45deg);"></div>`,
      iconSize: [11,11], iconAnchor: [5.5,5.5],
    });
    const m  = L.marker([ind.lat, ind.lon], { icon });
    const sc = `severity-${ind.severity}`;
    const pollutants = (ind.pollutants || []).join(', ');
    m.bindPopup(`
      <div class="popup-body">
        <h4>\uD83C\uDFED ${ind.name}</h4>
        <div class="popup-param"><span>Type</span><span>${ind.type}</span></div>
        <div class="popup-param"><span>Country</span><span>${ind.country}</span></div>
        <div class="popup-param"><span>Severity</span><span class="${sc}">${ind.severity}</span></div>
        <div class="popup-param"><span>WQI Impact</span><span style="color:#ff453a">-${ind.wqi_impact}</span></div>
        <div style="margin-top:6px;font-size:.72rem;color:#7a8fa8">Pollutants: ${pollutants}</div>
      </div>
    `);
    m.addTo(map);
    industryMarkers.push(m);
  });
}

async function refreshHeatmap(dateStr) {
  if (heatLayer) map.removeLayer(heatLayer);
  const pts = await fetchJSON(`/api/heatmap?date=${dateStr}&river=${currentRiver}`);
  if (!pts) return;
  heatLayer = L.heatLayer(pts, {
    radius: 40, blur: 30, maxZoom: 10,
    gradient: { 0: '#00c896', 0.35: '#4bc8ff', 0.55: '#ffd60a', 0.75: '#ff9f0a', 1: '#ff453a' },
  }).addTo(map);
}

// ── CHARTS VIEW ───────────────────────────────────────────────
async function loadChartsView() {
  const stationId   = document.getElementById('chart-station').value;
  const granularity = document.getElementById('chart-gran').value;
  const startDate   = document.getElementById('chart-start').value || '2012-01-01';
  const endDate     = document.getElementById('chart-end').value   || todayISO();
  const chartType   = document.getElementById('chart-type').value;

  console.log('[Charts] Loading:', { stationId, granularity, startDate, endDate, chartType });

  showLoading('charts-loading');
  const url = `/api/data?station=${stationId}&start=${startDate}&end=${endDate}&granularity=${granularity}`;
  const data = await fetchJSON(url);
  hideLoading('charts-loading');

  console.log('[Charts] API response:', url, '→', data ? `${Array.isArray(data) ? data.length + ' rows' : JSON.stringify(data)}` : 'NULL/ERROR', data?.[0]);

  if (!data || !Array.isArray(data) || !data.length) {
    console.warn('[Charts] No data returned — aborting render', data);
    return;
  }

  const labels = data.map(d => d.date);

  buildChart('chart-wqi-pi', 'line', labels, [
    { label: 'Water Quality Index', data: data.map(d => d.wqi),             borderColor: '#5a9e57', backgroundColor: 'rgba(90,158,87,.08)',  tension: .35, fill: true },
    { label: 'Pollution Index',     data: data.map(d => d.pollution_index), borderColor: '#b84545', backgroundColor: 'rgba(184,69,69,.07)', tension: .35, fill: true },
  ]);

  const param = document.getElementById('chart-param').value || 'dissolved_oxygen';
  const meta  = PARAM_META[param];
  buildChart('chart-param-main', chartType, labels, [
    { label: meta.label, data: data.map(d => d[param]), borderColor: meta.color,
      backgroundColor: chartType === 'bar' ? meta.color + '88' : meta.color + '22',
      tension: .35, fill: chartType === 'line', borderRadius: chartType === 'bar' ? 4 : 0 },
  ]);

  // Radar vs EU WFD
  const latest = data[data.length - 1];
  const idealMap = { ph:7.9, dissolved_oxygen:11, turbidity:5, nitrate_n:1.0, total_phosphorus:0.05, oxygen_demand:1.2, electrical_conductance:350, temperature:12 };
  const radarLabels = ['pH','DO','Turbidity (inv)','NO\u2083-N (inv)','TP (inv)','OD (inv)','EC (inv)','Temperature'];
  const radarKeys   = ['ph','dissolved_oxygen','turbidity','nitrate_n','total_phosphorus','oxygen_demand','electrical_conductance','temperature'];
  const invKeys     = ['turbidity','nitrate_n','total_phosphorus','oxygen_demand','electrical_conductance'];
  function normalise(key, val) {
    const m = PARAM_META[key]; if (!m) return 50;
    return Math.min(100, Math.max(0, ((val - m.min) / (m.max - m.min)) * 100));
  }
  const inv = (key, val) => {
    const pct = normalise(key, val);
    return invKeys.includes(key) ? 100 - pct : pct;
  };
  buildChart('chart-radar', 'radar', radarLabels, [
    { label: `${latest.station_name} (${latest.date})`,
      data: radarKeys.map(k => Math.round(inv(k, latest[k] ?? 0))),
      borderColor: '#3d8f84', backgroundColor: 'rgba(61,143,132,.15)', pointBackgroundColor: '#3d8f84' },
    { label: 'EU WFD Good Status',
      data: radarKeys.map(k => Math.round(inv(k, idealMap[k]))),
      borderColor: '#5a9e57', backgroundColor: 'rgba(90,158,87,.08)', pointBackgroundColor: '#5a9e57' },
  ]);

  buildChart('chart-temp-do', 'scatter', [], [
    { label: 'Temp vs DO', data: data.map(d => ({ x: d.temperature, y: d.dissolved_oxygen })),
      backgroundColor: 'rgba(61,143,132,.55)', pointRadius: 4 }
  ], {
    plugins: { legend: { display: true } },
    scales: {
      x: { title: { display:true, text:'Temperature (\u00b0C)', color:'#7a8fa8' }, ticks:{color:'#7a8fa8'}, grid:{color:'rgba(255,255,255,.05)'} },
      y: { title: { display:true, text:'DO (mg/L)', color:'#7a8fa8'          }, ticks:{color:'#7a8fa8'}, grid:{color:'rgba(255,255,255,.05)'} },
    }
  });
}

function buildChart(canvasId, type, labels, datasets, extraOptions = {}) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) { console.warn('[buildChart] Canvas not found:', canvasId); return; }
  console.log(`[buildChart] ${canvasId} — ${type} — ${labels.length} labels — datasets:`, datasets.map(d => d.label));
  if (chartInstances[canvasId]) { chartInstances[canvasId].destroy(); }

  const defaultOpts = {
    responsive: true, maintainAspectRatio: false,
    animation: { duration: 600 },
    plugins: {
      legend: { labels: { color: '#7a8870', boxWidth: 12, font: { size: 11 } } },
      tooltip: { backgroundColor: '#2a342f', borderColor: 'rgba(90,158,87,.25)', borderWidth: 1, titleColor: '#5a9e57', bodyColor: '#d5d9d2', padding: 10 },
    },
    scales: type === 'radar' ? {
      r: { min:0, max:100, grid:{color:'rgba(255,255,255,.06)'}, ticks:{color:'#7a8870',backdropColor:'transparent',stepSize:25}, pointLabels:{color:'#d5d9d2',font:{size:11}} }
    } : type === 'scatter' ? {} : {
      x: { ticks:{color:'#7a8870',maxTicksLimit:12}, grid:{color:'rgba(255,255,255,.04)'} },
      y: { ticks:{color:'#7a8870'},                  grid:{color:'rgba(255,255,255,.04)'} },
    },
  };

  chartInstances[canvasId] = new Chart(canvas, {
    type, data: { labels, datasets },
    options: deepMerge(defaultOpts, extraOptions),
  });
}

// ── STATISTICS VIEW ───────────────────────────────────────────
async function loadStatisticsView() {
  const year = document.getElementById('stats-year').value || new Date().getFullYear();
  console.log('[Statistics] Loading year:', year, 'river:', currentRiver);
  showLoading('stats-loading');
  const data = await fetchJSON(`/api/statistics?year=${year}&river=${currentRiver}`);
  hideLoading('stats-loading');
  console.log('[Statistics] API response:', data ? `${Object.keys(data).length} stations` : 'NULL/ERROR', data);
  if (!data) { console.warn('[Statistics] No data — aborting render'); return; }

  const allWQI = Object.values(data).map(s => s.stats.wqi?.mean ?? 0);
  const avgWQI = (allWQI.reduce((a,b)=>a+b,0) / allWQI.length).toFixed(1);
  const worstStation = Object.values(data).reduce((a,b) => (a.stats.wqi?.mean ?? 99) < (b.stats.wqi?.mean ?? 99) ? a : b);
  const bestStation  = Object.values(data).reduce((a,b) => (a.stats.wqi?.mean ?? 0) > (b.stats.wqi?.mean ?? 0) ? a : b);

  document.getElementById('stat-avg-wqi').textContent       = avgWQI;
  document.getElementById('stat-best-station').textContent  = bestStation.name;
  document.getElementById('stat-worst-station').textContent = worstStation.name;
  document.getElementById('stat-best-wqi').textContent      = (bestStation.stats.wqi?.mean  ?? 0).toFixed(1);
  document.getElementById('stat-worst-wqi').textContent     = (worstStation.stats.wqi?.mean ?? 0).toFixed(1);

  const stNames = Object.values(data).map(s => s.name.replace(' / ',' /\n'));
  const wqiVals = Object.values(data).map(s => s.stats.wqi?.mean ?? 0);
  const piVals  = Object.values(data).map(s => s.stats.pollution_index?.mean ?? 0);
  buildChart('chart-station-wqi', 'bar', stNames, [
    { label:'Avg WQI',             data:wqiVals, backgroundColor:wqiVals.map(v => WQI_COLOR(v)+'cc'), borderRadius:6 },
    { label:'Avg Pollution Index', data:piVals,  backgroundColor:'rgba(255,69,58,.45)',                borderRadius:6 },
  ]);

  const params = ['dissolved_oxygen','nitrate_n','total_phosphorus','oxygen_demand'];
  const colors = ['#3d8f84','#5a9e57','#9a7ac0','#c4893a'];
  buildChart('chart-param-compare', 'bar', stNames,
    params.map((p,i) => ({
      label: PARAM_META[p]?.label ?? p,
      data: Object.values(data).map(s => s.stats[p]?.mean ?? 0),
      backgroundColor: colors[i] + 'bb', borderRadius: 4,
    })),
    { scales: {
        x: { stacked:false, ticks:{color:'#7a8fa8'}, grid:{color:'rgba(255,255,255,.05)'} },
        y: { stacked:false, ticks:{color:'#7a8fa8'}, grid:{color:'rgba(255,255,255,.05)'} },
      }
    }
  );

  const tbody = document.getElementById('stats-tbody');
  tbody.innerHTML = '';
  for (const [, st] of Object.entries(data)) {
    const s   = st.stats;
    const wqi = s.wqi?.mean ?? 0;
    const col = WQI_COLOR(wqi);
    const row = document.createElement('tr');
    row.innerHTML = `
      <td class="fw-6">${st.name}</td>
      <td><span style="color:${col};font-weight:700">${wqi.toFixed(1)}</span></td>
      <td>${(s.pollution_index?.mean ?? 0).toFixed(1)}</td>
      <td>${(s.dissolved_oxygen?.mean ?? 0).toFixed(2)}</td>
      <td>${(s.total_phosphorus?.mean ?? 0).toFixed(4)}</td>
      <td>${(s.nitrate_n?.mean ?? 0).toFixed(3)}</td>
      <td>${(s.electrical_conductance?.mean ?? 0).toFixed(0)}</td>
      <td>${(s.oxygen_demand?.mean ?? 0).toFixed(2)}</td>
      <td>${(s.temperature?.mean ?? 0).toFixed(1)}</td>
    `;
    tbody.appendChild(row);
  }
}

// ── PREDICTIONS VIEW ──────────────────────────────────────────
async function loadPredictionsView() {
  const stationId = document.getElementById('pred-station').value;
  const years     = document.getElementById('pred-years').value;
  showLoading('pred-loading');
  const data = await fetchJSON(`/api/predictions?station=${stationId}&years=${years}`);
  hideLoading('pred-loading');
  if (!data || !data.length) return;

  const labels  = data.map(d => d.date);
  const piVals  = data.map(d => d.pollution_index);
  const piLow   = data.map(d => d.pi_lower);
  const piHigh  = data.map(d => d.pi_upper);
  const wqiVals = data.map(d => d.wqi);

  buildChart('chart-pred-pi', 'line', labels, [
    { label:'Upper bound',   data:piHigh, borderColor:'transparent', backgroundColor:'rgba(184,69,69,.12)', fill:'+1', tension:.3 },
    { label:'Predicted PI',  data:piVals, borderColor:'#b84545',     backgroundColor:'rgba(184,69,69,.07)', tension:.3, fill:false, borderWidth:2 },
    { label:'Lower bound',   data:piLow,  borderColor:'transparent', backgroundColor:'rgba(184,69,69,.12)', fill:'-1', tension:.3 },
    { label:'Predicted WQI', data:wqiVals,borderColor:'#5a9e57',     backgroundColor:'rgba(90,158,87,.07)', tension:.3, fill:false, borderWidth:2 },
  ]);

  buildChart('chart-pred-do', 'line', labels, [
    { label:'Dissolved Oxygen (mg/L)', data:data.map(d=>d.dissolved_oxygen), borderColor:'#3d8f84', backgroundColor:'rgba(61,143,132,.08)', tension:.3, fill:true },
    { label:'Temperature (\u00b0C)',   data:data.map(d=>d.temperature),       borderColor:'#c4893a', backgroundColor:'rgba(196,137,58,.07)',  tension:.3, fill:true },
  ]);

  const first = data[0], last = data[data.length - 1];
  document.getElementById('pred-pi-change').textContent =
    `${first.pollution_index.toFixed(1)} \u2192 ${last.pollution_index.toFixed(1)} (${last.pollution_index > first.pollution_index ? '\u25b2' : '\u25bc'} ${Math.abs(last.pollution_index - first.pollution_index).toFixed(1)})`;
  document.getElementById('pred-wqi-change').textContent =
    `${first.wqi.toFixed(1)} \u2192 ${last.wqi.toFixed(1)}`;
}

// ── INDUSTRIES VIEW ───────────────────────────────────────────
async function loadIndustriesView() {
  const data = await fetchJSON(`/api/industries?river=${currentRiver}`);
  if (!data) return;
  const tbody = document.getElementById('ind-tbody');
  tbody.innerHTML = '';
  data.forEach(ind => {
    const sc  = `severity-${ind.severity}`;
    const pollutants = (ind.pollutants || []).map(p => p.replace(/_/g,' ')).join(', ');
    const row = document.createElement('tr');
    row.innerHTML = `
      <td class="fw-6" style="max-width:200px">${ind.name}</td>
      <td>${ind.type}</td>
      <td>${ind.river_km ? ind.river_km + ' km' : '\u2014'}</td>
      <td><span class="severity-badge ${sc}">${ind.severity}</span></td>
      <td style="color:var(--red);font-weight:700">-${ind.wqi_impact}</td>
      <td class="small text-muted" style="max-width:200px">${pollutants}</td>
      <td class="small text-muted">${ind.source || 'ICPDR'}</td>
    `;
    tbody.appendChild(row);
  });
}

// ── GOVT ADVISORY ─────────────────────────────────────────────
async function loadGovtAlertsView() {
  const river     = document.getElementById('govt-river').value;
  const container = document.getElementById('govt-report');
  container.innerHTML = `<div style="display:flex;align-items:center;gap:10px;color:var(--text-muted);padding:20px">
    <i class="fas fa-spinner fa-spin"></i> Generating government advisory report\u2026
  </div>`;

  const data = await fetchJSON(`/api/govt_alerts?river=${river}`);
  if (!data) {
    container.innerHTML = '<div style="color:var(--red);padding:20px">Failed to generate report. Check API key.</div>';
    return;
  }

  // Convert markdown-ish report to HTML
  const html = data.report
    .replace(/^## (.+)$/gm, '<h3 class="govt-section-title">$1</h3>')
    .replace(/^\*\* (.+)$/gm, '<li>$1</li>')
    .replace(/^[*\-] (.+)$/gm, '<li>$1</li>')
    .replace(/^\d+\. (.+)$/gm, '<li style="margin-left:18px;margin-bottom:4px">$1</li>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\n\n/g, '</p><p style="margin-bottom:6px">')
    .replace(/\n/g, '<br>');

  container.innerHTML = `
    <div class="govt-report-header">
      <div class="govt-report-meta">
        <span class="badge-date"><i class="fas fa-calendar"></i> ${data.date}</span>
        <span class="badge-river"><i class="fas fa-water"></i> ${data.river}</span>
        <span class="${data.critical_count > 0 ? 'badge-critical' : 'badge-ok'}">
          <i class="fas fa-triangle-exclamation"></i>
          ${data.critical_count} station(s) above alert threshold
        </span>
      </div>
    </div>
    <div class="govt-report-body"><p>${html}</p></div>
    <div class="govt-station-grid">
      ${data.station_readings.map(r => `
        <div class="govt-station-card" style="border-left-color:${r.pollution_index>65?'var(--red)':r.pollution_index>50?'var(--amber)':'var(--green)'}">
          <div class="govt-station-name">${r.station_name}</div>
          <div class="govt-pi" style="color:${r.pollution_index>65?'var(--red)':r.pollution_index>50?'var(--amber)':'var(--green)'}">PI ${r.pollution_index}</div>
          <div class="govt-wqi text-muted">WQI ${r.wqi}</div>
        </div>
      `).join('')}
    </div>
  `;
}

// ── MODEL vs ACTUAL COMPARISON ────────────────────────────────
async function loadComparisonView() {
  const stationId = document.getElementById('cmp-station').value;
  const startDate = document.getElementById('cmp-start').value || '2018-01-01';
  const endDate   = document.getElementById('cmp-end').value   || '2023-12-31';
  const param     = document.getElementById('cmp-param').value || 'dissolved_oxygen';

  showLoading('cmp-loading');
  const data = await fetchJSON(
    `/api/comparison?station=${stationId}&start=${startDate}&end=${endDate}&param=${param}`
  );
  hideLoading('cmp-loading');
  if (!data) return;

  const { historical, predicted } = data;
  if (!historical.length) {
    document.getElementById('cmp-mae').textContent   = 'No data';
    document.getElementById('cmp-rmse').textContent  = 'No data';
    document.getElementById('cmp-r2').textContent    = 'No data';
    document.getElementById('cmp-count').textContent = '0 matched samples';
    return;
  }

  const meta = PARAM_META[param] || { label: param, unit: '', color: '#5a9e57' };
  const histMap = Object.fromEntries(historical.map(d => [d.date, d.value]));
  const predMap = Object.fromEntries(predicted.map(d => [d.date, d.value]));
  const allDates = [...new Set([...historical.map(d=>d.date), ...predicted.map(d=>d.date)])].sort();

  buildChart('chart-cmp-main', 'line', allDates, [
    {
      label: 'Measured (ICPDR real data)',
      data: allDates.map(d => histMap[d] ?? null),
      borderColor: meta.color, backgroundColor: meta.color + '22',
      tension: .2, fill: false, borderWidth: 2,
      pointRadius: 3, pointBackgroundColor: meta.color,
      spanGaps: false,
    },
    {
      label: 'Model Predicted',
      data: allDates.map(d => predMap[d] ?? null),
      borderColor: '#c4893a', backgroundColor: '#c4893a22',
      tension: .3, fill: false, borderWidth: 2,
      borderDash: [5, 3],
      pointRadius: 2, pointBackgroundColor: '#c4893a',
      spanGaps: false,
    },
  ]);

  // Accuracy metrics
  const pairs = historical.map(h => {
    const p = predMap[h.date];
    return p != null ? { hist: h.value, pred: p } : null;
  }).filter(Boolean);

  if (pairs.length > 0) {
    const mae  = pairs.reduce((s, p) => s + Math.abs(p.hist - p.pred), 0) / pairs.length;
    const rmse = Math.sqrt(pairs.reduce((s, p) => s + (p.hist - p.pred) ** 2, 0) / pairs.length);
    const mean = pairs.reduce((s, p) => s + p.hist, 0) / pairs.length;
    const ss_tot = pairs.reduce((s, p) => s + (p.hist - mean) ** 2, 0);
    const ss_res = pairs.reduce((s, p) => s + (p.hist - p.pred) ** 2, 0);
    const r2 = 1 - ss_res / ss_tot;

    document.getElementById('cmp-mae').textContent   = mae.toFixed(3)  + (meta.unit ? ' ' + meta.unit : '');
    document.getElementById('cmp-rmse').textContent  = rmse.toFixed(3) + (meta.unit ? ' ' + meta.unit : '');
    document.getElementById('cmp-r2').textContent    = r2.toFixed(3);
    document.getElementById('cmp-count').textContent = pairs.length + ' matched samples';
  }
}

// ── SIDEBAR WQI ───────────────────────────────────────────────
function renderSidebarWQI(snap) {
  const container = document.getElementById('sidebar-wqi-cards');
  container.innerHTML = '';
  snap.forEach(r => {
    const col = WQI_COLOR(r.wqi);
    const div = document.createElement('div');
    div.className = 'station-mini';
    div.innerHTML = `
      <div class="station-mini-top">
        <span class="station-mini-name">${r.station_name}</span>
        <span class="station-mini-wqi" style="color:${col}">${r.wqi}</span>
      </div>
      <div class="station-mini-bar">
        <div class="station-mini-fill" style="width:${r.wqi}%;background:${col}"></div>
      </div>
    `;
    div.onclick = () => {
      document.getElementById('chart-station').value = r.station_id;
      navigate('charts');
    };
    container.appendChild(div);
  });
}

// ── POLLUTION ALERTS ──────────────────────────────────────────
const ALERT_THRESHOLD = 60;

function checkPollutionAlerts(snap) {
  const container = document.getElementById('alert-container');
  container.innerHTML = '';

  const critical = snap
    .filter(s => s.pollution_index > ALERT_THRESHOLD)
    .sort((a, b) => b.pollution_index - a.pollution_index);

  if (critical.length === 0) return;

  critical.forEach((s, idx) => {
    const pi    = s.pollution_index;
    const color = piToHex(pi);
    const level = pi > 80 ? 'CRITICAL' : pi > 65 ? 'HIGH' : 'ELEVATED';
    const icon  = pi > 80 ? 'radiation' : 'triangle-exclamation';

    const worstParam = (() => {
      const checks = [
        { key: 'dissolved_oxygen',      label: 'Low DO',     bad: v => v < 7   },
        { key: 'total_phosphorus',       label: 'High TP',    bad: v => v > 0.2 },
        { key: 'nitrate_n',              label: 'High NO\u2083-N', bad: v => v > 3 },
        { key: 'electrical_conductance', label: 'High EC',    bad: v => v > 500 },
        { key: 'oxygen_demand',          label: 'High BOD',   bad: v => v > 4   },
      ];
      const hit = checks.find(c => s[c.key] !== undefined && c.bad(s[c.key]));
      return hit ? hit.label : 'Elevated PI';
    })();

    const alert = document.createElement('div');
    alert.className = 'pollution-alert';
    alert.style.setProperty('--alert-color', color);
    alert.style.animationDelay = `${idx * 0.12}s`;
    alert.innerHTML = `
      <div class="alert-icon"><i class="fas fa-${icon}"></i></div>
      <div class="alert-body">
        <div class="alert-title">
          <span class="alert-level">${level}</span> &nbsp;${s.station_name}
        </div>
        <div class="alert-detail">
          PI <strong>${pi.toFixed(1)}</strong> &nbsp;\u00b7&nbsp;
          DO ${s.dissolved_oxygen} mg/L &nbsp;\u00b7&nbsp; ${worstParam}
        </div>
      </div>
      <button class="alert-dismiss" onclick="this.parentElement.remove()">
        <i class="fas fa-xmark"></i>
      </button>
    `;
    setTimeout(() => {
      alert.style.opacity = '0';
      alert.style.transform = 'translateX(120%)';
      setTimeout(() => alert.remove(), 400);
    }, 10000 + idx * 1500);
    container.appendChild(alert);
  });
}

// ── CHATBOT ───────────────────────────────────────────────────
let chatHistory = [];

function appendMessage(role, text) {
  const msgs = document.getElementById('chat-messages');
  const div  = document.createElement('div');
  div.className = `msg ${role}`;
  div.innerHTML = `
    <div class="msg-avatar">${role === 'user' ? '<i class="fas fa-user"></i>' : '\uD83C\uDF0A'}</div>
    <div class="msg-bubble">${escapeHtml(text).replace(/\n/g, '<br>')}</div>
  `;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
  return div;
}

function showTyping() {
  const msgs = document.getElementById('chat-messages');
  const div  = document.createElement('div');
  div.className = 'msg ai'; div.id = 'typing-indicator';
  div.innerHTML = `<div class="msg-avatar">\uD83C\uDF0A</div><div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
}

function hideTyping() {
  const el = document.getElementById('typing-indicator');
  if (el) el.remove();
}

const PROVIDER_LABELS = {
  auto:   'Auto (OpenAI → Groq → Ollama)',
  openai: 'GPT-4o-mini (OpenAI)',
  groq:   'Llama 3.3 70B (Groq)',
  ollama: 'Local Model (Ollama)',
};

function getSelectedProvider() {
  const sel = document.getElementById('llm-provider');
  return sel ? sel.value : 'auto';
}

async function sendChatMessage(text) {
  if (!text.trim()) return;
  const input    = document.getElementById('chat-input');
  const btn      = document.getElementById('chat-send-btn');
  const provider = getSelectedProvider();
  input.value = '';
  input.style.height = 'auto';
  btn.disabled = true;

  // Update subtitle to show active provider
  const label = document.getElementById('chat-backend-label');
  if (label) label.textContent = PROVIDER_LABELS[provider] + ' · Serbian Danube Expert · ICPDR Data';

  appendMessage('user', text);
  chatHistory.push({ role: 'user', content: text });
  showTyping();

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, history: chatHistory, provider }),
    });
    const data = await resp.json();
    hideTyping();
    const reply = data.reply || 'No response.';
    // Update subtitle with actual backend used
    if (label && data.backend) label.textContent = data.backend + ' · Serbian Danube Expert';
    appendMessage('ai', reply);
    chatHistory.push({ role: 'assistant', content: reply });
  } catch (e) {
    hideTyping();
    appendMessage('ai', '\u26a0\ufe0f Connection error. Please try again.');
  }
  btn.disabled = false;
  input.focus();
}

// ── UTILITIES ─────────────────────────────────────────────────
async function fetchJSON(url) {
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(r.statusText);
    return await r.json();
  } catch (e) {
    console.error('fetchJSON error:', url, e);
    return null;
  }
}

function todayISO() { return new Date().toISOString().slice(0, 10); }

function escapeHtml(t) {
  const d = document.createElement('div');
  d.textContent = t;
  return d.innerHTML;
}

function showLoading(id) { const el = document.getElementById(id); if (el) el.style.display = 'flex'; }
function hideLoading(id) { const el = document.getElementById(id); if (el) el.style.display = 'none'; }

function deepMerge(target, source) {
  const out = Object.assign({}, target);
  for (const key in source) {
    if (source[key] && typeof source[key] === 'object' && !Array.isArray(source[key])) {
      out[key] = deepMerge(target[key] || {}, source[key]);
    } else {
      out[key] = source[key];
    }
  }
  return out;
}

// ── INIT ──────────────────────────────────────────────────────
async function initApp() {
  startClock();
  STATIONS_DATA = await fetchJSON('/api/stations?river=danube');

  // Default stats year = current year
  const yearSel = document.getElementById('stats-year');
  const thisYear = String(new Date().getFullYear());
  for (const opt of yearSel.options) {
    opt.selected = opt.value === thisYear;
  }

  // Initialise Flatpickr on all date inputs
  window._fp = {};
  document.querySelectorAll('input.date-input').forEach(el => {
    window._fp[el.id] = flatpickr(el, {
      dateFormat: 'Y-m-d',
      defaultDate: el.value || null,
      disableMobile: true,
    });
  });

  // Set default dates
  _fp['chart-start'].setDate('2012-01-01', false);
  _fp['chart-end'].setDate(todayISO(), false);
  _fp['map-date-input'].setDate(todayISO(), false);

  // Navigation
  document.querySelectorAll('.nav-item').forEach(el => {
    el.addEventListener('click', () => navigate(el.dataset.view));
  });

  // River selector
  document.getElementById('river-select').addEventListener('change', async e => {
    await switchRiver(e.target.value);
    // Sync stats & charts station lists to river
  });

  // Map buttons
  document.getElementById('btn-toggle-heatmap').addEventListener('click', async () => {
    showHeatmap = !showHeatmap;
    document.getElementById('btn-toggle-heatmap').classList.toggle('active', showHeatmap);
    if (showHeatmap) await refreshHeatmap(document.getElementById('map-date-input').value);
    else if (heatLayer) map.removeLayer(heatLayer);
  });

  document.getElementById('btn-toggle-industry').addEventListener('click', () => {
    showIndustry = !showIndustry;
    document.getElementById('btn-toggle-industry').classList.toggle('active', showIndustry);
    if (showIndustry) renderIndustryMarkers();
    else { industryMarkers.forEach(m => map.removeLayer(m)); industryMarkers = []; }
  });

  document.getElementById('map-date-input').addEventListener('change', () => loadMapView());

  // Charts controls
  ['chart-station','chart-gran','chart-start','chart-end','chart-type','chart-param'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', loadChartsView);
  });

  // Stats year
  document.getElementById('stats-year').addEventListener('change', loadStatisticsView);

  // Predictions
  ['pred-station','pred-years'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', loadPredictionsView);
  });

  // Govt advisory
  document.getElementById('btn-gen-report').addEventListener('click', loadGovtAlertsView);

  // Comparison
  document.getElementById('btn-run-cmp').addEventListener('click', loadComparisonView);

  // Chat
  const chatInput = document.getElementById('chat-input');
  const chatSend  = document.getElementById('chat-send-btn');
  chatSend.addEventListener('click', () => sendChatMessage(chatInput.value));
  chatInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChatMessage(chatInput.value); }
  });
  chatInput.addEventListener('input', () => {
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 100) + 'px';
  });
  document.querySelectorAll('.quick-q').forEach(el => {
    el.addEventListener('click', () => sendChatMessage(el.dataset.q));
  });

  navigate('map');
  initMap();
  renderIndustryMarkers();

  setTimeout(() => {
    if (chatHistory.length === 0) {
      const welcome = `Hello! I'm AquaWatch AI \uD83C\uDF0A\n\nI monitor water quality across two major river systems:\n\u2022 Danube River \u2014 7 Serbian ICPDR stations\n\u2022 Mississippi River \u2014 6 USGS stations (Minneapolis to New Orleans)\n\nYou can ask me about:\n\u2022 Current pollution levels at any station\n\u2022 Historical trends and past events\n\u2022 Future predictions (up to 10 years)\n\u2022 Industrial polluters and their impact\n\u2022 EU WFD / US EPA compliance\n\nWhat would you like to know?`;
      appendMessage('ai', welcome);
      chatHistory.push({ role: 'assistant', content: welcome });
    }
  }, 300);
}

window.addEventListener('DOMContentLoaded', runLoadingScreen);
