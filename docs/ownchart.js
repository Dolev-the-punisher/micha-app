// The app's own chart: candles, the "Micha 20" indicator (micha20.js), and drawing tools that are
// saved per stock on this device.  Charting library: TradingView Lightweight Charts (lw.js, Apache 2.0).
const OwnChart = (() => {
  const BARS = 'https://raw.githubusercontent.com/Dolev-the-punisher/micha-app/data/bars/';
  const NAMES = ['נר', 'טרנד', 'ווליום', 'ממוצע 20', 'גאפים', 'תמיכה', 'CCI'];
  const TOOLS = [['', '⌖', 'הזזה'], ['trend', '╱', 'קו מגמה'], ['hline', '―', 'קו אופקי'], ['fib', '≣', "פיבונאצ'י"],
    ['rect', '▭', 'מלבן'], ['measure', '↕', 'מדידה'], ['erase', '⌫', 'מחיקת ציור'], ['clear', '🗑', 'מחיקת כל הציורים']];
  let chart, candles, volume, ma20, ma150, lines = [], dates = [], sym = '', shown = '', tool = '', pending = null, hover = null;
  let drawings = [], last = '', showTable = localStorage.chartTable !== '0', levels = [];
  let report = null;                     // {label, at}: the next earnings date and its place on the time axis
  const el = {};

  function build(root) {
    root.innerHTML = '<div class="oc-tools"></div><div class="oc-main"><div class="oc-chart"></div><svg class="oc-svg"></svg><div class="oc-box"></div><div class="oc-msg"></div></div>';
    for (const k of ['tools', 'chart', 'svg', 'box', 'msg']) el[k] = root.querySelector('.oc-' + k);
    for (const [name, icon, title] of [...TOOLS, ['table', '▤', 'הטבלה של האינדיקטור']]) {
      const b = document.createElement('button');
      b.textContent = icon; b.title = title; b.setAttribute('aria-label', title); b.dataset.tool = name;
      b.onclick = () => pick(name);
      el.tools.appendChild(b);
    }
    const dark = matchMedia('(prefers-color-scheme: dark)').matches, grid = dark ? '#1f2433' : '#eef0f5';
    chart = LightweightCharts.createChart(el.chart, {autoSize: true,
      layout: {background: {color: dark ? '#131620' : '#ffffff'}, textColor: dark ? '#c9cede' : '#374151'},
      grid: {vertLines: {color: grid}, horzLines: {color: grid}}, timeScale: {rightOffset: 8}, crosshair: {mode: 0}});
    candles = chart.addSeries(LightweightCharts.CandlestickSeries, {upColor: '#26a69a', downColor: '#ef5350', borderVisible: false,
      wickUpColor: '#26a69a', wickDownColor: '#ef5350',
      autoscaleInfoProvider: base => {                 // keep the plan's levels in view, as on TradingView
        const r = base();
        if (r && levels.length) {
          r.priceRange.minValue = Math.min(r.priceRange.minValue, ...levels);
          r.priceRange.maxValue = Math.max(r.priceRange.maxValue, ...levels);
        }
        return r;
      }});
    volume = chart.addSeries(LightweightCharts.HistogramSeries, {priceScaleId: 'vol', priceFormat: {type: 'volume'}, lastValueVisible: false, priceLineVisible: false});
    chart.priceScale('vol').applyOptions({scaleMargins: {top: 0.84, bottom: 0}});
    const ma = color => chart.addSeries(LightweightCharts.LineSeries, {color, lineWidth: 1, lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false});
    ma20 = ma('#f59e0b'); ma150 = ma('#8b5cf6');
    el.svg.addEventListener('pointerdown', down);
    el.svg.addEventListener('pointermove', e => { hover = point(e); });
    el.svg.addEventListener('pointerup', up);
    pick('');
    requestAnimationFrame(frame);
  }

  function pick(name) {
    if (name === 'table') { showTable = !showTable; localStorage.chartTable = showTable ? '1' : '0'; el.box.style.display = showTable ? '' : 'none'; return mark(); }
    if (name === 'clear') { if (drawings.length && confirm('למחוק את כל הציורים של ' + sym + '?')) { drawings = []; save(); } return; }
    tool = name; pending = null;
    el.svg.style.pointerEvents = tool ? 'auto' : 'none';
    mark();
  }
  const mark = () => el.tools.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.tool === 'table' ? showTable : b.dataset.tool === tool));

  // ---------- drawings: a point is a bar (date + offset for the empty space to the right) and a price
  const save = () => localStorage.setItem('draw:' + sym, JSON.stringify(drawings));
  function point(e) {
    const r = el.svg.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const i = Math.round(chart.timeScale().coordinateToLogical(x) ?? 0), j = Math.max(0, Math.min(dates.length - 1, i));
    return {d: dates[j], off: i - j, p: candles.coordinateToPrice(y), x, y};
  }
  const logical = q => { const i = dates.indexOf(q.d); return (i < 0 ? dates.findIndex(d => d > q.d) : i) + q.off; };
  const xy = q => [chart.timeScale().logicalToCoordinate(logical(q)), candles.priceToCoordinate(q.p)];
  function down(e) {
    if (!dates.length) return;
    const q = point(e);
    if (tool === 'erase') return erase(q);
    if (tool === 'hline') return add({k: 'hline', a: q});
    el.svg.setPointerCapture(e.pointerId);
    if (pending) add({k: tool, a: pending, b: q}); else pending = hover = q;
  }
  function up(e) {                       // dragging from the first point to the second also works
    if (!pending) return;
    const q = point(e);
    if (Math.hypot(q.x - pending.x, q.y - pending.y) > 12) add({k: tool, a: pending, b: q});
  }
  function add(d) {
    for (const q of [d.a, d.b]) if (q) { delete q.x; delete q.y; }
    if (d.k !== 'measure') { drawings.push(d); save(); pick(''); }
    else { pending = null; hover = null; drawings = drawings.filter(x => x.k !== 'measure'); drawings.push(d); pick(''); }   // a ruler is not saved
  }
  function erase(q) {
    const near = (x1, y1, x2, y2) => {
      const dx = x2 - x1, dy = y2 - y1, t = Math.max(0, Math.min(1, ((q.x - x1) * dx + (q.y - y1) * dy) / (dx * dx + dy * dy || 1)));
      return Math.hypot(q.x - x1 - t * dx, q.y - y1 - t * dy) < 14;
    };
    const hit = [...drawings].reverse().find(d => {
      const [x1, y1] = xy(d.a);
      if (d.k === 'hline') return Math.abs(q.y - y1) < 14;
      const [x2, y2] = xy(d.b);
      if (d.k === 'trend') return near(x1, y1, x2, y2);
      return q.x >= Math.min(x1, x2) - 10 && q.x <= Math.max(x1, x2) + 10 && q.y >= Math.min(y1, y2) - 10 && q.y <= Math.max(y1, y2) + 10;
    });
    if (hit) { drawings.splice(drawings.indexOf(hit), 1); save(); }
  }
  function shape(d) {
    const [x1, y1] = xy(d.a), col = '#2962ff';
    const line = (a, b, c, e, color = col, dash = '') => `<line x1="${a}" y1="${b}" x2="${c}" y2="${e}" stroke="${color}" stroke-width="2" stroke-dasharray="${dash}"/>`;
    const text = (x, y, s, color = col) => `<text x="${x}" y="${y}" fill="${color}" font-size="12">${s}</text>`;
    if (x1 == null || y1 == null) return '';
    if (d.k === 'hline') return line(0, y1, el.svg.clientWidth, y1) + text(6, y1 - 4, d.a.p.toFixed(2));
    const [x2, y2] = xy(d.b);
    if (x2 == null || y2 == null) return '';
    if (d.k === 'trend') return line(x1, y1, x2, y2);
    const box = (color) => `<rect x="${Math.min(x1, x2)}" y="${Math.min(y1, y2)}" width="${Math.abs(x2 - x1)}" height="${Math.abs(y2 - y1)}" fill="${color}" fill-opacity=".14" stroke="${color}"/>`;
    if (d.k === 'rect') return box(col);
    if (d.k === 'measure') {
      const pc = (d.b.p / d.a.p - 1) * 100, color = pc >= 0 ? '#26a69a' : '#ef5350';
      return box(color) + text(Math.min(x1, x2) + 4, Math.min(y1, y2) - 5,
        `${pc >= 0 ? '+' : ''}${pc.toFixed(2)}% (${(d.b.p - d.a.p).toFixed(2)}), ${logical(d.b) - logical(d.a)} ימים`, color);
    }
    return [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1].map(r => {      // fib: 0 at the second point
      const p = d.b.p + r * (d.a.p - d.b.p), y = candles.priceToCoordinate(p);
      return line(Math.min(x1, x2), y, Math.max(x1, x2), y, col, r === 0 || r === 1 ? '' : '4 3') + text(Math.max(x1, x2) + 4, y + 4, `${r} (${p.toFixed(2)})`);
    }).join('');
  }
  function frame() {                      // redraw after every scroll, zoom or price-scale drag
    requestAnimationFrame(frame);
    if (!el.svg.clientWidth) return;
    el.box.style.right = chart.priceScale('right').width() + 6 + 'px';   // top right, just left of the price axis
    el.svg.style.width = `calc(100% - ${chart.priceScale('right').width()}px)`;
    el.svg.style.height = `calc(100% - ${chart.timeScale().height()}px)`;
    const all = pending && hover ? [...drawings, {k: tool, a: pending, b: hover}] : drawings;
    const html = dates.length ? reportLine() + all.map(shape).join('') : '';
    if (html !== last) el.svg.innerHTML = last = html;
  }

  // ---------- next earnings report
  const dayMonth = d => d.split('-').reverse().slice(0, 2).join('/');
  function weekdaysBetween(a, b) {                 // trading days from a to b (market holidays not counted)
    let n = 0;
    for (const t = new Date(a + 'T12:00:00Z'), end = new Date(b + 'T12:00:00Z'); t < end;) {
      t.setUTCDate(t.getUTCDate() + 1);
      if (t.getUTCDay() % 6) n++;
    }
    return n;
  }
  function reportLine() {
    if (!report) return '';
    const x = chart.timeScale().logicalToCoordinate(report.at);
    if (x == null) return '';
    const h = el.svg.clientHeight, color = report.near ? '#ef5350' : '#d97706';
    return `<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="${color}" stroke-width="2" stroke-dasharray="6 4"/>` +
      `<text x="${x - 5}" y="${h - 8}" fill="${color}" font-size="12" font-weight="700" text-anchor="end">${report.label}</text>`;
  }
  function reportRow(date, when) {                 // the line in the table; no date is not the same as no report
    if (!date || daysTo(date) < 0) return '<span class="warn">תאריך הדוח לא ידוע</span>';
    const n = daysTo(date), in_ = n === 0 ? 'היום' : n === 1 ? 'מחר' : `בעוד ${n} ימים`;
    return n <= 7 ? `<span class="down"><b>⚠ דוח ${in_}, לא נכנסים</b></span>` : `דוח ${dayMonth(date)} · ${in_}`;
  }

  // ---------- data + indicator
  function table(m, date, when) {
    const n = x => x.toFixed(1), col = s => s === 'עמודה מלאה' ? 'up' : s === 'כמעט מלאה' ? 'warn' : '';
    const rows = [`<b>שלב ${m.stage}${m.pullback ? ' (תיקון)' : ''}</b>`, `עמודה ${m.bulls}/${m.bears}`, `<span class="${col(m.status)}">${m.status}</span>`,
      {now: 'כניסה עכשיו', breakout: 'קניית פריצה', wait: 'מחכים לתמיכה'}[m.kind],
      isNaN(m.rr) ? '' : `<span class="${m.worth ? 'up' : 'down'}">יחס 1:${(Math.floor(m.rr * 10 + 1e-6) / 10).toFixed(1)} ${m.worth ? '✓' : '✗'}</span>`,
      isNaN(m.rr) ? '' : `<span class="up">רווח ${n((m.tp1 / m.entry - 1) * 100)}% ביעד 1</span>`,
      isNaN(m.rr) ? '' : `<span class="down">הפסד ${n((1 - m.stop / m.entry) * 100)}% בסטופ</span>`,
      m.turn ? '<span class="up">נר הסתובבות ✓</span>' : '', reportRow(date, when)].filter(Boolean);
    const items = m.items.map((v, i) => `<span class="${v > 0 ? 'up' : v < 0 ? 'down' : ''}">${NAMES[i]} ${v > 0 ? '▲' : v < 0 ? '▼' : '–'}</span>`);
    return `<div>${rows.map(r => `<div>${r}</div>`).join('')}</div><div>${items.map(r => `<div>${r}</div>`).join('')}</div>`;
  }

  async function show(root, symbol, version, [date, when] = []) {
    if (!chart) build(root);
    const key = symbol + '|' + version + '|' + (date || '');
    if (key === shown) return;
    shown = key; sym = symbol; pending = null; dates = []; levels = []; report = null;
    el.msg.textContent = 'טוען...'; el.box.innerHTML = '';
    lines.forEach(x => candles.removePriceLine(x)); lines = [];
    for (const s of [candles, volume, ma20, ma150]) s.setData([]);
    let d;
    try {
      const r = await fetch(`${BARS}${encodeURIComponent(symbol)}.json?v=${encodeURIComponent(version)}`);
      if (!r.ok) throw new Error(r.status);
      d = await r.json();
    } catch (e) {
      if (key !== shown) return;
      shown = '';
      el.msg.textContent = `אין נתוני נרות ל-${symbol} (רק מניות שבסריקה). אפשר לראות אותה בגרף "TradingView".`;
      return;
    }
    if (key !== shown) return;
    el.msg.textContent = '';
    dates = d.t;
    try { drawings = JSON.parse(localStorage.getItem('draw:' + symbol)) || []; } catch (e) { drawings = []; }
    candles.setData(d.t.map((t, i) => ({time: t, open: d.o[i], high: d.h[i], low: d.l[i], close: d.c[i]})));
    volume.setData(d.t.map((t, i) => ({time: t, value: d.v[i], color: d.c[i] >= d.o[i] ? 'rgba(38,166,154,.4)' : 'rgba(239,83,80,.4)'})));
    const ahead = date && daysTo(date) >= 0;
    if (ahead) report = {at: dates.length - 1 + weekdaysBetween(dates[dates.length - 1], date), near: daysTo(date) <= 7,
      label: 'דוח ' + dayMonth(date)};
    const m = micha20(d);
    if (m) {
      const series = x => d.t.map((t, i) => isNaN(x[i]) ? {time: t} : {time: t, value: x[i]});
      ma20.setData(series(m.sma20)); ma150.setData(series(m.sma150));
      for (const [price, color, title] of [[m.entry, '#787b86', m.kind === 'breakout' ? 'כניסה (פריצה)' : 'כניסה'], [m.stop, '#ef5350', 'סטופ'],
        [m.tp1, '#26a69a', 'יעד 1'], [m.tp2, '#00897b', 'יעד 2'], [m.support, '#2962ff', 'תמיכה']]) {
        if (isNaN(price)) continue;
        levels.push(price);
        lines.push(candles.createPriceLine({price, color, title, lineWidth: 2, lineStyle: 0, axisLabelVisible: true}));
      }
      el.box.innerHTML = table(m, date, when);
      el.box.style.display = showTable ? '' : 'none';
    } else el.msg.textContent = 'אין מספיק היסטוריה לאינדיקטור';
    const span = root.clientWidth < 600 ? 73 : 138;         // candles plus the empty space on the right
    const to = report && report.at - dates.length <= 45 ? Math.max(dates.length + 8, report.at + 4) : dates.length + 8;
    chart.timeScale().setVisibleLogicalRange({from: to - span, to});
    candles.priceScale().applyOptions({autoScale: true});
  }
  return {show};
})();
