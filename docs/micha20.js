// "Micha 20 - auto" for the app's own chart: a line-by-line port of pine/micha_auto.pine.
// Input: daily closed bars {t:[date], o, h, l, c, v}.  Output: the indicator's state on the last bar.
// Keep the two files in step.  The Pine "freeze plan on date" input is not ported.
(function (root) {
  const sma = (x, n) => x.map((_, i) => {
    if (i < n - 1) return NaN;
    let s = 0; for (let j = i - n + 1; j <= i; j++) s += x[j];
    return s / n;
  });

  function micha20({o, h, l, c, v}) {
    const n = c.length, t = n - 1;
    if (n < 140) return null;
    const max = (x, k, end = t) => Math.max(...x.slice(Math.max(0, end - k + 1), end + 1));
    const min = (x, k, end = t) => Math.min(...x.slice(Math.max(0, end - k + 1), end + 1));

    // ta.atr(14): Wilder's average of the true range
    let atr = 0;
    for (let i = 0; i < n; i++) {
      const tr = i ? Math.max(h[i] - l[i], Math.abs(h[i] - c[i - 1]), Math.abs(l[i] - c[i - 1])) : h[i] - l[i];
      if (i < 14) atr += tr / 14; else atr = (atr * 13 + tr) / 14;
    }
    const a = atr;
    const tp = c.map((_, i) => (h[i] + l[i] + c[i]) / 3), tpm = sma(tp, 14);
    const cci = tp.map((x, i) => {
      if (i < 13) return NaN;
      let d = 0; for (let j = i - 13; j <= i; j++) d += Math.abs(tp[j] - tpm[i]);
      return (x - tpm[i]) / (0.015 * d / 14);
    });
    const sma20 = sma(c, 20), ma50 = sma(c, 50), ma100 = sma(c, 100), ma150 = sma(c, 150), ma200 = sma(c, 200), vol5 = sma(v, 5);

    // candle shapes
    const bar = i => {
      const rng = h[i] - l[i], body = Math.abs(c[i] - o[i]);
      return {rng, body, up: h[i] - Math.max(o[i], c[i]), lo: Math.min(o[i], c[i]) - l[i], white: c[i] > o[i], black: c[i] < o[i]};
    };
    const k = bar(t), p = bar(t - 1);
    const move = c[t - 1] - c[t - 11], rose = move > 0, fell = move < 0;
    const downTail = k.body > 0 && k.lo >= 2 * k.body && k.up <= 0.1 * k.rng;
    const upTail = k.body > 0 && k.up >= 2 * k.body && k.lo <= 0.1 * k.rng;
    const big = k.body >= 0.6 * a;
    // big[1] in Pine: yesterday's body against yesterday's ATR
    let atrPrev = 0;
    for (let i = 0; i < t; i++) {
      const tr = i ? Math.max(h[i] - l[i], Math.abs(h[i] - c[i - 1]), Math.abs(l[i] - c[i - 1])) : h[i] - l[i];
      if (i < 14) atrPrev += tr / 14; else atrPrev = (atrPrev * 13 + tr) / 14;
    }
    const bigPrev = p.body >= 0.6 * atrPrev;
    const topP = Math.max(o[t - 1], c[t - 1]), botP = Math.min(o[t - 1], c[t - 1]);
    const bullEng = p.black && k.white && big && o[t] <= c[t - 1] && c[t] >= o[t - 1] && k.body > p.body;
    const bearEng = p.white && k.black && big && o[t] >= c[t - 1] && c[t] <= o[t - 1] && k.body > p.body;
    const piercing = bigPrev && p.black && k.white && o[t] < c[t - 1] && c[t - 1] < c[t] && c[t] < o[t - 1];
    const darkCloud = bigPrev && p.white && k.black && o[t] > c[t - 1] && o[t - 1] < c[t] && c[t] < c[t - 1];
    const expUp = (downTail && fell) || (upTail && fell) || bullEng || piercing;
    const expDown = (upTail && rose) || bearEng || darkCloud;

    const lastVol = red => {
      for (let j = 1; j <= 10; j++) if (red ? c[t - j] < o[t - j] : c[t - j] > o[t - j]) return v[t - j];
      return NaN;
    };
    const avg10 = sma(v, 10)[t - 1];
    const lastRed = lastVol(true), lastGreen = lastVol(false);
    const buyVol = v[t] > (isNaN(lastRed) ? avg10 : lastRed), sellVol = v[t] > (isNaN(lastGreen) ? avg10 : lastGreen);
    const buyC = k.white && k.rng > 0 && c[t] - l[t] >= 0.5 * k.rng && buyVol;
    const sellC = k.black && k.rng > 0 && h[t] - c[t] >= 0.5 * k.rng && sellVol;

    // the seven items
    const candleV = (expUp || buyC) && !expDown && !sellC ? 1 : (expDown || sellC) && !expUp && !buyC ? -1 : 0;
    const trendV = c[t] > c[t - 20] && c[t] > c[t - 5] ? 1 : c[t] < c[t - 20] && c[t] < c[t - 5] ? -1 : 0;
    const falling = vol5[t] < vol5[t - 5];
    const volV = c[t] - c[t - 5] < 0 ? (falling ? 1 : -1) : (falling ? -1 : 1);
    const dist = (c[t] - sma20[t]) / a;
    const smaV = dist <= -1 ? 1 : dist >= 1 ? -1 : 0;
    const cciItem = min(cci, 5) < -100 && cci[t] > cci[t - 1] ? 1 : max(cci, 5) > 100 && cci[t] < cci[t - 1] ? -1 : 0;

    const top = max(h, 252), bottom = min(l, 252);
    let hiAt = t, loAt = t;
    for (let i = t; i >= Math.max(0, t - 251); i--) { if (h[i] > h[hiAt]) hiAt = i; if (l[i] < l[loAt]) loAt = i; }
    const fibs = [0.382, 0.5, 0.618].map(r => hiAt > loAt ? top - r * (top - bottom) : bottom + r * (top - bottom));
    const low20 = min(l, 20), low60 = min(l, 60), high20 = max(h, 20), high60 = max(h, 60);

    // open gaps of the last 60 bars
    const gapsAbove = [];
    let hasAbove = false, hasBelow = false, runMinL = l[t], runMaxH = h[t];
    for (let j = 0; j <= 59; j++) {
      const i = t - j;
      runMinL = Math.min(runMinL, l[i]); runMaxH = Math.max(runMaxH, h[i]);
      if (l[i] > h[i - 1] && runMinL > h[i - 1]) hasBelow = true;
      if (h[i] < l[i - 1] && runMaxH < l[i - 1]) { hasAbove = true; gapsAbove.push(runMaxH); }
    }
    // unbroken swing highs / lows of the last 120 bars, k = 3
    const res = [], sup = [];
    let runMaxC = c[t], runMinC = c[t];
    for (let j = 1; j <= 120 && t - j - 3 >= 0; j++) {
      const i = t - j;
      if (j >= 3) {
        const isHigh = h[i] >= Math.max(h[i - 1], h[i - 2], h[i - 3]) && h[i] >= Math.max(h[i + 1], h[i + 2], h[i + 3]);
        const isLow = l[i] <= Math.min(l[i - 1], l[i - 2], l[i - 3]) && l[i] <= Math.min(l[i + 1], l[i + 2], l[i + 3]);
        if (isHigh && h[i] > c[t] && runMaxC <= h[i]) res.push(h[i]);
        if (isLow && l[i] < c[t] && runMinC >= l[i]) sup.push(l[i]);
      }
      runMaxC = Math.max(runMaxC, c[i]); runMinC = Math.min(runMinC, c[i]);
    }
    const below = (xs, ref) => xs.reduce((b, x) => !isNaN(x) && x < ref && (isNaN(b) || x > b) ? x : b, NaN);
    const above = (xs, ref) => xs.reduce((b, x) => !isNaN(x) && x > ref && (isNaN(b) || x < b) ? x : b, NaN);
    const close = c[t];
    const resN = above(res, close), supN = below(sup, close + 1e-9);
    const supAll = below([...sup, ...fibs.filter(f => f < close)], close + 1e-9);
    const resAll = above([...res, ...fibs.filter(f => f > close)], close);
    const low2 = Math.min(l[t], l[t - 1]), high2 = Math.max(h[t], h[t - 1]);
    const lvl = !isNaN(supAll) && low2 <= supAll + 0.5 * a ? 1 : !isNaN(resAll) && high2 >= resAll - 0.5 * a ? -1 : 0;
    const gapV = hasAbove && !hasBelow ? 1 : hasBelow && !hasAbove ? -1 : 0;

    const items = [candleV, trendV, volV, smaV, gapV, lvl, cciItem];
    const bulls = items.filter(x => x === 1).length, bears = items.filter(x => x === -1).length;
    // the column
    const ok = bears === 0 && lvl === 1 && cciItem === 1 && bulls >= 5;
    let longCol = false, planStop = NaN;
    if (lvl === 1 && !isNaN(supN)) {
      planStop = supN - 0.1 * a;
      const ups = [...res, ...gapsAbove].filter(x => x > close);
      if (ups.length && close > planStop) longCol = ok && (Math.min(...ups) - close) / (close - planStop) >= 1;
    }
    const status = longCol ? 'עמודה מלאה' : bulls >= 4 && bears === 0 ? 'כמעט מלאה' : 'אין עמודה';
    // the action
    let kind = '', entry = NaN, stopS = NaN;
    if (longCol) { kind = 'now'; entry = close; stopS = planStop; }
    else if (trendV === 1 && !isNaN(resN) && (resN - close) / close > 0 && (resN - close) / close <= 0.03 && bears <= 1) {
      kind = 'breakout'; entry = resN + 0.1 * a; stopS = resN - 0.1 * a;
    }
    // the plan
    const support = below([supN, low20, low60, ...fibs], close + 1e-9);
    if (kind === '') { kind = 'wait'; entry = support + 0.1 * a; stopS = support - 0.1 * a; }
    let tp1 = NaN, tp2 = NaN, stop = NaN, rr = NaN, worth = false;
    const cand = [...gapsAbove, resN, high20, high60, ...fibs].filter(x => !isNaN(x) && x > entry + 0.5 * a).sort((x, y) => x - y);
    const tg = [];
    for (const x of cand) if (!tg.length || x - tg[tg.length - 1] > 0.5 * a) tg.push(x);
    if (tg.length && stopS < entry) {
      tp1 = tg[0]; tp2 = tg.length > 1 ? tg[1] : NaN;
      const gain = tp1 / entry - 1, sp = Math.min(Math.max(gain / 2, 0.02), 0.05);
      stop = entry * (1 - sp); rr = gain / sp; worth = rr >= 2 - 1e-9;
    }
    // the stage
    const maxLong = Math.max(...[ma50[t], ma100[t], ma150[t], ma200[t]].map(x => isNaN(x) ? 0 : x));
    const newLow = min(l, 10) <= low60;
    const stage = close > maxLong && ma150[t] > ma150[t - 20] && ma50[t] > ma50[t - 20] ? 4 : close > ma50[t] || close > ma150[t] ? 3 : newLow ? 1 : 2;
    const turn = lvl === 1 && !isNaN(supN) && l[t] <= supN + 0.5 * a && close > o[t] && close > c[t - 1] && close >= l[t] + 0.66 * k.rng;

    return {stage, pullback: stage === 4 && close < sma20[t], bulls, bears, status, kind, entry, stop, tp1, tp2, support, rr, worth, turn,
      items, sma20, sma150: ma150};
  }

  if (typeof module !== 'undefined') module.exports = micha20; else root.micha20 = micha20;
})(this);
