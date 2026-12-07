const csvInput = document.getElementById("csvInput");
const sampleBtn = document.getElementById("sampleBtn");

function parsePort(val) {
  if (val === undefined || val === null) return -1;
  const s = String(val).trim();
  if (!s || s.toLowerCase() === "nan" || s.toLowerCase() === "none") return -1;
  try {
    if (s.toLowerCase().startsWith("0x")) return parseInt(s, 16);
    const n = Number(s);
    return Number.isFinite(n) ? Math.trunc(n) : -1;
  } catch {
    return -1;
  }
}

function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const parts = lines[i].split(",");
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = (parts[idx] ?? "").trim();
    });
    rows.push(obj);
  }
  return rows;
}

function preprocessRows(rawRows) {
  const eps = 1e-6;
  const cleaned = [];

  for (const r of rawRows) {
    const labelRaw = String(r.Label || "").toLowerCase();
    if (!labelRaw || labelRaw.includes("background")) continue;
    const isBotnet = labelRaw.includes("botnet") ? 1 : 0;

    const dur = Number(r.Dur);
    const totPkts = Number(r.TotPkts);
    const totBytes = Number(r.TotBytes);
    const srcBytes = Number(r.SrcBytes);
    if (![dur, totPkts, totBytes, srcBytes].every(Number.isFinite)) continue;
    if (dur < 0 || totPkts <= 0 || totBytes < 0) continue;

    const dport = parsePort(r.Dport);
    const bytesPerPkt = totBytes / totPkts;
    const pktsPerSec = totPkts / (dur + eps);
    const bytesPerSec = totBytes / (dur + eps);
    const srcByteRatio = totBytes > 0 ? srcBytes / totBytes : 0;
    const proto = String(r.Proto || "unknown").toLowerCase();
    const isTcp = proto === "tcp" ? 1 : 0;
    const isWellKnown = dport >= 0 && dport <= 1023 ? 1 : 0;

    cleaned.push({
      proto,
      dport,
      dur,
      totPkts,
      totBytes,
      bytesPerPkt,
      pktsPerSec,
      bytesPerSec,
      srcByteRatio,
      isTcp,
      isWellKnown,
      features: [bytesPerPkt, pktsPerSec, bytesPerSec, srcByteRatio, dur, totPkts, isTcp, isWellKnown],
      y: isBotnet,
    });
  }
  return cleaned;
}

function fitStump(X, y, indices, featureIdx) {
  let bestThresh = 0;
  let bestGini = Infinity;
  let bestLeftLabel = 0;
  let bestRightLabel = 0;

  const vals = indices.map((i) => X[i][featureIdx]).sort((a, b) => a - b);
  const candidates = [];
  for (let i = 0; i < vals.length - 1; i += Math.max(1, Math.floor(vals.length / 12))) {
    candidates.push((vals[i] + vals[i + 1]) / 2);
  }
  if (candidates.length === 0) candidates.push(vals[0] ?? 0);

  for (const t of candidates) {
    const left = [];
    const right = [];
    for (const idx of indices) {
      if (X[idx][featureIdx] <= t) left.push(y[idx]);
      else right.push(y[idx]);
    }
    if (!left.length || !right.length) continue;

    const pL = left.reduce((a, b) => a + b, 0) / left.length;
    const pR = right.reduce((a, b) => a + b, 0) / right.length;
    const giniL = 1 - pL * pL - (1 - pL) * (1 - pL);
    const giniR = 1 - pR * pR - (1 - pR) * (1 - pR);
    const weightedGini = (left.length * giniL + right.length * giniR) / indices.length;

    if (weightedGini < bestGini) {
      bestGini = weightedGini;
      bestThresh = t;
      bestLeftLabel = pL >= 0.5 ? 1 : 0;
      bestRightLabel = pR >= 0.5 ? 1 : 0;
    }
  }

  return { featureIdx, threshold: bestThresh, leftLabel: bestLeftLabel, rightLabel: bestRightLabel };
}

function predictStump(stump, x) {
  return x[stump.featureIdx] <= stump.threshold ? stump.leftLabel : stump.rightLabel;
}

function trainForest(X, y, nTrees = 25) {
  const numFeatures = X[0].length;
  const trees = [];
  for (let t = 0; t < nTrees; t++) {
    const boot = [];
    for (let i = 0; i < X.length; i++) {
      boot.push(Math.floor(Math.random() * X.length));
    }
    const fIdx = Math.floor(Math.random() * numFeatures);
    trees.push(fitStump(X, y, boot, fIdx));
  }
  return trees;
}

function predictForest(trees, x) {
  let votes = 0;
  for (const tree of trees) votes += predictStump(tree, x);
  return votes >= trees.length / 2 ? 1 : 0;
}

function computeMetrics(yTrue, yPred) {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 1 && yPred[i] === 1) tp++;
    else if (yTrue[i] === 0 && yPred[i] === 0) tn++;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
    else fn++;
  }
  const total = yTrue.length || 1;
  const acc = (tp + tn) / total;
  const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
  const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
  return { acc, prec, rec, f1, tp, tn, fp, fn };
}

function renderDashboard(rawCount, items) {
  document.getElementById("kpiRaw").textContent = rawCount.toLocaleString();
  document.getElementById("kpiClean").textContent = items.length.toLocaleString();

  if (items.length < 10) return;

  const splitIdx = Math.floor(items.length * 0.7);
  const train = items.slice(0, splitIdx);
  const test = items.slice(splitIdx);

  const XTrain = train.map((d) => d.features);
  const yTrain = train.map((d) => d.y);
  const XTest = test.map((d) => d.features);
  const yTest = test.map((d) => d.y);

  const baselineStump = fitStump(XTrain, yTrain, yTrain.map((_, i) => i), 0);
  const forest = trainForest(XTrain, yTrain, 25);

  const dtPred = XTest.map((x) => predictStump(baselineStump, x));
  const rfPred = XTest.map((x) => predictForest(forest, x));

  const dtM = computeMetrics(yTest, dtPred);
  const rfM = computeMetrics(yTest, rfPred);

  document.getElementById("kpiAcc").textContent = `${(rfM.acc * 100).toFixed(2)}%`;
  document.getElementById("kpiF1").textContent = `${(rfM.f1 * 100).toFixed(2)}%`;

  const fmt = (n) => (n * 100).toFixed(2) + "%";
  document.getElementById("metricsBody").innerHTML = `
    <tr>
      <td><strong>Random Forest (Ensemble)</strong></td>
      <td>${fmt(rfM.acc)}</td><td>${fmt(rfM.prec)}</td><td>${fmt(rfM.rec)}</td><td>${fmt(rfM.f1)}</td>
      <td>${rfM.tn}</td><td>${rfM.fp}</td><td>${rfM.fn}</td><td>${rfM.tp}</td>
    </tr>
    <tr>
      <td>Decision Tree Baseline</td>
      <td>${fmt(dtM.acc)}</td><td>${fmt(dtM.prec)}</td><td>${fmt(dtM.rec)}</td><td>${fmt(dtM.f1)}</td>
      <td>${dtM.tn}</td><td>${dtM.fp}</td><td>${dtM.fn}</td><td>${dtM.tp}</td>
    </tr>
  `;

  const botItems = items.filter((d) => d.y === 1);
  const normItems = items.filter((d) => d.y === 0);
  const avg = (arr, key) => (arr.length ? arr.reduce((s, r) => s + r[key], 0) / arr.length : 0);

  const signals = [
    { name: "Avg Bytes/Pkt", bot: avg(botItems, "bytesPerPkt"), norm: avg(normItems, "bytesPerPkt") },
    { name: "Avg Pkts/Sec", bot: avg(botItems, "pktsPerSec"), norm: avg(normItems, "pktsPerSec") },
    { name: "SrcByteRatio", bot: avg(botItems, "srcByteRatio") * 100, norm: avg(normItems, "srcByteRatio") * 100 },
  ];

  const barsEl = document.getElementById("featureBars");
  barsEl.innerHTML = signals
    .map((s) => {
      const maxVal = Math.max(s.bot, s.norm, 1);
      return `
        <div class="bar-row">
          <span>${s.name}</span>
          <div>
            <div class="bar-track" style="margin-bottom:4px"><div class="bar-fill bot" style="width:${(s.bot / maxVal) * 100}%"></div></div>
            <div class="bar-track"><div class="bar-fill" style="width:${(s.norm / maxVal) * 100}%"></div></div>
          </div>
          <span>B:${s.bot.toFixed(1)}<br/>N:${s.norm.toFixed(1)}</span>
        </div>
      `;
    })
    .join("");

  document.getElementById("predBody").innerHTML = test
    .slice(0, 20)
    .map((row, idx) => `
      <tr>
        <td>${row.proto}</td>
        <td>${row.dport}</td>
        <td>${row.bytesPerPkt.toFixed(1)}</td>
        <td>${row.pktsPerSec.toFixed(1)}</td>
        <td>${row.y === 1 ? "Botnet" : "Normal"}</td>
        <td>${rfPred[idx] === 1 ? "Botnet" : "Normal"}</td>
      </tr>
    `)
    .join("");
}

function generateSampleCSV() {
  const lines = ["StartTime,Dur,Proto,SrcAddr,Sport,Dir,DstAddr,Dport,State,sTos,dTos,TotPkts,TotBytes,SrcBytes,Label"];
  for (let i = 0; i < 300; i++) {
    const isBot = i % 3 === 0;
    const dur = isBot ? (Math.random() * 0.5).toFixed(4) : (Math.random() * 12).toFixed(4);
    const proto = isBot ? "tcp" : i % 2 === 0 ? "tcp" : "udp";
    const dport = isBot ? (i % 2 === 0 ? "6667" : "0x0303") : "443";
    const totPkts = isBot ? Math.floor(1 + Math.random() * 6) : Math.floor(5 + Math.random() * 80);
    const totBytes = isBot ? totPkts * Math.floor(40 + Math.random() * 80) : totPkts * Math.floor(200 + Math.random() * 1100);
    const srcBytes = Math.floor(totBytes * (isBot ? 0.85 : 0.45));
    const label = isBot ? "flow=Botnet-Neris" : i % 7 === 0 ? "flow=Background" : "flow=Normal";
    lines.push(`2011/08/10 10:00:00,${dur},${proto},147.32.84.165,1024,  ->,198.51.100.10,${dport},CON,0,0,${totPkts},${totBytes},${srcBytes},${label}`);
  }
  return lines.join("\n");
}

csvInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const text = await file.text();
  const raw = parseCSV(text);
  renderDashboard(raw.length, preprocessRows(raw));
});

sampleBtn.addEventListener("click", () => {
  const text = generateSampleCSV();
  const raw = parseCSV(text);
  renderDashboard(raw.length, preprocessRows(raw));
});

sampleBtn.click();
