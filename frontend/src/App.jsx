import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, AlertTriangle, ArrowRight, BellRing, Bot, CheckCircle2, Database,
  GitBranch, HeartPulse, Layers, Loader2, Play, RotateCcw, ShieldCheck,
  Sparkles, TrendingUp, Zap,
} from "lucide-react";
import { scoreCustomer } from "./scorer.js";

const DEFAULTS = {
  age: 35, gender: "Female", tenure_months: 12, monthly_spend: 95, total_spend: 1140,
  support_tickets: 4, contract_type: "Month-to-month", payment_method: "Credit card",
  internet_service: "Fiber optic", num_products: 2, late_payments: 2, distance_km: 30,
  satisfaction_score: 2, monthly_income: 4500, family_members: 2,
};

const RISK_STYLE = {
  Low: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  Medium: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  High: "bg-red-500/15 text-red-300 border-red-500/40",
};

function Slider({ label, k, min, max, step = 1, suffix = "", vals, set }) {
  return (
    <label className="block">
      <span className="mb-1 flex justify-between text-xs text-zinc-400">
        <span>{label}</span><span className="font-mono text-zinc-200">{vals[k]}{suffix}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={vals[k]}
        onChange={(e) => set({ ...vals, [k]: Number(e.target.value) })} className="w-full" />
    </label>
  );
}

function Select({ label, k, options, vals, set }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs text-zinc-400">{label}</span>
      <select value={vals[k]} onChange={(e) => set({ ...vals, [k]: e.target.value })}
        className="w-full rounded-lg border border-line bg-[#1b1b1e] px-2.5 py-2 text-sm outline-none focus:border-sky-500">
        {options.map(o => <option key={o}>{o}</option>)}
      </select>
    </label>
  );
}

function Gauge({ p, risk }) {
  const angle = -90 + p * 180;
  const color = risk === "High" ? "#f87171" : risk === "Medium" ? "#fbbf24" : "#34d399";
  return (
    <div className="relative mx-auto h-44 w-64">
      <svg viewBox="0 0 200 110" className="w-full">
        <path d="M10 100 A90 90 0 0 1 190 100" fill="none" stroke="#26262b" strokeWidth="14" strokeLinecap="round" />
        <path d="M10 100 A90 90 0 0 1 190 100" fill="none" stroke={color} strokeWidth="14" strokeLinecap="round"
          strokeDasharray={`${p * 283} 283`} style={{ transition: "stroke-dasharray .6s ease, stroke .3s" }} />
        <g transform={`rotate(${angle} 100 100)`} style={{ transition: "transform .6s ease" }}>
          <line x1="100" y1="100" x2="100" y2="30" stroke="#e7e7ea" strokeWidth="3" strokeLinecap="round" />
        </g>
        <circle cx="100" cy="100" r="6" fill="#e7e7ea" />
      </svg>
      <div className="absolute inset-x-0 bottom-0 text-center">
        <div className="text-3xl font-bold tabular-nums">{(p * 100).toFixed(1)}%</div>
        <div className="text-xs text-zinc-500">churn probability</div>
      </div>
    </div>
  );
}

/* ---------------- Drift simulator ---------------- */
const PIPELINE = [
  { icon: AlertTriangle, label: "Drift detected", sub: "PSI > 0.20 on spend / tickets" },
  { icon: BellRing, label: "Webhook fired", sub: "repository_dispatch → GitHub Actions" },
  { icon: ShieldCheck, label: "Pytest gate", sub: "Schema, ranges & quality checks" },
  { icon: Bot, label: "Retraining", sub: "XGBoost on latest data, MLflow logged" },
  { icon: CheckCircle2, label: "Model promoted", sub: "Only if ROC-AUC beats Production" },
];

function DriftSimulator() {
  const [series, setSeries] = useState(() =>
    Array.from({ length: 24 }, (_, i) => ({ t: i, psi: 0.04 + Math.random() * 0.07, w: 0.05 + Math.random() * 0.1 })));
  const [step, setStep] = useState(-1); // -1 idle, 0..4 pipeline, 5 done
  const [running, setRunning] = useState(false);
  const timers = useRef([]);

  const simulate = () => {
    timers.current.forEach(clearTimeout); timers.current = [];
    setRunning(true); setStep(-1);
    // Ramp drift over ~2.4s
    let count = 0;
    const iv = setInterval(() => {
      count++;
      setSeries(s => {
        const last = s[s.length - 1];
        const psi = Math.min(0.62, last.psi + 0.045 + Math.random() * 0.04);
        const w = Math.min(0.9, last.w + 0.06 + Math.random() * 0.05);
        return [...s.slice(-35), { t: last.t + 1, psi, w }];
      });
      if (count >= 12) {
        clearInterval(iv);
        PIPELINE.forEach((_, i) => {
          timers.current.push(setTimeout(() => setStep(i), 500 + i * 1100));
        });
        timers.current.push(setTimeout(() => { setStep(5); setRunning(false); }, 500 + PIPELINE.length * 1100 + 400));
      }
      timers.current.push({}); // no-op keep
    }, 200);
    timers.current.push(iv);
  };

  const reset = () => {
    timers.current.forEach(t => { clearTimeout(t); clearInterval(t); });
    setRunning(false); setStep(-1);
    setSeries(Array.from({ length: 24 }, (_, i) => ({ t: i, psi: 0.04 + Math.random() * 0.07, w: 0.05 + Math.random() * 0.1 })));
  };
  useEffect(() => () => timers.current.forEach(t => { clearTimeout(t); clearInterval(t); }), []);

  const maxPsi = Math.max(...series.map(d => d.psi));
  const drifted = maxPsi > 0.2;
  const W = 640, H = 150, maxV = 0.7;
  const pts = (key) => series.map((d, i) => `${(i / (series.length - 1)) * W},${H - (d[key] / maxV) * H}`).join(" ");
  const threshY = H - (0.2 / maxV) * H;

  return (
    <section className="rounded-2xl border border-line bg-panel p-5 sm:p-7">
      <div className="mb-1 flex flex-wrap items-center justify-between gap-3">
        <h2 className="flex items-center gap-2 text-lg font-semibold"><Activity className="text-sky-400" size={20} /> Drift &amp; Self-Healing Simulator</h2>
        <span className={`rounded-full border px-3 py-1 text-xs font-semibold ${drifted ? "border-red-500/40 bg-red-500/15 text-red-300" : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"}`}>
          {drifted ? `⚠ DRIFT — max PSI ${maxPsi.toFixed(2)} > 0.20` : `Stable — max PSI ${maxPsi.toFixed(2)}`}
        </span>
      </div>
      <p className="mb-4 text-sm text-zinc-400">Evidently compares logged production traffic against the training reference (PSI + Wasserstein). Push the button to inject a pricing shock + support surge, exactly like <code className="text-sky-300">monitoring/simulate_drift.py</code>.</p>

      <svg viewBox={`0 0 ${W} ${H}`} className="mb-1 w-full" preserveAspectRatio="none" style={{ height: 150 }}>
        <line x1="0" y1={threshY} x2={W} y2={threshY} stroke="#f87171" strokeDasharray="6 5" strokeWidth="1.5" />
        <polyline points={pts("psi")} fill="none" stroke="#38bdf8" strokeWidth="2.5" />
        <polyline points={pts("w")} fill="none" stroke="#a78bfa" strokeWidth="2" opacity="0.8" />
      </svg>
      <div className="mb-5 flex gap-4 text-xs text-zinc-500">
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-sky-400" />PSI (monthly spend)</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-violet-400" />Wasserstein distance</span>
        <span className="text-red-400">-- threshold 0.20</span>
      </div>

      <div className="mb-5 flex flex-wrap gap-2">
        <button onClick={simulate} disabled={running}
          className="flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2.5 text-sm font-semibold text-black transition hover:bg-sky-400 disabled:opacity-40">
          {running ? <Loader2 size={16} className="animate-spin" /> : <Zap size={16} />} Simulate Data Drift
        </button>
        <button onClick={reset} className="flex items-center gap-2 rounded-xl border border-line bg-[#1b1b1e] px-4 py-2.5 text-sm hover:bg-[#222226]">
          <RotateCcw size={15} /> Reset
        </button>
      </div>

      <div className="grid gap-2 sm:grid-cols-5">
        {PIPELINE.map((s, i) => {
          const state = step === -1 ? "idle" : i < step || step === 5 ? "done" : i === step ? "active" : "idle";
          const Icon = s.icon;
          return (
            <div key={s.label} className={`rounded-xl border p-3 transition-all duration-500 ${
              state === "active" ? "pulse-ring border-sky-500/60 bg-sky-500/10 opacity-100" :
              state === "done" ? "border-emerald-500/40 bg-emerald-500/5 opacity-100" : "border-line bg-[#101012] opacity-45"}`}>
              <Icon size={18} className={state === "done" ? "text-emerald-400" : state === "active" ? "text-sky-300" : "text-zinc-500"} />
              <div className="mt-1.5 text-xs font-semibold">{s.label}</div>
              <div className="text-[11px] leading-snug text-zinc-500">{s.sub}</div>
              {state === "active" && <div className="mt-1 text-[11px] text-sky-300">running…</div>}
              {state === "done" && <div className="mt-1 text-[11px] text-emerald-400">done ✓</div>}
            </div>
          );
        })}
      </div>
      {step === 5 && (
        <p className="fade-up mt-4 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-sm text-emerald-200">
          ✓ Self-healed: a retrained candidate beat Production on ROC-AUC and was promoted via the MLflow registry. No human paged.
        </p>
      )}
    </section>
  );
}

/* ---------------- Architecture ---------------- */
const STAGES = [
  { icon: Database, day: "Day 0 — Build", title: "Data + validation gates", body: "Synthetic telecom churn data is versioned with DVC. Pytest enforces schema, null thresholds and value ranges before any training is allowed to start.", tags: ["DVC", "Pytest", "Pandas"] },
  { icon: Layers, day: "Day 1 — Train & serve", title: "XGBoost + MLflow + FastAPI", body: "XGBoost is trained with MLflow logging (params, ROC-AUC, F1, PR curve). A promotion gate only replaces Production if the candidate wins. FastAPI serves it behind Pydantic validation and logs every prediction.", tags: ["XGBoost", "MLflow", "FastAPI", "Docker"] },
  { icon: HeartPulse, day: "Day 2 — Monitor & heal", title: "Evidently drift → auto-retrain", body: "PSI/Wasserstein compare production traffic to the training reference. Breaching 0.20 fires a GitHub repository_dispatch webhook; Actions retrains, re-validates and promotes — the loop closes itself.", tags: ["Evidently AI", "PSI", "GitHub Actions CT"] },
];

export default function App() {
  const [vals, setVals] = useState(DEFAULTS);
  const [result, setResult] = useState(() => scoreCustomer(DEFAULTS));
  const [source, setSource] = useState("demo engine (client-side)");

  const live = useMemo(() => scoreCustomer(vals), [vals]);

  useEffect(() => { setResult(live); }, [live]);

  const predict = async () => {
    setSource("demo engine (client-side)");
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 2500);
      const api = import.meta.env.VITE_API_URL;
      if (!api) return;
      const r = await fetch(`${api}/predict`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(vals), signal: ctrl.signal,
      });
      clearTimeout(t);
      if (r.ok) {
        const j = await r.json();
        setResult({ probability: j.churn_probability, risk: j.risk_level,
                    factors: (j.key_factors || []).map(f => ({ name: f.factor, impact: f.impact, pts: 0, why: "" })) });
        setSource("FastAPI backend");
      }
    } catch { /* backend asleep — demo engine already shown */ }
  };

  return (
    <div className="mx-auto max-w-6xl px-4 pb-20 sm:px-6">
      {/* Header */}
      <header className="flex items-center justify-between py-5">
        <div className="flex items-center gap-2.5">
          <span className="grid h-9 w-9 place-items-center rounded-xl bg-sky-500 text-black"><Activity size={20} /></span>
          <span className="text-lg font-bold tracking-tight">Drift<span className="text-sky-400">Zero</span></span>
        </div>
        <nav className="hidden gap-6 text-sm text-zinc-400 sm:flex">
          <a href="#predictor" className="hover:text-white">Live Predictor</a>
          <a href="#drift" className="hover:text-white">Drift Simulator</a>
          <a href="#architecture" className="hover:text-white">Architecture</a>
          <a href="https://github.com/mahasubramanyam/DriftZero" target="_blank" rel="noreferrer" className="flex items-center gap-1 hover:text-white"><GitBranch size={15} /> GitHub</a>
        </nav>
      </header>

      {/* Hero */}
      <section className="fade-up pb-10 pt-6 text-center">
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-xs text-sky-300">
          <Sparkles size={13} /> Self-healing MLOps · Day 0 → Day 1 → Day 2
        </div>
        <h1 className="mx-auto max-w-3xl text-4xl font-extrabold leading-tight tracking-tight sm:text-5xl">
          A churn model that <span className="text-sky-400">detects its own drift</span> and retrains itself.
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-zinc-400">
          XGBoost + MLflow + FastAPI in production, Evidently watching every prediction.
          When the world changes, DriftZero fires a webhook, re-validates, retrains — and only promotes a model that actually won.
        </p>
        <div className="mt-6 flex flex-wrap justify-center gap-2 text-xs">
          {["Python 3.11", "XGBoost", "MLflow Registry", "FastAPI", "Evidently AI", "DVC", "GitHub Actions CT", "Docker"].map(b => (
            <span key={b} className="rounded-full border border-line bg-panel px-3 py-1.5 text-zinc-300">{b}</span>
          ))}
        </div>
        <div className="mt-6 grid gap-3 sm:grid-cols-3">
          {[
            { k: "demo ROC-AUC", v: "see model/metrics.json", icon: TrendingUp },
            { k: "drift threshold", v: "PSI > 0.20", icon: AlertTriangle },
            { k: "promotion rule", v: "candidate must beat Production", icon: ShieldCheck },
          ].map(c => (
            <div key={c.k} className="rounded-2xl border border-line bg-panel p-4 text-left">
              <c.icon size={18} className="text-sky-400" />
              <div className="mt-2 text-sm font-semibold">{c.v}</div>
              <div className="text-xs text-zinc-500">{c.k}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Predictor */}
      <section id="predictor" className="mb-8 scroll-mt-24 rounded-2xl border border-line bg-panel p-5 sm:p-7">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-lg font-semibold"><Zap className="text-sky-400" size={20} /> Live Churn Predictor</h2>
          <span className="rounded-full border border-line bg-[#1b1b1e] px-3 py-1 text-xs text-zinc-400">scoring: <span className="text-sky-300">{source}</span></span>
        </div>
        <div className="grid gap-7 lg:grid-cols-[1fr_380px]">
          <div className="grid grid-cols-2 gap-x-5 gap-y-4 md:grid-cols-3">
            <Slider label="Age" k="age" min={18} max={90} vals={vals} set={setVals} />
            <Slider label="Tenure" k="tenure_months" min={0} max={120} suffix=" mo" vals={vals} set={setVals} />
            <Slider label="Monthly spend" k="monthly_spend" min={10} max={500} suffix=" $" vals={vals} set={setVals} />
            <Slider label="Support tickets" k="support_tickets" min={0} max={30} vals={vals} set={setVals} />
            <Slider label="Late payments" k="late_payments" min={0} max={24} vals={vals} set={setVals} />
            <Slider label="Satisfaction" k="satisfaction_score" min={1} max={5} suffix=" /5" vals={vals} set={setVals} />
            <Slider label="Products owned" k="num_products" min={1} max={10} vals={vals} set={setVals} />
            <Slider label="Distance" k="distance_km" min={0} max={500} suffix=" km" vals={vals} set={setVals} />
            <Slider label="Monthly income" k="monthly_income" min={500} max={30000} step={100} suffix=" $" vals={vals} set={setVals} />
            <Select label="Contract type" k="contract_type" options={["Month-to-month", "One year", "Two year"]} vals={vals} set={setVals} />
            <Select label="Internet service" k="internet_service" options={["Fiber optic", "DSL", "No"]} vals={vals} set={setVals} />
            <Select label="Payment method" k="payment_method" options={["Credit card", "Bank transfer", "Electronic check", "Mailed check"]} vals={vals} set={setVals} />
          </div>

          <div className="rounded-2xl border border-line bg-[#101012] p-5">
            <Gauge p={result.probability} risk={result.risk} />
            <div className="mt-2 flex items-center justify-center gap-2">
              <span className={`rounded-full border px-3 py-1 text-sm font-bold ${RISK_STYLE[result.risk]}`}>{result.risk} risk</span>
            </div>
            <button onClick={predict} className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-sky-500 py-2.5 text-sm font-semibold text-black hover:bg-sky-400">
              Predict with backend <ArrowRight size={15} />
            </button>
            <p className="mt-2 text-center text-[11px] leading-snug text-zinc-600">
              Instant gauge above uses the built-in demo engine. The button calls the FastAPI service when <code>VITE_API_URL</code> is configured.
            </p>
            <h3 className="mt-5 mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-500">Key risk drivers</h3>
            {result.factors.length === 0
              ? <p className="text-sm text-emerald-300">No major risk drivers — this customer looks sticky. 🎉</p>
              : result.factors.map(f => (
                <div key={f.name} className="mb-2 flex items-start justify-between gap-3 rounded-lg bg-[#17171a] px-3 py-2">
                  <div>
                    <div className="text-sm font-medium">{f.name}</div>
                    {f.why && <div className="text-[11px] text-zinc-500">{f.why}</div>}
                  </div>
                  <span className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${f.impact === "high" ? "bg-red-500/20 text-red-300" : "bg-amber-500/20 text-amber-300"}`}>{f.impact}</span>
                </div>
              ))}
            <button onClick={() => setVals(DEFAULTS)} className="mt-3 flex items-center gap-1.5 text-xs text-zinc-500 hover:text-white">
              <RotateCcw size={12} /> Reset to sample customer
            </button>
          </div>
        </div>
      </section>

      {/* Drift */}
      <div id="drift" className="mb-8 scroll-mt-24"><DriftSimulator /></div>

      {/* Architecture */}
      <section id="architecture" className="scroll-mt-24 rounded-2xl border border-line bg-panel p-5 sm:p-7">
        <h2 className="mb-1 flex items-center gap-2 text-lg font-semibold"><Layers className="text-sky-400" size={20} /> How the loop closes</h2>
        <p className="mb-5 text-sm text-zinc-400">Three operating stages — the same mental model used by production MLOps teams.</p>
        <div className="grid gap-4 md:grid-cols-3">
          {STAGES.map((s, i) => (
            <div key={s.day} className="relative rounded-2xl border border-line bg-[#101012] p-5">
              <s.icon size={22} className="text-sky-400" />
              <div className="mt-2 text-xs font-semibold uppercase tracking-wider text-sky-300">{s.day}</div>
              <div className="mt-1 font-semibold">{s.title}</div>
              <p className="mt-1.5 text-sm leading-relaxed text-zinc-400">{s.body}</p>
              <div className="mt-3 flex flex-wrap gap-1.5">
                {s.tags.map(t => <span key={t} className="rounded-md bg-[#1b1b1e] px-2 py-1 text-[11px] text-zinc-300">{t}</span>)}
              </div>
              {i < 2 && <ArrowRight className="absolute -right-3 top-1/2 z-10 hidden -translate-y-1/2 text-zinc-600 md:block" size={20} />}
            </div>
          ))}
        </div>
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-dashed border-line bg-[#0d0d0f] px-4 py-3 text-sm text-zinc-400">
          <span className="flex items-center gap-2"><Bot size={16} className="text-sky-400" /> Try it on your machine: clone the repo and run <code className="text-sky-300">docker compose up</code>, then hit <code className="text-sky-300">POST /predict</code>.</span>
          <a href="https://github.com/mahasubramanyam/DriftZero" target="_blank" rel="noreferrer" className="font-semibold text-sky-300 hover:text-sky-200">View source →</a>
        </div>
      </section>

      <footer className="pt-10 text-center text-xs text-zinc-600">
        DriftZero · Self-Healing Customer Churn Prediction Pipeline · Demo scoring is simulated client-side when the backend is asleep.
      </footer>
    </div>
  );
}
