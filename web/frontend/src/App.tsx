import { ChangeEvent, ReactNode, useEffect, useMemo, useState } from "react";
import { Link, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { Activity, ArrowDownToLine, ArrowLeft, ArrowRight, ChevronDown, CircleAlert, Clock3, FileHeart, FileJson2, HeartPulse, ShieldCheck, Upload, Waves, X } from "lucide-react";
import { useId } from "react";
import { Button } from "./components/ui/button";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
const LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
const TASK_ORDER = ["rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation"];

type ModelChoice = { task: string; display_name: string; condition: string; algorithm: string; validation_macro_f1: number; test_macro_f1: number; unsupported_class_indices: number[] };
type Prediction = {
  task: string; display_name: string; status: string; label?: string; class_index?: number; confidence?: number;
  condition: string; algorithm: string; validation_macro_f1?: number; test_macro_f1?: number;
  probabilities?: { label: string; probability: number; supported: boolean }[];
  unsupported_classes?: { label: string; supported: boolean }[]; message?: string;
};
type UsedFeature = { task: string; task_name: string; condition: string; algorithm: string; name: string; raw_value: number | null; model_value: number; imputed: boolean };
type SignalInfo = { sampling_rate_hz: number; sample_count: number; duration_seconds: number; lead_order: string[]; display_lead: string; display_trace: number[]; units: string; filtering?: string[] } | null;
type PredictionResult = { mode: string; predictions: Prediction[]; features_used: UsedFeature[]; signal: SignalInfo; notice: string };

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try { const payload = await response.json(); detail = typeof payload.detail === "string" ? payload.detail : detail; } catch { /* response may not be JSON */ }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

function Header() {
  const location = useLocation();
  return <header className="border-b border-border/80">
    <div className="mx-auto flex h-[72px] max-w-[1360px] items-center justify-between px-5 lg:px-10">
      <Link to="/" className="flex items-center gap-3 text-foreground no-underline">
        <span className="flex h-9 w-9 items-center justify-center rounded-md bg-maroon/25 text-signal"><Activity size={19} strokeWidth={2.2} /></span>
        <span><span className="block text-[14px] font-semibold tracking-[.01em]">ECG Classifier</span><span className="block text-[10px] uppercase tracking-[.19em] text-muted-foreground">Research demo · M5</span></span>
      </Link>
      <nav className="flex items-center gap-2 text-[13px]">
        <Link to="/" className={`rounded-md px-3 py-2 no-underline ${location.pathname === "/" ? "text-foreground" : "text-muted-foreground hover:text-foreground"}`}>Detection</Link>
        <Link to="/result" className={`rounded-md px-3 py-2 no-underline ${location.pathname === "/result" ? "text-foreground" : "text-muted-foreground hover:text-foreground"}`}>Results</Link>
      </nav>
    </div>
  </header>;
}

function ECGChart({ trace, height = 190, compact = false }: { trace: number[]; height?: number; compact?: boolean }) {
  const patternId = useId().replace(/:/g, "");
  const path = useMemo(() => {
    if (!trace.length) return "";
    const min = Math.min(...trace), max = Math.max(...trace), range = Math.max(max - min, 1e-9);
    const pad = compact ? 6 : 14;
    return trace.map((value, index) => {
      const x = (index / Math.max(trace.length - 1, 1)) * 1000;
      const y = pad + ((max - value) / range) * (height - pad * 2);
      return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
  }, [trace, height, compact]);
  return <div className={`ecg-grid overflow-hidden rounded-md border border-border ${compact ? "h-[115px]" : ""}`}>
    <svg viewBox={`0 0 1000 ${height}`} preserveAspectRatio="none" className="block h-full w-full" aria-label="Trace ECG lead II">
      <defs>
        <pattern id={`minor-${patternId}`} width="24" height="24" patternUnits="userSpaceOnUse">
          <path d="M 24 0 L 0 0 0 24" fill="none" stroke="rgba(255,255,255,.055)" strokeWidth="1" />
        </pattern>
        <pattern id={`major-${patternId}`} width="120" height="120" patternUnits="userSpaceOnUse">
          <path d="M 120 0 L 0 0 0 120" fill="none" stroke="rgba(158,69,91,.22)" strokeWidth="1" />
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill={`url(#minor-${patternId})`} />
      <rect width="100%" height="100%" fill={`url(#major-${patternId})`} />
      <path d={path} fill="none" stroke="#8bd2c2" strokeWidth={compact ? 1.6 : 1.8} vectorEffect="non-scaling-stroke" />
    </svg>
  </div>;
}

function MetricStrip({ models }: { models: ModelChoice[] }) {
  const [open, setOpen] = useState(false);
  return <section className="border-y border-border bg-white/[0.015]">
    <div className="mx-auto max-w-[1360px] px-5 lg:px-10">
      <button onClick={() => setOpen(!open)} className="flex min-h-[60px] w-full items-center justify-between gap-4 text-left">
        <span className="flex items-center gap-2 text-[12px] text-muted-foreground"><ShieldCheck size={15} className="text-signal" /> Models routed by per-head validation performance</span>
        <span className="flex items-center gap-3"><span className="hidden text-[11px] text-muted-foreground sm:inline">6 heads · 3 filters · 3 algorithms</span><ChevronDown size={16} className={`text-muted-foreground transition-transform ${open ? "rotate-180" : ""}`} /></span>
      </button>
      {open && <div className="grid gap-px overflow-hidden border-t border-border bg-border pb-5 md:grid-cols-2 xl:grid-cols-3">
        {models.map(item => <div className="flex items-center justify-between gap-3 bg-background px-4 py-3" key={item.task}>
          <div><p className="text-[12px] font-medium">{item.display_name}</p><p className="mt-1 text-[11px] text-muted-foreground">{item.condition} · {item.algorithm}</p></div>
          <div className="text-right"><p className="mono text-[12px] text-signal">F1 {item.validation_macro_f1.toFixed(3)}</p><p className="mono mt-1 text-[10px] text-muted-foreground">test {item.test_macro_f1.toFixed(3)}</p></div>
        </div>)}
        <p className="col-span-full bg-background px-4 py-3 text-[10px] leading-5 text-muted-foreground">Selection prioritizes training class coverage, then the highest validation macro-F1. Test metrics are shown for context only and are not used to select models. These are research results, not a performance guarantee for new inputs.</p>
      </div>}
    </div>
  </section>;
}

type InputMode = "demo" | "signal" | "features";
type Phase = "idle" | "reading" | "sending" | "error";

function HomePage() {
  const navigate = useNavigate();
  const [models, setModels] = useState<ModelChoice[]>([]);
  const [mode, setMode] = useState<InputMode | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [demoTrace, setDemoTrace] = useState<number[]>([]);
  const [error, setError] = useState("");
  const [signalFile, setSignalFile] = useState<File | null>(null);
  const [featureFile, setFeatureFile] = useState<File | null>(null);
  const [samplingRate, setSamplingRate] = useState("500");

  useEffect(() => { api<{ heads: ModelChoice[] }>("/api/model-selection").then(data => setModels(data.heads)).catch(() => setModels([])); }, []);

  function begin(selected: InputMode) {
    setError(""); setMode(selected); setPhase("idle");
    if (selected === "demo") void runDemo();
  }
  function back() { setMode(null); setPhase("idle"); setError(""); }
  async function runDemo() {
    setError(""); setPhase("reading");
    try {
      const sample = await api<{ trace: number[] }>("/api/demo-signal");
      setDemoTrace(sample.trace);
      await new Promise(resolve => window.setTimeout(resolve, 1900));
      setPhase("sending");
      const [result] = await Promise.all([
        api<PredictionResult>("/api/predict/demo", { method: "POST" }),
        new Promise(resolve => window.setTimeout(resolve, 650)),
      ]);
      sessionStorage.setItem("ecg-classifier:last-result", JSON.stringify(result));
      navigate("/result", { state: result });
    } catch (caught) { setError(caught instanceof Error ? caught.message : "Unable to process the ECG."); setPhase("error"); }
  }
  async function runSignal() {
    if (!signalFile) { setError("Choose an ECG signal CSV first."); return; }
    setError(""); setPhase("sending");
    try {
      const signal = await parseSignalCsv(signalFile);
      const result = await api<PredictionResult>("/api/predict/signal", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sampling_rate_hz: Number(samplingRate), lead_order: LEADS, signal }) });
      sessionStorage.setItem("ecg-classifier:last-result", JSON.stringify(result)); navigate("/result", { state: result });
    } catch (caught) { setError(caught instanceof Error ? caught.message : "The signal file is invalid."); setPhase("error"); }
  }
  async function runFeatures() {
    if (!featureFile) { setError("Choose a feature JSON file first."); return; }
    setError(""); setPhase("sending");
    try {
      const body = new FormData(); body.append("file", featureFile);
      const result = await api<PredictionResult>("/api/predict/features-file", { method: "POST", body });
      sessionStorage.setItem("ecg-classifier:last-result", JSON.stringify(result)); navigate("/result", { state: result });
    } catch (caught) { setError(caught instanceof Error ? caught.message : "The feature file is invalid."); setPhase("error"); }
  }
  async function downloadTemplate() {
    try {
      const template = await api<unknown>("/api/feature-template");
      const blob = new Blob([JSON.stringify(template, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob); const link = document.createElement("a"); link.href = url; link.download = "ecg-feature-input-template.json"; link.click(); URL.revokeObjectURL(url);
    } catch (caught) { setError(caught instanceof Error ? caught.message : "The template is unavailable."); }
  }
  async function onSignalFile(event: ChangeEvent<HTMLInputElement>) { setSignalFile(event.target.files?.[0] || null); setError(""); }
  async function onFeatureFile(event: ChangeEvent<HTMLInputElement>) { setFeatureFile(event.target.files?.[0] || null); setError(""); }

  const busy = phase === "reading" || phase === "sending";
  return <>
    <Header />
    {models.length > 0 && <MetricStrip models={models} />}
    <main className="mx-auto max-w-[1360px] px-5 pb-20 pt-10 lg:px-10 lg:pt-14">
      <div className="mb-10 flex items-center gap-2 text-[11px] uppercase tracking-[.18em] text-muted-foreground"><span className="h-1.5 w-1.5 rounded-full bg-signal" /> ECG MULTI-HEAD CLASSIFICATION <span className="text-border">/</span> SESSION 01</div>
      <div className="grid gap-10 lg:grid-cols-[1.08fr_.92fr] lg:gap-14">
        <section className="flex flex-col justify-center">
          {mode === null && <>
            <p className="mb-4 text-[13px] font-medium text-signal">One signal · six classifications</p>
            <h1 className="max-w-[730px] text-[clamp(2.8rem,6vw,5.3rem)] font-semibold leading-[1.02] tracking-[-.055em] text-foreground">Read the signal.<br /><span className="text-white/55">Map the pattern.</span></h1>
            <p className="mt-6 max-w-[560px] text-[15px] leading-7 text-muted-foreground">Run an ECG through trained machine-learning models. Try a real training-set sample, upload a 12-lead signal, or provide previously extracted features.</p>
            <div className="mt-10 flex flex-wrap items-center gap-3"><Button size="lg" onClick={() => begin("demo")}><HeartPulse size={17} className="mr-2" /> Start Detection <ArrowRight size={16} className="ml-3" /></Button><span className="text-[11px] text-muted-foreground">No database storage</span></div>
            <div className="mt-12 grid max-w-[650px] grid-cols-3 border-y border-border py-5">
              {[{ value: "12", label: "ECG leads" }, { value: "6", label: "classification heads" }, { value: "9", label: "trained configurations" }].map(item => <div key={item.label} className="border-r border-border px-4 first:pl-0 last:border-0"><p className="mono text-[20px] text-foreground">{item.value}</p><p className="mt-1 text-[10px] uppercase tracking-[.13em] text-muted-foreground">{item.label}</p></div>)}
            </div>
          </>}
          {mode !== null && phase !== "reading" && phase !== "sending" && <>
            <button onClick={back} className="mb-6 flex w-fit items-center gap-2 text-[12px] text-muted-foreground hover:text-foreground"><ArrowLeft size={14} /> Back</button>
            <h1 className="text-3xl font-semibold tracking-[-.04em]">{mode === "demo" ? "Training-set sample" : mode === "signal" ? "ECG signal input" : "Feature input"}</h1>
            {mode === "demo" && <><p className="mt-4 max-w-[520px] text-sm leading-6 text-muted-foreground">A real ECG from the training partition will be read as a demonstration. The backend then computes F0/F1/F2 features and runs the selected model for each head.</p><Button className="mt-7 w-fit" onClick={runDemo}><HeartPulse size={16} className="mr-2" /> Run training sample <ArrowRight size={15} className="ml-3" /></Button></>}
            {mode === "signal" && <div className="mt-6 max-w-[560px]">
              <p className="text-sm leading-6 text-muted-foreground">Upload a CSV with 12 lead columns and 5,000 sample rows. Use the standard lead order below and provide amplitudes in mV.</p>
              <div className="mono mt-4 rounded-md border border-border bg-white/[0.025] px-4 py-3 text-[11px] leading-5 text-signal">I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6</div>
              <label className="mt-5 block text-[11px] uppercase tracking-[.14em] text-muted-foreground">Sampling rate (Hz)<input value={samplingRate} onChange={event => setSamplingRate(event.target.value)} inputMode="numeric" className="mt-2 block h-10 w-full max-w-[200px] rounded-md border border-border bg-white/[.035] px-3 text-sm text-foreground outline-none focus:border-signal" /></label>
              <FilePicker accept=".csv,text/csv" file={signalFile} onChange={onSignalFile} label="Choose ECG signal CSV" />
              <Button className="mt-5" onClick={runSignal} disabled={!signalFile}><Waves size={15} className="mr-2" /> Send signal to models <ArrowRight size={15} className="ml-3" /></Button>
            </div>}
            {mode === "features" && <div className="mt-6 max-w-[560px]">
              <p className="text-sm leading-6 text-muted-foreground">Use a JSON file containing 12-lead features for the required filter conditions. Each head may use F0, F1, or F2, so include every condition listed in the template.</p>
              <Button variant="outline" size="sm" className="mt-5" onClick={downloadTemplate}><ArrowDownToLine size={15} className="mr-2" /> Download feature template</Button>
              <FilePicker accept=".json,application/json" file={featureFile} onChange={onFeatureFile} label="Choose feature JSON" />
              <Button className="mt-5" onClick={runFeatures} disabled={!featureFile}><FileJson2 size={15} className="mr-2" /> Send features to models <ArrowRight size={15} className="ml-3" /></Button>
            </div>}
            {error && <ErrorBanner message={error} onClose={() => setError("")} />}
          </>}
          {busy && <LoadingBlock phase={phase} trace={demoTrace} />}
        </section>
        <section className="relative min-h-[380px] lg:min-h-[520px]">
          <div className="absolute inset-0 overflow-hidden rounded-lg border border-border bg-[#151115]">
            <div className="ecg-grid absolute inset-0 opacity-70" />
            <div className="relative flex h-full flex-col p-5 sm:p-7">
              <div className="flex items-start justify-between">
                <div><p className="text-[10px] uppercase tracking-[.2em] text-muted-foreground">Live acquisition</p><p className="mt-2 text-sm font-medium">ECG signal monitor</p></div>
                <span className="flex items-center gap-2 rounded-full border border-border bg-black/25 px-3 py-1.5 text-[10px] text-muted-foreground"><span className="h-1.5 w-1.5 rounded-full bg-signal" /> READY</span>
              </div>
              <div className="mt-8 flex-1">
                {demoTrace.length ? <ECGChart trace={demoTrace} height={210} /> : <div className="ecg-grid flex h-[210px] items-center justify-center rounded-md border border-border text-[10px] text-muted-foreground">The sample trace will appear when a session starts</div>}
                <div className="mt-3 flex justify-between text-[10px] text-muted-foreground"><span>Lead II · mV</span><span>500 Hz / 10 s</span></div>
              </div>
              <div className="mt-8 border-t border-border/80 pt-5">
                <div className="mb-4 flex items-center justify-between"><span className="text-[11px] text-muted-foreground">Model routing</span><span className="mono text-[10px] text-signal">VALIDATION-SELECTED</span></div>
                <div className="grid grid-cols-3 gap-2">
                  {[{ v: "F0", n: "Butterworth" }, { v: "F1", n: "Blackman FIR" }, { v: "F2", n: "Chebyshev II" }].map(item => <div key={item.v} className="rounded border border-border/80 bg-black/15 p-2.5"><p className="mono text-xs text-foreground">{item.v}</p><p className="mt-1 text-[9px] text-muted-foreground">{item.n}</p></div>)}
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
      {mode === null && <SpaceflightContextPanel />}
      {mode === null && <div className="mt-16 border-t border-border pt-7">
        <div className="mb-5 flex items-end justify-between"><div><p className="text-[11px] uppercase tracking-[.18em] text-muted-foreground">Choose an input source</p><h2 className="mt-2 text-lg font-medium">Start a classification session</h2></div><span className="hidden text-[11px] text-muted-foreground sm:block">Sessions are not stored in a database</span></div>
        <div className="grid gap-3 md:grid-cols-3">
          <InputChoice number="01" icon={<HeartPulse size={18} />} title="Training-set sample" detail="Use a real ECG sample from the training partition." onClick={() => begin("demo")} action="Start detection" />
          <InputChoice number="02" icon={<Waves size={18} />} title="ECG signal" detail="Upload 12 leads as a 500 Hz, 10-second CSV." onClick={() => begin("signal")} action="Choose signal" />
          <InputChoice number="03" icon={<FileJson2 size={18} />} title="Extracted features" detail="Upload structured feature JSON for F0/F1/F2." onClick={() => begin("features")} action="Choose features" />
        </div>
      </div>}
      <footer className="mt-16 flex flex-col gap-2 border-t border-border pt-5 text-[10px] leading-5 text-muted-foreground sm:flex-row sm:items-center sm:justify-between"><span>ECG Classifier · research interface</span><span>Results are not a clinical diagnosis and do not replace professional evaluation.</span></footer>
    </main>
  </>;
}

function SpaceflightContextPanel() {
  return <section className="mt-16 overflow-hidden rounded-md border border-border bg-maroon/[.06]">
    <div className="border-b border-border px-5 py-5 sm:px-7">
      <div className="flex flex-col justify-between gap-3 md:flex-row md:items-start">
        <div>
          <p className="text-[10px] uppercase tracking-[.18em] text-signal">NASA OSDR · NASA Human Research Program · published flight research</p>
          <h2 className="mt-2 text-xl font-medium tracking-[-.02em]">Spaceflight Microgravity &amp; HRV Baseline (NASA OSDR Reference)</h2>
        </div>
        <span className="w-fit rounded border border-signal/25 px-2.5 py-1.5 text-[9px] uppercase tracking-[.12em] text-signal">Context only · not a risk score</span>
      </div>
      <p className="mt-3 max-w-[980px] text-[12px] leading-6 text-muted-foreground">Long-duration spaceflight research has tracked autonomic and rhythm-related ECG measures. The values below are group-level observations from a published 24-hour Holter study of 10 healthy astronauts; they are not clinical cutoffs, individual astronaut baselines, or inputs to this classifier.</p>
    </div>
    <div className="grid divide-y divide-border sm:grid-cols-3 sm:divide-x sm:divide-y-0">
      <div className="px-5 py-5 sm:px-7">
        <p className="text-[9px] uppercase tracking-[.14em] text-muted-foreground">Reference cohort</p>
        <p className="mono mt-2 text-[22px] text-foreground">n = 10</p>
        <p className="mt-1 text-[11px] leading-5 text-muted-foreground">24-hour ECG recordings: preflight, about days 21, 73, and 153 in flight, and after return.</p>
      </div>
      <div className="px-5 py-5 sm:px-7">
        <p className="text-[9px] uppercase tracking-[.14em] text-muted-foreground">HRV total spectral power · ms²</p>
        <p className="mono mt-2 text-[17px] text-foreground">154.9 ± 105.0 <span className="text-muted-foreground">→</span> 532.7 ± 301.3</p>
        <p className="mt-1 text-[11px] leading-5 text-muted-foreground">Preflight to the late in-flight session (~day 153); reported mean ± SD.</p>
      </div>
      <div className="px-5 py-5 sm:px-7">
        <p className="text-[9px] uppercase tracking-[.14em] text-muted-foreground">HRV ultra-low-frequency power · ms²</p>
        <p className="mono mt-2 text-[17px] text-foreground">117.9 ± 57.5 <span className="text-muted-foreground">→</span> 442.4 ± 202.9</p>
        <p className="mt-1 text-[11px] leading-5 text-muted-foreground">Preflight to the late in-flight session (~day 153); ULF band 0.0001–0.003 Hz.</p>
      </div>
    </div>
    <div className="border-t border-border px-5 py-4 sm:px-7">
      <div className="grid gap-4 md:grid-cols-[1.1fr_.9fr]">
        <p className="text-[11px] leading-5 text-muted-foreground"><span className="font-medium text-foreground">Arrhythmia context.</span> NASA’s Human Research Program review notes rhythm disturbances in some spaceflight records and discusses QTc changes after long-duration missions; it also says the extent to which spaceflight itself causes arrhythmia remains uncertain. Long-term HRV and QTc require dedicated recordings and analysis; this app’s 10-second feature models do not measure ULF power or QTc.</p>
        <p className="text-[10px] leading-5 text-muted-foreground">The cited human HRV numbers come from published Holter research, not a live NASA OSDR feed. HRV changes are physiological context, not proof of arrhythmia or an individual risk estimate. The project’s edge-AI concept is to run lightweight inference locally aboard a spacecraft, avoiding dependence on Earth-link round-trip latency; flight-qualified deployment has not been demonstrated.</p>
      </div>
      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-2 border-t border-border/80 pt-3 text-[10px]">
        <a className="text-signal underline-offset-4 hover:underline" href="https://pubmed.ncbi.nlm.nih.gov/28050606/" target="_blank" rel="noreferrer">Astronaut HRV study · Otsuka et al. 2016 ↗</a>
        <a className="text-signal underline-offset-4 hover:underline" href="https://ntrs.nasa.gov/citations/20170005625" target="_blank" rel="noreferrer">NASA HRP cardiac rhythm risk review ↗</a>
        <a className="text-signal underline-offset-4 hover:underline" href="https://www.nasa.gov/wp-content/uploads/2022/03/iss_technical_publication_030116.pdf" target="_blank" rel="noreferrer">NASA ISS Biological Rhythms research ↗</a>
        <a className="text-signal underline-offset-4 hover:underline" href="https://osdr.nasa.gov/bio/repo/" target="_blank" rel="noreferrer">NASA Open Science Data Repository ↗</a>
      </div>
    </div>
  </section>;
}

function InputChoice({ number, icon, title, detail, action, onClick }: { number: string; icon: ReactNode; title: string; detail: string; action: string; onClick: () => void }) {
  return <button onClick={onClick} className="group flex min-h-[160px] flex-col justify-between rounded-md border border-border bg-white/[.02] p-5 text-left transition-colors hover:border-maroon/70 hover:bg-maroon/[.07]">
    <div className="flex w-full items-start justify-between"><span className="text-signal">{icon}</span><span className="mono text-[10px] text-muted-foreground">{number}</span></div>
    <div className="mt-5"><h3 className="text-sm font-medium">{title}</h3><p className="mt-2 max-w-[290px] text-xs leading-5 text-muted-foreground">{detail}</p><span className="mt-4 inline-flex items-center gap-2 text-[11px] text-signal">{action}<ArrowRight size={13} className="transition-transform group-hover:translate-x-1" /></span></div>
  </button>;
}

function LoadingBlock({ phase, trace }: { phase: Phase; trace: number[] }) {
  const reading = phase === "reading";
  return <div className="mt-8 max-w-[610px] rounded-md border border-border bg-white/[.025] p-5">
    <div className="mb-5 flex items-center justify-between"><div><p className="text-[10px] uppercase tracking-[.17em] text-muted-foreground">Session pipeline</p><p className="mt-1 text-sm font-medium">{reading ? "Reading signals" : "Sending to models"}</p></div><span className="mono text-xs text-signal">{reading ? "01 / 02" : "02 / 02"}</span></div>
    <div className="grid grid-cols-2 gap-3">
      <div className={`rounded border p-3 ${reading ? "border-signal/40 bg-signal/[.05]" : "border-border"}`}><div className="flex items-center gap-2 text-xs"><span className={`h-1.5 w-1.5 rounded-full ${reading ? "animate-pulse-soft bg-signal" : "bg-signal"}`} /> Reading Signals</div><p className="mt-2 text-[10px] text-muted-foreground">{reading ? "Acquiring 12 leads from source..." : "12 leads · 5,000 samples"}</p></div>
      <div className={`rounded border p-3 ${!reading ? "border-signal/40 bg-signal/[.05]" : "border-border"}`}><div className="flex items-center gap-2 text-xs"><span className={`h-1.5 w-1.5 rounded-full ${!reading ? "animate-pulse-soft bg-signal" : "bg-border"}`} /> Sending To Models</div><p className="mt-2 text-[10px] text-muted-foreground">{reading ? "Waiting for signal window" : "Calculating features · running six heads"}</p></div>
    </div>
    <div className="mt-5 h-[78px]">{trace.length > 0 ? <ECGChart trace={trace} height={78} compact /> : <div className="flex h-full items-center justify-center rounded border border-border bg-black/10"><span className="mono animate-pulse-soft text-[11px] text-signal">{reading ? "ACQUIRING LEAD II..." : "INFERENCE REQUEST SENT..."}</span></div>}</div>
  </div>;
}

function FilePicker({ accept, file, onChange, label }: { accept: string; file: File | null; onChange: (event: ChangeEvent<HTMLInputElement>) => void; label: string }) {
  return <label className="mt-5 flex min-h-[64px] cursor-pointer items-center gap-3 rounded-md border border-dashed border-border bg-white/[.02] px-4 py-3 transition-colors hover:border-signal/60">
    <span className="flex h-8 w-8 items-center justify-center rounded bg-white/[.05] text-signal"><Upload size={15} /></span>
    <span className="min-w-0 flex-1"><span className="block truncate text-xs font-medium">{file?.name || label}</span><span className="mt-1 block text-[10px] text-muted-foreground">{file ? `${(file.size / 1024).toFixed(1)} KB` : `Format ${accept.split(",")[0]}`}</span></span>
    {file && <button type="button" aria-label="Remove file" className="text-muted-foreground hover:text-foreground" onClick={event => { event.preventDefault(); event.stopPropagation(); const input = event.currentTarget.closest("label")?.querySelector("input"); if (input) input.value = ""; onChange({ target: { files: null } } as unknown as ChangeEvent<HTMLInputElement>); }}><X size={15} /></button>}
    <input type="file" className="sr-only" accept={accept} onChange={onChange} />
  </label>;
}

function ErrorBanner({ message, onClose }: { message: string; onClose: () => void }) {
  return <div className="mt-6 flex items-start gap-3 rounded-md border border-red-900/70 bg-red-950/25 p-3 text-[12px] leading-5 text-red-200"><CircleAlert size={15} className="mt-0.5 shrink-0" /><span className="flex-1">{message}</span><button onClick={onClose} aria-label="Dismiss error"><X size={14} /></button></div>;
}

async function parseSignalCsv(file: File): Promise<number[][]> {
  const text = await file.text();
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) throw new Error("The CSV must include a header and sample rows.");
  const header = lines[0].replace(/^\uFEFF/, "").split(",").map(value => value.trim().replace(/^"|"$/g, ""));
  if (header.length !== 12 || header.some((lead, index) => lead !== LEADS[index])) throw new Error(`CSV header order must be: ${LEADS.join(", ")}`);
  if (lines.length - 1 !== 5000) throw new Error(`Found ${lines.length - 1} rows. The file must contain exactly 5,000 samples.`);
  const rows = lines.slice(1).map((line, rowIndex) => {
    const columns = line.split(",");
    if (columns.length !== 12) throw new Error(`Row ${rowIndex + 2} must contain 12 values.`);
    const values = columns.map(value => Number(value.trim().replace(/^"|"$/g, "")));
    if (values.some(value => !Number.isFinite(value))) throw new Error(`Row ${rowIndex + 2} contains a non-numeric value.`);
    return values;
  });
  return LEADS.map((_, column) => rows.map(row => row[column]));
}

function ResultPage() {
  const location = useLocation();
  const navigate = useNavigate();
  const [result, setResult] = useState<PredictionResult | null>(location.state as PredictionResult | null);
  const [activeTask, setActiveTask] = useState("rhythm");
  useEffect(() => {
    if (location.state) {
      const value = location.state as PredictionResult;
      setResult(value); sessionStorage.setItem("ecg-classifier:last-result", JSON.stringify(value)); return;
    }
    const saved = sessionStorage.getItem("ecg-classifier:last-result");
    if (saved) { try { setResult(JSON.parse(saved) as PredictionResult); } catch { sessionStorage.removeItem("ecg-classifier:last-result"); } }
  }, [location.state]);
  const activeFeatures = result?.features_used.filter(item => item.task === activeTask) || [];

  if (!result) return <><Header /><main className="mx-auto max-w-[1000px] px-5 py-24 text-center"><span className="mx-auto flex h-12 w-12 items-center justify-center rounded-md bg-maroon/20 text-signal"><FileHeart size={20} /></span><h1 className="mt-6 text-2xl font-semibold">No detection results yet</h1><p className="mx-auto mt-3 max-w-md text-sm leading-6 text-muted-foreground">Start a session from the home page to view predictions and the features used by each model.</p><Button className="mt-7" onClick={() => navigate("/")}>Back to detection <ArrowRight size={15} className="ml-3" /></Button></main></>;

  const predictions = [...result.predictions].sort((a, b) => TASK_ORDER.indexOf(a.task) - TASK_ORDER.indexOf(b.task));
  const trace = result.signal?.display_trace || [];
  return <><Header /><main className="mx-auto max-w-[1360px] px-5 pb-20 pt-10 lg:px-10">
    <button onClick={() => navigate("/")} className="mb-8 flex items-center gap-2 text-[12px] text-muted-foreground hover:text-foreground"><ArrowLeft size={14} /> New detection</button>
    <div className="flex flex-col justify-between gap-5 border-b border-border pb-7 md:flex-row md:items-end">
      <div><p className="text-[11px] uppercase tracking-[.18em] text-signal">Inference complete</p><h1 className="mt-3 text-3xl font-semibold tracking-[-.04em]">Classification results</h1><p className="mt-2 text-sm text-muted-foreground">Six heads · model routing by validation macro-F1 and training class coverage</p></div>
      <div className="flex items-center gap-2 text-[11px] text-muted-foreground"><Clock3 size={14} /> {result.mode === "training_demo" ? "Training-set demo" : result.mode === "uploaded_signal" ? "Uploaded ECG signal" : "Uploaded features"}</div>
    </div>
    <div className="mt-6 flex items-start gap-3 border-l-2 border-maroon bg-maroon/[.08] px-4 py-3 text-[11px] leading-5 text-muted-foreground"><ShieldCheck size={15} className="mt-0.5 shrink-0 text-signal" />{result.notice}</div>

    <section className="mt-9">
      <div className="mb-4 flex items-end justify-between"><div><p className="text-[10px] uppercase tracking-[.17em] text-muted-foreground">Predictions</p><h2 className="mt-2 text-lg font-medium">Results by classification head</h2></div><span className="mono text-[10px] text-muted-foreground">MODEL RUN · VALIDATION-SELECTED</span></div>
      <div className="overflow-hidden rounded-md border border-border">
        <div className="hidden grid-cols-[1.1fr_1.2fr_1.3fr_1fr_1fr] gap-4 border-b border-border bg-white/[.025] px-4 py-3 text-[9px] uppercase tracking-[.14em] text-muted-foreground md:grid"><span>Classification head</span><span>Predicted class</span><span>Model route</span><span>Confidence</span><span>Macro-F1 · val/test</span></div>
        {predictions.map((prediction, index) => <PredictionRow prediction={prediction} key={prediction.task} index={index} />)}
      </div>
      <p className="mt-3 text-[10px] leading-5 text-muted-foreground">Classes not represented in training are marked unsupported and are not predicted by that model.</p>
    </section>

    <div className="mt-12 grid gap-8 xl:grid-cols-[.82fr_1.18fr]">
      <section>
        <div className="mb-4"><p className="text-[10px] uppercase tracking-[.17em] text-muted-foreground">Input signal</p><h2 className="mt-2 text-lg font-medium">Recording summary</h2></div>
        {result.signal ? <div className="rounded-md border border-border bg-white/[.02] p-4">
          <div className="mb-4 flex items-center justify-between"><span className="text-xs font-medium">Lead {result.signal.display_lead} · {result.signal.units}</span><span className="mono text-[10px] text-signal">{result.signal.sampling_rate_hz} Hz</span></div>
          {trace.length ? <ECGChart trace={trace} height={180} /> : <p className="rounded border border-border p-5 text-xs text-muted-foreground">Manual feature input does not include a raw ECG signal to display.</p>}
          <div className="mt-4 grid grid-cols-3 border-t border-border pt-4"><DataPoint value={`${result.signal.duration_seconds}s`} label="duration" /><DataPoint value={result.signal.sample_count.toLocaleString()} label="samples / lead" /><DataPoint value={`${result.signal.lead_order.length}`} label="available leads" /></div>
        </div> : <div className="rounded-md border border-border p-5 text-xs leading-5 text-muted-foreground">Features were entered manually; no raw ECG signal is available for this session.</div>}
        <div className="mt-5 flex flex-wrap gap-2">{(result.signal?.filtering || []).map(filter => <span className="mono rounded border border-border bg-white/[.025] px-2.5 py-1.5 text-[10px] text-muted-foreground" key={filter}>{filter}</span>)}</div>
      </section>
      <section>
        <div className="mb-4 flex flex-col justify-between gap-4 sm:flex-row sm:items-end"><div><p className="text-[10px] uppercase tracking-[.17em] text-muted-foreground">Feature trace</p><h2 className="mt-2 text-lg font-medium">Features passed to the model</h2></div><label className="text-[10px] text-muted-foreground">Classification head<select value={activeTask} onChange={event => setActiveTask(event.target.value)} className="ml-2 rounded border border-border bg-surface px-2 py-1.5 text-xs text-foreground outline-none">{predictions.map(item => <option value={item.task} key={item.task}>{item.display_name}</option>)}</select></label></div>
        <div className="overflow-hidden rounded-md border border-border">
          <div className="grid grid-cols-[1.45fr_.75fr_.75fr] gap-3 border-b border-border bg-white/[.025] px-4 py-3 text-[9px] uppercase tracking-[.13em] text-muted-foreground"><span>Feature · unit by suffix</span><span>Extracted value</span><span>Model input</span></div>
          <div className="scrollbar-thin max-h-[420px] overflow-auto">
            {activeFeatures.length ? activeFeatures.map(feature => <div key={`${feature.name}-${feature.task}`} className="grid grid-cols-[1.45fr_.75fr_.75fr] gap-3 border-b border-border/70 px-4 py-3 last:border-0">
              <div className="min-w-0"><p className="mono truncate text-[10px] text-foreground">{feature.name}</p><p className="mt-1 text-[9px] text-muted-foreground">{feature.condition} · {feature.algorithm}</p></div>
              <span className="mono self-center text-[10px] text-muted-foreground">{formatValue(feature.raw_value)}</span><span className="mono self-center text-[10px] text-signal">{feature.model_value.toFixed(5)}{feature.imputed ? "*" : ""}</span>
            </div>) : <p className="p-5 text-xs text-muted-foreground">No features are available for this head.</p>}
          </div>
          <p className="border-t border-border bg-white/[.015] px-4 py-3 text-[9px] leading-4 text-muted-foreground">An asterisk (*) marks a missing value filled with the median fitted on training data. Extracted values are shown before imputation.</p>
        </div>
      </section>
    </div>
    <footer className="mt-16 flex flex-col gap-2 border-t border-border pt-5 text-[10px] leading-5 text-muted-foreground sm:flex-row sm:justify-between"><span>ECG Classifier · no database · session-only result</span><span>Research demonstration only · not a medical diagnosis</span></footer>
  </main></>;
}

function PredictionRow({ prediction, index }: { prediction: Prediction; index: number }) {
  const [expanded, setExpanded] = useState(false);
  const complete = prediction.status === "complete";
  return <div className={`border-b border-border last:border-0 ${index % 2 ? "bg-white/[.012]" : ""}`}>
    <button onClick={() => setExpanded(!expanded)} className="relative grid w-full grid-cols-2 gap-x-4 gap-y-3 px-4 py-4 text-left md:grid-cols-[1.1fr_1.2fr_1.3fr_1fr_1fr] md:items-center">
      <span><span className="block text-xs font-medium">{prediction.display_name}</span><span className="mt-1 block text-[9px] text-muted-foreground md:hidden">{prediction.condition} · {prediction.algorithm}</span></span>
      <span className="row-span-1 md:row-span-1"><span className={`inline-flex items-center gap-2 text-xs ${complete ? "text-foreground" : "text-muted-foreground"}`}>{complete ? <><span className="h-1.5 w-1.5 rounded-full bg-signal" />{prediction.label}</> : <><CircleAlert size={13} /> Not available</>}</span>{prediction.unsupported_classes && prediction.unsupported_classes.length > 0 && <span className="mt-1 block text-[9px] text-amber-300/75">{prediction.unsupported_classes.map(item => item.label).join(", ")} unsupported</span>}</span>
      <span className="hidden text-[11px] text-muted-foreground md:block">{prediction.condition} <span className="text-border">/</span> {prediction.algorithm}</span>
      <span><span className="mono text-[11px] text-foreground">{complete ? `${(prediction.confidence! * 100).toFixed(1)}%` : "—"}</span>{complete && <span className="mt-1 block h-1 w-24 overflow-hidden rounded-full bg-white/10"><span className="block h-full bg-signal" style={{ width: `${prediction.confidence! * 100}%` }} /></span>}</span>
      <span className="mono text-[10px] text-muted-foreground">{complete ? `${prediction.validation_macro_f1!.toFixed(3)} / ${prediction.test_macro_f1!.toFixed(3)}` : "—"}</span>
      <span className="col-span-2 flex items-center justify-between md:hidden"><span className="text-[9px] uppercase tracking-[.1em] text-muted-foreground">val/test macro-F1</span><span className="mono text-[10px]">{complete ? `${prediction.validation_macro_f1!.toFixed(3)} / ${prediction.test_macro_f1!.toFixed(3)}` : "—"}</span></span>
      <ChevronDown size={13} className={`absolute right-4 hidden text-muted-foreground transition-transform md:block ${expanded ? "rotate-180" : ""}`} />
    </button>
    {expanded && complete && <div className="border-t border-border bg-black/10 px-4 py-4"><p className="mb-3 text-[9px] uppercase tracking-[.14em] text-muted-foreground">Class probabilities · model-supported labels</p><div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">{prediction.probabilities?.map(probability => <div key={probability.label} className="flex items-center justify-between gap-3 rounded border border-border/80 px-3 py-2"><span className="text-[10px]">{probability.label}</span><span className="mono text-[10px] text-signal">{(probability.probability * 100).toFixed(2)}%</span></div>)}</div></div>}
  </div>;
}

function DataPoint({ value, label }: { value: string; label: string }) { return <div className="border-r border-border px-3 first:pl-0 last:border-0"><p className="mono text-[12px]">{value}</p><p className="mt-1 text-[9px] uppercase tracking-[.1em] text-muted-foreground">{label}</p></div>; }
function formatValue(value: number | null) { return value === null ? "NA" : Number(value).toFixed(5); }

export default function App() {
  return <div className="min-h-screen bg-background text-foreground"><Routes><Route path="/" element={<HomePage />} /><Route path="/result" element={<ResultPage />} /><Route path="*" element={<HomePage />} /></Routes></div>;
}
