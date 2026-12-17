"use client";

import { ChangeEvent, DragEvent, FormEvent, useEffect, useMemo, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type Result = {
  predicted_class: string;
  raw_predicted_class?: string;
  accepted?: boolean;
  rejection_threshold?: number;
  confidence: number;
  probabilities: Record<string, number>;
  note: string;
  inspection_id?: number;
  device?: string;
};

type Inspection = {
  id: number;
  filename: string;
  predicted_class: string;
  confidence: number;
  probabilities?: Record<string, number>;
  created_at?: string;
};

const CLASSES = [
  "crazing",
  "inclusion",
  "patches",
  "pitted_surface",
  "rolled-in_scale",
  "scratches",
];

function pretty(value: string) {
  return value.replaceAll("_", " ").replaceAll("-", " ");
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  if (name === "grid") return <svg {...common}><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>;
  if (name === "scan") return <svg {...common}><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M4 12h16"/></svg>;
  if (name === "history") return <svg {...common}><path d="M3 12a9 9 0 1 0 2.64-6.36L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/></svg>;
  if (name === "chart") return <svg {...common}><path d="M4 19V5M4 19h17"/><path d="m7 15 4-4 3 2 6-7"/></svg>;
  if (name === "settings") return <svg {...common}><circle cx="12" cy="12" r="3"/><path d="m19.4 15 .1.1 1.4 1.1-1.4 2.4-1.7-.6a8 8 0 0 1-1.5.9l-.3 1.8h-2.8l-.3-1.8a8 8 0 0 1-1.5-.9l-1.7.6-1.4-2.4 1.4-1.1a7 7 0 0 1 0-1.8l-1.4-1.1 1.4-2.4 1.7.6a8 8 0 0 1 1.5-.9l.3-1.8h2.8l.3 1.8a8 8 0 0 1 1.5.9l1.7-.6 1.4 2.4-1.4 1.1a7 7 0 0 1 0 1.8Z" transform="translate(-1 -1)"/></svg>;
  if (name === "upload") return <svg {...common}><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/><path d="M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/></svg>;
  if (name === "check") return <svg {...common}><path d="m5 12 4 4L19 6"/></svg>;
  if (name === "activity") return <svg {...common}><path d="M3 12h4l3-8 4 16 3-8h4"/></svg>;
  if (name === "arrow") return <svg {...common}><path d="M5 12h14m-6-6 6 6-6 6"/></svg>;
  return <svg {...common}><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01"/></svg>;
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [history, setHistory] = useState<Inspection[]>([]);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [apiOnline, setApiOnline] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  async function refreshHistory() {
    try {
      const response = await fetch(`${API}/api/v1/inspections?limit=100`, { cache: "no-store" });
      if (!response.ok) throw new Error("History endpoint unavailable");
      setHistory(await response.json());
      setApiOnline(true);
    } catch {
      setApiOnline(false);
    }
  }

  useEffect(() => {
    refreshHistory();
    const interval = window.setInterval(refreshHistory, 15000);
    return () => window.clearInterval(interval);
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function acceptFile(next: File | undefined) {
    setError("");
    setResult(null);
    if (!next) return;
    const allowed = ["image/bmp", "image/png", "image/jpeg", "image/tiff"];
    const extOk = /\.(bmp|png|jpe?g|tiff?)$/i.test(next.name);
    if (!allowed.includes(next.type) && !extOk) {
      setError("Unsupported file. Choose a BMP, PNG, JPEG or TIFF image.");
      return;
    }
    if (next.size > 10 * 1024 * 1024) {
      setError("The image is larger than the 10 MB upload limit.");
      return;
    }
    setFile(next);
  }

  function onInputChange(event: ChangeEvent<HTMLInputElement>) {
    acceptFile(event.target.files?.[0]);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    acceptFile(event.dataTransfer.files?.[0]);
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || busy) return;
    setBusy(true);
    setError("");
    setResult(null);
    const body = new FormData();
    body.append("file", file);
    try {
      const response = await fetch(`${API}/api/v1/predict`, { method: "POST", body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "The inspection could not be completed.");
      setResult(payload);
      await refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to reach the inspection API.");
    } finally {
      setBusy(false);
    }
  }

  const total = history.length;
  const defectCounts = useMemo(
    () => CLASSES.map((name) => ({
      name,
      count: history.filter((item) => item.predicted_class === name).length,
    })),
    [history],
  );
  const topDefect = [...defectCounts].sort((a, b) => b.count - a.count)[0];
  const averageConfidence = total
    ? history.reduce((sum, item) => sum + item.confidence, 0) / total
    : 0;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="SurfaceIQ home">
          <span className="brand-mark"><Icon name="scan" size={22}/></span>
          <span><strong>SurfaceIQ</strong><small>VISION SYSTEMS</small></span>
        </a>

        <div className="nav-caption">WORKSPACE</div>
        <nav className="side-nav">
          <a className="nav-link active" href="#overview"><Icon name="grid"/>Overview</a>
          <a className="nav-link" href="#inspection"><Icon name="scan"/>New inspection</a>
          <a className="nav-link" href="#history"><Icon name="history"/>Inspection history</a>
          <a className="nav-link" href="#analytics"><Icon name="chart"/>Analytics</a>
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-card-head"><span className={`status-dot ${apiOnline ? "online" : ""}`}/><span>{apiOnline ? "API connected" : "Checking API"}</span></div>
            <p>Inference service</p>
            <small>Local development environment</small>
          </div>
          <div className="profile-row">
            <div className="avatar">SI</div>
            <div><strong>SurfaceIQ</strong><small>Inspection workspace</small></div>
            <Icon name="settings" size={17}/>
          </div>
        </div>
      </aside>

      <main className="main-content" id="overview">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> <strong>Overview</strong></div>
          <div className="topbar-right"><span className={`connection-pill ${apiOnline ? "connected" : ""}`}><span className="status-dot"/> {apiOnline ? "System operational" : "Connecting to API"}</span><span className="date-label">NEU-CLS · 6 defect classes</span></div>
        </header>

        <section className="page-heading">
          <div>
            <div className="eyebrow">INDUSTRIAL QUALITY INTELLIGENCE</div>
            <h1>Inspection overview</h1>
            <p>Analyze steel surfaces, review model predictions and monitor inspection activity.</p>
          </div>
          <a className="primary-link" href="#inspection"><Icon name="upload" size={17}/> New inspection</a>
        </section>

        <section className="metrics-grid" aria-label="Inspection metrics">
          <article className="metric-card">
            <div className="metric-top"><span>Total inspections</span><span className="metric-icon blue"><Icon name="scan"/></span></div>
            <div className="metric-value">{total}</div><div className="metric-foot">Recorded in inspection history</div>
          </article>
          <article className="metric-card">
            <div className="metric-top"><span>Defect categories</span><span className="metric-icon violet"><Icon name="grid"/></span></div>
            <div className="metric-value">06</div><div className="metric-foot">Supported classification labels</div>
          </article>
          <article className="metric-card">
            <div className="metric-top"><span>Average model score</span><span className="metric-icon teal"><Icon name="activity"/></span></div>
            <div className="metric-value">{total ? `${(averageConfidence * 100).toFixed(1)}%` : "—"}</div><div className="metric-foot">Mean softmax score of saved results</div>
          </article>
          <article className="metric-card">
            <div className="metric-top"><span>Most detected class</span><span className="metric-icon amber"><Icon name="chart"/></span></div>
            <div className="metric-value metric-text">{total ? pretty(topDefect.name) : "—"}</div><div className="metric-foot">{total ? `${topDefect.count} recorded predictions` : "No predictions recorded yet"}</div>
          </article>
        </section>

        <div className="content-grid">
          <section className="surface-card inspection-card" id="inspection">
            <div className="section-heading">
              <div><div className="eyebrow">COMPUTER VISION</div><h2>New inspection</h2><p>Upload a surface image for six-class defect classification.</p></div>
              <span className="step-badge">01 / ANALYZE</span>
            </div>

            <form onSubmit={analyze}>
              <div
                className={`dropzone ${dragging ? "dragging" : ""} ${preview ? "has-preview" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
                onClick={() => inputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") inputRef.current?.click(); }}
              >
                <input ref={inputRef} type="file" accept=".bmp,.png,.jpg,.jpeg,.tif,.tiff,image/*" onChange={onInputChange} onClick={(event) => event.stopPropagation()} hidden/>
                {preview ? (
                  <div className="preview-wrap">
                    <img src={preview} alt="Selected steel surface preview" className="image-preview"/>
                    <div className="preview-meta"><strong>{file?.name}</strong><span>{file ? `${(file.size / 1024).toFixed(0)} KB` : ""}</span></div>
                    <span className="change-file">Change image</span>
                  </div>
                ) : (
                  <div className="drop-prompt">
                    <span className="upload-icon"><Icon name="upload" size={24}/></span>
                    <strong>Drop your surface image here</strong>
                    <span>or <em>browse files</em> from your computer</span>
                    <small> BMP, PNG, JPG or TIFF · Maximum 10 MB</small>
                  </div>
                )}
              </div>

              {error && <div className="error-banner"><Icon name="info" size={17}/>{error}</div>}
              <div className="form-actions">
                <span className="privacy-note">Images are processed by your local API.</span>
                <button className="analyze-button" type="submit" disabled={!file || busy}>
                  {busy ? <><span className="spinner"/> Analyzing image</> : <>Run inspection <Icon name="arrow" size={17}/></>}
                </button>
              </div>
            </form>

            {result && (
              <div className="result-panel">
                <div className="result-heading"><div><div className="eyebrow">MODEL RESULT</div><h3>{result.accepted === false ? "Review required" : "Classification complete"}</h3></div><span className="success-tag"><Icon name="check" size={14}/> Saved · #{result.inspection_id ?? "—"}</span></div>
                <div className="prediction-summary">
                  <div><span className="result-label">{result.accepted === false ? "No reliable classification" : "Predicted defect"}</span><strong>{result.accepted === false ? "Uncertain / unfamiliar image" : pretty(result.predicted_class)}</strong>{result.accepted === false && <small>Closest class: {pretty(result.raw_predicted_class || "unknown")}</small>}</div>
                  <div className="score-block"><strong>{(result.confidence * 100).toFixed(1)}%</strong><span>Top softmax score</span></div>
                </div>
                <div className="probability-list">
                  {Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]).map(([name, value]) => (
                    <div className="probability-item" key={name}>
                      <div className="probability-caption"><span>{pretty(name)}</span><strong>{(value * 100).toFixed(1)}%</strong></div>
                      <div className="probability-track"><div className="probability-fill" style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }}/></div>
                    </div>
                  ))}
                </div>
                <p className="result-note">{result.note}</p>
              </div>
            )}
          </section>

          <section className="surface-card classes-card" id="analytics">
            <div className="section-heading"><div><div className="eyebrow">CLASSIFICATION LABELS</div><h2>Defect categories</h2><p>Classes supported by the NEU-CLS model.</p></div></div>
            <div className="class-list">
              {CLASSES.map((name, index) => (
                <div className="class-row" key={name}><span className={`class-index tone-${index + 1}`}>{String(index + 1).padStart(2, "0")}</span><span className="class-name">{pretty(name)}</span><span className="class-count">{defectCounts[index].count} detected</span></div>
              ))}
            </div>
            <div className="dataset-note"><span className="dataset-note-icon"><Icon name="activity" size={18}/></span><div><strong>Model information</strong><p>ResNet18 · Transfer learning · 224 × 224 input</p><small>Research prototype trained on the NEU-CLS dataset.</small></div></div>
          </section>
        </div>

        <section className="surface-card history-card" id="history">
          <div className="section-heading history-heading"><div><div className="eyebrow">ACTIVITY LOG</div><h2>Recent inspections</h2><p>Latest saved classifications from this workspace.</p></div><button className="subtle-button" onClick={refreshHistory} type="button"><Icon name="history" size={16}/> Refresh</button></div>
          {history.length === 0 ? (
            <div className="empty-state"><span className="empty-icon"><Icon name="history" size={22}/></span><strong>No inspections yet</strong><p>Your completed inspections will appear here.</p></div>
          ) : (
            <div className="table-wrap"><table><thead><tr><th>Inspection</th><th>Image file</th><th>Predicted defect</th><th>Softmax score</th><th>Date recorded</th><th>Status</th></tr></thead><tbody>
              {history.slice(0, 8).map((item) => (
                <tr key={item.id}><td className="id-cell">#{String(item.id).padStart(4, "0")}</td><td className="file-cell">{item.filename}</td><td><span className="defect-chip">{pretty(item.predicted_class)}</span></td><td><strong>{(item.confidence * 100).toFixed(1)}%</strong></td><td>{item.created_at ? new Date(item.created_at).toLocaleString() : "—"}</td><td><span className="saved-status"><span/>Saved</span></td></tr>
              ))}
            </tbody></table></div>
          )}
          {history.length > 8 && <div className="table-footer">Showing the 8 most recent of {history.length} inspections.</div>}
        </section>

        <footer className="page-footer"><span>SurfaceIQ · Industrial surface inspection prototype</span><span>Model scores are not calibrated probabilities. Validate before operational use.</span></footer>
      </main>
    </div>
  );
}
