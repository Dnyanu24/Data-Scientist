import { useEffect, useState, useCallback, useRef } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import {
  projectsApi,
  datasetsApi,
  recommendationsApi,
  experimentsApi,
  deploymentsApi,
  tasksApi,
} from '../api/client';
import { PredictionPanel } from './PredictPage';
import { primaryMetric, type Experiment } from '../api/records';
import { useToast } from '../contexts/ToastContext';
import {
  Upload, Search, Fingerprint, Sparkles, Target,
  SlidersHorizontal, Bot, BarChart3, Rocket,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from 'recharts';

const PHASES = [
  { key: 'created', label: '1. Ingestion', IconComp: Upload },
  { key: 'uploaded', label: '2. Understanding', IconComp: Search },
  { key: 'profiled', label: '3. Fingerprint', IconComp: Fingerprint },
  { key: 'fingerprinted', label: '4. Meta-Learn', IconComp: Sparkles },
  { key: 'recommended', label: '5. Recommend', IconComp: Target },
  { key: 'preprocessing', label: '6. Preprocess', IconComp: SlidersHorizontal },
  { key: 'training', label: '7. Training', IconComp: Bot },
  { key: 'trained', label: '8. Evaluation', IconComp: BarChart3 },
  { key: 'deployed', label: '9. Deployed', IconComp: Rocket },
];

interface Column { name: string; detected_type?: string; dtype: string; missing_pct: number }
interface Recommendation { id: number; algorithm_name: string; recommendation_score: number; reasoning?: string }
interface Match { id: number; problem_type: string; similarity_score: number; best_algorithm: string }
interface Pipeline { applied: boolean; pipeline_steps?: { step: string; strategy?: string; columns?: string[] }[] }

const PHASE_ORDER = PHASES.map((p) => p.key);

const PIE_COLORS = ['#0284c7', '#38bdf8', '#818cf8', '#34d399', '#f59e0b'];

type ActiveTask = { id: number; type: string; progress: number; message: string } | null;

export default function ProjectPage() {
  const { id } = useParams<{ id: string }>();
  const projectId = Number(id);
  const { addToast } = useToast();
  const navigate = useNavigate();

  const [project, setProject] = useState<Record<string, unknown> | null>(null);
  const [dataset, setDataset] = useState<Record<string, unknown> | null>(null);
  const [recommendations, setRecommendations] = useState<Recommendation[]>([]);
  const [leaderboard, setLeaderboard] = useState<unknown[]>([]);
  const [similarDatasets, setSimilarDatasets] = useState<Match[]>([]);
  const [activeTask, setActiveTask] = useState<ActiveTask>(null);
  const [activeTab, setActiveTab] = useState('overview');
  const [uploading, setUploading] = useState(false);
  const [preview, setPreview] = useState<{ columns: string[]; data: Record<string, unknown>[] } | null>(null);
  const [fingerprint, setFingerprint] = useState<Record<string, number | string> | null>(null);
  const [pipeline, setPipeline] = useState<Pipeline | null>(null);
  const [runs, setRuns] = useState<Experiment[]>([]);
  const [unavailable, setUnavailable] = useState<string[]>([]);
  const [loadFailed, setLoadFailed] = useState(false);

  const fileRef = useRef<HTMLInputElement>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const loadProject = useCallback(async () => {
    try {
      const r = await projectsApi.get(projectId);
      setLoadFailed(false);
      setProject(r.data);
      return r.data;
    } catch {
      setLoadFailed(true);
      addToast('Failed to load project', 'error');
      return null;
    }
  }, [projectId, addToast]);

  const pollTask = useCallback(
    (taskId: number, onDone?: () => void, autoFollow = true) => {
      if (pollRef.current) clearInterval(pollRef.current);
      let currentTaskId = taskId;
      let consecutiveErrors = 0;

      const tick = async () => {
        try {
          const r = await tasksApi.get(currentTaskId);
          consecutiveErrors = 0;
          const t = r.data;
          setActiveTask({ id: currentTaskId, type: t.task_type, progress: t.progress, message: t.message || '' });

          if (t.status === 'completed' || t.status === 'failed') {
            if (t.status === 'completed') {
              // Reload project from DB
              try { await loadProject(); } catch (e) { console.warn('[pollTask] loadProject graceful:', e); }

              // ── 1. Direct chained task lookup from task response payload ──
              const chainedTaskId =
                t.next_task_id ||
                t.active_task_id ||
                t.result?.next_task_id ||
                t.result?.active_task_id ||
                t.project?.active_task_id ||
                t.project?.next_task_id;

              if (chainedTaskId && Number(chainedTaskId) !== currentTaskId) {
                console.info(`[pollTask] Auto-following direct chained task ID: ${chainedTaskId}`);
                addToast('Pipeline advancing to next phase…', 'info');
                currentTaskId = Number(chainedTaskId);
                return;
              }

              // ── 2. Fallback: detect next pending/running task for project ──
              if (autoFollow) {
                try {
                  const tasksRes = await tasksApi.listByProject(projectId);
                  const allTasks: Array<{ id: number; status: string; task_type: string; created_at: string }> =
                    tasksRes.data || [];
                  const nextTask = allTasks
                    .filter((tk) => tk.id !== currentTaskId && (tk.status === 'pending' || tk.status === 'running'))
                    .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime())[0];

                  if (nextTask) {
                    console.info(`[pollTask] Auto-following chained task from project: ${nextTask.task_type} (id=${nextTask.id})`);
                    addToast(`Pipeline advancing: ${nextTask.task_type.replace(/_/g, ' ')}…`, 'info');
                    currentTaskId = nextTask.id;
                    return;
                  }
                } catch (e) {
                  console.warn('[pollTask] autoFollow listByProject failed gracefully:', e);
                }
              }

              // No chained task found — pipeline segment done
              clearInterval(pollRef.current!);
              pollRef.current = null;
              setActiveTask(null);
              if (onDone) {
                try { await onDone(); } catch (e) { console.warn('[pollTask] onDone graceful:', e); }
              }
              addToast('Pipeline stage completed!', 'success');
            } else {
              // Failed
              clearInterval(pollRef.current!);
              pollRef.current = null;
              setActiveTask(null);
              await loadProject();
              addToast(`Task failed: ${t.message || 'Unknown error'}`, 'error');
            }
          }
        } catch (err) {
          consecutiveErrors++;
          console.warn(`[pollTask] Network glitch polling task ${currentTaskId} (${consecutiveErrors}/5):`, err);
          if (consecutiveErrors >= 5) {
            clearInterval(pollRef.current!);
            pollRef.current = null;
            setActiveTask(null);
            addToast('Task polling lost connectivity after 5 retries', 'error');
          }
        }
      };

      // Run once immediately, then every 2s
      tick();
      pollRef.current = setInterval(tick, 2000);
    },
    [loadProject, addToast, projectId]
  );

  useEffect(() => {
    loadProject();
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, [loadProject]);

  useEffect(() => {
    if (!project || project.id !== projectId) return;
    let cancelled = false;
    setUnavailable([]);
    const read = async <T,>(name: string, request: Promise<{ data: T }>, apply: (value: T) => void, optional = false) => {
      try {
        const { data } = await request;
        if (!cancelled) apply(data);
      } catch (error) {
        if (cancelled || (optional && (error as { response?: { status: number } }).response?.status === 404)) return;
        setUnavailable(previous => [...previous, name]);
      }
    };
    setPreview(null);
    setFingerprint(null);
    setSimilarDatasets([]);
    setPipeline(null);
    setRecommendations([]);
    setLeaderboard([]);
    setRuns([]);
    read('datasets', datasetsApi.listByProject(projectId), data => {
      const latest = data[0];
      setDataset(latest ?? null);
      if (!latest) return;
      read('preview', datasetsApi.preview(latest.id, 1, 10), setPreview);
      read('fingerprint', datasetsApi.getFingerprint(latest.id), setFingerprint, true);
      read('similarity', datasetsApi.getSimilar(latest.id), result => setSimilarDatasets(result.similar_datasets));
    });
    read('recommendations', recommendationsApi.list(projectId), setRecommendations);
    read('preprocessing', recommendationsApi.getPreprocessing(projectId), setPipeline, true);
    read('experiments', experimentsApi.listExperiments(projectId), setRuns);
    read('leaderboard', experimentsApi.leaderboard(projectId), setLeaderboard);
    return () => { cancelled = true; };
  }, [project, projectId]);

  const uploadDataset = async (file: File) => {
    setUploading(true);
    const fd = new FormData();
    fd.append('project_id', String(projectId));
    fd.append('file', file);
    try {
      const r = await datasetsApi.upload(fd);
      const uploaded = r.data;
      setDataset(uploaded);
      setPreview(null);
      addToast('Dataset uploaded', 'success');
      loadProject();
      const taskId: number | null = uploaded.task_id || uploaded.auto_profile_task_id || null;
      if (taskId) {
        addToast('Profiling auto-started! Monitoring pipeline…', 'info');
        pollTask(taskId);
      } else if (uploaded.id) {
        // Fallback: manually trigger profiling
        try {
          const profRes = await datasetsApi.profile(uploaded.id);
          const profTaskId = profRes.data?.task_id;
          if (profTaskId) {
            addToast('Profiling initiated! Monitoring pipeline…', 'info');
            pollTask(profTaskId, () => {
              loadProject();
            }, true /* autoFollow */);
          }
        } catch {
          addToast('Could not start profiling automatically', 'error');
        }
      }
    } catch {
      addToast('Upload failed. Please ensure file is valid CSV or Excel.', 'error');
    } finally {
      setUploading(false);
    }
  };

  const triggerProfile = async () => {
    if (!dataset) return;
    try {
      const r = await datasetsApi.profile((dataset as { id: number }).id);
      addToast('Statistical profiling initiated — pipeline will auto-advance…', 'info');
      pollTask(r.data.task_id, loadProject, true /* autoFollow */);
    } catch {
      addToast('Profiling failed to initiate', 'error');
    }
  };

  const triggerFingerprint = async () => {
    if (!dataset) return;
    const dsId = (dataset as { id: number }).id;
    try {
      const r = await datasetsApi.fingerprint(dsId);
      addToast('Extracting meta-features & fingerprint — pipeline will auto-advance…', 'info');
      pollTask(r.data.task_id);
    } catch {
      addToast('Fingerprinting failed', 'error');
    }
  };

  const triggerRecommendations = async () => {
    try {
      const r = await recommendationsApi.trigger(projectId);
      addToast('Running hybrid AI algorithm recommendation...', 'info');
      pollTask(r.data.task_id);
    } catch {
      addToast('Recommendation failed', 'error');
    }
  };

  const triggerPreprocessing = async () => {
    try {
      const r = await recommendationsApi.generatePreprocessing(projectId);
      addToast('Generating adaptive preprocessing pipeline...', 'info');
      pollTask(r.data.task_id, loadProject);
    } catch {
      addToast('Preprocessing pipeline failed', 'error');
    }
  };

  const triggerTraining = async () => {
    try {
      const r = await experimentsApi.startTraining(projectId);
      addToast('Starting 3-stage training & hyperparameter optimization...', 'info');
      pollTask(r.data.task_id);
    } catch {
      addToast('Training failed to start', 'error');
    }
  };

  const deployBestModel = async () => {
    const best = (leaderboard as Array<{ id: number; is_best?: boolean }>).find((m) => m.is_best) || (leaderboard as Array<{ id: number; is_best?: boolean }>)[0];
    if (!best) return addToast('No trained models available to deploy', 'error');
    try {
      await deploymentsApi.deploy(best.id);
      addToast('Deployment activated.', 'success');
      loadProject();
    } catch {
      addToast('Deployment failed', 'error');
    }
  };

  const handleSetBestModel = async (modelId: number) => {
    try {
      await experimentsApi.setBest(modelId);
      addToast('Champion model set! Advanced to Phase 9 (Deployed).', 'success');
      await loadProject();
    } catch {
      addToast('Failed to set champion model', 'error');
    }
  };

  if (loadFailed) return <p role="alert">Project unavailable.</p>;
  if (!project) {
    return (
      <div className="loading-center">
        <span className="spinner" style={{ width: 44, height: 44 }} />
      </div>
    );
  }

  const p = project as Record<string, unknown>;
  const currentPhaseIdx = PHASE_ORDER.indexOf(p.phase as string);
  const ds = dataset as Record<string, unknown> | null;

  const columns = (ds?.columns_info as Column[] | undefined) ?? [];
  const profile = ds?.profile_report as { overview?: { total_missing_percentage?: number } } | undefined;
  const missing = profile?.overview?.total_missing_percentage;
  const missingData = columns.map(c => ({ name: c.name, missing: c.missing_pct }));
  const typeCounts = new Map<string, number>();
  for (const column of columns) {
    const name = column.detected_type || column.dtype;
    typeCounts.set(name, (typeCounts.get(name) ?? 0) + 1);
  }
  const dataTypeData = Array.from(typeCounts, ([name, value]) => ({ name, value }));
  const progress = Math.round(Number(activeTask?.progress ?? p.phase_progress ?? 0) * 100);

  return (
    <div className="page-body">
      {/* Project Top Header */}
      <div className="page-header" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 4 }}>
            <button className="btn btn-secondary btn-sm" onClick={() => navigate('/')}>
              ← Back
            </button>
            <h1 className="page-title">{p.name as string}</h1>
            <span className="badge badge-primary">{p.problem_type as string || 'Undetermined'}</span>
          </div>
          <p className="page-desc">
            🎯 Business Goal: {p.business_goal as string || p.description as string || 'No goal specified.'}
          </p>
        </div>

        <div style={{ display: 'flex', gap: 10 }}>
          <button
            className="btn btn-secondary"
            onClick={() => navigate(`/projects/${projectId}/chat`)}
          >
            💬 AI Data Scientist Chat
          </button>
          <button className="btn btn-primary" disabled={!ds || Boolean(activeTask)} onClick={triggerTraining}>
            🚀 Run Training & AutoML
          </button>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 24, padding: '18px 24px' }}>
        <div className="phase-bar">
          {PHASES.map((ph, i) => {
            const isDeployed = p.phase === 'deployed';
            const isCompleted = isDeployed ? true : (p.phase === 'trained' ? i <= currentPhaseIdx : i < currentPhaseIdx);
            const isActive = isDeployed ? false : (p.phase === 'trained' ? i === currentPhaseIdx + 1 : i === currentPhaseIdx);
            return (
              <div
                key={ph.key}
                className={`phase-step ${isCompleted ? 'completed' : ''} ${isActive ? 'active' : ''}`}
              >
                <div className="phase-dot">{isCompleted ? '✓' : <ph.IconComp size={14} />}</div>
                <div className="phase-label">{ph.label}</div>
              </div>
            );
          })}
        </div>

        <div
          style={{
            marginTop: 14,
            display: 'flex',
            justifyContent: 'space-between',
            fontSize: 12.5,
            color: '#475569',
            fontWeight: 600,
          }}
        >
          <span>{p.phase_message as string || String(p.phase)}</span>
          <span style={{ color: '#0284c7' }}>{progress}%</span>
        </div>
        <div className="progress-bar" style={{ marginTop: 6 }}>
          <div
            className="progress-fill animated"
            style={{ width: `${progress}%` }}
          />
        </div>
      </div>

      {unavailable.length > 0 && <p className="card" role="alert">Unavailable — {unavailable.join(', ')}</p>}
      {/* Active Polling Task Alert */}
      {activeTask && (
        <div
          className="card"
          style={{
            marginBottom: 24,
            borderColor: '#38bdf8',
            background: '#f0f9ff',
            boxShadow: '0 4px 16px rgba(56, 189, 248, 0.2)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
            <span className="spinner" style={{ width: 28, height: 28 }} />
            <div style={{ flex: 1 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, fontWeight: 700, color: '#0369a1' }}>
                <span>Phase Running: {activeTask.type}</span>
                <span>{progress}%</span>
              </div>
              <div style={{ fontSize: 13, color: '#475569', marginTop: 3 }}>{activeTask.message}</div>
              <div className="progress-bar" style={{ marginTop: 8, height: 6 }}>
                <div className="progress-fill" style={{ width: `${progress}%` }} />
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="tabs-nav">
        {[
          { key: 'overview', label: '📁 Dataset & Upload' },
          { key: 'eda', label: '📊 Data Quality & EDA' },
          { key: 'fingerprint', label: '🧬 Dataset Fingerprint' },
          { key: 'similarity', label: '🔍 Historical Similarity' },
          { key: 'recommendations', label: '🎯 Recommendations' },
          { key: 'preprocessing', label: '⚙️ Preprocessing' },
          { key: 'training', label: '🤖 Training & AutoML' },
          { key: 'leaderboard', label: '🏆 Leaderboard & Deploy' },
          { key: 'predict', label: '⚡ Real-Time Predict' },
        ].map((t) => (
          <button
            key={t.key}
            className={`tab-btn ${activeTab === t.key ? 'active' : ''}`}
            onClick={() => setActiveTab(t.key)}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* ───────────────── TAB 1: DATASET & UPLOAD ───────────────── */}
      {activeTab === 'overview' && (
        <div>
          {/* 4 Stat Chips */}
          <div className="stats-grid">
            <div className="stat-card">
              <div className="stat-info">
                <span className="stat-label">Total Rows</span>
                <span className="stat-value">{profile && ds?.num_rows != null ? Number(ds.num_rows).toLocaleString() : '—'}</span>
              </div>
              <div className="stat-icon-wrapper blue">📈</div>
            </div>
            <div className="stat-card">
              <div className="stat-info">
                <span className="stat-label">Total Columns</span>
                <span className="stat-value">{String(ds?.num_columns ?? '—')}</span>
              </div>
              <div className="stat-icon-wrapper cyan">📋</div>
            </div>
            <div className="stat-card">
              <div className="stat-info">
                <span className="stat-label">Missing Values</span>
                <span className="stat-value">{missing != null ? `${missing}%` : '—'}</span>
              </div>
              <div className="stat-icon-wrapper indigo">⚠️</div>
            </div>
            <div className="stat-card">
              <div className="stat-info">
                <span className="stat-label">File Size</span>
                <span className="stat-value">
                  {ds?.file_size != null ? `${(Number(ds.file_size) / 1024).toFixed(1)} KB` : '—'}
                </span>
              </div>
              <div className="stat-icon-wrapper green">💾</div>
            </div>
          </div>

          <div className="grid-2">
            {/* Upload Zone */}
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">📤 Upload Dataset</h3>
                <span className="badge badge-primary">Phase 1 Ingestion</span>
              </div>

              <p className="card-subtitle">Uploading starts profiling, training and automatic deployment of the selected model.</p>
              <input
                disabled={uploading || Boolean(activeTask)}
                ref={fileRef}
                type="file"
                accept=".csv,.xlsx,.xls"
                style={{ display: 'none' }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) uploadDataset(f);
                }}
              />

              <div className="upload-dropzone" onClick={() => fileRef.current?.click()}>
                <div className="upload-icon-circle">📂</div>
                <div style={{ fontWeight: 700, fontSize: 15, color: '#0f172a' }}>
                  {uploading ? 'Ingesting Dataset...' : 'Choose a file to upload'}
                </div>
                <p style={{ fontSize: 13, color: '#64748b' }}>
                  Supported formats: CSV, Excel (.xlsx, .xls)
                </p>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={uploading || Boolean(activeTask)}
                  style={{ marginTop: 8 }}
                >
                  {uploading && <span className="spinner" style={{ width: 14, height: 14 }} />}
                  {uploading ? 'Processing...' : 'Browse Files'}
                </button>
              </div>

              {ds && (
                <div style={{ marginTop: 18, display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                  <button className="btn btn-secondary btn-sm" disabled={Boolean(activeTask)} onClick={triggerProfile}>
                    🔍 Run Profiler
                  </button>
                  <button className="btn btn-secondary btn-sm" disabled={Boolean(activeTask)} onClick={triggerFingerprint}>
                    🧬 Generate Fingerprint
                  </button>
                  <button className="btn btn-primary btn-sm" disabled={Boolean(activeTask)} onClick={triggerRecommendations}>
                    🎯 Get Algorithm Recommendations
                  </button>
                </div>
              )}
            </div>

            {/* Upload Guidelines */}
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">📋 Upload Guidelines</h3>
                <span className="badge badge-success">Automated Validation</span>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div className="guideline-item">
                  <span className="guideline-check">✓</span>
                  <div>
                    <strong>CSV or Excel format</strong>
                    <div style={{ fontSize: 12, color: '#64748b' }}>Comma-separated files or Excel workbooks.</div>
                  </div>
                </div>
                <div className="guideline-item">
                  <span className="guideline-check">✓</span>
                  <div>
                    <strong>No completely empty columns</strong>
                    <div style={{ fontSize: 12, color: '#64748b' }}>Columns with 100% missing values will be flagged during profiling.</div>
                  </div>
                </div>
                <div className="guideline-item">
                  <span className="guideline-check">✓</span>
                  <div>
                    <strong>Valid Data Types</strong>
                    <div style={{ fontSize: 12, color: '#64748b' }}>Automatic inference of Numeric, Categorical, Datetime, and Text fields.</div>
                  </div>
                </div>
                <div className="guideline-item">
                  <span className="guideline-check">✓</span>
                  <div>
                    <strong>Target Column Specification</strong>
                    <div style={{ fontSize: 12, color: '#64748b' }}>Choose the exact column name when creating your project.</div>
                  </div>
                </div>
                <div className="guideline-item">
                  <span className="guideline-check">✓</span>
                  <div>
                    <strong>Current target</strong>
                    <div style={{ fontSize: 12, color: '#64748b' }}>{String(p.target_column || 'Not selected')}</div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Dataset Preview & Column Info Table */}
          <div className="card" style={{ marginTop: 24 }}>
            <div className="card-header">
              <div>
                <h3 className="card-title">Column Information & Preview</h3>
                <p className="card-subtitle">{String(ds?.original_filename ?? 'No dataset uploaded')}</p>
              </div>
              {preview?.columns && (
                <span className="badge badge-primary">{preview.columns.length} Columns Detected</span>
              )}
            </div>

            {preview && preview.data.length > 0 ? (
              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      {preview.columns.map((col) => (
                        <th key={col}>{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {preview.data.map((row, idx) => (
                      <tr key={idx}>
                        {preview.columns.map((col) => (
                          <td key={col} style={{ whiteSpace: 'nowrap' }}>
                            {String(row[col] ?? '—')}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div style={{ textAlign: 'center', padding: '32px 16px', color: '#64748b' }}>
                No preview rows available.
              </div>
            )}
          </div>
        </div>
      )}

      {/* ───────────────── TAB 2: DATA QUALITY & EDA ───────────────── */}
      {activeTab === 'eda' && !profile && <p className="card">Waiting for a completed dataset profile.</p>}
      {activeTab === 'eda' && profile && (
        <div className="grid-2">
          {/* Missing Values Chart */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Missing Values Distribution</h3>
              <span className="badge badge-primary">Data Quality</span>
            </div>
            <div style={{ height: 260, width: '100%' }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={missingData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} unit="%" />
                  <Tooltip
                    contentStyle={{ background: '#ffffff', border: '1px solid #bfdbfe', borderRadius: 8 }}
                  />
                  <Bar dataKey="missing" fill="#0284c7" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Data Types Donut Chart */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Data Types Breakdown</h3>
              <span className="badge badge-accent">Schema Inference</span>
            </div>
            <div style={{ height: 260, width: '100%', display: 'flex', alignItems: 'center' }}>
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={dataTypeData}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={90}
                    paddingAngle={5}
                    dataKey="value"
                    label={({ name, value }) => `${name}: ${value}`}
                  >
                    {dataTypeData.map((_, index) => (
                      <Cell key={`cell-${index}`} fill={PIE_COLORS[index % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'fingerprint' && (
        <section className="card">
          <h3 className="card-title">Dataset fingerprint</h3>
          {!fingerprint ? <p>No fingerprint available for this dataset.</p> :
            <div className="table-container"><table><tbody>
              {Object.entries(fingerprint).filter(([key, value]) =>
                !['id', 'project_id', 'dataset_id', 'created_at', 'fingerprint_data'].includes(key) && value != null
              ).map(([key, value]) => <tr key={key}><th>{key.replace(/_/g, ' ')}</th><td>{value}</td></tr>)}
            </tbody></table></div>}
        </section>
      )}

      {activeTab === 'similarity' && (
        <section className="card table-container">
          <h3 className="card-title">Similar training histories from other projects</h3>
          {similarDatasets.length === 0 ? <p>No matching history available.</p> :
            <table><thead><tr><th>History</th><th>Problem</th><th>Cosine similarity</th><th>Best algorithm</th></tr></thead>
              <tbody>{similarDatasets.map(item => <tr key={item.id}>
                <td>#{item.id}</td><td>{item.problem_type}</td><td>{item.similarity_score}</td><td>{item.best_algorithm}</td>
              </tr>)}</tbody>
            </table>}
        </section>
      )}

      {activeTab === 'recommendations' && (
        <section className="card table-container">
          <h3 className="card-title">Algorithm recommendations</h3>
          <p className="card-subtitle">Heuristic ranking for the project. Model evaluation is shown separately on the leaderboard.</p>
          {!recommendations.length ? <p>No recommendations recorded yet.</p> :
            <table><thead><tr><th>Algorithm</th><th>Ranking score</th><th>Reasoning</th></tr></thead>
              <tbody>{recommendations.map(r => <tr key={r.id}>
                <td>{r.algorithm_name}</td><td>{r.recommendation_score}</td><td>{r.reasoning ?? '—'}</td>
              </tr>)}</tbody>
            </table>}
        </section>
      )}

      {activeTab === 'preprocessing' && (
        <section className="card">
          <div className="card-header">
            <h3 className="card-title">Preprocessing pipeline</h3>
            <button className="btn btn-primary" disabled={!fingerprint || Boolean(activeTask)} onClick={triggerPreprocessing}>
              Generate pipeline and train
            </button>
          </div>
          {!pipeline ? <p>No preprocessing configuration recorded yet.</p> : <>
            <p>{pipeline.applied ? 'Applied' : 'Configured'}</p>
            <div className="table-container"><table>
              <thead><tr><th>Step</th><th>Strategy</th><th>Columns</th></tr></thead>
              <tbody>{pipeline.pipeline_steps?.map((step, index) => <tr key={index}>
                <td>{step.step}</td><td>{step.strategy ?? '—'}</td><td>{step.columns?.join(', ') || '—'}</td>
              </tr>)}</tbody>
            </table></div>
          </>}
        </section>
      )}

      {activeTab === 'training' && (
        <section className="card table-container">
          <div className="card-header">
            <h3 className="card-title">Training runs</h3>
            <button className="btn btn-secondary" onClick={loadProject}>Refresh</button>
          </div>
          {!runs.length ? <p>No experiments recorded yet.</p> :
            <table><thead><tr><th>Run</th><th>Algorithm</th><th>Stage</th><th>Time (s)</th><th>Recorded metric</th><th>Status</th></tr></thead>
              <tbody>{runs.map(r => <tr key={r.id}>
                <td>#{r.id}</td><td>{r.algorithm_name}</td><td>{r.training_stage ?? '—'}</td>
                <td>{r.training_time ?? '—'}</td><td>{primaryMetric(r.metrics)}</td><td>{r.status}</td>
              </tr>)}</tbody>
            </table>}
        </section>
      )}

      {/* ───────────────── TAB 8: LEADERBOARD & DEPLOY ───────────────── */}
      {activeTab === 'leaderboard' && (() => {
        const modelsList = (leaderboard as any[]) || [];
        const bestModel = modelsList.find((m) => m.is_best) || modelsList[0] || null;
        const isReg =
          (project?.problem_type && String(project.problem_type).toLowerCase().includes('regression')) ||
          (bestModel?.metrics && ('r2' in bestModel.metrics || 'rmse' in bestModel.metrics || 'mse' in bestModel.metrics));

        return (
          <div>
            {/* Best Model Highlight Card */}
            {bestModel ? (
              <div
                className="card"
                style={{
                  marginBottom: 20,
                  background: 'linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%)',
                  border: '2px solid #38bdf8',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span className="badge badge-success">
                        {bestModel.is_best ? '👑 Champion Model' : '🌟 Top Performing Candidate'}
                      </span>
                      <span className="badge badge-primary">Model #{bestModel.id}</span>
                      <span className="badge badge-secondary">{bestModel.status}</span>
                    </div>
                    <h2 style={{ fontSize: 22, fontWeight: 800, color: '#0f172a', marginTop: 6 }}>
                      {bestModel.name || bestModel.algorithm_name}
                    </h2>
                    <p style={{ fontSize: 13.5, color: '#475569', marginTop: 4 }}>
                      {isReg ? (
                        <>
                          R² Score: <strong style={{ color: '#0284c7' }}>{bestModel.metrics?.r2 != null ? Number(bestModel.metrics.r2).toFixed(4) : 'N/A'}</strong> · RMSE: <strong>{bestModel.metrics?.rmse != null ? Number(bestModel.metrics.rmse).toLocaleString() : 'N/A'}</strong> · MAE: <strong>{bestModel.metrics?.mae != null ? Number(bestModel.metrics.mae).toLocaleString() : 'N/A'}</strong> · MSE: <strong>{bestModel.metrics?.mse != null ? Number(bestModel.metrics.mse).toLocaleString() : 'N/A'}</strong>
                        </>
                      ) : (
                        <>
                          Accuracy: <strong style={{ color: '#0284c7' }}>{bestModel.metrics?.accuracy != null ? (Number(bestModel.metrics.accuracy) * 100).toFixed(1) + '%' : 'N/A'}</strong> · F1 Score: <strong>{bestModel.metrics?.f1_score != null ? Number(bestModel.metrics.f1_score).toFixed(4) : 'N/A'}</strong> · ROC-AUC: <strong>{bestModel.metrics?.auc_roc != null ? Number(bestModel.metrics.auc_roc).toFixed(4) : 'N/A'}</strong>
                        </>
                      )}
                    </p>
                  </div>
                  <div style={{ display: 'flex', gap: 8 }}>
                    {!bestModel.is_best && (
                      <button className="btn btn-outline-primary" onClick={() => handleSetBestModel(bestModel.id)}>
                        👑 Set as Champion
                      </button>
                    )}
                    <button className="btn btn-primary btn-lg" onClick={deployBestModel}>
                      🚀 Deploy Model to Endpoint
                    </button>
                  </div>
                </div>
              </div>
            ) : (
              <div className="card" style={{ marginBottom: 20, textAlign: 'center', padding: '30px 20px' }}>
                <p style={{ fontSize: 16, color: '#475569', marginBottom: 12 }}>
                  No models trained yet. Start 3-stage training to evaluate real Scikit-Learn, XGBoost, and LightGBM models.
                </p>
                <button className="btn btn-primary" disabled={!ds || Boolean(activeTask)} onClick={triggerTraining}>
                  🚀 Start Training Pipeline
                </button>
              </div>
            )}

            {/* Model Comparison Table */}
            <div className="card">
              <div className="card-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <h3 className="card-title">Model Comparison & Leaderboard ({modelsList.length} Models)</h3>
                  <p style={{ fontSize: 12.5, color: '#64748b', margin: 0 }}>
                    Recorded scores may include older runs evaluated on training data. Validate on independent data before use.
                  </p>
                </div>
                <span className="badge badge-primary">
                  {isReg ? 'Regression Metrics' : 'Classification Metrics'}
                </span>
              </div>

              <div className="table-container">
                <table>
                  <thead>
                    <tr>
                      <th style={{ width: 60 }}>ID</th>
                      <th>Model Name</th>
                      <th>Algorithm</th>
                      {isReg ? (
                        <>
                          <th>R² Score</th>
                          <th>RMSE</th>
                          <th>MAE</th>
                        </>
                      ) : (
                        <>
                          <th>Accuracy</th>
                          <th>Precision</th>
                          <th>Recall</th>
                          <th>F1 Score</th>
                        </>
                      )}
                      <th>Stage</th>
                      <th>Status</th>
                      <th style={{ textAlign: 'right' }}>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {modelsList.length === 0 ? (
                      <tr>
                        <td colSpan={isReg ? 8 : 9} style={{ textAlign: 'center', padding: 30, color: '#64748b' }}>
                          No models evaluated yet.
                        </td>
                      </tr>
                    ) : (
                      modelsList.map((m: any) => {
                        const isChampion = Boolean(m.is_best);
                        const metrics = m.metrics || {};
                        return (
                          <tr key={m.id} style={{ background: isChampion ? '#f0f9ff' : 'transparent' }}>
                            <td style={{ fontWeight: 600, color: '#64748b' }}>#{m.id}</td>
                            <td style={{ fontWeight: 700, color: '#0f172a' }}>
                              {m.name}{' '}
                              {isChampion && <span className="badge badge-success">👑 Champion</span>}
                            </td>
                            <td>
                              <span className="badge badge-secondary">{m.algorithm_name}</span>
                            </td>
                            {isReg ? (
                              <>
                                <td>
                                  <strong style={{ color: metrics.r2 != null ? '#0284c7' : '#64748b' }}>
                                    {metrics.r2 != null ? Number(metrics.r2).toFixed(4) : '-'}
                                  </strong>
                                </td>
                                <td>{metrics.rmse != null ? Number(metrics.rmse).toLocaleString() : '-'}</td>
                                <td>{metrics.mae != null ? Number(metrics.mae).toLocaleString() : '-'}</td>
                              </>
                            ) : (
                              <>
                                <td>{metrics.accuracy != null ? (Number(metrics.accuracy) * 100).toFixed(1) + '%' : '-'}</td>
                                <td>{metrics.precision != null ? (Number(metrics.precision) * 100).toFixed(1) + '%' : '-'}</td>
                                <td>{metrics.recall != null ? (Number(metrics.recall) * 100).toFixed(1) + '%' : '-'}</td>
                                <td>
                                  <strong style={{ color: '#0284c7' }}>
                                    {metrics.f1_score != null ? Number(metrics.f1_score).toFixed(4) : '-'}
                                  </strong>
                                </td>
                              </>
                            )}
                            <td>
                              <span className="badge badge-outline">{m.training_stage || '—'}</span>
                            </td>
                            <td>
                              <span className="badge badge-success">{m.status}</span>
                            </td>
                            <td style={{ textAlign: 'right' }}>
                              <div style={{ display: 'inline-flex', gap: 6 }}>
                                {!isChampion ? (
                                  <button
                                    className="btn btn-sm btn-primary"
                                    onClick={() => handleSetBestModel(m.id)}
                                  >
                                    👑 Set Best
                                  </button>
                                ) : (
                                  <button className="btn btn-sm btn-success" disabled>
                                    ✓ Active Best
                                  </button>
                                )}
                                <button
                                  className="btn btn-sm btn-outline-primary"
                                  onClick={() => navigate(`/projects/${projectId}/model/${m.id}`)}
                                >
                                  Details
                                </button>
                              </div>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        );
      })()}

      {activeTab === 'predict' && <PredictionPanel key={projectId} projectId={projectId} />}
    </div>
  );
}
