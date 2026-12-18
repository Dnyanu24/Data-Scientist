import { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { ArrowLeft, Rocket, Zap, CheckCircle2, Clock } from 'lucide-react';
import { deploymentsApi } from '../api/client';
import { useToast } from '../contexts/ToastContext';

export default function PredictPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const navigate = useNavigate();
  return (
    <div className="page-body">
      <button className="btn btn-secondary" onClick={() => navigate(`/projects/${projectId}`)}><ArrowLeft size={16} /> Back</button>
      <h1 className="page-title">Real-time Prediction</h1>
      <PredictionPanel projectId={Number(projectId)} />
    </div>
  );
}

export function PredictionPanel({ projectId }: { projectId: number }) {
  const { addToast } = useToast();

  const [deployments, setDeployments] = useState<Array<Record<string, unknown>>>([]);
  const [selectedDeploy, setSelectedDeploy] = useState<number | null>(null);
  const [jsonInput, setJsonInput] = useState('{}');
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [history, setHistory] = useState<unknown[]>([]);
  const [loading, setLoading] = useState(false);
  const [state, setState] = useState('loading');

  useEffect(() => {
    deploymentsApi.list(projectId).then(r => {
      const active = r.data.filter((d: { status: string }) => d.status === 'active');
      setDeployments(active);
      setSelectedDeploy(active[0]?.id ?? null);
      setState('ready');
    }).catch(() => setState('error'));
  }, [projectId]);

  useEffect(() => {
    setHistory([]);
    setResult(null);
    setJsonInput('');
    if (!selectedDeploy) return;
    let ignore = false;
    deploymentsApi.history(selectedDeploy).then(r => { if (!ignore) setHistory(r.data); })
      .catch(() => { if (!ignore) addToast('Prediction history unavailable', 'error'); });
    return () => { ignore = true; };
  }, [selectedDeploy, addToast]);

  const predict = async () => {
    if (!selectedDeploy) return addToast('Select a deployment', 'error');
    setResult(null);
    let features: Record<string, unknown>;
    try {
      features = JSON.parse(jsonInput);
    } catch {
      return addToast('Invalid JSON input', 'error');
    }
    setLoading(true);
    try {
      const r = await deploymentsApi.predict(selectedDeploy, features);
      setResult(r.data);
      addToast('Prediction successful!', 'success');
      deploymentsApi.history(selectedDeploy).then((hr) => setHistory(hr.data)).catch(() => {});
    } catch (e: unknown) {
      const msg = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail || 'Prediction failed';
      addToast(typeof msg === 'string' ? msg : 'Invalid prediction request', 'error');
    } finally { setLoading(false); }
  };

  const features = deployments.find(d => d.id === selectedDeploy)?.feature_names as string[] | undefined;
  if (state === 'loading') return <p>Loading deployments…</p>;
  if (state === 'error') return <p role="alert">Could not load deployments.</p>;
  return (
    <>
      {deployments.length === 0 ? (
        <div className="empty-state">
          <div className="empty-icon"><Rocket size={32} /></div>
          <div className="empty-title">No active deployments</div>
          <div className="empty-desc">Deploy a trained model first from the project page</div>
        </div>
      ) : (
        <div className="grid-2" style={{ alignItems: 'flex-start' }}>
          {/* Input Panel */}
          <div>
            <div className="card" style={{ marginBottom: 16 }}>
              <div className="card-title" style={{ marginBottom: 16 }}>Select Deployment</div>
              <select disabled={loading} className="form-select" value={selectedDeploy || ''} onChange={(e) => setSelectedDeploy(Number(e.target.value))}>
                {deployments.map((d) => (
                  <option key={d.id as number} value={d.id as number}>
                    {d.endpoint_name as string} ({d.status as string})
                  </option>
                ))}
              </select>
            </div>

            <div className="card">
              <div className="card-header">
                <div className="card-title">Input Features (JSON)</div>

              </div>
              {features?.length ? <p>Required features — {features.join(', ')}</p> : null}
              <textarea
                className="form-textarea"
                style={{ fontFamily: 'var(--font-mono)', minHeight: 240, fontSize: 13 }}
                value={jsonInput}
                onChange={(e) => setJsonInput(e.target.value)}
                placeholder="Enter a JSON object or an array of rows"
              />
              <button className="btn btn-primary w-full" style={{ marginTop: 12, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8 }} onClick={predict} disabled={loading}>
                {loading ? <span className="spinner" /> : <Zap size={16} />}
                {loading ? 'Predicting...' : 'Run Prediction'}
              </button>
            </div>
          </div>

          {/* Output Panel */}
          <div>
            {result && (
              <div className="card" style={{ marginBottom: 16, borderColor: 'var(--success)' }}>
                <div className="card-title" style={{ marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8, color: '#16a34a' }}>
                  <CheckCircle2 size={18} /> Prediction Result
                </div>
                <div style={{ marginBottom: 12 }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>PREDICTION</div>
                  <div style={{ fontSize: 32, fontWeight: 800, color: 'var(--primary)', fontFamily: 'var(--font-mono)' }}>
                    {String(result.prediction)}
                  </div>
                </div>
                {Boolean(result.probability) && (
                  <div style={{ marginBottom: 12 }}>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>PROBABILITY</div>
                    <div style={{ fontSize: 16, fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>
                      {JSON.stringify(result.probability, null, 2)}
                    </div>
                  </div>
                )}
                <div style={{ display: 'flex', gap: 16, fontSize: 12, color: 'var(--text-muted)', alignItems: 'center' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}><Zap size={14} /> {result.latency_ms as number}ms</span>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}><Clock size={14} /> {new Date(result.timestamp as string).toLocaleTimeString()}</span>
                </div>
              </div>
            )}

            {/* Prediction History */}
            {history.length > 0 && (
              <div className="card">
                <div className="card-title" style={{ marginBottom: 16 }}>Recent Predictions</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 320, overflowY: 'auto' }}>
                  {(history as Array<Record<string, unknown>>).slice(0, 10).map((h) => (
                    <div key={h.id as number} style={{
                      padding: '10px 12px', background: 'var(--bg-input)', borderRadius: 8,
                      fontSize: 13, display: 'flex', justifyContent: 'space-between', alignItems: 'center'
                    }}>
                      <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--primary)' }}>
                        {JSON.stringify((h.prediction as Record<string, unknown>)?.prediction ?? h.prediction)}
                      </span>
                      <div style={{ display: 'flex', gap: 8, fontSize: 11, color: 'var(--text-muted)' }}>
                        <span>{h.latency_ms as number}ms</span>
                        <span>{new Date(h.created_at as string).toLocaleTimeString()}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
