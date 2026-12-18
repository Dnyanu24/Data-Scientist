import { useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { monitoringApi } from '../api/client';
import { useRecords } from '../api/records';
import { useToast } from '../contexts/ToastContext';

interface Endpoint {
  id: number;
  endpoint_name: string;
  status: string;
}

interface Monitoring {
  deployment_id: number;
  request_count: number;
  latency: { avg_ms: number | null; p95_ms: number | null; p99_ms: number | null };
  drift_records: {
    id: number;
    feature_name: string;
    created_at: string;
    details?: { test?: string; p_value?: number };
    is_drifted: boolean;
  }[];
}

export default function MonitoringPage() {
  const { deploymentId } = useParams();
  const navigate = useNavigate();
  const { addToast } = useToast();
  const { rows, error } = useRecords<Endpoint>('/deployments/');
  const selected = deploymentId ? rows?.find(d => d.id === Number(deploymentId))
    : rows?.find(d => d.status === 'active') ?? rows?.[0];
  const [report, setReport] = useState<Monitoring | null>(null);
  const [failed, setFailed] = useState(false);
  const [checking, setChecking] = useState(false);
  const [revision, refresh] = useState(0);
  const id = selected?.id;

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    setReport(null);
    setFailed(false);
    monitoringApi.get(id)
      .then(r => { if (!cancelled) setReport(r.data); })
      .catch(() => { if (!cancelled) setFailed(true); });
    return () => { cancelled = true; };
  }, [id, revision]);

  const checkDrift = async () => {
    if (!id) return;
    setChecking(true);
    try {
      const { data } = await monitoringApi.checkDrift(id);
      if (data.status === 'skipped') addToast(data.message, 'info');
      else if (data.status === 'completed') {
        addToast(data.overall_drift ? 'Overall drift detected' : 'Overall drift threshold not exceeded', 'info');
        refresh(n => n + 1);
      } else addToast('No drift result returned', 'error');
    } catch {
      addToast('Drift check failed. No new result is available.', 'error');
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="page-body">
      <div className="page-header">
        <h1 className="page-title">Monitoring</h1>
        <p className="page-desc">Request totals, latency over the latest 100 requests and recent feature tests</p>
      </div>
      {error ? <p role="alert">Could not load deployments.</p> : !rows ? <p>Loading…</p>
        : !rows.length ? <p className="card">Deploy a model to begin monitoring.</p> : <>
          <div className="card" style={{ display: 'flex', gap: 12, marginBottom: 20 }}>
            <select className="form-select" aria-label="Deployment" value={id ?? ''} disabled={checking}
              onChange={e => navigate('/monitoring/' + e.target.value)}>
              {!id && <option value="" disabled>Choose a deployment</option>}
              {rows.map(d => <option key={d.id} value={d.id}>{d.endpoint_name} ({d.status})</option>)}
            </select>
            <button className="btn btn-secondary" disabled={!id || checking} onClick={() => refresh(n => n + 1)}>Refresh</button>
            <button className="btn btn-primary" disabled={!id || checking} onClick={checkDrift}>
              {checking ? 'Checking…' : 'Check drift'}
            </button>
          </div>
          {!id ? <p>Deployment unavailable.</p> : failed ? <p role="alert">Monitoring data unavailable.</p>
            : report?.deployment_id !== id ? <p>Loading…</p> : <>
              <div className="stats-grid">
                {Object.entries({ Requests: report.request_count, 'Mean (ms)': report.latency.avg_ms,
                  'P95 (ms)': report.latency.p95_ms, 'P99 (ms)': report.latency.p99_ms }).map(([label, value]) =>
                  <div className="stat-card" key={label}><div className="stat-info">
                    <span className="stat-label">{label}</span>
                    <strong className="stat-value">{label === 'Requests' || report.request_count ? value ?? '—' : '—'}</strong>
                  </div></div>)}
              </div>
              <section className="card table-container">
                <h2 className="card-title">Feature drift</h2>
                {report.drift_records.length === 0 ? <p>No drift checks recorded. At least five requests are required.</p> :
                  <table>
                    <thead><tr><th>Time</th><th>Feature</th><th>Test</th><th>p-value</th><th>Drift detected</th></tr></thead>
                    <tbody>{report.drift_records.map(d => <tr key={d.id}>
                      <td>{new Date(d.created_at).toLocaleString()}</td><td>{d.feature_name}</td>
                      <td>{d.details?.test ?? '—'}</td><td>{d.details?.p_value ?? '—'}</td>
                      <td>{d.is_drifted ? 'Yes' : 'No'}</td>
                    </tr>)}</tbody>
                  </table>}
              </section>
            </>}
        </>}
    </div>
  );
}
