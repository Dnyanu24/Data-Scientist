import { useNavigate } from 'react-router-dom';
import { useRecords, primaryMetric, type Experiment } from '../api/records';

export default function ExperimentsPage() {
  const { rows, error } = useRecords<Experiment>('/experiments/');
  const navigate = useNavigate();

  return (
    <div className="page-body">
      <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <h1 className="page-title">Experiments & Training Runs</h1>
          <p className="page-desc">Automated screening, Bayesian hyperparameter tuning, and ensemble optimization</p>
        </div>
      </div>

      <div className="card">
        {error ? <p role="alert">Could not load experiments.</p>
          : !rows ? <p>Loading…</p>
          : !rows.length ? <p>No experiments yet.</p>
          : <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Experiment ID</th>
                <th>Project</th>
                <th>Algorithm</th>
                <th>Stage</th>
                <th>Recorded metric</th>
                <th>Status</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(p => (
                <tr key={p.id}>
                  <td>#{p.id}</td>
                  <td>{p.project_name}</td>
                  <td>{p.algorithm_name}</td>
                  <td>{p.training_stage ?? '—'}</td>
                  <td>{primaryMetric(p.metrics)}</td>
                  <td>{p.status}</td>
                  <td style={{ textAlign: 'right' }}>
                    <button className="btn btn-sm btn-outline-primary" onClick={() => navigate(`/projects/${p.project_id}`)}>
                      Open Project
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>}
      </div>
    </div>
  );
}
