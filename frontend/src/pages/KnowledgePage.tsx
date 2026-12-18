import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { knowledgeApi } from '../api/client';
import { primaryMetric } from '../api/records';

interface Algorithm {
  id: number;
  display_name: string;
  category: string;
  library: string;
  supports_classification: boolean;
  supports_regression: boolean;
}

interface Experience {
  id: number;
  project_id: number;
  problem_type: string;
  best_algorithm: string;
  best_metrics: Record<string, number>;
  created_at: string;
}

export default function KnowledgePage() {
  const [showHistory, setShowHistory] = useState(false);
  const [stats, setStats] = useState<Record<string, number> | null>(null);
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [history, setHistory] = useState<Experience[]>([]);
  const [error, setError] = useState(false);

  useEffect(() => {
    Promise.all([knowledgeApi.stats(), knowledgeApi.algorithms(), knowledgeApi.experiences(100)])
      .then(([summary, catalog, experiences]) => {
        setStats(summary.data);
        setAlgorithms(catalog.data);
        setHistory(experiences.data);
      })
      .catch(() => setError(true));
  }, []);

  return (
    <div className="page-body">
      <div className="page-header">
        <h1 className="page-title">Knowledge &amp; Experience</h1>
        <p className="page-desc">Algorithm definitions and results recorded by your projects</p>
      </div>
      {error ? <p role="alert">Could not load the knowledge base.</p> : !stats ? <p>Loading…</p> : <>
        <div className="stats-grid">
          {Object.entries({
            'Catalog entries': stats.known_algorithms, 'Training histories': stats.historical_experiments,
            'Models': stats.total_models_trained, 'Projects': stats.total_projects,
          }).map(([label, count]) => <div className="stat-card" key={label}>
            <div className="stat-info"><span className="stat-label">{label}</span>
              <strong className="stat-value">{count ?? '—'}</strong></div>
          </div>)}
        </div>
        <div className="tabs-nav">
          <button className={showHistory ? 'tab-btn' : 'tab-btn active'} onClick={() => setShowHistory(false)}>Algorithm catalog</button>
          <button className={showHistory ? 'tab-btn active' : 'tab-btn'} onClick={() => setShowHistory(true)}>Recent training history</button>
        </div>
        <div className="card table-container">
          {showHistory ? history.length === 0 ? <p>No training history yet.</p> :
            <table>
              <thead><tr><th>Run date</th><th>Project</th><th>Task</th><th>Best algorithm</th><th>Recorded metric</th></tr></thead>
              <tbody>{history.map(record => <tr key={record.id}>
                <td>{new Date(record.created_at).toLocaleDateString()}</td>
                <td><Link to={`/projects/${record.project_id}`}>#{record.project_id}</Link></td>
                <td>{record.problem_type}</td><td>{record.best_algorithm}</td>
                <td>{primaryMetric(record.best_metrics)}</td>
              </tr>)}</tbody>
            </table>
            : algorithms.length === 0 ? <p>The algorithm catalog is empty.</p> :
              <table>
                <thead><tr><th>Algorithm</th><th>Category</th><th>Library</th><th>Classification</th><th>Regression</th></tr></thead>
                <tbody>{algorithms.map(a => <tr key={a.id}>
                  <td>{a.display_name}</td><td>{a.category}</td><td>{a.library}</td>
                  <td>{a.supports_classification ? 'Yes' : 'No'}</td><td>{a.supports_regression ? 'Yes' : 'No'}</td>
                </tr>)}</tbody>
              </table>}
        </div>
      </>}
    </div>
  );
}
