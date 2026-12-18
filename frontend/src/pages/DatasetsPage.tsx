import { useNavigate } from 'react-router-dom';
import { useRecords } from '../api/records';

interface Dataset {
  id: number;
  project_id: number;
  project_name: string;
  original_filename: string;
  file_type: string;
  num_rows: number | null;
  num_columns: number | null;
  profiled: boolean;
}

export default function DatasetsPage() {
  const { rows, error } = useRecords<Dataset>('/datasets/');
  const navigate = useNavigate();

  return (
    <div className="page-body">
      <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <h1 className="page-title">Datasets</h1>
          <p className="page-desc">Ingested tabular datasets, feature profiles, and fingerprints</p>
        </div>
        <button className="btn btn-primary" onClick={() => navigate('/')}>
          Choose Project to Upload
        </button>
      </div>

      <div className="card">
        {error ? <p role="alert">Could not load datasets.</p>
          : !rows ? <p>Loading…</p>
          : !rows.length ? <p>No datasets yet.</p>
          : <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Dataset / Project</th>
                <th>File Format</th>
                <th>Rows</th>
                <th>Columns</th>
                <th>Status</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(p => (
                <tr key={p.id}>
                  <td><strong>{p.original_filename}</strong><br />{p.project_name}</td>
                  <td>{p.file_type.toUpperCase()}</td>
                  <td>{p.profiled ? p.num_rows?.toLocaleString() ?? '—' : 'Pending profile'}</td>
                  <td>{p.num_columns ?? '—'}</td>
                  <td>{p.profiled ? 'Profiled' : 'Uploaded'}</td>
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
