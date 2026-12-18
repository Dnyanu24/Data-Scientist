import { useEffect, useState } from 'react';
import api from './client';

export interface Experiment {
  id: number;
  project_id: number;
  project_name: string;
  algorithm_name: string;
  training_stage: string | null;
  metrics: Record<string, number> | null;
  status: string;
  training_time: number | null;
}

export function primaryMetric(metrics?: Record<string, number> | null) {
  for (const key of ['f1_score', 'r2', 'accuracy', 'rmse', 'auc_roc', 'mse']) {
    const value = metrics?.[key];
    if (typeof value === 'number' && Number.isFinite(value)) {
      return key.replace(/_/g, ' ') + ' ' + value.toFixed(4);
    }
  }
  return '—';
}

export function useRecords<T>(path: string) {
  const [rows, setRows] = useState<T[] | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    api.get<T[]>(path, { signal: controller.signal })
      .then(r => setRows(r.data))
      .catch(() => { if (!controller.signal.aborted) setError(true); });
    return () => controller.abort();
  }, [path]);
  return { rows, error };
}
