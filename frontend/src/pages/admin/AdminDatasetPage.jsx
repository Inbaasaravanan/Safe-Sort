import { useCallback, useEffect, useState } from 'react';
import { Database, RefreshCw, Save } from 'lucide-react';
import { fetchAdminDataset, updateAdminDataset } from '../../services/adminService';
import { formatDateTime } from '../../utils/formatters';
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorMessage,
  PageLoader,
  StatusIndicator,
  TextareaField,
  TextField,
} from '../../components/ui';

export function AdminDatasetPage() {
  const [dataset, setDataset] = useState(null);
  const [pathExists, setPathExists] = useState(false);
  const [datasetPath, setDatasetPath] = useState('');
  const [datasetVersion, setDatasetVersion] = useState('');
  const [notes, setNotes] = useState('');
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  const loadDataset = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchAdminDataset();
      setDataset(res.dataset);
      setPathExists(Boolean(res.path_exists));
      setDatasetPath(res.dataset?.dataset_path || '');
      setDatasetVersion(res.dataset?.dataset_version || '');
      setNotes(res.dataset?.notes || '');
    } catch (err) {
      setError(err.message || 'Unable to load dataset metadata.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDataset();
  }, [loadDataset]);

  async function handleSave(event) {
    event.preventDefault();
    setSaving(true);
    setError('');
    setSuccess('');
    try {
      const res = await updateAdminDataset({
        dataset_path: datasetPath,
        dataset_version: datasetVersion,
        notes,
      });
      setDataset(res.dataset);
      setPathExists(Boolean(res.path_exists));
      setSuccess(res.message || 'Dataset metadata updated.');
    } catch (err) {
      setError(err.message || 'Failed to update dataset metadata.');
    } finally {
      setSaving(false);
    }
  }

  if (loading) {
    return <PageLoader label="Loading MedBin dataset metadata..." />;
  }

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">MedBin Dataset Verification</h2>
          <p className="page-subtitle">
            Inspect and configure the verified MedBin COCO-segmentation directory and class synchronization state.
          </p>
        </div>
        <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadDataset}>
          Refresh Status
        </Button>
      </div>

      {error && <ErrorMessage variant="error" message={error} />}
      {success && <ErrorMessage variant="success" message={success} />}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '18px' }}>
        <Card>
          <CardHeader>
            <div>
              <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Database size={17} color="#0F766E" aria-hidden="true" />
                <span>MedBin Verification State</span>
              </CardTitle>
              <CardDescription>Last updated: {formatDateTime(dataset?.updated_at)}</CardDescription>
            </div>
            <StatusIndicator
              variant={dataset?.dataset_status === 'verified' ? 'success' : 'warning'}
              label={dataset?.dataset_status || 'not_configured'}
            />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '14px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Dataset Name</span>
                <span className="clinical-kv-value">{dataset?.dataset_name || 'MedBin'}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Verified Classes</span>
                <span className="clinical-kv-value mono">{dataset?.number_of_verified_classes ?? 0}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Dataset Version</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {dataset?.dataset_version || '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Disk Path Status</span>
                <div>
                  <StatusIndicator
                    variant={pathExists ? 'success' : 'danger'}
                    label={pathExists ? 'Found On Disk' : 'Missing'}
                  />
                </div>
              </div>
            </div>

            <div className="auth-notice-box">
              <strong>Pipeline Reference:</strong> Keep the COCO-annotated MedBin archive in{' '}
              <code className="mono">ml_training/dataset/</code> and use{' '}
              <code className="mono">python -m ml_training.inspect_dataset</code> to verify splits without leakage.
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Update Metadata Configuration</CardTitle>
              <CardDescription>Configure local dataset directory path and version notes.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSave} className="auth-form">
              <TextField
                id="dataset-path"
                name="dataset_path"
                label="Dataset Directory Path"
                value={datasetPath}
                onChange={(e) => setDatasetPath(e.target.value)}
                required
              />
              <TextField
                id="dataset-version"
                name="dataset_version"
                label="Dataset Version"
                value={datasetVersion}
                onChange={(e) => setDatasetVersion(e.target.value)}
              />
              <TextareaField
                id="dataset-notes"
                name="notes"
                label="Inspection Notes"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                rows={3}
              />
              <Button type="submit" variant="primary" leftIcon={Save} loading={saving}>
                Save Dataset Metadata
              </Button>
            </form>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
