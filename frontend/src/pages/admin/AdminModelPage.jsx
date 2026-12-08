import { useCallback, useEffect, useState } from 'react';
import { Cpu, Lock, RefreshCw } from 'lucide-react';
import { fetchAdminModelStatus } from '../../services/adminService';
import { fetchModelStatus } from '../../services/systemService';
import { formatDateTime } from '../../utils/formatters';
import { MedBinTaxonomyPanel } from '../../components/clinical';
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
} from '../../components/ui';

export function AdminModelPage() {
  const [model, setModel] = useState(null);
  const [publicModel, setPublicModel] = useState(null);
  const [weightsPresent, setWeightsPresent] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadStatus = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [res, pubRes] = await Promise.all([
        fetchAdminModelStatus(),
        fetchModelStatus().catch(() => null),
      ]);
      setModel(res.model);
      setWeightsPresent(Boolean(res.weights_present));
      setPublicModel(pubRes);
    } catch (err) {
      setError(err.message || 'Unable to load model metadata.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  if (loading) {
    return <PageLoader label="Loading model metadata..." />;
  }

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">Model &amp; Threshold Governance</h2>
          <p className="page-subtitle">
            Read-only configuration, calibration temperature, OOD fusion thresholds, and validation state.
          </p>
        </div>
        <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadStatus}>
          Refresh
        </Button>
      </div>

      {error && <ErrorMessage variant="error" message={error} />}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '18px' }}>
        <Card>
          <CardHeader>
            <div>
              <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Cpu size={17} color="#0F766E" aria-hidden="true" />
                <span>{model?.model_name || 'SAFE-SORT EfficientNet-B0'}</span>
              </CardTitle>
              <CardDescription>Architecture: {model?.architecture || 'EfficientNet-B0'}</CardDescription>
            </div>
            <StatusIndicator
              variant={model?.model_status === 'calibrated_ready' ? 'success' : 'warning'}
              label={model?.model_status || 'not_ready'}
            />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '14px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Model Version</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {model?.model_version || 'untrained'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Checkpoint Integrity</span>
                <div>
                  <StatusIndicator
                    variant={weightsPresent ? 'success' : 'danger'}
                    label={weightsPresent ? 'Verified on Disk' : 'Not Found'}
                  />
                </div>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Calibration Temp (T*)</span>
                <span className="clinical-kv-value mono">
                  {model?.calibration_temperature ?? 'Not fitted'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">OOD Fusion Threshold</span>
                <span className="clinical-kv-value mono">
                  {model?.ood_threshold ?? 'Not calibrated'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Feature Bank Vectors</span>
                <span className="clinical-kv-value mono">
                  {publicModel?.feature_bank_samples ?? '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Registered Training Date</span>
                <span className="clinical-kv-value" style={{ fontSize: '0.8125rem' }}>
                  {formatDateTime(model?.training_date)}
                </span>
              </div>
            </div>

            <div className="auth-notice-box" style={{ display: 'flex', gap: '10px', alignItems: 'flex-start' }}>
              <Lock size={15} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
              <span>
                Trained model weights and calibration parameters are locked against dashboard mutation for audit integrity and reproducibility.
              </span>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Validation Metrics Snapshot</CardTitle>
              <CardDescription>Recorded evaluation report metrics persisted with the checkpoint.</CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {model?.validation_metrics ? (
              <pre
                className="mono"
                style={{
                  backgroundColor: 'var(--color-bg-subtle)',
                  border: '1px solid var(--color-border)',
                  padding: '14px',
                  borderRadius: 'var(--radius-md)',
                  overflowX: 'auto',
                  fontSize: '0.8rem',
                  margin: 0,
                }}
              >
                {JSON.stringify(model.validation_metrics, null, 2)}
              </pre>
            ) : (
              <p style={{ fontSize: '0.875rem', color: 'var(--color-text-secondary)' }}>
                No validation metrics recorded yet.
              </p>
            )}
          </CardContent>
        </Card>
      </div>

      <MedBinTaxonomyPanel
        classNames={publicModel?.verified_class_names || []}
        defaultOpen={false}
        title="Deployed MedBin Class Vocabulary"
      />
    </div>
  );
}
