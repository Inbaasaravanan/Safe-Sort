import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Clock,
  RefreshCw,
  ShieldAlert,
  Users,
} from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import {
  fetchAdminDashboard,
  fetchAdminPredictions,
} from '../../services/adminService';
import { buildPredictionAnalytics } from '../../utils/analyticsHelpers';
import { formatDateTime } from '../../utils/formatters';
import { KpiStatGrid } from '../../components/clinical';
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
  Table,
} from '../../components/ui';

export function AdminDashboardPage() {
  const { user } = useAuth();
  const [data, setData] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [result, predRes] = await Promise.all([
        fetchAdminDashboard(),
        fetchAdminPredictions().catch(() => ({ predictions: [] })),
      ]);
      setData(result);
      setPredictions(predRes?.predictions || []);
    } catch (err) {
      setError(err.message || 'Unable to load administrator dashboard.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  const stats = data?.stats || {};
  const model = data?.model;
  const dataset = data?.dataset;
  const logs = data?.recent_logs || [];
  const computed = useMemo(() => buildPredictionAnalytics(predictions), [predictions]);

  if (loading) {
    return <PageLoader label="Loading clinical administration overview..." />;
  }

  const kpis = [
    {
      label: 'Total Inspections',
      value: stats.total_predictions ?? 0,
      note: 'Database prediction records',
      accent: 'navy',
      icon: Activity,
      iconColor: '#10243A',
    },
    {
      label: 'Accepted Samples',
      value: stats.accepted_predictions ?? 0,
      note: 'High-confidence known waste',
      accent: 'green',
      icon: CheckCircle2,
      iconColor: '#15803D',
    },
    {
      label: 'Unknown Detections',
      value: predictions.length > 0 ? computed.rejectUnknownCount : (stats.rejected_predictions ?? 0),
      note: 'Rejected outside MedBin classes',
      accent: 'danger',
      icon: ShieldAlert,
      iconColor: '#DC2626',
    },
    {
      label: 'Pending Reviews',
      value: stats.pending_reviews ?? 0,
      note: 'Queued for supervisor audit',
      accent: 'warning',
      icon: Clock,
      iconColor: '#D97706',
    },
    {
      label: 'Registered Staff',
      value: stats.total_users ?? 0,
      note: `Supervisors pending: ${stats.pending_supervisor_approvals ?? 0}`,
      accent: 'teal',
      icon: Users,
      iconColor: '#0F9D91',
    },
  ];

  const logColumns = [
    { key: 'action', label: 'Action', render: (row) => <code className="mono">{row.action}</code> },
    { key: 'user_email', label: 'Actor', render: (row) => row.user_email || 'System' },
    { key: 'description', label: 'Description' },
    { key: 'timestamp', label: 'Time', render: (row) => formatDateTime(row.timestamp) },
  ];

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">Administrator Overview</h2>
          <p className="page-subtitle">
            Welcome{user?.name ? `, ${user.name}` : ''}. Live system governance, ML calibration, and
            audit metrics from MySQL.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadDashboard}>
            Refresh
          </Button>
          <Button to="/admin/analytics" variant="secondary" size="sm" leftIcon={BarChart3}>
            Analytics
          </Button>
          <Button to="/admin/users" variant="primary" size="sm" leftIcon={Users}>
            Manage Users
          </Button>
        </div>
      </div>

      {error && <ErrorMessage variant="error" message={error} />}

      <KpiStatGrid items={kpis} columns={5} />

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '18px' }}>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Deployed ML Model Status</CardTitle>
              <CardDescription>{model?.architecture || 'EfficientNet-B0'}</CardDescription>
            </div>
            <StatusIndicator
              variant={model?.model_status === 'calibrated_ready' ? 'success' : 'warning'}
              label={model?.model_status || 'not_ready'}
            />
          </CardHeader>
          <CardContent>
            <div className="clinical-kv-grid" style={{ marginBottom: '12px' }}>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Version</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {model?.model_version || 'untrained'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Temp (T*) / OOD Thr</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {model?.calibration_temperature ?? '—'} / {model?.ood_threshold ?? '—'}
                </span>
              </div>
            </div>
            <Button to="/admin/model" variant="secondary" size="sm">
              Inspect Model Details
            </Button>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>MedBin Dataset Synchronization</CardTitle>
              <CardDescription>Verified active classes: {dataset?.number_of_verified_classes ?? 0}</CardDescription>
            </div>
            <StatusIndicator
              variant={dataset?.dataset_status === 'verified' ? 'success' : 'warning'}
              label={dataset?.dataset_status || 'not_configured'}
            />
          </CardHeader>
          <CardContent>
            <p style={{ fontSize: '0.84375rem', color: 'var(--color-text-secondary)', marginBottom: '12px', lineHeight: 1.55 }}>
              {dataset?.notes || 'Configure dataset directory and metadata in Dataset Management.'}
            </p>
            <Button to="/admin/dataset" variant="secondary" size="sm">
              Manage Dataset Metadata
            </Button>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Recent System Audit Activity</CardTitle>
            <CardDescription>Audited authentication, role governance, and classification events.</CardDescription>
          </div>
          <Button to="/admin/settings" variant="ghost" size="sm">
            View All Logs
          </Button>
        </CardHeader>
        <CardContent>
          <Table
            columns={logColumns}
            data={logs}
            emptyTitle="No activity logged yet"
            emptyDescription="Authentication events, supervisor approvals, and inspections appear here."
          />
        </CardContent>
      </Card>
    </div>
  );
}
