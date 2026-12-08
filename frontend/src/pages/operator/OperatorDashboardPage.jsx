import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Clock,
  Eye,
  RefreshCw,
  ShieldAlert,
  UploadCloud,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useAuth } from '../../hooks/useAuth';
import {
  fetchOperatorDashboard,
  fetchOperatorPredictions,
} from '../../services/operatorService';
import {
  buildPredictionAnalytics,
  formatPredictedClassLabel,
} from '../../utils/analyticsHelpers';
import { formatDateTime, formatDecimal, formatPercent } from '../../utils/formatters';
import { KpiStatGrid } from '../../components/clinical';
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  DecisionBadge,
  EmptyState,
  ErrorMessage,
  PageLoader,
  Table,
} from '../../components/ui';

const CATEGORY_COLORS = ['#0F9D91', '#10243A', '#15803D', '#D97706', '#61C7E8'];

export function OperatorDashboardPage() {
  const { user } = useAuth();
  const [data, setData] = useState(null);
  const [allPredictions, setAllPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [dashRes, historyRes] = await Promise.all([
        fetchOperatorDashboard(),
        fetchOperatorPredictions().catch(() => ({ predictions: [] })),
      ]);
      setData(dashRes);
      setAllPredictions(historyRes?.predictions || dashRes?.recent_predictions || []);
    } catch (err) {
      setError(err.message || 'Unable to load operator dashboard.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  const stats = data?.stats || {};
  const recent = data?.recent_predictions || [];

  const computed = useMemo(() => buildPredictionAnalytics(allPredictions), [allPredictions]);

  if (loading) {
    return <PageLoader label="Loading clinical inspection overview..." />;
  }

  const kpis = [
    {
      label: 'Total Inspections',
      value: stats.total_predictions ?? computed.total,
      note: 'Stored database specimens',
      accent: 'navy',
      icon: Activity,
      iconColor: '#10243A',
    },
    {
      label: 'Accepted Samples',
      value: stats.accepted_predictions ?? computed.acceptCount,
      note: 'Safe known-class outputs',
      accent: 'green',
      icon: CheckCircle2,
      iconColor: '#15803D',
    },
    {
      label: 'Unknown Detections',
      value: computed.rejectUnknownCount,
      note: 'Open-set OOD rejections',
      accent: 'danger',
      icon: ShieldAlert,
      iconColor: '#DC2626',
    },
    {
      label: 'Manual Review Cases',
      value: computed.manualReviewCount,
      note: 'Uncertain or borderline items',
      accent: 'warning',
      icon: Clock,
      iconColor: '#D97706',
    },
    {
      label: 'Pending Reviews',
      value: stats.pending_reviews ?? 0,
      note: 'Awaiting supervisor verification',
      accent: 'teal',
      icon: Clock,
      iconColor: '#0F9D91',
    },
  ];

  const columns = [
    { key: 'id', label: 'Inspection ID', render: (r) => <span className="mono">#{r.id}</span> },
    { key: 'predicted_class', label: 'Predicted Class', render: (r) => formatPredictedClassLabel(r) },
    { key: 'waste_category', label: 'Waste Stream', render: (r) => r.waste_category || '—' },
    {
      key: 'calibrated_confidence',
      label: 'Confidence',
      render: (r) => <span className="mono">{formatPercent(r.calibrated_confidence)}</span>,
    },
    {
      key: 'mutual_information',
      label: 'Uncertainty (MI)',
      render: (r) => <span className="mono">{formatDecimal(r.mutual_information, 4)}</span>,
    },
    {
      key: 'final_decision',
      label: 'Decision',
      render: (r) => <DecisionBadge decision={r.final_decision} />,
    },
    { key: 'created_at', label: 'Inspected At', render: (r) => formatDateTime(r.created_at) },
    {
      key: 'action',
      label: 'Inspect',
      render: (r) => (
        <Button to={`/operator/predictions/${r.id}`} size="sm" variant="secondary" leftIcon={Eye}>
          Report
        </Button>
      ),
    },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">Inspection Overview</h2>
          <p className="page-subtitle">
            Welcome{user?.name ? `, ${user.name}` : ''}. Live specimen statistics, open-set
            rejections, and recent inspection activity.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadDashboard}>
            Refresh
          </Button>
          <Button to="/operator/analytics" variant="secondary" size="sm" leftIcon={BarChart3}>
            Analytics &amp; Reports
          </Button>
          <Button to="/operator/upload" variant="primary" size="sm" leftIcon={UploadCloud}>
            New Waste Inspection
          </Button>
        </div>
      </div>

      {error && (
        <div style={{ marginBottom: '16px' }}>
          <ErrorMessage variant="error" message={error} />
        </div>
      )}

      <KpiStatGrid items={kpis} columns={5} />

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))',
          gap: '18px',
          marginBottom: '20px',
        }}
      >
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Biomedical Waste Category Distribution</CardTitle>
              <CardDescription>Classified items grouped across verified WHO waste streams.</CardDescription>
            </div>
          </CardHeader>
          <CardContent style={{ height: '240px' }}>
            {computed.categoryDistribution.length === 0 ? (
              <EmptyState
                icon={BarChart3}
                title="No Category Records Yet"
                description="Waste stream counts appear once specimens are classified."
              />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={computed.categoryDistribution}
                  margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475569' }} />
                  <Tooltip />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                    {computed.categoryDistribution.map((entry, idx) => (
                      <Cell key={entry.name} fill={CATEGORY_COLORS[idx % CATEGORY_COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Decision Protocol Distribution</CardTitle>
              <CardDescription>Safety gate split across Accepted, Manual Review, and Rejected Unknown.</CardDescription>
            </div>
          </CardHeader>
          <CardContent style={{ height: '240px' }}>
            {computed.decisionDistribution.length === 0 ? (
              <EmptyState
                icon={BarChart3}
                title="No Inspections Yet"
                description="Submit an image via Waste Inspection to view live decision stats."
              />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={computed.decisionDistribution}
                  margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475569' }} />
                  <Tooltip />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                    {computed.decisionDistribution.map((entry) => (
                      <Cell
                        key={entry.name}
                        fill={
                          entry.name === 'ACCEPT'
                            ? '#15803D'
                            : entry.name === 'REJECT-UNKNOWN'
                            ? '#DC2626'
                            : '#D97706'
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Recent Inspection Activity</CardTitle>
            <CardDescription>Latest biomedical waste specimens submitted from this account.</CardDescription>
          </div>
          <Button to="/operator/history" variant="ghost" size="sm">
            View Full History
          </Button>
        </CardHeader>
        <CardContent>
          <Table
            columns={columns}
            data={recent}
            emptyTitle="No inspections submitted yet"
            emptyDescription="Upload a biomedical waste specimen image to run EfficientNet-B0 open-set classification."
          />
        </CardContent>
      </Card>
    </div>
  );
}
