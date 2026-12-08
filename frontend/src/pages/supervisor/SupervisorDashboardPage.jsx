import { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  CheckSquare,
  ClipboardCheck,
  Clock,
  Eye,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import {
  fetchPendingReviews,
  fetchReviewerDashboard,
} from '../../services/reviewerService';
import { formatPredictedClassLabel } from '../../utils/analyticsHelpers';
import { formatDateTime, formatPercent } from '../../utils/formatters';
import { KpiStatGrid } from '../../components/clinical';
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  DecisionBadge,
  ErrorMessage,
  PageLoader,
  Table,
} from '../../components/ui';

export function SupervisorDashboardPage() {
  const { user } = useAuth();
  const [stats, setStats] = useState({});
  const [pendingItems, setPendingItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [dashRes, pendingRes] = await Promise.all([
        fetchReviewerDashboard(),
        fetchPendingReviews().catch(() => ({ reviews: [] })),
      ]);
      setStats(dashRes.stats || {});
      setPendingItems((pendingRes.reviews || []).slice(0, 6));
    } catch (err) {
      setError(err.message || 'Unable to load supervisor dashboard.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  if (loading) {
    return <PageLoader label="Loading supervisor verification workspace..." />;
  }

  const kpis = [
    {
      label: 'Pending Reviews',
      value: stats.pending_reviews ?? 0,
      note: 'Awaiting human verification',
      accent: 'warning',
      icon: Clock,
      iconColor: '#D97706',
    },
    {
      label: 'Approved Cases',
      value: stats.approved_cases ?? 0,
      note: 'Model prediction confirmed',
      accent: 'green',
      icon: CheckCircle2,
      iconColor: '#15803D',
    },
    {
      label: 'Corrected Labels',
      value: stats.corrected_cases ?? 0,
      note: 'Logged for dataset curation',
      accent: 'teal',
      icon: ClipboardCheck,
      iconColor: '#0F9D91',
    },
    {
      label: 'Confirmed Rejections',
      value: stats.rejected_cases ?? 0,
      note: 'Verified unknown / unusable',
      accent: 'danger',
      icon: ShieldAlert,
      iconColor: '#DC2626',
    },
    {
      label: 'Completed Audits',
      value: stats.completed_reviews ?? 0,
      note: 'Total signed supervisor actions',
      accent: 'navy',
      icon: CheckSquare,
      iconColor: '#10243A',
    },
  ];

  const queueColumns = [
    { key: 'prediction_id', label: 'Inspection', render: (r) => <span className="mono">#{r.prediction_id}</span> },
    { key: 'operator', label: 'Submitted By', render: (r) => r.prediction?.operator?.name || 'Operator' },
    {
      key: 'original_prediction',
      label: 'Model Prediction',
      render: (r) =>
        formatPredictedClassLabel({
          predicted_class: r.original_prediction,
          final_decision: r.prediction?.final_decision,
          decision_category: r.prediction?.decision_category,
        }),
    },
    {
      key: 'confidence',
      label: 'Confidence',
      render: (r) => <span className="mono">{formatPercent(r.prediction?.calibrated_confidence)}</span>,
    },
    {
      key: 'decision',
      label: 'System Gate',
      render: (r) => <DecisionBadge decision={r.prediction?.final_decision} />,
    },
    { key: 'created_at', label: 'Queued At', render: (r) => formatDateTime(r.created_at) },
    {
      key: 'action',
      label: 'Inspect',
      render: (r) => (
        <Button to={`/supervisor/reviews/${r.prediction_id}`} size="sm" variant="primary" leftIcon={Eye}>
          Review
        </Button>
      ),
    },
  ];

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">Supervisor Verification Overview</h2>
          <p className="page-subtitle">
            Welcome{user?.name ? `, ${user.name}` : ''}. Audit escalated biomedical waste
            classifications, confirm unknown rejections, and record verified labels.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadDashboard}>
            Refresh
          </Button>
          <Button to="/supervisor/history" variant="secondary" size="sm" leftIcon={CheckSquare}>
            Review History
          </Button>
          <Button to="/supervisor/pending" variant="primary" size="sm" leftIcon={Clock}>
            Pending Queue
          </Button>
        </div>
      </div>

      {error && <ErrorMessage variant="error" message={error} />}

      <KpiStatGrid items={kpis} columns={5} />

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Active Escalation Queue</CardTitle>
            <CardDescription>Cases withheld or escalated for manual clinical verification.</CardDescription>
          </div>
          <Button to="/supervisor/pending" variant="ghost" size="sm">
            Open Full Queue
          </Button>
        </CardHeader>
        <CardContent>
          <Table
            columns={queueColumns}
            data={pendingItems}
            emptyTitle="All escalated cases are cleared"
            emptyDescription="When the decision engine or an operator flags a prediction for review, it appears here."
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <CheckSquare size={17} color="#0F9D91" aria-hidden="true" />
            <span>Governance &amp; Retraining Boundary</span>
          </CardTitle>
        </CardHeader>
        <CardContent>
          <p style={{ fontSize: '0.875rem', color: 'var(--color-text-secondary)', lineHeight: 1.6 }}>
            Supervisor corrections are logged cleanly in MySQL together with reviewer identity,
            timestamps, and comments for curated dataset refinement. Verified corrections never
            modify deployed EfficientNet-B0 weights automatically during live operation.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
