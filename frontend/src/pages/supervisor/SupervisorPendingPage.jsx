import { useCallback, useEffect, useMemo, useState } from 'react';
import { ClipboardCheck, RefreshCw, Search } from 'lucide-react';
import { fetchPendingReviews } from '../../services/reviewerService';
import {
  formatPredictedClassLabel,
  getNormalizedDecisionLabel,
} from '../../utils/analyticsHelpers';
import { formatDateTime, formatDecimal, formatPercent } from '../../utils/formatters';
import {
  Button,
  DecisionBadge,
  ErrorMessage,
  SelectField,
  Table,
  TextField,
} from '../../components/ui';

export function SupervisorPendingPage() {
  const [reviews, setReviews] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [decisionFilter, setDecisionFilter] = useState('');

  const loadPending = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchPendingReviews();
      setReviews(res.reviews || []);
    } catch (err) {
      setError(err.message || 'Unable to load pending review queue.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadPending();
  }, [loadPending]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return reviews.filter((r) => {
      const norm = getNormalizedDecisionLabel(r.prediction?.final_decision);
      if (decisionFilter && norm !== decisionFilter) return false;
      if (q) {
        const hay = [
          String(r.prediction_id),
          r.original_prediction || '',
          r.prediction?.operator?.name || '',
          r.prediction?.rejection_reason || '',
        ]
          .join(' ')
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [reviews, search, decisionFilter]);

  const columns = [
    { key: 'prediction_id', label: 'Inspection', render: (r) => <span className="mono">#{r.prediction_id}</span> },
    {
      key: 'operator',
      label: 'Submitted By',
      render: (r) => r.prediction?.operator?.name || 'Operator',
    },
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
      key: 'calibrated_confidence',
      label: 'Confidence',
      render: (r) => (
        <span className="mono">{formatPercent(r.prediction?.calibrated_confidence)}</span>
      ),
    },
    {
      key: 'mutual_information',
      label: 'Uncertainty (MI)',
      render: (r) => (
        <span className="mono">{formatDecimal(r.prediction?.mutual_information, 4)}</span>
      ),
    },
    {
      key: 'final_decision',
      label: 'System Decision',
      render: (r) => <DecisionBadge decision={r.prediction?.final_decision} />,
    },
    { key: 'created_at', label: 'Queued At', render: (r) => formatDateTime(r.created_at) },
    {
      key: 'action',
      label: 'Action',
      render: (r) => (
        <Button
          to={`/supervisor/reviews/${r.prediction_id}`}
          size="sm"
          variant="primary"
          leftIcon={ClipboardCheck}
        >
          Review Case
        </Button>
      ),
    },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">Pending Review Queue</h2>
          <p className="page-subtitle">
            Cases requiring manual verification due to uncertainty, OOD flags, or operator escalation.
          </p>
        </div>
        <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadPending}>
          Refresh Queue
        </Button>
      </div>

      {error && (
        <div style={{ marginBottom: '16px' }}>
          <ErrorMessage variant="error" message={error} />
        </div>
      )}

      <div className="clinical-toolbar">
        <div style={{ flex: '1 1 240px' }}>
          <TextField
            id="pending-search"
            name="pendingSearch"
            label="Search Queue"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by ID, predicted class, operator, or reason..."
            icon={Search}
          />
        </div>
        <div style={{ minWidth: '180px' }}>
          <SelectField
            id="pending-decision-filter"
            name="pendingDecisionFilter"
            label="System Decision"
            value={decisionFilter}
            onChange={(e) => setDecisionFilter(e.target.value)}
            options={[
              { value: '', label: 'All Queued' },
              { value: 'MANUAL REVIEW', label: 'MANUAL REVIEW' },
              { value: 'REJECT-UNKNOWN', label: 'REJECT-UNKNOWN' },
            ]}
          />
        </div>
      </div>

      <Table
        columns={columns}
        data={filtered}
        loading={loading}
        emptyTitle="No pending cases in queue"
        emptyDescription="When the decision engine or an operator flags a prediction for review, it will appear here."
      />
    </div>
  );
}
