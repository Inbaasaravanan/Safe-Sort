import { useCallback, useEffect, useMemo, useState } from 'react';
import { Eye, RefreshCw, Search } from 'lucide-react';
import { fetchReviewHistory } from '../../services/reviewerService';
import { formatPredictedClassLabel } from '../../utils/analyticsHelpers';
import { formatDateTime } from '../../utils/formatters';
import {
  Button,
  ErrorMessage,
  SelectField,
  StatusIndicator,
  Table,
  TextField,
} from '../../components/ui';

const STATUS_VARIANTS = {
  approved: 'success',
  corrected: 'info',
  rejected: 'danger',
};

export function SupervisorHistoryPage() {
  const [reviews, setReviews] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [outcomeFilter, setOutcomeFilter] = useState('');

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchReviewHistory();
      setReviews(res.reviews || []);
    } catch (err) {
      setError(err.message || 'Unable to load review history.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return reviews.filter((r) => {
      if (outcomeFilter && r.review_status !== outcomeFilter) return false;
      if (q) {
        const hay = [
          String(r.id),
          String(r.prediction_id),
          r.original_prediction || '',
          r.final_verified_class || '',
          r.comments || '',
        ]
          .join(' ')
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [reviews, search, outcomeFilter]);

  const columns = [
    { key: 'id', label: 'Review ID', render: (r) => <span className="mono">#{r.id}</span> },
    { key: 'prediction_id', label: 'Inspection', render: (r) => <span className="mono">#{r.prediction_id}</span> },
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
    { key: 'final_verified_class', label: 'Verified Class', render: (r) => r.final_verified_class || '—' },
    {
      key: 'review_status',
      label: 'Outcome',
      render: (r) => (
        <StatusIndicator
          variant={STATUS_VARIANTS[r.review_status] || 'neutral'}
          label={r.review_status}
        />
      ),
    },
    { key: 'comments', label: 'Comments', render: (r) => r.comments || '—' },
    { key: 'reviewed_date', label: 'Reviewed At', render: (r) => formatDateTime(r.reviewed_date) },
    {
      key: 'inspect',
      label: 'Details',
      render: (r) => (
        <Button to={`/supervisor/reviews/${r.prediction_id}`} size="sm" variant="secondary" leftIcon={Eye}>
          Inspect
        </Button>
      ),
    },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">Verification History</h2>
          <p className="page-subtitle">
            Completed manual review decisions and ground-truth labels stored in MySQL.
          </p>
        </div>
        <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadHistory}>
          Refresh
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
            id="sup-history-search"
            name="supHistorySearch"
            label="Search Audits"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search ID, verified class, or comments..."
            icon={Search}
          />
        </div>
        <div style={{ minWidth: '170px' }}>
          <SelectField
            id="sup-outcome-filter"
            name="supOutcomeFilter"
            label="Outcome"
            value={outcomeFilter}
            onChange={(e) => setOutcomeFilter(e.target.value)}
            options={[
              { value: '', label: 'All Outcomes' },
              { value: 'approved', label: 'Approved' },
              { value: 'corrected', label: 'Corrected' },
              { value: 'rejected', label: 'Rejected' },
            ]}
          />
        </div>
      </div>

      <Table
        columns={columns}
        data={filtered}
        loading={loading}
        emptyTitle="No matching review records"
        emptyDescription="Completed supervisor approvals, corrections, or confirmed rejections appear here."
      />
    </div>
  );
}
