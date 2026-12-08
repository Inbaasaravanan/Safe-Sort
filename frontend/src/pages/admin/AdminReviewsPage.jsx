import { useCallback, useEffect, useMemo, useState } from 'react';
import { RefreshCw, Search } from 'lucide-react';
import { fetchAdminReviews } from '../../services/adminService';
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

const REVIEW_VARIANTS = {
  pending: 'warning',
  approved: 'success',
  corrected: 'info',
  rejected: 'danger',
};

export function AdminReviewsPage() {
  const [reviews, setReviews] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('');

  const loadReviews = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchAdminReviews();
      setReviews(res.reviews || []);
    } catch (err) {
      setError(err.message || 'Unable to load review cases.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadReviews();
  }, [loadReviews]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return reviews.filter((r) => {
      if (statusFilter && r.review_status !== statusFilter) return false;
      if (q) {
        const hay = [
          String(r.id),
          String(r.prediction_id),
          r.original_prediction || '',
          r.final_verified_class || '',
          r.reviewer_name || '',
          r.comments || '',
        ]
          .join(' ')
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [reviews, search, statusFilter]);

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
    { key: 'reviewer_name', label: 'Reviewer', render: (r) => r.reviewer_name || 'Unassigned' },
    {
      key: 'review_status',
      label: 'Status',
      render: (r) => (
        <StatusIndicator
          variant={REVIEW_VARIANTS[r.review_status] || 'neutral'}
          label={r.review_status}
        />
      ),
    },
    { key: 'comments', label: 'Comments', render: (r) => r.comments || '—' },
    { key: 'reviewed_date', label: 'Reviewed At', render: (r) => formatDateTime(r.reviewed_date) },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">Review Audit Queue</h2>
          <p className="page-subtitle">
            Monitor human verification cases, supervisor outcomes, and label corrections stored in MySQL.
          </p>
        </div>
        <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadReviews}>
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
            id="admin-rev-search"
            name="adminRevSearch"
            label="Search Reviews"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search ID, verified class, reviewer, or comments..."
            icon={Search}
          />
        </div>
        <div style={{ minWidth: '170px' }}>
          <SelectField
            id="admin-rev-status"
            name="adminRevStatus"
            label="Review Status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            options={[
              { value: '', label: 'All Statuses' },
              { value: 'pending', label: 'Pending' },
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
        emptyDescription="Escalated predictions and supervisor verifications appear here."
      />
    </div>
  );
}
