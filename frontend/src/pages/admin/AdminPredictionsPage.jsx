import { useCallback, useEffect, useMemo, useState } from 'react';
import { Download, Eye, RefreshCw, Search } from 'lucide-react';
import { fetchAdminPredictions } from '../../services/adminService';
import {
  exportPredictionsToCsv,
  formatPredictedClassLabel,
  getNormalizedDecisionLabel,
} from '../../utils/analyticsHelpers';
import { formatDateTime, formatDecimal, formatPercent } from '../../utils/formatters';
import { AuthorizedImage } from '../../components/common/AuthorizedImage';
import {
  Button,
  DecisionBadge,
  ErrorMessage,
  Modal,
  SelectField,
  Table,
  TextField,
} from '../../components/ui';

export function AdminPredictionsPage() {
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');
  const [selected, setSelected] = useState(null);

  const [search, setSearch] = useState('');
  const [decisionFilter, setDecisionFilter] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('');

  const loadPredictions = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchAdminPredictions();
      setPredictions(res.predictions || []);
    } catch (err) {
      setError(err.message || 'Unable to load prediction records.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadPredictions();
  }, [loadPredictions]);

  const categories = useMemo(() => {
    const s = new Set();
    predictions.forEach((p) => {
      if (p.waste_category) s.add(p.waste_category);
    });
    return Array.from(s).sort();
  }, [predictions]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return predictions.filter((row) => {
      const norm = getNormalizedDecisionLabel(row.final_decision || row.decision_category);
      if (decisionFilter && norm !== decisionFilter) return false;
      if (categoryFilter && (row.waste_category || '') !== categoryFilter) return false;
      if (q) {
        const hay = [
          String(row.id),
          row.operator?.name || '',
          row.predicted_class || '',
          row.waste_category || '',
          row.rejection_reason || '',
          norm,
        ]
          .join(' ')
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [predictions, search, decisionFilter, categoryFilter]);

  function handleExport() {
    setFeedback('');
    const ok = exportPredictionsToCsv(filtered, 'safe_sort_admin_inspections');
    if (ok) {
      setFeedback(`Exported ${filtered.length} inspection records to CSV.`);
    }
  }

  const columns = [
    { key: 'id', label: 'ID', render: (row) => <span className="mono">#{row.id}</span> },
    { key: 'operator', label: 'Operator', render: (row) => row.operator?.name || `User #${row.user_id}` },
    { key: 'predicted_class', label: 'Predicted Class', render: (row) => formatPredictedClassLabel(row) },
    { key: 'waste_category', label: 'Waste Stream', render: (row) => row.waste_category || '—' },
    {
      key: 'calibrated_confidence',
      label: 'Confidence',
      render: (row) => <span className="mono">{formatPercent(row.calibrated_confidence)}</span>,
    },
    {
      key: 'mutual_information',
      label: 'Uncertainty (MI)',
      render: (row) => <span className="mono">{formatDecimal(row.mutual_information, 4)}</span>,
    },
    {
      key: 'final_decision',
      label: 'Decision',
      render: (row) => <DecisionBadge decision={row.final_decision} />,
    },
    { key: 'created_at', label: 'Timestamp', render: (row) => formatDateTime(row.created_at) },
    {
      key: 'inspect',
      label: 'Inspect',
      render: (row) => (
        <Button size="sm" variant="secondary" leftIcon={Eye} onClick={() => setSelected(row)}>
          Details
        </Button>
      ),
    },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">Inspection Records Audit</h2>
          <p className="page-subtitle">
            Central audit directory of all biomedical waste inspections persisted in MySQL.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadPredictions}>
            Refresh
          </Button>
          <Button
            variant="primary"
            size="sm"
            leftIcon={Download}
            onClick={handleExport}
            disabled={filtered.length === 0}
          >
            Export Filtered CSV
          </Button>
        </div>
      </div>

      {error && (
        <div style={{ marginBottom: '16px' }}>
          <ErrorMessage variant="error" message={error} />
        </div>
      )}
      {feedback && (
        <div style={{ marginBottom: '16px' }}>
          <ErrorMessage variant="success" message={feedback} />
        </div>
      )}

      <div className="clinical-toolbar">
        <div style={{ flex: '1 1 240px' }}>
          <TextField
            id="admin-pred-search"
            name="adminPredSearch"
            label="Search Inspections"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search ID, operator, class, stream, or reason..."
            icon={Search}
          />
        </div>
        <div style={{ minWidth: '170px' }}>
          <SelectField
            id="admin-pred-decision"
            name="adminPredDecision"
            label="Decision Status"
            value={decisionFilter}
            onChange={(e) => setDecisionFilter(e.target.value)}
            options={[
              { value: '', label: 'All Decisions' },
              { value: 'ACCEPT', label: 'ACCEPT' },
              { value: 'MANUAL REVIEW', label: 'MANUAL REVIEW' },
              { value: 'REJECT-UNKNOWN', label: 'REJECT-UNKNOWN' },
            ]}
          />
        </div>
        <div style={{ minWidth: '170px' }}>
          <SelectField
            id="admin-pred-category"
            name="adminPredCategory"
            label="Waste Stream"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            options={[
              { value: '', label: 'All Streams' },
              ...categories.map((c) => ({ value: c, label: c })),
            ]}
          />
        </div>
      </div>

      <Table
        columns={columns}
        data={filtered}
        loading={loading}
        emptyTitle="No matching prediction records"
        emptyDescription="Classification records appear here once operators submit specimens."
      />

      <Modal
        isOpen={Boolean(selected)}
        onClose={() => setSelected(null)}
        title={selected ? `Clinical Inspection #${selected.id}` : 'Prediction Details'}
      >
        {selected && (
          <div style={{ display: 'grid', gap: '14px' }}>
            <div className="specimen-preview-frame">
              <AuthorizedImage
                endpointPath={`/predictions/${selected.id}/image`}
                alt={`Prediction #${selected.id}`}
              />
            </div>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Class / Stream</span>
                <span className="clinical-kv-value" style={{ fontSize: '0.84375rem' }}>
                  {selected.predicted_class || 'Rejected (Unknown)'} ({selected.waste_category || '—'})
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Calibrated / Raw Conf.</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.84375rem' }}>
                  {formatPercent(selected.calibrated_confidence)} / {formatPercent(selected.raw_confidence)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Energy / Mutual Info</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.84375rem' }}>
                  {formatDecimal(selected.energy_score, 3)} / {formatDecimal(selected.mutual_information, 4)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">k-NN Sim / OOD Score</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.84375rem' }}>
                  {formatDecimal(selected.feature_similarity, 4)} / {formatDecimal(selected.ood_score, 3)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Quality / OOD Status</span>
                <span className="clinical-kv-value" style={{ fontSize: '0.84375rem' }}>
                  {selected.image_quality_status || 'SUITABLE'} · {selected.ood_status || '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">System Decision</span>
                <div><DecisionBadge decision={selected.final_decision} /></div>
              </div>
            </div>
            {selected.rejection_reason && (
              <div className="auth-notice-box">
                <strong>Rationale:</strong> {selected.rejection_reason}
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
}
