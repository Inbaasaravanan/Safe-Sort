import { useCallback, useEffect, useMemo, useState } from 'react';
import { Download, Eye, RefreshCw, Search, UploadCloud } from 'lucide-react';
import { fetchOperatorPredictions } from '../../services/operatorService';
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

export function OperatorHistoryPage() {
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');

  const [search, setSearch] = useState('');
  const [decisionFilter, setDecisionFilter] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('');
  const [previewItem, setPreviewItem] = useState(null);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchOperatorPredictions();
      setPredictions(res.predictions || []);
    } catch (err) {
      setError(err.message || 'Unable to load inspection history.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const categories = useMemo(() => {
    const set = new Set();
    predictions.forEach((p) => {
      if (p.waste_category) set.add(p.waste_category);
    });
    return Array.from(set).sort();
  }, [predictions]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return predictions.filter((row) => {
      const normDecision = getNormalizedDecisionLabel(row.final_decision || row.decision_category);
      if (decisionFilter && normDecision !== decisionFilter) return false;
      if (categoryFilter && (row.waste_category || '') !== categoryFilter) return false;
      if (q) {
        const haystack = [
          String(row.id),
          row.predicted_class || '',
          row.waste_category || '',
          row.rejection_reason || '',
          normDecision,
        ]
          .join(' ')
          .toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [predictions, search, decisionFilter, categoryFilter]);

  function handleExportCsv() {
    setFeedback('');
    const ok = exportPredictionsToCsv(filtered, 'safe_sort_operator_history');
    if (ok) {
      setFeedback(`Exported ${filtered.length} inspection records cleanly to CSV.`);
    }
  }

  const columns = [
    { key: 'id', label: 'ID', render: (r) => <span className="mono">#{r.id}</span> },
    {
      key: 'thumb',
      label: 'Image',
      render: (r) => (
        <button
          type="button"
          onClick={() => setPreviewItem(r)}
          style={{
            padding: 0,
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-sm)',
            background: 'var(--color-bg-subtle)',
            width: '44px',
            height: '44px',
            overflow: 'hidden',
            cursor: 'pointer',
          }}
          title={`Preview specimen #${r.id}`}
          aria-label={`Preview specimen image #${r.id}`}
        >
          <AuthorizedImage
            endpointPath={`/predictions/${r.id}/image`}
            alt={`Specimen #${r.id}`}
            style={{ minHeight: '44px', height: '44px', width: '44px', objectFit: 'cover' }}
            emptyLabel="—"
          />
        </button>
      ),
    },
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
    { key: 'created_at', label: 'Date & Time', render: (r) => formatDateTime(r.created_at) },
    {
      key: 'view',
      label: 'Details',
      render: (r) => (
        <Button to={`/operator/predictions/${r.id}`} size="sm" variant="secondary" leftIcon={Eye}>
          Inspect
        </Button>
      ),
    },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">Inspection History</h2>
          <p className="page-subtitle">
            Complete audit archive of your specimen uploads, confidence/uncertainty scores, and
            decisions.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadHistory}>
            Refresh
          </Button>
          <Button
            variant="secondary"
            size="sm"
            leftIcon={Download}
            onClick={handleExportCsv}
            disabled={filtered.length === 0}
          >
            Export CSV
          </Button>
          <Button to="/operator/upload" variant="primary" size="sm" leftIcon={UploadCloud}>
            New Inspection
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
            id="history-search"
            name="historySearch"
            label="Search Records"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search ID, class, stream, or reason..."
            icon={Search}
          />
        </div>
        <div style={{ minWidth: '180px' }}>
          <SelectField
            id="history-decision-filter"
            name="historyDecisionFilter"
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
        <div style={{ minWidth: '180px' }}>
          <SelectField
            id="history-category-filter"
            name="historyCategoryFilter"
            label="Waste Stream"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            options={[
              { value: '', label: 'All Streams' },
              ...categories.map((cat) => ({ value: cat, label: cat })),
            ]}
          />
        </div>
      </div>

      <Table
        columns={columns}
        data={filtered}
        loading={loading}
        emptyTitle="No matching inspection records"
        emptyDescription="Submit an image via Waste Inspection or adjust your active filters."
      />

      <Modal
        isOpen={Boolean(previewItem)}
        onClose={() => setPreviewItem(null)}
        title={previewItem ? `Specimen Quick View — Inspection #${previewItem.id}` : 'Specimen Preview'}
        footer={
          previewItem && (
            <Button to={`/operator/predictions/${previewItem.id}`} variant="primary" size="sm" leftIcon={Eye}>
              Open Full Clinical Report
            </Button>
          )
        }
      >
        {previewItem && (
          <div style={{ display: 'grid', gap: '12px' }}>
            <AuthorizedImage
              endpointPath={`/predictions/${previewItem.id}/image`}
              alt={`Specimen #${previewItem.id}`}
            />
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Class</span>
                <span className="clinical-kv-value">{previewItem.predicted_class || 'Rejected (Unknown)'}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Decision</span>
                <div><DecisionBadge decision={previewItem.final_decision} /></div>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Confidence / MI</span>
                <span className="clinical-kv-value mono">
                  {formatPercent(previewItem.calibrated_confidence)} / {formatDecimal(previewItem.mutual_information, 4)}
                </span>
              </div>
            </div>
            {previewItem.rejection_reason && (
              <div className="auth-notice-box">
                <strong>Rationale:</strong> {previewItem.rejection_reason}
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
}
