import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Clock,
  Download,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import { fetchOperatorPredictions } from '../../services/operatorService';
import {
  buildPredictionAnalytics,
  exportPredictionsToCsv,
} from '../../utils/analyticsHelpers';
import { InspectionAnalyticsSection, KpiStatGrid } from '../../components/clinical';
import { Button, ErrorMessage, PageLoader } from '../../components/ui';

export function OperatorAnalyticsPage() {
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchOperatorPredictions();
      setPredictions(res.predictions || []);
    } catch (err) {
      setError(err.message || 'Unable to load operator inspection analytics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const analytics = useMemo(() => buildPredictionAnalytics(predictions), [predictions]);

  function handleExportCsv() {
    setFeedback('');
    const ok = exportPredictionsToCsv(predictions, 'safe_sort_operator_report');
    if (ok) {
      setFeedback(`Exported ${predictions.length} inspection records to CSV.`);
    }
  }

  if (loading) {
    return <PageLoader label="Aggregating your inspection analytics..." />;
  }

  const kpis = [
    {
      label: 'Total Inspections',
      value: analytics.total,
      note: 'All recorded submissions',
      accent: 'navy',
      icon: Activity,
      iconColor: '#10243A',
    },
    {
      label: 'Accepted',
      value: analytics.acceptCount,
      note: 'High-confidence known waste',
      accent: 'green',
      icon: CheckCircle2,
      iconColor: '#15803D',
    },
    {
      label: 'Rejected Unknown',
      value: analytics.rejectUnknownCount,
      note: 'Open-set OOD detections',
      accent: 'danger',
      icon: ShieldAlert,
      iconColor: '#DC2626',
    },
    {
      label: 'Manual Review',
      value: analytics.manualReviewCount,
      note: 'Uncertain or borderline flags',
      accent: 'warning',
      icon: Clock,
      iconColor: '#D97706',
    },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">Analytics &amp; Inspection Reports</h2>
          <p className="page-subtitle">
            Real-time statistics computed directly from your persisted MySQL inspection records.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadAnalytics}>
            Refresh
          </Button>
          <Button
            variant="primary"
            size="sm"
            leftIcon={Download}
            onClick={handleExportCsv}
            disabled={predictions.length === 0}
          >
            Export Report CSV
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

      <KpiStatGrid items={kpis} columns={4} />

      <InspectionAnalyticsSection
        decisions={analytics.decisionDistribution}
        categories={analytics.categoryDistribution}
        uncertaintyDistribution={analytics.uncertaintyDistribution}
        dailyTrends={analytics.dailyTrends}
      />
    </div>
  );
}
