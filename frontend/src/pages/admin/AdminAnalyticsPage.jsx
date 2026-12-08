import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Clock,
  Download,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  fetchAdminAnalytics,
  fetchAdminPredictions,
} from '../../services/adminService';
import {
  buildPredictionAnalytics,
  exportPredictionsToCsv,
} from '../../utils/analyticsHelpers';
import { InspectionAnalyticsSection, KpiStatGrid } from '../../components/clinical';
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  ErrorMessage,
  PageLoader,
} from '../../components/ui';

export function AdminAnalyticsPage() {
  const [analytics, setAnalytics] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [res, predRes] = await Promise.all([
        fetchAdminAnalytics(),
        fetchAdminPredictions().catch(() => ({ predictions: [] })),
      ]);
      setAnalytics(res);
      setPredictions(predRes?.predictions || []);
    } catch (err) {
      setError(err.message || 'Unable to load system analytics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const computed = useMemo(() => buildPredictionAnalytics(predictions), [predictions]);

  function handleExportReport() {
    setFeedback('');
    const ok = exportPredictionsToCsv(predictions, 'safe_sort_analytics_report');
    if (ok) {
      setFeedback(`Exported ${predictions.length} inspection records cleanly to CSV.`);
    }
  }

  if (loading) {
    return <PageLoader label="Aggregating live database analytics..." />;
  }

  const decisions = analytics?.decision_distribution || computed.decisionDistribution;
  const categories = analytics?.category_distribution || computed.categoryDistribution;
  const reviews = analytics?.review_distribution || [];
  const roles = analytics?.user_roles || [];

  const kpis = [
    {
      label: 'Total Inspections',
      value: computed.total || decisions.reduce((s, d) => s + Number(d.count || 0), 0),
      note: 'Persisted database rows',
      accent: 'navy',
      icon: Activity,
      iconColor: '#10243A',
    },
    {
      label: 'Accepted Samples',
      value: computed.acceptCount,
      note: 'Known MedBin classifications',
      accent: 'green',
      icon: CheckCircle2,
      iconColor: '#15803D',
    },
    {
      label: 'Rejected Unknown',
      value: computed.rejectUnknownCount,
      note: 'Open-set OOD rejections',
      accent: 'danger',
      icon: ShieldAlert,
      iconColor: '#DC2626',
    },
    {
      label: 'Manual Review',
      value: computed.manualReviewCount,
      note: 'Escalated / borderline cases',
      accent: 'warning',
      icon: Clock,
      iconColor: '#D97706',
    },
  ];

  const extraAdminCards = (
    <>
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Registered Staff Roles</CardTitle>
            <CardDescription>Active and provisioned database accounts by role.</CardDescription>
          </div>
        </CardHeader>
        <CardContent style={{ height: '290px' }}>
          {roles.length === 0 ? (
            <EmptyState icon={BarChart3} title="No Users" description="No user accounts found." />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={roles} margin={{ top: 10, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip />
                <Bar dataKey="count" fill="#10243A" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Supervisor Verification Outcomes</CardTitle>
            <CardDescription>Pending vs. approved, corrected, and rejected supervisor audits.</CardDescription>
          </div>
        </CardHeader>
        <CardContent style={{ height: '290px' }}>
          {reviews.length === 0 ? (
            <EmptyState
              icon={BarChart3}
              title="No Reviews Recorded"
              description="Supervisor verification outcomes appear here once cases are reviewed."
            />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={reviews} margin={{ top: 10, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip />
                <Bar dataKey="count" fill="#15803D" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>
    </>
  );

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">System Analytics &amp; Reports</h2>
          <p className="page-subtitle">
            Real-time distributions, uncertainty spread, and inspection trends computed from MySQL.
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
            onClick={handleExportReport}
            disabled={predictions.length === 0}
          >
            Export Analytics CSV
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
        decisions={decisions}
        categories={categories}
        uncertaintyDistribution={computed.uncertaintyDistribution}
        dailyTrends={computed.dailyTrends}
        extraCards={extraAdminCards}
      />
    </div>
  );
}
