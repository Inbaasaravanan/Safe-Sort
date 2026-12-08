import { useCallback, useEffect, useMemo, useState } from 'react';
import { Database, Download, RefreshCw, Search } from 'lucide-react';
import {
  fetchAdminLogs,
  fetchAdminPredictions,
} from '../../services/adminService';
import { checkBackendHealth } from '../../services/systemService';
import { exportPredictionsToCsv } from '../../utils/analyticsHelpers';
import { formatDateTime } from '../../utils/formatters';
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorMessage,
  StatusIndicator,
  Table,
  TextField,
} from '../../components/ui';

export function AdminSettingsPage() {
  const [logs, setLogs] = useState([]);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');
  const [search, setSearch] = useState('');

  const loadLogs = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [res, healthRes] = await Promise.all([
        fetchAdminLogs(),
        checkBackendHealth().catch(() => null),
      ]);
      setLogs(res.logs || []);
      setHealth(healthRes);
    } catch (err) {
      setError(err.message || 'Unable to load system logs.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadLogs();
  }, [loadLogs]);

  const filteredLogs = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return logs;
    return logs.filter((l) =>
      [String(l.id), l.action || '', l.user_email || '', l.description || '']
        .join(' ')
        .toLowerCase()
        .includes(q)
    );
  }, [logs, search]);

  async function handleExportPredictionsCsv() {
    setExporting(true);
    setError('');
    setFeedback('');
    try {
      const res = await fetchAdminPredictions();
      const rows = res.predictions || [];
      if (rows.length === 0) {
        setFeedback('No prediction records available to export yet.');
        return;
      }
      exportPredictionsToCsv(rows, 'safe_sort_predictions');
      setFeedback(`Exported ${rows.length} prediction records to CSV.`);
    } catch (err) {
      setError(err.message || 'Unable to export prediction report.');
    } finally {
      setExporting(false);
    }
  }

  const columns = [
    { key: 'id', label: 'ID', render: (l) => <span className="mono">#{l.id}</span> },
    { key: 'action', label: 'Action', render: (l) => <code className="mono">{l.action}</code> },
    { key: 'user_email', label: 'Actor', render: (l) => l.user_email || 'System' },
    { key: 'description', label: 'Details' },
    { key: 'timestamp', label: 'Timestamp', render: (l) => formatDateTime(l.timestamp) },
  ];

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">System Audit Logs &amp; Reports</h2>
          <p className="page-subtitle">
            Inspect database connectivity, security audit logs, and export prediction reports.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button
            variant="primary"
            size="sm"
            leftIcon={Download}
            onClick={handleExportPredictionsCsv}
            loading={exporting}
          >
            Export Predictions CSV
          </Button>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadLogs}>
            Refresh Logs
          </Button>
        </div>
      </div>

      {error && <ErrorMessage variant="error" message={error} />}
      {feedback && <ErrorMessage variant="info" message={feedback} />}

      <Card>
        <CardHeader>
          <div>
            <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Database size={17} color="#0F766E" aria-hidden="true" />
              <span>Backend &amp; Persistence Health</span>
            </CardTitle>
            <CardDescription>Live verification from Flask <code className="mono">/api/health</code></CardDescription>
          </div>
          <StatusIndicator
            variant={health?.database === 'connected' ? 'success' : 'warning'}
            label={health?.database ? `${health.engine?.toUpperCase()} · ${health.database}` : 'Checking...'}
          />
        </CardHeader>
      </Card>

      <div className="clinical-toolbar" style={{ marginBottom: 0 }}>
        <div style={{ flex: '1 1 280px' }}>
          <TextField
            id="admin-log-search"
            name="adminLogSearch"
            label="Filter Audit Events"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by action code, actor email, or description..."
            icon={Search}
            autoComplete="off"
          />
        </div>
      </div>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Activity Audit Log</CardTitle>
            <CardDescription>Latest 100 recorded security, review, and operational events.</CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          <Table
            columns={columns}
            data={filteredLogs}
            loading={loading}
            emptyTitle="No matching activity logs"
            emptyDescription="Events appear here as users authenticate and process images."
          />
        </CardContent>
      </Card>
    </div>
  );
}
