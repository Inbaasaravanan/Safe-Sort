import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { CheckCircle2, Cpu, Database, KeyRound, Shield, User } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { checkBackendHealth, fetchModelStatus } from '../../services/systemService';
import { ROLE_LABELS, ROLES } from '../../utils/constants';
import { formatDateTime, formatDecimal } from '../../utils/formatters';
import { Card, CardContent, CardDescription, CardHeader, CardTitle, StatusIndicator } from '../../components/ui';

const ROLE_CAPABILITIES = {
  [ROLES.OPERATOR]: [
    'Submit biomedical waste specimen images for EfficientNet-B0 open-set classification',
    'Inspect Temperature-Scaled confidence, 20-pass MC Dropout uncertainty, and Cosine k-NN scores',
    'Escalate borderline or rejected inspections to Supervisor review queue and export CSV history',
  ],
  [ROLES.SUPERVISOR]: [
    'Triage pending uncertain, OOD-flagged, and operator-escalated waste inspections',
    'Inspect specimen photographs side-by-side with Grad-CAM overlays and uncertainty diagnostics',
    'Record verified labels (Approved / Corrected / Rejected) to the audit database',
  ],
  [ROLES.ADMIN]: [
    'Manage Operator and Supervisor accounts, pending approvals, and role permissions',
    'Monitor MedBin dataset status, active EfficientNet-B0 calibration/OOD parameters, and audit logs',
    'Inspect system-wide analytics and export CSV compliance reports',
  ],
};

export function ProfilePage() {
  const { user } = useAuth();
  const [health, setHealth] = useState(null);
  const [model, setModel] = useState(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      checkBackendHealth().catch(() => null),
      fetchModelStatus().catch(() => null),
    ]).then(([h, m]) => {
      if (!active) return;
      setHealth(h);
      setModel(m);
    });
    return () => {
      active = false;
    };
  }, []);

  const capabilities = ROLE_CAPABILITIES[user?.role] || [];

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">Account Profile &amp; System Settings</h2>
          <p className="page-subtitle">
            Authenticated user identity, role permissions, and active ML runtime thresholds.
          </p>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '18px' }}>
        <Card>
          <CardHeader>
            <div>
              <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <User size={17} color="#0F766E" aria-hidden="true" />
                <span>User Identity &amp; Role Scope</span>
              </CardTitle>
              <CardDescription>Server-verified session attributes</CardDescription>
            </div>
            <StatusIndicator
              variant={user?.account_status === 'active' ? 'success' : 'warning'}
              label={user?.account_status || 'unknown'}
            />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '16px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Full Name</span>
                <span className="clinical-kv-value">{user?.name || '—'}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Email Address</span>
                <span className="clinical-kv-value" style={{ fontSize: '0.84375rem', wordBreak: 'break-all' }}>
                  {user?.email || '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Assigned Role</span>
                <span className="clinical-kv-value" style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                  <Shield size={14} color="#0F766E" aria-hidden="true" />
                  <span>{ROLE_LABELS[user?.role] || user?.role || '—'}</span>
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Registered Date</span>
                <span className="clinical-kv-value" style={{ fontSize: '0.84375rem' }}>
                  {formatDateTime(user?.created_at)}
                </span>
              </div>
            </div>

            {capabilities.length > 0 && (
              <div>
                <div style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--color-text-muted)', marginBottom: '8px' }}>
                  Authorized Workspace Permissions
                </div>
                <ul style={{ display: 'grid', gap: '8px', fontSize: '0.84375rem', color: 'var(--color-text-secondary)' }}>
                  {capabilities.map((cap) => (
                    <li key={cap} style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                      <CheckCircle2 size={15} color="#15803D" style={{ flexShrink: 0, marginTop: '3px' }} />
                      <span>{cap}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="auth-notice-box" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px' }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                <KeyRound size={15} color="#0F766E" aria-hidden="true" />
                Need to rotate your account password?
              </span>
              <Link to="/forgot-password" className="auth-link">
                Request Password Reset
              </Link>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Cpu size={17} color="#0F766E" aria-hidden="true" />
                <span>Configured ML &amp; Backend Parameters</span>
              </CardTitle>
              <CardDescription>Read-only runtime status reported by Flask API</CardDescription>
            </div>
            <StatusIndicator
              variant={model?.model_ready ? 'success' : 'warning'}
              label={model?.model_ready ? 'Model Active' : 'Pending'}
            />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '14px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Database Engine</span>
                <span className="clinical-kv-value" style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                  <Database size={14} color="#0F766E" aria-hidden="true" />
                  <span className="mono">{health?.engine ? `${health.engine.toUpperCase()} (${health.database})` : 'Checking...'}</span>
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Active Model Version</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {model?.model_version || '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Calibration Temp (T*)</span>
                <span className="clinical-kv-value mono">
                  {model?.calibration_temperature !== undefined && model?.calibration_temperature !== null
                    ? formatDecimal(model.calibration_temperature, 6)
                    : '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">OOD Fusion Threshold</span>
                <span className="clinical-kv-value mono">
                  {model?.ood_threshold !== undefined && model?.ood_threshold !== null
                    ? formatDecimal(model.ood_threshold, 5)
                    : '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">MedBin Classes</span>
                <span className="clinical-kv-value mono">
                  {model?.verified_classes ?? '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Feature Bank Vectors</span>
                <span className="clinical-kv-value mono">
                  {model?.feature_bank_samples ?? '—'}
                </span>
              </div>
            </div>

            <div className="auth-notice-box">
              Runtime thresholds, calibration temperature, and feature banks are locked on disk and synchronized read-only for clinical audit consistency.
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
