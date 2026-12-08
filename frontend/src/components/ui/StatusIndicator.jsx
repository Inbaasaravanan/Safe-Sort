import { DECISION_META } from '../../utils/constants';

export function StatusIndicator({ variant = 'neutral', label, dot = true, className = '' }) {
  return (
    <span className={`status-badge status-${variant} ${className}`.trim()}>
      {dot && <span className="status-dot" aria-hidden="true" />}
      <span>{label}</span>
    </span>
  );
}

export function DecisionBadge({ decision }) {
  const meta = DECISION_META[decision] || {
    label: decision || 'Unknown Status',
    variant: 'neutral',
  };
  return <StatusIndicator variant={meta.variant} label={meta.label} />;
}
