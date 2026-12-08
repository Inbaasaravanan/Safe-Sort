import { Loader2 } from 'lucide-react';

export function Spinner({ size = 20, label = '' }) {
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        justifyContent: 'center',
        gap: '10px',
      }}
    >
      <Loader2 size={size} className="spinner" aria-hidden="true" />
      {label && <span>{label}</span>}
    </span>
  );
}

export function PageLoader({ label = 'Loading SAFE-SORT workspace...' }) {
  return (
    <div className="page-loader" role="status" aria-live="polite">
      <Loader2 size={28} className="spinner" color="#0D9488" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}
