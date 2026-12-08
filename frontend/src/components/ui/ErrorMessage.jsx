import { AlertCircle, AlertTriangle, CheckCircle2, Info } from 'lucide-react';

const VARIANT_ICONS = {
  error: AlertCircle,
  warning: AlertTriangle,
  info: Info,
  success: CheckCircle2,
};

export function ErrorMessage({
  variant = 'error',
  title = '',
  message = '',
  children = null,
}) {
  if (!message && !children) return null;

  const Icon = VARIANT_ICONS[variant] || AlertCircle;

  return (
    <div className={`alert-banner alert-${variant}`} role="alert">
      <Icon size={18} className="alert-banner-icon" aria-hidden="true" />
      <div className="alert-banner-body">
        {title && <div className="alert-banner-title">{title}</div>}
        {message && <div>{message}</div>}
        {children}
      </div>
    </div>
  );
}
