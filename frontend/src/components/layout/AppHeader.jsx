import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { LogOut, Menu } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { ROLE_LABELS } from '../../utils/constants';
import { Button, ConfirmDialog } from '../ui';

function getInitials(name) {
  if (!name) return 'U';
  const parts = String(name).trim().split(/\s+/);
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0] || ''}${parts[parts.length - 1][0] || ''}`.toUpperCase();
}

export function AppHeader({ title, modelStatus, onOpenMobileMenu }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [confirmLogoutOpen, setConfirmLogoutOpen] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);

  async function handleConfirmLogout() {
    setLoggingOut(true);
    await logout();
    setLoggingOut(false);
    setConfirmLogoutOpen(false);
    navigate('/login');
  }

  const isModelReady = Boolean(modelStatus?.model_ready);
  const verifiedClasses = modelStatus?.verified_classes;

  return (
    <>
      <header className="app-header">
        <div className="app-header-left">
          <button
            type="button"
            className="mobile-menu-toggle"
            onClick={onOpenMobileMenu}
            aria-label="Open navigation menu"
          >
            <Menu size={20} />
          </button>
          <div className="app-header-breadcrumb">
            <span className="app-header-eyebrow">SAFE-SORT Platform</span>
            <h1 className="app-header-title">{title}</h1>
          </div>
        </div>

        <div className="app-header-right">
          {modelStatus && (
            <div
              className={`header-status-pill ${isModelReady ? 'is-ready' : 'is-warn'}`}
              title={
                isModelReady
                  ? `Model ready (${modelStatus.model_version || 'EfficientNet-B0'})`
                  : 'Model metadata check needed'
              }
            >
              <span className="status-dot" aria-hidden="true" />
              <span>
                {isModelReady
                  ? `Model Ready${verifiedClasses ? ` · ${verifiedClasses} Classes` : ''}`
                  : 'Model Offline'}
              </span>
            </div>
          )}

          {user && (
            <div className="user-chip">
              <div className="user-avatar-initials" aria-hidden="true">
                {getInitials(user.name)}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', lineHeight: 1.2 }}>
                <span style={{ fontWeight: 600, color: 'var(--color-navy-900)' }}>{user.name}</span>
                <span className="user-chip-role">{ROLE_LABELS[user.role] || user.role}</span>
              </div>
            </div>
          )}

          <Button
            variant="secondary"
            size="sm"
            leftIcon={LogOut}
            onClick={() => setConfirmLogoutOpen(true)}
          >
            Logout
          </Button>
        </div>
      </header>

      <ConfirmDialog
        isOpen={confirmLogoutOpen}
        onClose={() => setConfirmLogoutOpen(false)}
        onConfirm={handleConfirmLogout}
        title="Sign Out of SAFE-SORT"
        message="Are you sure you want to end your current session?"
        confirmLabel="Sign Out"
        confirmVariant="navy"
        loading={loggingOut}
      />
    </>
  );
}
