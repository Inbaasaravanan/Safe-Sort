import { useEffect, useState } from 'react';
import { Outlet } from 'react-router-dom';
import { useAuth } from '../hooks/useAuth';
import { Sidebar } from '../components/layout/Sidebar';
import { AppHeader } from '../components/layout/AppHeader';
import { fetchModelStatus } from '../services/systemService';
import { ROLE_LABELS } from '../utils/constants';

export function DashboardLayout({ headerTitle }) {
  const { user } = useAuth();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [modelStatus, setModelStatus] = useState(null);

  useEffect(() => {
    let active = true;
    fetchModelStatus()
      .then((res) => {
        if (active) setModelStatus(res);
      })
      .catch(() => {
        if (active) setModelStatus(null);
      });
    return () => {
      active = false;
    };
  }, []);

  const computedTitle =
    headerTitle || `${ROLE_LABELS[user?.role] || 'SAFE-SORT'} Workspace`;

  return (
    <div className="app-shell">
      <Sidebar
        role={user?.role}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />
      <div className="app-main">
        <AppHeader
          title={computedTitle}
          modelStatus={modelStatus}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
        />
        <main className="app-content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
