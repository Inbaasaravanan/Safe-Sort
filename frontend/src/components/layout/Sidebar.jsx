import { NavLink } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  CheckSquare,
  ClipboardCheck,
  Clock,
  Cpu,
  Database,
  History,
  LayoutDashboard,
  Settings,
  ShieldCheck,
  UploadCloud,
  User,
  Users,
  X,
} from 'lucide-react';
import { ROLE_LABELS, ROLE_NAV_ITEMS } from '../../utils/constants';
import { BrandLogo } from '../ui';

const ICON_MAP = {
  LayoutDashboard,
  Users,
  Database,
  Activity,
  ClipboardCheck,
  Cpu,
  BarChart3,
  Settings,
  UploadCloud,
  History,
  User,
  Clock,
  CheckSquare,
};

export function Sidebar({ role, mobileOpen, onCloseMobile }) {
  const navItems = ROLE_NAV_ITEMS[role] || [];
  const roleLabel = ROLE_LABELS[role] || 'Workspace';

  const grouped = navItems.reduce((acc, item) => {
    const key = item.section || 'Navigation';
    if (!acc[key]) acc[key] = [];
    acc[key].push(item);
    return acc;
  }, {});

  return (
    <>
      <div
        className={`sidebar-mobile-overlay ${mobileOpen ? 'is-open' : ''}`}
        onClick={onCloseMobile}
        aria-hidden="true"
      />
      <aside
        className={`app-sidebar ${mobileOpen ? 'is-mobile-open' : ''}`}
        aria-label="Role Navigation"
      >
        <div className="app-sidebar-top">
          <BrandLogo to="/" showTagline />
          <button
            type="button"
            className="modal-close-btn"
            style={{ display: mobileOpen ? 'flex' : 'none' }}
            onClick={onCloseMobile}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        <div className="app-sidebar-role">
          <ShieldCheck size={14} aria-hidden="true" />
          <span>{roleLabel}</span>
        </div>

        <nav className="app-sidebar-nav">
          {Object.entries(grouped).map(([sectionName, items]) => (
            <div key={sectionName}>
              <div className="sidebar-section-label">{sectionName}</div>
              {items.map((item) => {
                const Icon = ICON_MAP[item.icon] || LayoutDashboard;
                return (
                  <NavLink
                    key={item.path}
                    to={item.path}
                    onClick={onCloseMobile}
                    className={({ isActive }) =>
                      `sidebar-nav-item ${isActive ? 'is-active' : ''}`
                    }
                  >
                    <Icon size={17} aria-hidden="true" />
                    <span>{item.label}</span>
                  </NavLink>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="app-sidebar-footer">
          <div style={{ fontWeight: 600, color: 'var(--color-navy-900)' }}>
            SAFE-SORT Clinical Console
          </div>
          <div style={{ color: 'var(--color-text-muted)', marginTop: '2px' }}>
            EfficientNet-B0 · Open-Set Gate
          </div>
        </div>
      </aside>
    </>
  );
}
