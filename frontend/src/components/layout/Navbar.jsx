import { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { ArrowRight, Menu, X } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { BrandLogo, Button } from '../ui';

const NAV_LINKS = [
  { label: 'Home', to: '/', hash: '#home' },
  { label: 'Technology', to: '/', hash: '#technology' },
  { label: 'How It Works', to: '/', hash: '#how-it-works' },
  { label: 'Features', to: '/', hash: '#features' },
  { label: 'About', to: '/about', hash: null },
];

export function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { isAuthenticated, getHomeRouteForUser } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  function handleNavClick(event, item) {
    setMobileOpen(false);
    if (!item.hash) {
      return;
    }

    if (location.pathname === '/') {
      event.preventDefault();
      const targetId = item.hash.replace('#', '');
      const el = document.getElementById(targetId);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth' });
      }
    } else {
      event.preventDefault();
      navigate(`/${item.hash}`);
    }
  }

  return (
    <header className="public-navbar">
      <div className="public-navbar-inner">
        <div className="public-navbar-left">
          <BrandLogo to="/" />
        </div>

        <nav className="public-nav-links" aria-label="Primary Navigation">
          {NAV_LINKS.map((item) => {
            const target = item.hash ? `${item.to}${item.hash}` : item.to;
            const isActive =
              (!item.hash && location.pathname === item.to) ||
              (item.hash === '#home' &&
                location.pathname === '/' &&
                (!location.hash || location.hash === '#home')) ||
              (Boolean(item.hash) &&
                location.pathname === '/' &&
                location.hash === item.hash);

            return (
              <Link
                key={item.label}
                to={target}
                onClick={(e) => handleNavClick(e, item)}
                className={`public-nav-link ${isActive ? 'is-active' : ''}`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <div className="public-nav-actions">
          {isAuthenticated ? (
            <Button
              to={getHomeRouteForUser()}
              variant="navy"
              size="sm"
              className="btn-pill"
              rightIcon={ArrowRight}
            >
              Open Workspace
            </Button>
          ) : (
            <>
              <Button to="/login" variant="ghost" size="sm">
                Login
              </Button>
              <Button to="/register" variant="navy" size="sm" className="btn-pill">
                Get Started
              </Button>
            </>
          )}
        </div>

        <button
          type="button"
          className="mobile-menu-toggle"
          onClick={() => setMobileOpen((prev) => !prev)}
          aria-expanded={mobileOpen}
          aria-label="Toggle navigation menu"
        >
          {mobileOpen ? <X size={20} /> : <Menu size={20} />}
        </button>
      </div>

      <div className={`mobile-drawer ${mobileOpen ? 'is-open' : ''}`}>
        <div className="mobile-drawer-links">
          {NAV_LINKS.map((item) => {
            const target = item.hash ? `${item.to}${item.hash}` : item.to;
            return (
              <Link
                key={item.label}
                to={target}
                onClick={(e) => handleNavClick(e, item)}
                className="public-nav-link"
              >
                {item.label}
              </Link>
            );
          })}
        </div>
        <div className="mobile-drawer-actions">
          {isAuthenticated ? (
            <Button
              to={getHomeRouteForUser()}
              variant="navy"
              block
              onClick={() => setMobileOpen(false)}
            >
              Open Workspace
            </Button>
          ) : (
            <>
              <Button
                to="/login"
                variant="secondary"
                block
                onClick={() => setMobileOpen(false)}
              >
                Login
              </Button>
              <Button
                to="/register"
                variant="navy"
                block
                onClick={() => setMobileOpen(false)}
              >
                Get Started
              </Button>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
