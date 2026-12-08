import { ShieldAlert } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { Button, Card, CardContent } from '../../components/ui';

export function UnauthorizedPage() {
  const { isAuthenticated, getHomeRouteForUser } = useAuth();

  return (
    <section className="auth-page">
      <div className="auth-container">
        <Card>
          <CardContent style={{ textAlign: 'center', padding: '40px 28px' }}>
            <div className="empty-state-icon" style={{ color: '#DC2626' }}>
              <ShieldAlert size={24} aria-hidden="true" />
            </div>
            <h1 style={{ fontSize: '1.375rem', fontWeight: 700, marginBottom: '8px' }}>
              Access Denied (403)
            </h1>
            <p style={{ fontSize: '0.9375rem', color: 'var(--color-text-secondary)', marginBottom: '24px' }}>
              Your account role does not have permission to view the requested workspace route.
            </p>
            <div style={{ display: 'flex', justifyContent: 'center', gap: '12px', flexWrap: 'wrap' }}>
              {isAuthenticated ? (
                <Button to={getHomeRouteForUser()} variant="primary">
                  Return to My Dashboard
                </Button>
              ) : (
                <Button to="/login" variant="primary">
                  Sign In
                </Button>
              )}
              <Button to="/" variant="secondary">
                Landing Page
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>
    </section>
  );
}
