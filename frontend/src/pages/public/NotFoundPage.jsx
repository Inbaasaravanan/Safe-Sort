import { Compass } from 'lucide-react';
import { Button, Card, CardContent } from '../../components/ui';

export function NotFoundPage() {
  return (
    <section className="auth-page">
      <div className="auth-container">
        <Card>
          <CardContent style={{ textAlign: 'center', padding: '40px 28px' }}>
            <div className="empty-state-icon">
              <Compass size={24} aria-hidden="true" />
            </div>
            <h1 style={{ fontSize: '1.375rem', fontWeight: 700, marginBottom: '8px' }}>
              Page Not Found (404)
            </h1>
            <p style={{ fontSize: '0.9375rem', color: 'var(--color-text-secondary)', marginBottom: '24px' }}>
              The requested page does not exist within the SAFE-SORT application.
            </p>
            <Button to="/" variant="primary">
              Back to Home
            </Button>
          </CardContent>
        </Card>
      </div>
    </section>
  );
}
