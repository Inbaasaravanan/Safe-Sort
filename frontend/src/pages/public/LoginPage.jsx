import { useEffect, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { CheckCircle2, Lock, Mail, ShieldCheck } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { validateEmail, validatePassword } from '../../utils/validators';
import {
  Button,
  ErrorMessage,
  PasswordField,
  TextField,
} from '../../components/ui';

export function LoginPage() {
  const { login, isAuthenticated, getHomeRouteForUser } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [rememberMe, setRememberMe] = useState(false);
  const [fieldErrors, setFieldErrors] = useState({});
  const [submitError, setSubmitError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const redirectMessage = location.state?.message || '';

  useEffect(() => {
    if (isAuthenticated) {
      navigate(getHomeRouteForUser(), { replace: true });
    }
  }, [isAuthenticated, navigate, getHomeRouteForUser]);

  function validateForm() {
    const errors = {
      email: validateEmail(email),
      password: validatePassword(password, { requiredOnly: true }),
    };
    setFieldErrors(errors);
    return !errors.email && !errors.password;
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitError('');

    if (!validateForm()) {
      return;
    }

    setSubmitting(true);
    try {
      const authenticatedUser = await login({ email, password, rememberMe });
      const fromPath = location.state?.from?.pathname;
      const targetPath = fromPath || getHomeRouteForUser(authenticatedUser);
      navigate(targetPath, { replace: true });
    } catch (err) {
      setSubmitError(err.message || 'Unable to sign in. Please verify your credentials.');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="auth-page">
      <div className="auth-split-shell">
        <div className="auth-info-panel">
          <div>
            <div className="auth-info-eyebrow">Clinical Governance Portal</div>
            <h2 className="auth-info-title">SAFE-SORT Decision Support</h2>
            <p className="auth-info-copy">
              Uncertainty-aware biomedical waste inspection backed by server-enforced RBAC, MySQL
              audit logging, and verified EfficientNet-B0 inference.
            </p>

            <ul className="auth-checklist">
              <li className="auth-checklist-item">
                <CheckCircle2 size={16} color="#61C7E8" style={{ flexShrink: 0, marginTop: '2px' }} />
                <span><strong>Operators:</strong> Upload waste images, inspect confidence, uncertainty, and OOD status.</span>
              </li>
              <li className="auth-checklist-item">
                <CheckCircle2 size={16} color="#61C7E8" style={{ flexShrink: 0, marginTop: '2px' }} />
                <span><strong>Supervisors:</strong> Review flagged or rejected specimens alongside Grad-CAM overlays.</span>
              </li>
              <li className="auth-checklist-item">
                <CheckCircle2 size={16} color="#61C7E8" style={{ flexShrink: 0, marginTop: '2px' }} />
                <span><strong>Administrators:</strong> Audit inspection analytics, manage staff accounts, and verify datasets.</span>
              </li>
            </ul>
          </div>

          <div className="auth-info-footer">
            All sessions use JWT token-version validation and role-scoped authorization enforced
            by the Flask API server.
          </div>
        </div>

        <div className="auth-card">
          <div className="auth-form-wrap">
            <div className="auth-header">
            <div className="auth-badge">
              <ShieldCheck size={13} aria-hidden="true" />
              <span>Authenticated Access</span>
            </div>
            <h1 className="auth-title">Sign in to SAFE-SORT</h1>
            <p className="auth-subtitle">
              Enter your registered institutional credentials to open your assigned workspace.
            </p>
          </div>

          {redirectMessage && (
            <div style={{ marginBottom: '16px' }}>
              <ErrorMessage variant="success" message={redirectMessage} />
            </div>
          )}

          {submitError && (
            <div style={{ marginBottom: '16px' }}>
              <ErrorMessage variant="error" title="Authentication Error" message={submitError} />
            </div>
          )}

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            <TextField
              id="login-email"
              name="email"
              label="Email Address"
              type="email"
              value={email}
              onChange={(e) => {
                setEmail(e.target.value);
                if (fieldErrors.email) {
                  setFieldErrors((prev) => ({ ...prev, email: '' }));
                }
              }}
              placeholder="name@organization.org"
              icon={Mail}
              autoComplete="email"
              required
              error={fieldErrors.email}
            />

            <PasswordField
              id="login-password"
              name="password"
              label="Password"
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                if (fieldErrors.password) {
                  setFieldErrors((prev) => ({ ...prev, password: '' }));
                }
              }}
              placeholder="Enter your password"
              icon={Lock}
              autoComplete="current-password"
              required
              error={fieldErrors.password}
            />

            <div className="auth-row-between">
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                />
                <span>Remember me</span>
              </label>

              <Link to="/forgot-password" className="auth-link">
                Forgot password?
              </Link>
            </div>

            <Button
              type="submit"
              variant="primary"
              size="lg"
              block
              loading={submitting}
            >
              {submitting ? 'Signing in...' : 'Login'}
            </Button>
          </form>

          <div className="auth-divider" />

          <p className="auth-footer-text">
            Need an account?{' '}
            <Link to="/register" className="auth-link">
              Register as Operator or Supervisor
            </Link>
          </p>
          </div>
        </div>
      </div>
    </section>
  );
}
