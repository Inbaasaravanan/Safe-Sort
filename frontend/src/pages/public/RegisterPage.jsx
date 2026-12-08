import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { CheckCircle2, Lock, Mail, User, UserPlus } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { ROLES } from '../../utils/constants';
import {
  validateEmail,
  validateFullName,
  validatePassword,
} from '../../utils/validators';
import {
  Button,
  ErrorMessage,
  PasswordField,
  SelectField,
  TextField,
} from '../../components/ui';

const REGISTRATION_ROLE_OPTIONS = [
  {
    value: ROLES.OPERATOR,
    label: 'Biomedical Waste Operator (Standard Registration)',
  },
  {
    value: ROLES.SUPERVISOR,
    label: 'Supervisor / Reviewer (Requires Administrator Approval)',
  },
];

export function RegisterPage() {
  const { register, isAuthenticated, getHomeRouteForUser } = useAuth();
  const navigate = useNavigate();

  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [requestedRole, setRequestedRole] = useState(ROLES.OPERATOR);
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [fieldErrors, setFieldErrors] = useState({});
  const [submitError, setSubmitError] = useState('');
  const [successMessage, setSuccessMessage] = useState('');
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (isAuthenticated) {
      navigate(getHomeRouteForUser(), { replace: true });
    }
  }, [isAuthenticated, navigate, getHomeRouteForUser]);

  function validateForm() {
    const errors = {
      name: validateFullName(name),
      email: validateEmail(email),
      password: validatePassword(password, { minLength: 8 }),
      confirmPassword:
        confirmPassword !== password ? 'Passwords do not match.' : '',
    };
    setFieldErrors(errors);
    return !errors.name && !errors.email && !errors.password && !errors.confirmPassword;
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitError('');
    setSuccessMessage('');

    if (!validateForm()) {
      return;
    }

    setSubmitting(true);
    try {
      const response = await register({
        name,
        email,
        password,
        requestedRole,
      });

      const fallbackMsg =
        requestedRole === ROLES.SUPERVISOR
          ? 'Registration submitted. Supervisor accounts require Administrator approval before sign-in.'
          : 'Operator registration complete. You can now sign in with your credentials.';

      setSuccessMessage(response?.message || fallbackMsg);
      setPassword('');
      setConfirmPassword('');
    } catch (err) {
      setSubmitError(err.message || 'Unable to complete registration.');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="auth-page">
      <div className="auth-split-shell">
        <div className="auth-info-panel">
          <div>
            <div className="auth-info-eyebrow">Account Provisioning</div>
            <h2 className="auth-info-title">Role-Based Access Control</h2>
            <p className="auth-info-copy">
              Register an Operator workspace for waste inspections or request Supervisor access for
              uncertainty &amp; rejection triage.
            </p>

            <ul className="auth-checklist">
              <li className="auth-checklist-item">
                <CheckCircle2 size={16} color="#61C7E8" style={{ flexShrink: 0, marginTop: '2px' }} />
                <span><strong>Immediate Operator Access:</strong> Submit biomedical waste specimens right away.</span>
              </li>
              <li className="auth-checklist-item">
                <CheckCircle2 size={16} color="#61C7E8" style={{ flexShrink: 0, marginTop: '2px' }} />
                <span><strong>Admin-Verified Supervisors:</strong> Supervisor sign-ins unlock after Administrator approval.</span>
              </li>
              <li className="auth-checklist-item">
                <CheckCircle2 size={16} color="#61C7E8" style={{ flexShrink: 0, marginTop: '2px' }} />
                <span><strong>Zero Privilege Escalation:</strong> Administrator role requests are strictly blocked server-side.</span>
              </li>
            </ul>
          </div>

          <div className="auth-info-footer">
            Every registration action is logged in the backend audit trail for security compliance.
          </div>
        </div>

        <div className="auth-card">
          <div className="auth-form-wrap">
            <div className="auth-header">
            <div className="auth-badge">
              <UserPlus size={13} aria-hidden="true" />
              <span>Account Registration</span>
            </div>
            <h1 className="auth-title">Create a SAFE-SORT Account</h1>
            <p className="auth-subtitle">
              Operators activate immediately; Supervisor accounts require Administrator approval.
            </p>
          </div>

          {submitError && (
            <div style={{ marginBottom: '16px' }}>
              <ErrorMessage variant="error" title="Registration Error" message={submitError} />
            </div>
          )}

          {successMessage && (
            <div style={{ marginBottom: '16px' }}>
              <ErrorMessage variant="success" title="Registration Submitted" message={successMessage}>
                <div style={{ marginTop: '8px' }}>
                  <Link to="/login" className="auth-link">
                    Proceed to Login
                  </Link>
                </div>
              </ErrorMessage>
            </div>
          )}

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            <TextField
              id="reg-name"
              name="name"
              label="Full Name"
              value={name}
              onChange={(e) => {
                setName(e.target.value);
                if (fieldErrors.name) setFieldErrors((p) => ({ ...p, name: '' }));
              }}
              placeholder="Dr. A. Sharma"
              icon={User}
              autoComplete="name"
              required
              error={fieldErrors.name}
            />

            <TextField
              id="reg-email"
              name="email"
              label="Email Address"
              type="email"
              value={email}
              onChange={(e) => {
                setEmail(e.target.value);
                if (fieldErrors.email) setFieldErrors((p) => ({ ...p, email: '' }));
              }}
              placeholder="name@organization.org"
              icon={Mail}
              autoComplete="email"
              required
              error={fieldErrors.email}
            />

            <SelectField
              id="reg-role"
              name="requestedRole"
              label="Account Role Request"
              value={requestedRole}
              onChange={(e) => setRequestedRole(e.target.value)}
              options={REGISTRATION_ROLE_OPTIONS}
              required
              helperText="Administrator accounts are provisioned strictly through system setup."
            />

            <PasswordField
              id="reg-password"
              name="password"
              label="Password"
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                if (fieldErrors.password) setFieldErrors((p) => ({ ...p, password: '' }));
              }}
              placeholder="At least 8 characters with letters and numbers"
              icon={Lock}
              autoComplete="new-password"
              required
              error={fieldErrors.password}
            />

            <PasswordField
              id="reg-confirm-password"
              name="confirmPassword"
              label="Confirm Password"
              value={confirmPassword}
              onChange={(e) => {
                setConfirmPassword(e.target.value);
                if (fieldErrors.confirmPassword) {
                  setFieldErrors((p) => ({ ...p, confirmPassword: '' }));
                }
              }}
              placeholder="Re-enter your password"
              icon={Lock}
              autoComplete="new-password"
              required
              error={fieldErrors.confirmPassword}
            />

            <Button
              type="submit"
              variant="primary"
              size="lg"
              block
              loading={submitting}
            >
              {submitting ? 'Creating Account...' : 'Create Account'}
            </Button>
          </form>

          <div className="auth-divider" />

          <p className="auth-footer-text">
            Already have an account?{' '}
            <Link to="/login" className="auth-link">
              Sign In
            </Link>
          </p>
          </div>
        </div>
      </div>
    </section>
  );
}
