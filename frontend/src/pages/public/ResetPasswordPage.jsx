import { useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { KeyRound, Lock } from 'lucide-react';
import { resetPasswordRequest } from '../../services/authService';
import { validatePassword } from '../../utils/validators';
import {
  Button,
  ErrorMessage,
  PasswordField,
  TextField,
} from '../../components/ui';

export function ResetPasswordPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();

  const [token, setToken] = useState(searchParams.get('token') || '');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [fieldErrors, setFieldErrors] = useState({});
  const [submitError, setSubmitError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  function validateForm() {
    const errors = {
      token: !token.trim() ? 'Reset token is required.' : '',
      password: validatePassword(password, { minLength: 8 }),
      confirmPassword:
        confirmPassword !== password ? 'Passwords do not match.' : '',
    };
    setFieldErrors(errors);
    return !errors.token && !errors.password && !errors.confirmPassword;
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitError('');

    if (!validateForm()) return;

    setSubmitting(true);
    try {
      await resetPasswordRequest({ token: token.trim(), password });
      navigate('/login', {
        replace: true,
        state: { message: 'Password updated successfully. You may now sign in.' },
      });
    } catch (error) {
      setSubmitError(error.message || 'Unable to reset password.');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="auth-page">
      <div className="auth-split-shell auth-split-shell--single">
        <div className="auth-card">
          <div className="auth-header">
            <div className="auth-badge">
              <KeyRound size={13} aria-hidden="true" />
              <span>Set New Password</span>
            </div>
            <h1 className="auth-title">Reset Password</h1>
            <p className="auth-subtitle">
              Provide your valid reset token and choose a new secure password.
            </p>
          </div>

          {submitError && (
            <div style={{ marginBottom: '16px' }}>
              <ErrorMessage variant="error" message={submitError} />
            </div>
          )}

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            <TextField
              id="reset-token"
              name="token"
              label="Reset Token"
              value={token}
              onChange={(e) => {
                setToken(e.target.value);
                if (fieldErrors.token) setFieldErrors((p) => ({ ...p, token: '' }));
              }}
              placeholder="Paste your reset token"
              icon={KeyRound}
              required
              error={fieldErrors.token}
            />

            <PasswordField
              id="reset-password"
              name="password"
              label="New Password"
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
              id="reset-confirm-password"
              name="confirmPassword"
              label="Confirm New Password"
              value={confirmPassword}
              onChange={(e) => {
                setConfirmPassword(e.target.value);
                if (fieldErrors.confirmPassword) {
                  setFieldErrors((p) => ({ ...p, confirmPassword: '' }));
                }
              }}
              placeholder="Re-enter your new password"
              icon={Lock}
              autoComplete="new-password"
              required
              error={fieldErrors.confirmPassword}
            />

            <Button type="submit" variant="primary" size="lg" block loading={submitting}>
              {submitting ? 'Updating Password...' : 'Reset Password'}
            </Button>
          </form>

          <div className="auth-divider" />

          <p className="auth-footer-text">
            <Link to="/login" className="auth-link">
              Back to Login
            </Link>
          </p>
        </div>
      </div>
    </section>
  );
}
