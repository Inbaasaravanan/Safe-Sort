import { useState } from 'react';
import { Link } from 'react-router-dom';
import { KeyRound, Mail } from 'lucide-react';
import { forgotPasswordRequest } from '../../services/authService';
import { validateEmail } from '../../utils/validators';
import { Button, ErrorMessage, TextField } from '../../components/ui';

export function ForgotPasswordPage() {
  const [email, setEmail] = useState('');
  const [emailError, setEmailError] = useState('');
  const [submitError, setSubmitError] = useState('');
  const [successInfo, setSuccessInfo] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitError('');
    setSuccessInfo(null);

    const err = validateEmail(email);
    setEmailError(err);
    if (err) return;

    setSubmitting(true);
    try {
      const result = await forgotPasswordRequest(email);
      setSuccessInfo(result);
    } catch (error) {
      setSubmitError(error.message || 'Unable to process password reset request.');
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
              <span>Account Recovery</span>
            </div>
            <h1 className="auth-title">Forgot Password</h1>
            <p className="auth-subtitle">
              Enter your registered email address to request a password reset token.
            </p>
          </div>

          {submitError && (
            <div style={{ marginBottom: '16px' }}>
              <ErrorMessage variant="error" message={submitError} />
            </div>
          )}

          {successInfo && (
            <div style={{ marginBottom: '16px' }}>
              <ErrorMessage
                variant="success"
                title="Reset Instructions Issued"
                message={
                  successInfo.message ||
                  'If an account matches this email, password reset instructions have been issued.'
                }
              >
                {successInfo.reset_token && (
                  <div style={{ marginTop: '8px', fontSize: '0.8125rem' }}>
                    Development Reset Token:{' '}
                    <code className="mono">{successInfo.reset_token}</code>
                    <div style={{ marginTop: '6px' }}>
                      <Link
                        to={`/reset-password?token=${encodeURIComponent(successInfo.reset_token)}`}
                        className="auth-link"
                      >
                        Continue to Reset Password
                      </Link>
                    </div>
                  </div>
                )}
              </ErrorMessage>
            </div>
          )}

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            <TextField
              id="forgot-email"
              name="email"
              label="Registered Email Address"
              type="email"
              value={email}
              onChange={(e) => {
                setEmail(e.target.value);
                if (emailError) setEmailError('');
              }}
              placeholder="name@organization.org"
              icon={Mail}
              autoComplete="email"
              required
              error={emailError}
            />

            <Button type="submit" variant="primary" size="lg" block loading={submitting}>
              {submitting ? 'Submitting Request...' : 'Request Password Reset'}
            </Button>
          </form>

          <div className="auth-divider" />

          <p className="auth-footer-text">
            Already have a reset token?{' '}
            <Link to="/reset-password" className="auth-link">
              Enter Reset Token
            </Link>
            <br />
            Remembered your password?{' '}
            <Link to="/login" className="auth-link">
              Return to Login
            </Link>
          </p>
        </div>
      </div>
    </section>
  );
}
