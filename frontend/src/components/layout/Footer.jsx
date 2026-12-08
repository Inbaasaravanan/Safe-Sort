import { Link } from 'react-router-dom';
import { BrandLogo } from '../ui';

export function Footer() {
  const currentYear = new Date().getFullYear();

  return (
    <footer className="public-footer">
      <div className="container">
        <div className="footer-grid">
          <div>
            <BrandLogo to="/" inverse />
            <p style={{ marginTop: '14px', fontSize: '0.875rem', lineHeight: 1.65, maxWidth: '460px' }}>
              SAFE-SORT: An Uncertainty-Aware Open-Set Deep Learning Framework for Reliable
              Biomedical Waste Classification and Intelligent Rejection.
            </p>
            <p style={{ marginTop: '12px', fontSize: '0.8125rem', color: '#94A3B8' }}>
              Core Stack: React.js, Python, Flask, MySQL, PyTorch, Deep Learning, MC Dropout &amp;
              Open-Set Rejection.
            </p>
          </div>

          <div>
            <h2 className="footer-heading">Navigation</h2>
            <ul className="footer-links">
              <li>
                <Link to="/#home">Home</Link>
              </li>
              <li>
                <Link to="/#features">Features</Link>
              </li>
              <li>
                <Link to="/about">About SAFE-SORT</Link>
              </li>
              <li>
                <Link to="/#how-it-works">How It Works</Link>
              </li>
              <li>
                <Link to="/#technology">Technology</Link>
              </li>
            </ul>
          </div>

          <div>
            <h2 className="footer-heading">Workspace Access</h2>
            <ul className="footer-links">
              <li>
                <Link to="/login">Login</Link>
              </li>
              <li>
                <Link to="/register">Get Started</Link>
              </li>
              <li>
                <Link to="/forgot-password">Password Recovery</Link>
              </li>
            </ul>
          </div>
        </div>

        <div className="footer-bottom">
          <span>
            &copy; {currentYear} SAFE-SORT Project. Biomedical Waste Intelligence Platform.
          </span>
          <span>
            Academic research &amp; engineering prototype; not an official medical certification system.
          </span>
        </div>
      </div>
    </footer>
  );
}
