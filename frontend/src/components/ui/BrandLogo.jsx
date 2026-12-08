import { Link } from 'react-router-dom';

export function BrandLogo({ to = '/', inverse = false, showTagline = true }) {
  return (
    <Link to={to} className="brand-link">
      <div className="brand-mark" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
          <path
            d="M12 2.5L19.5 5.8V11.2C19.5 16.3 16.2 20.6 12 22C7.8 20.6 4.5 16.3 4.5 11.2V5.8L12 2.5Z"
            stroke="#61C7E8"
            strokeWidth="1.9"
            fill="#10243A"
          />
          <path
            d="M8.8 12.2L11 14.4L15.4 9.8"
            stroke="#0F9D91"
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </div>
      <div className="brand-text-group">
        <span className={`brand-name ${inverse ? 'brand-name--inverse' : ''}`}>
          SAFE-SORT
        </span>
        {showTagline && (
          <span className={`brand-tagline ${inverse ? 'brand-tagline--inverse' : ''}`}>
            Clinical Waste AI
          </span>
        )}
      </div>
    </Link>
  );
}
