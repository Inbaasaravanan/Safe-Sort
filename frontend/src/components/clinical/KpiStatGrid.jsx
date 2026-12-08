export function KpiStatGrid({ items = [], columns = 4 }) {
  return (
    <div className={`metrics-grid ${columns === 5 ? 'metrics-grid--5' : ''}`}>
      {items.map((item) => {
        const Icon = item.icon;
        const accentClass = item.accent ? `metric-card--${item.accent}` : '';
        return (
          <div key={item.label} className={`metric-card ${accentClass}`.trim()}>
            <div className="metric-top-row">
              <span className="metric-label">{item.label}</span>
              {Icon && (
                <Icon
                  size={15}
                  color={item.iconColor || 'var(--color-teal-700)'}
                  aria-hidden="true"
                />
              )}
            </div>
            <span className="metric-value">{item.value}</span>
            {item.note && <span className="metric-note">{item.note}</span>}
          </div>
        );
      })}
    </div>
  );
}
