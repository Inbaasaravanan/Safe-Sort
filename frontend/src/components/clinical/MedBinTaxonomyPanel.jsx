import { useMemo, useState } from 'react';
import { ChevronDown, ChevronUp, Search } from 'lucide-react';
import { Button } from '../ui';

export function MedBinTaxonomyPanel({
  classNames = [],
  defaultOpen = false,
  title = 'Known Biomedical Waste Taxonomy (MedBin)',
}) {
  const [open, setOpen] = useState(defaultOpen);
  const [filter, setFilter] = useState('');

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return classNames;
    return classNames.filter((name) => name.toLowerCase().includes(q));
  }, [classNames, filter]);

  return (
    <div
      style={{
        border: '1px solid var(--color-border)',
        borderRadius: 'var(--radius-lg)',
        backgroundColor: 'var(--color-bg-subtle)',
        overflow: 'hidden',
      }}
    >
      <div
        style={{
          padding: '12px 16px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '12px',
          backgroundColor: 'var(--color-white)',
          borderBottom: open ? '1px solid var(--color-border)' : 'none',
        }}
      >
        <div>
          <div style={{ fontWeight: 600, fontSize: '0.875rem', color: 'var(--color-navy-900)' }}>
            {title}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)' }}>
            {classNames.length} verified in-distribution classes recognized by EfficientNet-B0
          </div>
        </div>
        <Button
          type="button"
          size="sm"
          variant="secondary"
          rightIcon={open ? ChevronUp : ChevronDown}
          onClick={() => setOpen((p) => !p)}
        >
          {open ? 'Hide Classes' : 'View Known Classes'}
        </Button>
      </div>

      {open && (
        <div style={{ padding: '14px 16px', display: 'grid', gap: '12px' }}>
          <div className="form-input-wrapper" style={{ maxWidth: '320px' }}>
            <span className="form-input-icon" aria-hidden="true">
              <Search size={15} />
            </span>
            <input
              id="medbin-class-filter"
              name="medbin-class-filter"
              type="text"
              className="form-input has-left-icon"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter known MedBin classes..."
              aria-label="Filter known MedBin classes"
            />
          </div>

          {filtered.length === 0 ? (
            <div style={{ fontSize: '0.8125rem', color: 'var(--color-text-muted)' }}>
              {classNames.length === 0
                ? 'Model class list is unavailable until model metadata loads.'
                : 'No classes match that search filter.'}
            </div>
          ) : (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
              {filtered.map((cls) => (
                <span
                  key={cls}
                  className="mono"
                  style={{
                    fontSize: '0.75rem',
                    padding: '4px 9px',
                    borderRadius: 'var(--radius-sm)',
                    backgroundColor: 'var(--color-white)',
                    border: '1px solid var(--color-border)',
                    color: 'var(--color-navy-900)',
                  }}
                >
                  {cls}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
