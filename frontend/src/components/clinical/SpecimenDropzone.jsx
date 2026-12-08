import { useEffect, useState } from 'react';
import { FileImage, Trash2, UploadCloud } from 'lucide-react';
import { Button } from '../ui';

export function SpecimenDropzone({
  fileInputRef,
  selectedFile,
  previewUrl,
  onSelectFile,
  onClearFile,
  disabled = false,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [dimensions, setDimensions] = useState(null);

  useEffect(() => {
    if (!previewUrl) {
      setDimensions(null);
      return undefined;
    }
    let active = true;
    const img = new window.Image();
    img.onload = () => {
      if (active) {
        setDimensions({ width: img.naturalWidth, height: img.naturalHeight });
      }
    };
    img.src = previewUrl;
    return () => {
      active = false;
    };
  }, [previewUrl]);

  function handleDragOver(event) {
    event.preventDefault();
    if (!disabled) setIsDragging(true);
  }

  function handleDragLeave(event) {
    event.preventDefault();
    setIsDragging(false);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    const dropped = event.dataTransfer?.files?.[0];
    if (dropped) {
      onSelectFile(dropped);
    }
  }

  return (
    <div>
      <input
        ref={fileInputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        onChange={(e) => {
          const picked = e.target.files?.[0];
          if (picked) onSelectFile(picked);
        }}
        className="sr-only"
        id="waste-image-input"
      />

      {!previewUrl ? (
        <div
          className={`specimen-dropzone ${isDragging ? 'is-dragging' : ''}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => !disabled && fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          aria-label="Drag and drop biomedical waste image or browse"
          onKeyDown={(e) => {
            if ((e.key === 'Enter' || e.key === ' ') && !disabled) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
        >
          <div
            style={{
              width: '44px',
              height: '44px',
              borderRadius: 'var(--radius-md)',
              backgroundColor: 'var(--color-white)',
              border: '1px solid var(--color-border)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--color-teal-700)',
            }}
          >
            <UploadCloud size={22} aria-hidden="true" />
          </div>
          <div style={{ fontWeight: 600, color: 'var(--color-navy-900)', fontSize: '0.9375rem' }}>
            Drag &amp; drop a specimen image here
          </div>
          <div style={{ fontSize: '0.8125rem', color: 'var(--color-text-secondary)' }}>
            Accepts JPG, PNG, or WEBP photographs up to 10 MB for single-item inspection.
          </div>
          <div style={{ marginTop: '4px' }}>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              leftIcon={FileImage}
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
            >
              Browse Image
            </Button>
          </div>
        </div>
      ) : (
        <div style={{ display: 'grid', gap: '12px' }}>
          <div className="specimen-preview-frame">
            <img
              src={previewUrl}
              alt="Selected biomedical waste specimen preview"
              className="specimen-preview-img"
            />
          </div>

          <div className="clinical-kv-grid">
            <div className="clinical-kv-cell">
              <span className="clinical-kv-label">File Name</span>
              <span className="clinical-kv-value" style={{ fontSize: '0.8125rem', wordBreak: 'break-all' }}>
                {selectedFile?.name || 'image'}
              </span>
            </div>
            <div className="clinical-kv-cell">
              <span className="clinical-kv-label">Format &amp; Size</span>
              <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                {(selectedFile?.type || 'image').replace('image/', '').toUpperCase()} ·{' '}
                {((selectedFile?.size || 0) / 1024).toFixed(1)} KB
              </span>
            </div>
            <div className="clinical-kv-cell">
              <span className="clinical-kv-label">Resolution</span>
              <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                {dimensions ? `${dimensions.width} × ${dimensions.height} px` : 'Reading...'}
              </span>
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '8px', flexWrap: 'wrap' }}>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => fileInputRef.current?.click()}
              disabled={disabled}
            >
              Replace Image
            </Button>
            <Button
              type="button"
              variant="danger"
              size="sm"
              leftIcon={Trash2}
              onClick={onClearFile}
              disabled={disabled}
            >
              Remove
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
