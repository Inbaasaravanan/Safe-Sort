import { useEffect, useRef, useState } from 'react';
import { Camera, FileImage, Aperture, Trash2, UploadCloud, X } from 'lucide-react';
import { Button } from '../ui';

export function SpecimenDropzone({
  fileInputRef,
  selectedFile,
  previewUrl,
  onSelectFile,
  onClearFile,
  disabled = false,
}) {
  const cameraInputRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [isDragging, setIsDragging] = useState(false);
  const [dimensions, setDimensions] = useState(null);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [cameraReady, setCameraReady] = useState(false);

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

  function stopCameraStream() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraReady(false);
    setCameraOpen(false);
  }

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  async function startCameraCapture() {
    if (disabled) return;
    setCameraError('');
    if (!navigator?.mediaDevices?.getUserMedia) {
      // Fallback to native device capture input on mobile/older browsers
      cameraInputRef.current?.click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOpen(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => {
            videoRef.current?.play().catch(() => {});
            setCameraReady(true);
          };
        }
      }, 30);
    } catch (err) {
      setCameraError(
        err?.message
          ? `Camera unavailable (${err.message}). Use Mobile Camera Capture or Browse Image instead.`
          : 'Unable to access live camera. Check browser permissions or upload a photo file.'
      );
    }
  }

  function captureCameraFrame() {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const stamp = new Date().toISOString().replace(/[:.]/g, '-');
        const file = new File([blob], `safesort-camera-${stamp}.jpg`, {
          type: 'image/jpeg',
        });
        stopCameraStream();
        onSelectFile(file);
      },
      'image/jpeg',
      0.94
    );
  }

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
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        onChange={(e) => {
          const picked = e.target.files?.[0];
          if (picked) {
            stopCameraStream();
            onSelectFile(picked);
          }
        }}
        className="sr-only"
        id="waste-camera-input"
      />

      {cameraError && (
        <div
          style={{
            marginBottom: '12px',
            padding: '10px 12px',
            borderRadius: 'var(--radius-md)',
            backgroundColor: '#FFFBEB',
            border: '1px solid #FDE68A',
            color: '#92400E',
            fontSize: '0.8125rem',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '8px',
            flexWrap: 'wrap',
          }}
        >
          <span>{cameraError}</span>
          <Button
            type="button"
            size="sm"
            variant="secondary"
            leftIcon={Camera}
            onClick={() => cameraInputRef.current?.click()}
            disabled={disabled}
          >
            Native Camera
          </Button>
        </div>
      )}

      {cameraOpen ? (
        <div
          style={{
            display: 'grid',
            gap: '12px',
            padding: '12px',
            borderRadius: 'var(--radius-lg)',
            border: '1px solid var(--color-border)',
            backgroundColor: '#0F172A',
          }}
        >
          <div style={{ position: 'relative', borderRadius: 'var(--radius-md)', overflow: 'hidden' }}>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              style={{ width: '100%', maxHeight: '340px', objectFit: 'cover', display: 'block' }}
            />
            <div
              style={{
                position: 'absolute',
                bottom: '10px',
                left: '10px',
                right: '10px',
                padding: '6px 10px',
                borderRadius: '6px',
                backgroundColor: 'rgba(15, 23, 42, 0.72)',
                color: '#F8FAFC',
                fontSize: '0.75rem',
              }}
            >
              Center the single biomedical waste item in bright lighting, keep camera steady, then click Capture Frame.
            </div>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px', flexWrap: 'wrap' }}>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              leftIcon={X}
              onClick={stopCameraStream}
            >
              Close Camera
            </Button>
            <Button
              type="button"
              variant="primary"
              size="sm"
              leftIcon={Aperture}
              onClick={captureCameraFrame}
              disabled={!cameraReady || disabled}
            >
              Capture Frame
            </Button>
          </div>
        </div>
      ) : !previewUrl ? (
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
            Accepts JPG, PNG, or WEBP photographs up to 10 MB, or capture directly from webcam / mobile camera.
          </div>
          <div style={{ marginTop: '4px', display: 'flex', gap: '8px', flexWrap: 'wrap', justifyContent: 'center' }}>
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
            <Button
              type="button"
              variant="secondary"
              size="sm"
              leftIcon={Camera}
              onClick={(e) => {
                e.stopPropagation();
                startCameraCapture();
              }}
            >
              Use Camera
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
              leftIcon={Camera}
              onClick={startCameraCapture}
              disabled={disabled}
            >
              Retake with Camera
            </Button>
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
