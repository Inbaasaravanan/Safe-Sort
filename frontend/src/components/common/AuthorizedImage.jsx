import { useEffect, useState } from 'react';
import { ImageOff } from 'lucide-react';
import { fetchAuthorizedImageUrl } from '../../services/operatorService';
import { Spinner } from '../ui';

export function AuthorizedImage({
  endpointPath,
  alt,
  style = {},
  emptyLabel = 'Image unavailable',
}) {
  const [blobUrl, setBlobUrl] = useState(null);
  const [loading, setLoading] = useState(Boolean(endpointPath));
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!endpointPath) {
      setBlobUrl(null);
      setLoading(false);
      return undefined;
    }

    let cancelled = false;
    let createdUrl = null;
    setLoading(true);
    setFailed(false);

    fetchAuthorizedImageUrl(endpointPath)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        createdUrl = url;
        setBlobUrl(url);
      })
      .catch(() => {
        if (!cancelled) {
          setFailed(true);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
      }
    };
  }, [endpointPath]);

  if (loading) {
    return (
      <div
        style={{
          minHeight: '180px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          backgroundColor: 'var(--color-bg-muted)',
          borderRadius: 'var(--radius-md)',
          border: '1px solid var(--color-border)',
          ...style,
        }}
      >
        <Spinner size={20} label="Loading image..." />
      </div>
    );
  }

  if (failed || !blobUrl) {
    return (
      <div
        style={{
          minHeight: '180px',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '8px',
          backgroundColor: 'var(--color-bg-muted)',
          borderRadius: 'var(--radius-md)',
          border: '1px dashed var(--color-border-strong)',
          color: 'var(--color-text-muted)',
          fontSize: '0.875rem',
          padding: '16px',
          ...style,
        }}
      >
        <ImageOff size={22} aria-hidden="true" />
        <span>{emptyLabel}</span>
      </div>
    );
  }

  return (
    <img
      src={blobUrl}
      alt={alt}
      style={{
        width: '100%',
        maxHeight: '340px',
        objectFit: 'contain',
        borderRadius: 'var(--radius-md)',
        border: '1px solid var(--color-border)',
        backgroundColor: '#0F172A',
        ...style,
      }}
    />
  );
}
