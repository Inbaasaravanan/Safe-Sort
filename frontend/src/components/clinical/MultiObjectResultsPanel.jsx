import { useState } from 'react';
import { Boxes, Eye, Flame } from 'lucide-react';
import { AuthorizedImage } from '../common/AuthorizedImage';
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  DecisionBadge,
} from '../ui';
import { formatPredictedClassLabel } from '../../utils/analyticsHelpers';
import { formatDecimal, formatPercent } from '../../utils/formatters';

function getDecisionAccent(decision) {
  if (decision === 'ACCEPT') {
    return { border: '#86EFAC', bg: '#F0FDF4', text: '#166534', hex: '#16A34A' };
  }
  if (decision === 'REJECT-UNKNOWN' || decision === 'REJECT-UNCERTAIN') {
    return { border: '#FECACA', bg: '#FEF2F2', text: '#991B1B', hex: '#DC2626' };
  }
  return { border: '#FDE68A', bg: '#FFFBEB', text: '#92400E', hex: '#D97706' };
}

function DetectedObjectCard({
  predictionId,
  obj,
  isSelected,
  onSelect,
}) {
  const [viewMode, setViewMode] = useState('crop');
  const accent = getDecisionAccent(obj.final_decision);
  const classText = obj.predicted_class || formatPredictedClassLabel(obj);

  return (
    <div
      onClick={() => onSelect?.(obj.object_number)}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onSelect?.(obj.object_number);
        }
      }}
      style={{
        borderRadius: 'var(--radius-md)',
        border: isSelected ? `2px solid ${accent.hex}` : '1px solid var(--color-border)',
        backgroundColor: '#FFFFFF',
        padding: '14px',
        display: 'grid',
        gap: '12px',
        cursor: 'pointer',
        boxShadow: isSelected ? `0 0 0 3px ${accent.bg}` : 'none',
        transition: 'border-color 0.15s ease, box-shadow 0.15s ease',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span
            className="mono"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: '2px 8px',
              borderRadius: '999px',
              backgroundColor: accent.bg,
              border: `1px solid ${accent.border}`,
              color: accent.text,
              fontWeight: 700,
              fontSize: '0.75rem',
            }}
          >
            Object #{obj.object_number}
          </span>
          {obj.detector_confidence !== null && obj.detector_confidence !== undefined && (
            <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)' }}>
              ROI {Math.round(Number(obj.detector_confidence) * 100)}%
            </span>
          )}
        </div>
        <DecisionBadge decision={obj.final_decision} />
      </div>

      <div style={{ display: 'grid', gap: '8px' }}>
        <div style={{ display: 'flex', gap: '6px' }}>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setViewMode('crop');
            }}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '5px',
              padding: '4px 10px',
              fontSize: '0.75rem',
              fontWeight: viewMode === 'crop' ? 700 : 500,
              borderRadius: 'var(--radius-sm)',
              border: viewMode === 'crop' ? '1px solid #0F766E' : '1px solid var(--color-border)',
              backgroundColor: viewMode === 'crop' ? '#F0FDFA' : '#FFFFFF',
              color: viewMode === 'crop' ? '#0F766E' : 'var(--color-text-secondary)',
              cursor: 'pointer',
            }}
          >
            <Eye size={13} aria-hidden="true" />
            <span>Object Crop</span>
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setViewMode('gradcam');
            }}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '5px',
              padding: '4px 10px',
              fontSize: '0.75rem',
              fontWeight: viewMode === 'gradcam' ? 700 : 500,
              borderRadius: 'var(--radius-sm)',
              border: viewMode === 'gradcam' ? '1px solid #0F766E' : '1px solid var(--color-border)',
              backgroundColor: viewMode === 'gradcam' ? '#F0FDFA' : '#FFFFFF',
              color: viewMode === 'gradcam' ? '#0F766E' : 'var(--color-text-secondary)',
              cursor: 'pointer',
            }}
          >
            <Flame size={13} aria-hidden="true" />
            <span>Grad-CAM</span>
          </button>
        </div>

        <AuthorizedImage
          endpointPath={
            viewMode === 'gradcam'
              ? obj.gradcam_path
                ? `/predictions/${predictionId}/objects/${obj.object_number}/gradcam`
                : null
              : `/predictions/${predictionId}/objects/${obj.object_number}/crop`
          }
          alt={`Object #${obj.object_number} ${viewMode === 'gradcam' ? 'Grad-CAM' : 'cropped specimen'}`}
          emptyLabel={viewMode === 'gradcam' ? 'Grad-CAM unavailable' : 'Object crop unavailable'}
          style={{ maxHeight: '190px', minHeight: '140px' }}
        />
      </div>

      <div className="clinical-kv-grid" style={{ gap: '8px' }}>
        <div className="clinical-kv-cell">
          <span className="clinical-kv-label">Predicted Class</span>
          <span className="clinical-kv-value" style={{ fontSize: '0.875rem' }}>{classText}</span>
        </div>
        <div className="clinical-kv-cell">
          <span className="clinical-kv-label">Category / Bin</span>
          <span className="clinical-kv-value" style={{ fontSize: '0.8125rem' }}>
            {obj.recommended_bin || obj.waste_category || 'Verification Required'}
          </span>
        </div>
        <div className="clinical-kv-cell">
          <span className="clinical-kv-label">Confidence (MSP)</span>
          <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
            {formatPercent(obj.calibrated_confidence)}
          </span>
        </div>
        <div className="clinical-kv-cell">
          <span className="clinical-kv-label">Uncertainty (MI)</span>
          <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
            {formatDecimal(obj.mutual_information, 4)}
          </span>
        </div>
        <div className="clinical-kv-cell">
          <span className="clinical-kv-label">k-NN Sim / OOD</span>
          <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
            {formatDecimal(obj.feature_similarity, 3)} / {formatDecimal(obj.ood_score, 3)}
          </span>
        </div>
        <div className="clinical-kv-cell">
          <span className="clinical-kv-label">Quality Status</span>
          <span className="clinical-kv-value" style={{ fontSize: '0.8125rem' }}>
            {obj.image_quality_status || 'SUITABLE'}
          </span>
        </div>
      </div>

      <div
        style={{
          fontSize: '0.8rem',
          lineHeight: 1.45,
          padding: '8px 10px',
          borderRadius: 'var(--radius-sm)',
          backgroundColor: accent.bg,
          border: `1px solid ${accent.border}`,
          color: accent.text,
        }}
      >
        <strong>Decision Rationale:</strong> {obj.rejection_reason || 'Evaluated by SAFE-SORT multi-signal policy.'}
      </div>
    </div>
  );
}

export function MultiObjectResultsPanel({
  prediction,
  summary,
  selectedObjectNumber,
  onSelectObject,
}) {
  if (!prediction || (!summary?.noObjectsDetected && (!summary?.objects || summary.objects.length === 0))) {
    return null;
  }

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Boxes size={18} color="#0F766E" aria-hidden="true" />
            <span>
              {summary.noObjectsDetected
                ? 'Object Detection Outcome'
                : summary.isMultiObject
                  ? `Multi-Object Detection Breakdown (${summary.totalObjects} Objects)`
                  : 'Localized Object Crop Verification'}
            </span>
          </CardTitle>
          <CardDescription>
            {summary.noObjectsDetected
              ? 'MedBin spatial detector scanned the uploaded frame for biomedical waste objects.'
              : 'Each detected object is independently cropped, preprocessed, assessed for image quality, and evaluated with V3 classification, MC Dropout, Energy OOD, k-NN similarity, and hazard rules.'}
          </CardDescription>
        </div>
      </CardHeader>
      <CardContent style={{ display: 'grid', gap: '16px' }}>
        {summary.noObjectsDetected ? (
          <div
            style={{
              padding: '16px',
              borderRadius: 'var(--radius-md)',
              border: '1px dashed var(--color-border-strong)',
              backgroundColor: '#F8FAFC',
              color: '#334155',
              fontSize: '0.9375rem',
            }}
          >
            <strong>No biomedical waste objects detected.</strong> Place the biomedical waste item cleanly inside the camera frame with adequate illumination and retry inspection.
          </div>
        ) : (
          <>
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
                gap: '10px',
              }}
            >
              <div className="clinical-kv-cell" style={{ padding: '10px 12px', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-sm)' }}>
                <span className="clinical-kv-label">Total Detected</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '1.125rem' }}>{summary.totalObjects}</span>
              </div>
              <div className="clinical-kv-cell" style={{ padding: '10px 12px', border: '1px solid #86EFAC', backgroundColor: '#F0FDF4', borderRadius: 'var(--radius-sm)' }}>
                <span className="clinical-kv-label" style={{ color: '#166534' }}>Accepted</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '1.125rem', color: '#166534' }}>{summary.acceptedCount}</span>
              </div>
              <div className="clinical-kv-cell" style={{ padding: '10px 12px', border: '1px solid #FECACA', backgroundColor: '#FEF2F2', borderRadius: 'var(--radius-sm)' }}>
                <span className="clinical-kv-label" style={{ color: '#991B1B' }}>Rejected (OOD)</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '1.125rem', color: '#991B1B' }}>{summary.rejectedCount}</span>
              </div>
              <div className="clinical-kv-cell" style={{ padding: '10px 12px', border: '1px solid #FDE68A', backgroundColor: '#FFFBEB', borderRadius: 'var(--radius-sm)' }}>
                <span className="clinical-kv-label" style={{ color: '#92400E' }}>Human Review</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '1.125rem', color: '#92400E' }}>
                  {summary.humanReviewCount + summary.lowQualityCount}
                </span>
              </div>
            </div>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
                gap: '14px',
              }}
            >
              {summary.objects.map((obj) => (
                <DetectedObjectCard
                  key={obj.object_number}
                  predictionId={prediction.id}
                  obj={obj}
                  isSelected={selectedObjectNumber === obj.object_number}
                  onSelect={onSelectObject}
                />
              ))}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
