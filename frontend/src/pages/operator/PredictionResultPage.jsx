import { useCallback, useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Download,
  Info,
  ScanSearch,
  ShieldAlert,
  UserCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  fetchPredictionDetail,
  requestPredictionReview,
} from '../../services/operatorService';
import { fetchModelStatus } from '../../services/systemService';
import { exportPredictionsToCsv, summarizeDetectedObjects } from '../../utils/analyticsHelpers';
import { formatDateTime, formatDecimal, formatPercent } from '../../utils/formatters';
import { AuthorizedImage } from '../../components/common/AuthorizedImage';
import { BoundingBoxOverlay, MedBinTaxonomyPanel, MultiObjectResultsPanel } from '../../components/clinical';
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  DecisionBadge,
  ErrorMessage,
  PageLoader,
  StatusIndicator,
} from '../../components/ui';

function getUncertaintyLevel(prediction) {
  const mi = Number(prediction?.mutual_information ?? 0);
  const normEnt = Number(prediction?.normalized_entropy ?? 0);
  if (mi > 0.25 || normEnt > 0.45) {
    return {
      label: 'High Uncertainty',
      variant: 'danger',
      explanation:
        'Stochastic Monte Carlo Dropout passes show substantial variance across forward passes. Prediction confidence is unreliable without manual review.',
    };
  }
  if (mi > 0.08 || normEnt > 0.22) {
    return {
      label: 'Moderate Uncertainty',
      variant: 'warning',
      explanation:
        'Elevated epistemic disagreement or predictive entropy was observed across MC Dropout passes. Supervisor inspection is recommended.',
    };
  }
  return {
    label: 'Low Uncertainty',
    variant: 'success',
    explanation:
      'Consistent predictions across 20 MC Dropout forward passes (with BatchNorm frozen) indicate low epistemic ambiguity.',
  };
}

function getDecisionBannerMeta(prediction) {
  const cat = prediction?.decision_category || prediction?.final_decision;
  if (cat === 'ACCEPT' || prediction?.final_decision === 'ACCEPT') {
    return {
      title: 'ACCEPT — Verified Known Biomedical Waste Classification',
      bg: '#F0FDF4',
      border: '#86EFAC',
      text: '#166534',
      Icon: CheckCircle2,
    };
  }
  if (cat === 'LOW QUALITY' || prediction?.final_decision === 'LOW QUALITY') {
    return {
      title: 'LOW QUALITY — Image Unsuitable for Automated Segregation',
      bg: '#F8FAFC',
      border: '#94A3B8',
      text: '#334155',
      Icon: AlertTriangle,
    };
  }
  if (cat === 'REJECT-UNKNOWN' || prediction?.final_decision === 'REJECT-UNKNOWN') {
    return {
      title: 'REJECT-UNKNOWN — Unknown / Out-of-Distribution Object',
      bg: '#FEF2F2',
      border: '#FECACA',
      text: '#991B1B',
      Icon: ShieldAlert,
    };
  }
  if (cat === 'NO OBJECTS DETECTED' || prediction?.final_decision === 'NO OBJECTS DETECTED') {
    return {
      title: 'NO OBJECTS DETECTED — No Biomedical Waste Objects Found',
      bg: '#F8FAFC',
      border: '#94A3B8',
      text: '#334155',
      Icon: ScanSearch,
    };
  }
  const caseType = prediction?.quality_details?.case_type;
  return {
    title:
      caseType === 'CASE_CONTEXT_BMW_AMBIGUITY'
        ? 'MANUAL REVIEW — Context-Dependent Indian BMW Verification Required'
        : caseType === 'CASE_C_UNSUPPORTED_OR_CROSS_DOMAIN'
          ? 'MANUAL REVIEW — Auto-Classification Rejected (Unsupported / Cross-Domain Biomedical)'
          : 'MANUAL REVIEW — Supervisor Verification Required',
    bg: '#FFFBEB',
    border: '#FDE68A',
    text: '#92400E',
    Icon: AlertTriangle,
  };
}

function getBmwSwatchColor(bmwBin) {
  const b = (bmwBin || '').toLowerCase();
  if (b.startsWith('yellow')) return '#CA8A04';
  if (b.startsWith('red')) return '#DC2626';
  if (b.startsWith('white')) return '#475569';
  if (b.startsWith('blue')) return '#2563EB';
  if (b.includes('radioactive') || b.includes('mercury')) return '#9333EA';
  if (b.includes('low quality') || b.includes('reject')) return '#64748B';
  return '#0F766E';
}

function getRecommendedActionText(prediction) {
  if (prediction?.recommended_action) {
    return prediction.recommended_action;
  }
  if (prediction?.quality_details?.recommended_action) {
    return prediction.quality_details.recommended_action;
  }
  const cat = prediction?.decision_category || prediction?.final_decision;
  if (cat === 'ACCEPT') {
    return 'Route safely to the verified biomedical waste stream and retain audit log.';
  }
  if (cat === 'LOW QUALITY' || prediction?.final_decision === 'LOW QUALITY') {
    return 'Recapture specimen image under brighter lighting and clear focus before sorting.';
  }
  if (cat === 'REJECT-UNKNOWN' || prediction?.final_decision === 'REJECT-UNKNOWN') {
    return 'Reject from automated biomedical sorting; isolate and verify outside known classes.';
  }
  if (cat === 'NO OBJECTS DETECTED' || prediction?.final_decision === 'NO OBJECTS DETECTED') {
    return 'No biomedical waste objects detected. Frame the specimen cleanly inside the camera view and retry.';
  }
  return 'Reject automatic classification and route specimen for manual supervisor inspection.';
}

export function PredictionResultPage() {
  const { id } = useParams();
  const [prediction, setPrediction] = useState(null);
  const [review, setReview] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [activeTab, setActiveTab] = useState('all');
  const [selectedObjectNum, setSelectedObjectNum] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [escalating, setEscalating] = useState(false);
  const [feedback, setFeedback] = useState('');

  const loadResult = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [res, modRes] = await Promise.all([
        fetchPredictionDetail(id),
        fetchModelStatus().catch(() => null),
      ]);
      setPrediction(res.prediction);
      setReview(res.review);
      setModelStatus(modRes);
    } catch (err) {
      setError(err.message || 'Unable to load prediction details.');
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    loadResult();
  }, [loadResult]);

  async function handleEscalateToHumanReview() {
    setEscalating(true);
    setError('');
    setFeedback('');
    try {
      const res = await requestPredictionReview(id);
      setReview(res.review);
      setFeedback(res.message || 'Prediction escalated for supervisor verification.');
    } catch (err) {
      setError(err.message || 'Unable to submit case for human review.');
    } finally {
      setEscalating(false);
    }
  }

  function handleExportCase() {
    if (!prediction) return;
    exportPredictionsToCsv([prediction], `safe_sort_inspection_${prediction.id}`);
    setFeedback(`Inspection report #${prediction.id} downloaded cleanly.`);
  }

  if (loading) {
    return <PageLoader label="Loading clinical inspection report..." />;
  }

  if (error && !prediction) {
    return (
      <div>
        <ErrorMessage variant="error" message={error} />
        <div style={{ marginTop: '16px' }}>
          <Button to="/operator/history" variant="secondary" leftIcon={ArrowLeft}>
            Back to Inspection History
          </Button>
        </div>
      </div>
    );
  }

  const uncMeta = getUncertaintyLevel(prediction);
  const banner = getDecisionBannerMeta(prediction);
  const BannerIcon = banner.Icon;
  const objSummary = summarizeDetectedObjects(prediction);
  const activeObject =
    objSummary.objects.find((item) => item.object_number === selectedObjectNum) || null;
  const top3 = (prediction?.top_3_predictions || []).map((item) => ({
    name: item.class_name,
    group: item.waste_group,
    percent: Number(((item.probability || 0) * 100).toFixed(2)),
  }));

  const signalBars = [
    {
      label: 'Calibrated Confidence (Temp-Scaled MSP)',
      value: prediction?.calibrated_confidence ?? 0,
      pctText: formatPercent(prediction?.calibrated_confidence),
      color: '#0F9D91',
    },
    {
      label: 'Feature Cosine Similarity (k-NN Bank)',
      value: Math.max(0, Math.min(1, prediction?.feature_similarity ?? 0)),
      pctText:
        prediction?.feature_similarity !== null && prediction?.feature_similarity !== undefined
          ? formatDecimal(prediction.feature_similarity, 4)
          : '—',
      color: '#10243A',
    },
    {
      label: 'OOD Anomaly Score (Higher = Unknown)',
      value: Math.max(0, Math.min(1, prediction?.ood_score ?? 0)),
      pctText:
        prediction?.ood_score !== null && prediction?.ood_score !== undefined
          ? formatDecimal(prediction.ood_score, 4)
          : '—',
      color: (prediction?.ood_score ?? 0) >= 0.5 ? '#DC2626' : '#15803D',
    },
  ];

  const isKnownOod = prediction?.ood_status === 'IN_DISTRIBUTION';
  const showClassification = activeTab === 'all';
  const showUncertainty = activeTab === 'all' || activeTab === 'uncertainty';
  const showOpenSet = activeTab === 'all' || activeTab === 'openset';
  const showRejection = activeTab === 'all' || activeTab === 'rejection';

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">Inspection Report #{prediction?.id}</h2>
          <p className="page-subtitle">
            Recorded {formatDateTime(prediction?.created_at)} · Model:{' '}
            <code className="mono">{modelStatus?.model_version || 'EfficientNet-B0'}</code>
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button to="/operator/history" variant="secondary" size="sm" leftIcon={ArrowLeft}>
            Inspection History
          </Button>
          <Button variant="secondary" size="sm" leftIcon={Download} onClick={handleExportCase}>
            Export CSV
          </Button>
          {!review &&
            prediction?.final_decision !== 'ACCEPT' &&
            prediction?.final_decision !== 'NO OBJECTS DETECTED' && (
            <Button
              variant="primary"
              size="sm"
              leftIcon={UserCheck}
              onClick={handleEscalateToHumanReview}
              loading={escalating}
            >
              Send for Manual Review
            </Button>
          )}
        </div>
      </div>

      {error && <ErrorMessage variant="error" message={error} />}
      {feedback && <ErrorMessage variant="success" message={feedback} />}

      {/* Intelligent Decision Status Banner */}
      <div
        style={{
          backgroundColor: banner.bg,
          border: `1px solid ${banner.border}`,
          color: banner.text,
          borderRadius: 'var(--radius-lg)',
          padding: '14px 18px',
          display: 'flex',
          gap: '14px',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', gap: '12px', alignItems: 'flex-start', flex: '1 1 340px' }}>
          <BannerIcon size={20} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
          <div>
            <div style={{ fontWeight: 700, fontSize: '0.9375rem', marginBottom: '3px' }}>
              {banner.title}
            </div>
            <div style={{ fontSize: '0.875rem', lineHeight: 1.5 }}>
              {prediction?.rejection_reason || 'Verified under calibrated operational thresholds.'}
            </div>
            <div style={{ fontSize: '0.8125rem', marginTop: '6px', opacity: 0.92 }}>
              <strong>Recommended Action:</strong> {getRecommendedActionText(prediction)}
            </div>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <StatusIndicator
            variant={prediction?.image_quality_status === 'SUITABLE' ? 'success' : 'warning'}
            label={`Quality: ${prediction?.image_quality_status || 'SUITABLE'}`}
          />
          <DecisionBadge decision={prediction?.decision_category || prediction?.final_decision} />
        </div>
      </div>

      {/* Diagnostic Module Switcher */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
        <div className="clinical-tabs" style={{ marginBottom: 0 }} role="tablist" aria-label="Inspection Diagnostic Views">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'all'}
            className={`clinical-tab-btn ${activeTab === 'all' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('all')}
          >
            Complete Report
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'uncertainty'}
            className={`clinical-tab-btn ${activeTab === 'uncertainty' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('uncertainty')}
          >
            <Activity size={14} aria-hidden="true" />
            Uncertainty Estimation
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'openset'}
            className={`clinical-tab-btn ${activeTab === 'openset' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('openset')}
          >
            <ScanSearch size={14} aria-hidden="true" />
            Open-Set Recognition
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'rejection'}
            className={`clinical-tab-btn ${activeTab === 'rejection' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('rejection')}
          >
            <ShieldAlert size={14} aria-hidden="true" />
            Rejection &amp; Review
          </button>
        </div>
      </div>

      {/* Specimen & Grad-CAM Side-by-Side (Shown on Overview & Rejection/Review) */}
      {(showClassification || showRejection) && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '18px' }}>
          <Card>
            <CardHeader>
              <div>
                <CardTitle>Uploaded Biomedical Waste Image</CardTitle>
                <CardDescription>
                  Suitability: <strong>{prediction?.image_quality_status || 'SUITABLE'}</strong>
                  {prediction?.quality_details?.width
                    ? ` · ${prediction.quality_details.width}×${prediction.quality_details.height} px`
                    : ''}
                  {prediction?.quality_details?.laplacian_var !== undefined ||
                  prediction?.quality_details?.laplacian_variance !== undefined
                    ? ` · Sharpness ${formatDecimal(
                        prediction.quality_details.laplacian_var ??
                          prediction.quality_details.laplacian_variance,
                        2
                      )}`
                    : ''}
                </CardDescription>
              </div>
            </CardHeader>
            <CardContent>
              <div className="specimen-preview-frame">
                <AuthorizedImage
                  endpointPath={`/predictions/${prediction?.id}/image`}
                  alt={`Uploaded sample for prediction ${prediction?.id}`}
                  renderOverlay={
                    objSummary.objects.some((item) => Array.isArray(item.bbox) && item.bbox.length === 4)
                      ? ({ width, height }) => (
                          <BoundingBoxOverlay
                            objects={objSummary.objects}
                            width={width}
                            height={height}
                            selectedObjectNumber={selectedObjectNum}
                            onSelectObject={setSelectedObjectNum}
                          />
                        )
                      : null
                  }
                />
              </div>
              {objSummary.objects.length > 0 && (
                <div style={{ marginTop: '10px', fontSize: '0.8rem', color: 'var(--color-text-secondary)' }}>
                  Detected <strong>{objSummary.totalObjects}</strong> object{objSummary.totalObjects === 1 ? '' : 's'} (Accepted: {objSummary.acceptedCount}, Rejected: {objSummary.rejectedCount}, Human Review: {objSummary.humanReviewCount + objSummary.lowQualityCount}). Click a box or card to focus its crop &amp; Grad-CAM.
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>
                  {activeObject ? `Object #${activeObject.object_number} Grad-CAM Explanation` : 'Grad-CAM Saliency Explanation'}
                </CardTitle>
                <CardDescription>Spatial gradient heatmap extracted from <code className="mono">features[-1]</code>.</CardDescription>
              </div>
            </CardHeader>
            <CardContent>
              <div className="specimen-preview-frame">
                <AuthorizedImage
                  endpointPath={
                    activeObject?.gradcam_path
                      ? `/predictions/${prediction?.id}/objects/${activeObject.object_number}/gradcam`
                      : prediction?.gradcam_path
                        ? `/predictions/${prediction?.id}/gradcam`
                        : null
                  }
                  alt={`Grad-CAM heatmap for prediction ${prediction?.id}`}
                  emptyLabel="No Grad-CAM overlay stored for this case."
                />
              </div>
              <div className="auth-notice-box" style={{ marginTop: '12px', display: 'flex', gap: '8px', alignItems: 'flex-start' }}>
                <Info size={15} style={{ flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
                <span>
                  Grad-CAM highlights salient visual regions for human review; it serves as an explanation aid rather than proof of correctness.
                </span>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Per-Object Multi-Object Breakdown & Independent Decisions */}
      {showClassification && (objSummary.noObjectsDetected || objSummary.objects.length > 0) && (
        <MultiObjectResultsPanel
          prediction={prediction}
          summary={objSummary}
          selectedObjectNumber={selectedObjectNum}
          onSelectObject={setSelectedObjectNum}
        />
      )}

      {/* Module 03: Core Classification Summary */}
      {showClassification && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Classification &amp; Calibrated Confidence Summary</CardTitle>
              <CardDescription>
                Primary class inference paired with Temperature-Scaled probability and multi-signal indicators.
              </CardDescription>
            </div>
            <DecisionBadge decision={prediction?.decision_category || prediction?.final_decision} />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '16px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Predicted Object</span>
                <span className="clinical-kv-value">
                  {prediction?.predicted_class ||
                    (prediction?.final_decision === 'NO OBJECTS DETECTED'
                      ? 'No biomedical waste objects detected.'
                      : prediction?.final_decision === 'REJECT-UNKNOWN'
                        ? 'Rejected (Unknown / OOD)'
                        : prediction?.final_decision === 'LOW QUALITY'
                          ? 'Withheld (Low Image Quality)'
                          : 'Rejected Auto-Classification (Manual Review)')}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Biomedical Waste Category</span>
                <span className="clinical-kv-value">
                  {prediction?.bmw_category || prediction?.waste_category || 'Not Assigned'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Recommended Bin (BMW Rules 2016)</span>
                <span
                  className="clinical-kv-value"
                  style={{ display: 'inline-flex', alignItems: 'center', gap: '7px' }}
                >
                  <span
                    aria-hidden="true"
                    style={{
                      width: '10px',
                      height: '10px',
                      borderRadius: '999px',
                      backgroundColor: getBmwSwatchColor(prediction?.bmw_bin),
                      border: '1px solid rgba(15, 23, 42, 0.25)',
                      flexShrink: 0,
                    }}
                  />
                  <span>{prediction?.recommended_bin || prediction?.waste_category || 'Manual Verification Required'}</span>
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Calibrated Confidence (MSP)</span>
                <span className="clinical-kv-value mono">
                  {formatPercent(prediction?.calibrated_confidence)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Uncertainty (MI) / Top-2 Margin</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.mutual_information, 4)} / {formatPercent(prediction?.top2_margin)}
                </span>
              </div>
            </div>

            {prediction?.context_warning && (
              <div className="auth-notice-box" style={{ borderColor: '#FDE68A', backgroundColor: '#FFFBEB', color: '#92400E' }}>
                <strong>Clinical Context Verification:</strong> {prediction.context_warning}
              </div>
            )}

            {Array.isArray(prediction?.multi_object_detections) && prediction.multi_object_detections.length >= 2 && (
              <div className="auth-notice-box" style={{ borderColor: '#BAE6FD', backgroundColor: '#F0F9FF', color: '#0369A1' }}>
                <strong>Multi-Object Inspection Complete ({prediction.multi_object_detections.length} Objects):</strong>{' '}
                {objSummary.isMultiObject
                  ? `Each object was cropped and evaluated independently (${objSummary.acceptedCount} accepted, ${objSummary.rejectedCount} rejected, ${objSummary.humanReviewCount + objSummary.lowQualityCount} human review). Review individual cards above before bin segregation.`
                  : 'Spatial detector identified multiple distinct items in this frame. Separate items before assigning a final biomedical waste bin.'}
              </div>
            )}

            {prediction?.v2_verifier?.checked && (
              <div
                className="auth-notice-box"
                style={
                  prediction.v2_verifier.agrees_with_v3
                    ? { borderColor: '#BBF7D0', backgroundColor: '#F0FDF4', color: '#166534' }
                    : { borderColor: '#FDE68A', backgroundColor: '#FFFBEB', color: '#92400E' }
                }
              >
                <strong>Secondary 37-Class V2 Verifier:</strong>{' '}
                {prediction.v2_verifier.agrees_with_v3
                  ? `Agreed with V3 (${prediction.v2_verifier.v2_top1_class} at ${formatPercent(prediction.v2_verifier.v2_confidence)}).`
                  : `Predicted ${prediction.v2_verifier.v2_top1_class} (${formatPercent(prediction.v2_verifier.v2_confidence)})${
                      prediction.v2_verifier.escalated_for_disagreement
                        ? ' — conflict escalated to Manual Review.'
                        : ' (advisory cross-check recorded).'
                    }`}
              </div>
            )}

            {prediction?.signal_disagreement && (
              <div className="auth-notice-box" style={{ borderColor: '#FDE68A', backgroundColor: '#FFFBEB', color: '#92400E' }}>
                <strong>Signal Disagreement Detected:</strong> Confidence and feature-space similarity/uncertainty signals disagree. Manual supervisor verification is advised.
              </div>
            )}

            <div style={{ display: 'grid', gap: '10px' }}>
              {signalBars.map((bar) => (
                <div key={bar.label}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8125rem', marginBottom: '4px' }}>
                    <span style={{ fontWeight: 600, color: 'var(--color-text-secondary)' }}>{bar.label}</span>
                    <span className="mono" style={{ fontWeight: 600 }}>{bar.pctText}</span>
                  </div>
                  <div style={{ height: '7px', borderRadius: '999px', backgroundColor: 'var(--color-bg-muted)', overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${Math.round(bar.value * 100)}%`,
                        height: '100%',
                        backgroundColor: bar.color,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Module 04: Uncertainty Estimation (Dedicated MC Dropout Section) */}
      {showUncertainty && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Activity size={17} color="#0F766E" aria-hidden="true" />
                <span>Uncertainty Estimation (20-Pass Monte Carlo Dropout)</span>
              </CardTitle>
              <CardDescription>
                Real stochastic forward-pass dispersion computed with Dropout enabled and BatchNorm layers frozen.
              </CardDescription>
            </div>
            <StatusIndicator variant={uncMeta.variant} label={uncMeta.label} />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '14px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Epistemic Mutual Info (MI)</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.mutual_information, 4)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Predictive Entropy (H)</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.predictive_entropy, 4)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Normalized Entropy</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.normalized_entropy, 4)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Configured Temp (T*)</span>
                <span className="clinical-kv-value mono">
                  {modelStatus?.calibration_temperature !== undefined && modelStatus?.calibration_temperature !== null
                    ? formatDecimal(modelStatus.calibration_temperature, 6)
                    : 'Fitted in Checkpoint'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Reliability Score</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.reliability_score, 3)}
                </span>
              </div>
            </div>

            <div className="auth-notice-box">
              <strong>Uncertainty Interpretation:</strong> {uncMeta.explanation}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Module 05: Open-Set Recognition */}
      {showOpenSet && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <ScanSearch size={17} color="#0F766E" aria-hidden="true" />
                <span>Open-Set Recognition &amp; Out-of-Distribution Screening</span>
              </CardTitle>
              <CardDescription>
                Evaluates 1280-d Cosine k-NN feature similarity and Energy OOD logits against verified MedBin training samples.
              </CardDescription>
            </div>
            <StatusIndicator
              variant={isKnownOod ? 'success' : 'danger'}
              label={prediction?.ood_status || 'UNAVAILABLE'}
            />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '14px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Recognition Outcome</span>
                <span className="clinical-kv-value">
                  {isKnownOod ? 'Known In-Distribution Item' : 'Out-of-Distribution / Unseen'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Feature Similarity (Cosine k-NN)</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.feature_similarity, 4)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Energy Score / OOD Score</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.energy_score, 3)} / {formatDecimal(prediction?.ood_score, 4)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Configured OOD Threshold</span>
                <span className="clinical-kv-value mono">
                  {modelStatus?.ood_threshold !== undefined && modelStatus?.ood_threshold !== null
                    ? formatDecimal(modelStatus.ood_threshold, 5)
                    : 'Model Default'}
                </span>
              </div>
            </div>

            <MedBinTaxonomyPanel
              classNames={modelStatus?.verified_class_names || []}
              defaultOpen={activeTab === 'openset'}
              title="Verified Known MedBin Waste Classes"
            />
          </CardContent>
        </Card>
      )}

      {/* Module 06: Intelligent Rejection & Review Governance */}
      {showRejection && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Intelligent Rejection &amp; Supervisor Review Status</CardTitle>
              <CardDescription>
                Records why a prediction was accepted, withheld as unknown, or escalated for manual inspection.
              </CardDescription>
            </div>
            <DecisionBadge decision={prediction?.decision_category || prediction?.final_decision} />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '14px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Final System Decision</span>
                <span className="clinical-kv-value">{prediction?.final_decision || '—'}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Image Suitability</span>
                <span className="clinical-kv-value">{prediction?.image_quality_status || 'SUITABLE'}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Signal Disagreement Flag</span>
                <span className="clinical-kv-value">
                  {prediction?.signal_disagreement ? 'Yes — Disagreement' : 'Aligned'}
                </span>
              </div>
            </div>

            <div className="auth-notice-box">
              <strong>Configured Decision Rationale:</strong>{' '}
              {prediction?.rejection_reason || 'All confidence, uncertainty, and OOD checks passed.'}
              <div style={{ marginTop: '6px' }}>
                <strong>Recommended Action:</strong> {getRecommendedActionText(prediction)}
              </div>
            </div>

            {review ? (
              <div
                className="auth-notice-box"
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '12px',
                  alignItems: 'center',
                  backgroundColor: 'var(--color-white)',
                }}
              >
                <div>
                  <strong>Manual Review Record (#{review.id}):</strong>{' '}
                  Verified Class: <strong>{review.final_verified_class || 'Pending'}</strong>
                  {review.reviewer_name ? ` · Reviewer: ${review.reviewer_name}` : ''}
                  {review.comments ? ` — "${review.comments}"` : ''}
                </div>
                <StatusIndicator
                  variant={
                    {
                      pending: 'warning',
                      approved: 'success',
                      corrected: 'info',
                      rejected: 'danger',
                    }[review.review_status] || 'neutral'
                  }
                  label={review.review_status}
                />
              </div>
            ) : (
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
                <span style={{ fontSize: '0.84375rem', color: 'var(--color-text-secondary)' }}>
                  No supervisor review ticket created for this inspection yet.
                </span>
                {prediction?.final_decision !== 'ACCEPT' && (
                  <Button
                    variant="primary"
                    size="sm"
                    leftIcon={UserCheck}
                    onClick={handleEscalateToHumanReview}
                    loading={escalating}
                  >
                    Send for Manual Review
                  </Button>
                )}
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Top-3 Predicted Classes Probability Distribution */}
      {showClassification && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Top-3 Calibrated Class Probabilities</CardTitle>
              <CardDescription>
                Probability mass across leading MedBin categories (close margins indicate semantic ambiguity).
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent style={{ height: top3.length > 0 ? '220px' : 'auto' }}>
            {top3.length === 0 ? (
              <p style={{ fontSize: '0.875rem', color: 'var(--color-text-secondary)', margin: 0 }}>
                Top-3 class distribution was not stored for this legacy prediction record.
              </p>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={top3} layout="vertical" margin={{ left: 20, right: 30, top: 6, bottom: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} />
                  <YAxis type="category" dataKey="name" width={160} tick={{ fontSize: 12 }} />
                  <Tooltip formatter={(val) => [`${val}%`, 'Probability']} />
                  <Bar dataKey="percent" radius={[0, 4, 4, 0]}>
                    {top3.map((entry, idx) => (
                      <Cell key={entry.name} fill={idx === 0 ? '#0F9D91' : '#61C7E8'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
