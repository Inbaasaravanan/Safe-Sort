import { useCallback, useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, CheckCircle2 } from 'lucide-react';
import { fetchPredictionDetail } from '../../services/operatorService';
import { submitReviewDecision } from '../../services/reviewerService';
import { fetchModelStatus } from '../../services/systemService';
import { formatPredictedClassLabel, summarizeDetectedObjects } from '../../utils/analyticsHelpers';
import { formatDateTime, formatDecimal, formatPercent } from '../../utils/formatters';
import { AuthorizedImage } from '../../components/common/AuthorizedImage';
import { BoundingBoxOverlay, MultiObjectResultsPanel } from '../../components/clinical';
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
  SelectField,
  TextareaField,
  TextField,
} from '../../components/ui';

export function SupervisorReviewDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [prediction, setPrediction] = useState(null);
  const [review, setReview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [reviewStatus, setReviewStatus] = useState('approved');
  const [verifiedClass, setVerifiedClass] = useState('');
  const [verifiedClassOptions, setVerifiedClassOptions] = useState([]);
  const [comments, setComments] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [selectedObjectNum, setSelectedObjectNum] = useState(null);

  const loadDetail = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [res, modelStatus] = await Promise.all([
        fetchPredictionDetail(id),
        fetchModelStatus().catch(() => ({ verified_class_names: [] })),
      ]);
      setVerifiedClassOptions(modelStatus?.verified_class_names || []);
      setPrediction(res.prediction);
      const summary = summarizeDetectedObjects(res.prediction);
      setSelectedObjectNum(summary.objects[0]?.object_number ?? null);
      setReview(res.review);
      setVerifiedClass(
        res.review?.final_verified_class || res.prediction?.predicted_class || ''
      );
      if (res.review?.review_status && res.review.review_status !== 'pending') {
        setReviewStatus(res.review.review_status);
      }
      setComments(res.review?.comments || '');
    } catch (err) {
      setError(err.message || 'Unable to load review case details.');
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    loadDetail();
  }, [loadDetail]);

  async function handleSubmitReview(event) {
    event.preventDefault();
    setError('');

    if (reviewStatus === 'corrected' && !verifiedClass.trim()) {
      setError('Please enter the verified waste class when correcting a prediction.');
      return;
    }

    setSubmitting(true);
    try {
      await submitReviewDecision(id, {
        review_status: reviewStatus,
        final_verified_class: verifiedClass.trim(),
        comments: comments.trim(),
      });
      navigate('/supervisor/history');
    } catch (err) {
      setError(err.message || 'Unable to submit review decision.');
    } finally {
      setSubmitting(false);
    }
  }

  if (loading) {
    return <PageLoader label="Loading clinical review dossier..." />;
  }

  const objSummary = summarizeDetectedObjects(prediction);
  const activeObject =
    objSummary.objects.find((item) => item.object_number === selectedObjectNum) ||
    objSummary.objects[0] ||
    null;

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">Verification Case #{prediction?.id}</h2>
          <p className="page-subtitle">
            Submitted {formatDateTime(prediction?.created_at)} by{' '}
            {prediction?.operator?.name || 'Operator'}
          </p>
        </div>
        <Button to="/supervisor/pending" variant="secondary" size="sm" leftIcon={ArrowLeft}>
          Back to Pending Queue
        </Button>
      </div>

      {error && <ErrorMessage variant="error" message={error} />}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '18px' }}>
        <Card>
          <CardHeader>
            <CardTitle>Uploaded Specimen</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="specimen-preview-frame">
              <AuthorizedImage
                endpointPath={`/predictions/${prediction?.id}/image`}
                alt={`Case #${prediction?.id}`}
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
                Detected <strong>{objSummary.totalObjects}</strong> object{objSummary.totalObjects === 1 ? '' : 's'} (Accepted: {objSummary.acceptedCount}, Rejected: {objSummary.rejectedCount}, Human Review: {objSummary.humanReviewCount + objSummary.lowQualityCount}). Click a box or card to inspect its crop &amp; Grad-CAM.
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>
              {activeObject ? `Object #${activeObject.object_number} Grad-CAM Saliency Map` : 'Grad-CAM Saliency Map'}
            </CardTitle>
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
                alt={`Grad-CAM #${prediction?.id}`}
                emptyLabel="No Grad-CAM overlay stored."
              />
            </div>
          </CardContent>
        </Card>
      </div>

      {(objSummary.noObjectsDetected || objSummary.objects.length > 0) && (
        <MultiObjectResultsPanel
          prediction={prediction}
          summary={objSummary}
          selectedObjectNumber={selectedObjectNum}
          onSelectObject={setSelectedObjectNum}
        />
      )}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '18px' }}>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Model Diagnostics &amp; Rejection Rationale</CardTitle>
              <CardDescription>
                {prediction?.rejection_reason || 'No rejection reason recorded.'}
              </CardDescription>
            </div>
            <DecisionBadge decision={prediction?.final_decision} />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '14px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Predicted Class</span>
                <span className="clinical-kv-value">{formatPredictedClassLabel(prediction)}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Waste Group</span>
                <span className="clinical-kv-value">{prediction?.waste_category || '—'}</span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Calibrated / Raw Conf.</span>
                <span className="clinical-kv-value mono">
                  {formatPercent(prediction?.calibrated_confidence)} / {formatPercent(prediction?.raw_confidence)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Entropy / Mutual Info</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.predictive_entropy, 4)} / {formatDecimal(prediction?.mutual_information, 4)}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Energy / OOD Status</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.energy_score, 3)} ({prediction?.ood_status || '—'})
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">k-NN Sim / Quality</span>
                <span className="clinical-kv-value mono">
                  {formatDecimal(prediction?.feature_similarity, 4)} · {prediction?.image_quality_status || 'SUITABLE'}
                </span>
              </div>
            </div>

            {prediction?.top_3_predictions?.length > 0 && (
              <div className="auth-notice-box">
                <strong>Top-3 Candidates:</strong>{' '}
                <span className="mono">
                  {prediction.top_3_predictions
                    .map((t) => `${t.class_name} (${formatPercent(t.probability)})`)
                    .join(' · ')}
                </span>
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Record Supervisor Decision</CardTitle>
              <CardDescription>
                {review?.reviewed_date
                  ? `Previously reviewed ${formatDateTime(review.reviewed_date)}`
                  : 'Stored for auditability; never retrains model weights automatically.'}
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSubmitReview} className="auth-form">
              <SelectField
                id="review-decision"
                name="review_status"
                label="Verification Decision"
                value={reviewStatus}
                onChange={(e) => setReviewStatus(e.target.value)}
                options={[
                  { value: 'approved', label: 'Approve Model Prediction' },
                  { value: 'corrected', label: 'Correct Classification Label' },
                  { value: 'rejected', label: 'Confirm Rejection (Non-Biomedical / Unusable)' },
                ]}
              />

              {verifiedClassOptions.length > 0 ? (
                <SelectField
                  id="verified-class"
                  name="final_verified_class"
                  label="Final Verified Class"
                  value={verifiedClass}
                  onChange={(e) => setVerifiedClass(e.target.value)}
                  required={reviewStatus === 'corrected'}
                  options={[
                    { value: '', label: 'Select verified class...' },
                    ...verifiedClassOptions.map((c) => ({ value: c, label: c })),
                    { value: 'Non-Biomedical / Unknown', label: 'Non-Biomedical / Unknown' },
                  ]}
                />
              ) : (
                <TextField
                  id="verified-class"
                  name="final_verified_class"
                  label="Final Verified Class"
                  value={verifiedClass}
                  onChange={(e) => setVerifiedClass(e.target.value)}
                  placeholder="Enter verified MedBin class or Non-Biomedical"
                  required={reviewStatus === 'corrected'}
                />
              )}

              <TextareaField
                id="review-comments"
                name="comments"
                label="Supervisor Comments"
                value={comments}
                onChange={(e) => setComments(e.target.value)}
                placeholder="Document reasoning, visibility issues, or disposal guidance notes..."
                rows={3}
              />

              <Button type="submit" variant="primary" leftIcon={CheckCircle2} loading={submitting}>
                {submitting ? 'Saving Decision...' : 'Record Final Decision'}
              </Button>
            </form>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
