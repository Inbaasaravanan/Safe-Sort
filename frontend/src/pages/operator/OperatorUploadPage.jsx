import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Cpu, RefreshCw, ShieldCheck } from 'lucide-react';
import { submitPredictionImage } from '../../services/operatorService';
import { fetchModelStatus } from '../../services/systemService';
import { validateImageFile } from '../../utils/validators';
import { formatDecimal } from '../../utils/formatters';
import { MedBinTaxonomyPanel, SpecimenDropzone } from '../../components/clinical';
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorMessage,
  StatusIndicator,
} from '../../components/ui';

export function OperatorUploadPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [inspectionMode, setInspectionMode] = useState('auto');
  const [fileError, setFileError] = useState('');
  const [submitError, setSubmitError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const [modelInfo, setModelInfo] = useState(null);
  const [statusError, setStatusError] = useState('');
  const [checkingModel, setCheckingModel] = useState(true);

  async function loadModelStatus() {
    setCheckingModel(true);
    setStatusError('');
    try {
      const status = await fetchModelStatus();
      setModelInfo(status);
    } catch (err) {
      setModelInfo(null);
      setStatusError(err.message || 'Unable to verify Flask backend model status.');
    } finally {
      setCheckingModel(false);
    }
  }

  useEffect(() => {
    loadModelStatus();
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  function handleSelectFile(file) {
    setFileError('');
    setSubmitError('');
    if (!file) return;

    const validationErr = validateImageFile(file);
    if (validationErr) {
      setFileError(validationErr);
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  }

  function handleClearImage() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setFileError('');
    setSubmitError('');
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  }

  async function handleAnalyze(event) {
    event.preventDefault();
    setSubmitError('');

    const validationErr = validateImageFile(selectedFile);
    if (validationErr) {
      setFileError(validationErr);
      return;
    }

    setSubmitting(true);
    try {
      const result = await submitPredictionImage(selectedFile, inspectionMode);
      const predictionId = result?.prediction?.id || result?.id;
      if (predictionId) {
        navigate(`/operator/predictions/${predictionId}`);
      } else {
        setSubmitError('Unexpected server response missing prediction ID.');
      }
    } catch (err) {
      setSubmitError(err.message || 'Image analysis failed.');
    } finally {
      setSubmitting(false);
    }
  }

  const modelReady = Boolean(modelInfo?.model_ready);
  const classNames = modelInfo?.verified_class_names || [];

  return (
    <div style={{ display: 'grid', gap: '18px' }}>
      <div className="page-header-row" style={{ marginBottom: 0 }}>
        <div>
          <h2 className="page-title">Biomedical Waste Classification</h2>
          <p className="page-subtitle">
            Upload or drop a single biomedical waste specimen image for calibrated classification,
            MC Dropout uncertainty analysis, open-set OOD detection, and Grad-CAM explanation.
          </p>
        </div>
        <Button
          variant="secondary"
          size="sm"
          leftIcon={RefreshCw}
          onClick={loadModelStatus}
          loading={checkingModel}
        >
          Verify Model Status
        </Button>
      </div>

      {!checkingModel && (!modelInfo || !modelReady) && (
        <ErrorMessage
          variant="warning"
          title={statusError ? 'Backend / Model Status Unreachable' : 'Model Not Ready'}
          message={
            statusError ||
            'Machine learning model weights are not loaded. Contact the administrator before running analysis.'
          }
        />
      )}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: '18px' }}>
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Specimen Upload &amp; Preview</CardTitle>
              <CardDescription>Drag &amp; drop or browse JPG, PNG, or WEBP photographs (max 10 MB).</CardDescription>
            </div>
            <StatusIndicator
              variant={modelReady ? 'success' : 'warning'}
              label={modelReady ? 'Model Ready' : 'Model Not Loaded'}
            />
          </CardHeader>
          <CardContent>
            {fileError && (
              <div style={{ marginBottom: '12px' }}>
                <ErrorMessage variant="error" message={fileError} />
              </div>
            )}

            {submitError && (
              <div style={{ marginBottom: '12px' }}>
                <ErrorMessage variant="error" title="Analysis Failed" message={submitError} />
              </div>
            )}

            <form onSubmit={handleAnalyze} style={{ display: 'grid', gap: '14px' }}>
              <SpecimenDropzone
                fileInputRef={fileInputRef}
                selectedFile={selectedFile}
                previewUrl={previewUrl}
                onSelectFile={handleSelectFile}
                onClearFile={handleClearImage}
                disabled={submitting}
              />

              <div
                style={{
                  display: 'grid',
                  gap: '6px',
                  padding: '10px 12px',
                  borderRadius: 'var(--radius-md)',
                  border: '1px solid var(--color-border)',
                  backgroundColor: 'var(--color-bg-subtle, #F8FAFC)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                  <span style={{ fontSize: '0.8125rem', fontWeight: 600, color: 'var(--color-text-primary)' }}>
                    Detection Mode
                  </span>
                  <span style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)' }}>
                    {inspectionMode === 'auto'
                      ? 'Auto-detects single specimens or multiple waste items'
                      : inspectionMode === 'multi'
                        ? 'Detects & classifies each waste object independently'
                        : 'Preserves whole-image single specimen workflow'}
                  </span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '6px' }}>
                  {[
                    { value: 'auto', label: 'Auto Detect' },
                    { value: 'multi', label: 'Multi-Object' },
                    { value: 'single', label: 'Single Object' },
                  ].map((opt) => {
                    const active = inspectionMode === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        disabled={submitting}
                        onClick={() => setInspectionMode(opt.value)}
                        style={{
                          padding: '7px 10px',
                          fontSize: '0.8125rem',
                          fontWeight: active ? 700 : 500,
                          borderRadius: 'var(--radius-sm)',
                          border: active ? '1.5px solid #0F766E' : '1px solid var(--color-border)',
                          backgroundColor: active ? '#F0FDFA' : '#FFFFFF',
                          color: active ? '#0F766E' : 'var(--color-text-secondary)',
                          cursor: submitting ? 'not-allowed' : 'pointer',
                        }}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <Button
                type="submit"
                variant="primary"
                size="lg"
                block
                disabled={!selectedFile}
                loading={submitting}
              >
                {submitting ? 'Running Classification, MC Dropout & Open-Set Gate...' : 'Run Clinical Classification'}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Cpu size={17} color="#0F766E" aria-hidden="true" />
                <span>Active ML Configuration &amp; Pipeline</span>
              </CardTitle>
              <CardDescription>Live configuration retrieved from the Flask model status endpoint.</CardDescription>
            </div>
            <ShieldCheck size={17} color="#15803D" aria-hidden="true" />
          </CardHeader>
          <CardContent style={{ display: 'grid', gap: '16px' }}>
            <div className="clinical-kv-grid">
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Model Version</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {modelInfo?.model_version || 'EfficientNet-B0'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Calibration Temp (T*)</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {modelInfo?.calibration_temperature !== undefined && modelInfo?.calibration_temperature !== null
                    ? formatDecimal(modelInfo.calibration_temperature, 6)
                    : '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">Feature Bank Vectors</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {modelInfo?.feature_bank_samples ?? '—'}
                </span>
              </div>
              <div className="clinical-kv-cell">
                <span className="clinical-kv-label">OOD Threshold</span>
                <span className="clinical-kv-value mono" style={{ fontSize: '0.8125rem' }}>
                  {modelInfo?.ood_threshold !== undefined && modelInfo?.ood_threshold !== null
                    ? formatDecimal(modelInfo.ood_threshold, 5)
                    : '—'}
                </span>
              </div>
            </div>

            <ol style={{ display: 'grid', gap: '10px', fontSize: '0.84375rem', color: 'var(--color-text-secondary)' }}>
              <li><strong>1. Image Suitability Check:</strong> Validates integrity, resolution (&ge;16px / &ge;32px), blur Laplacian variance, and clipping before preprocessing (224&times;224 RGB).</li>
              <li><strong>2. EfficientNet-B0 &amp; Grad-CAM:</strong> Computes logits across {modelInfo?.verified_classes || 41} MedBin classes and generates Grad-CAM saliency maps from <code className="mono">features[-1]</code>.</li>
              <li><strong>3. Open-Set Screening:</strong> Evaluates 1280-d cosine k-NN similarity against the verified training bank alongside Energy-based OOD score <code className="mono">s_E</code>.</li>
              <li><strong>4. MC Dropout Uncertainty:</strong> Runs 20 stochastic dropout passes (BatchNorm eval-locked) for predictive entropy and mutual information.</li>
              <li><strong>5. Intelligent Rejection Engine:</strong> Outputs <code className="mono">ACCEPT</code>, <code className="mono">MANUAL REVIEW</code>, or <code className="mono">REJECT-UNKNOWN</code> with full rationale saved to MySQL.</li>
            </ol>
          </CardContent>
        </Card>
      </div>

      <MedBinTaxonomyPanel classNames={classNames} defaultOpen={false} />
    </div>
  );
}
