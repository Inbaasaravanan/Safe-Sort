import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Eye,
  FileImage,
  Gauge,
  HelpCircle,
  Layers,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
} from 'lucide-react';
import { DecisionBadge } from '../ui';

export function HeroArchitectureVisual() {
  return (
    <div className="clinical-dossier-panel" aria-label="SAFE-SORT Clinical Decision Protocol">
      <div className="clinical-dossier-header">
        <div>
          <div className="clinical-dossier-title">SAFE-SORT Inference Protocol</div>
          <div style={{ fontSize: '0.72rem', color: 'var(--color-text-secondary)', marginTop: '2px' }}>
            MedBin 41-Class Open-Set Verification Gate
          </div>
        </div>
        <span className="clinical-dossier-badge">EfficientNet-B0</span>
      </div>

      <div className="clinical-dossier-body">
        <div className="clinical-stage-row">
          <div className="clinical-stage-left">
            <div className="clinical-stage-icon">
              <FileImage size={15} aria-hidden="true" />
            </div>
            <div>
              <div className="clinical-stage-name">1. Image Suitability &amp; Preprocessing</div>
              <div className="clinical-stage-sub">Format check, blur/clipping screen, 224×224 normalization</div>
            </div>
          </div>
          <span className="clinical-stage-tag">Quality Gate</span>
        </div>

        <div className="clinical-stage-row">
          <div className="clinical-stage-left">
            <div className="clinical-stage-icon">
              <Cpu size={15} aria-hidden="true" />
            </div>
            <div>
              <div className="clinical-stage-name">2. Backbone Feature &amp; Logit Extraction</div>
              <div className="clinical-stage-sub">1280-d embeddings, 41 MedBin+MW4 logits &amp; Grad-CAM overlay</div>
            </div>
          </div>
          <span className="clinical-stage-tag">Classification</span>
        </div>

        <div className="clinical-stage-row">
          <div className="clinical-stage-left">
            <div className="clinical-stage-icon">
              <ScanSearch size={15} aria-hidden="true" />
            </div>
            <div>
              <div className="clinical-stage-name">3. Multi-Signal Open-Set Screening</div>
              <div className="clinical-stage-sub">Cosine k-NN feature bank similarity + Energy OOD score</div>
            </div>
          </div>
          <span className="clinical-stage-tag">Open-Set Gate</span>
        </div>

        <div className="clinical-stage-row">
          <div className="clinical-stage-left">
            <div className="clinical-stage-icon">
              <Gauge size={15} aria-hidden="true" />
            </div>
            <div>
              <div className="clinical-stage-name">4. Calibration &amp; Epistemic Uncertainty</div>
              <div className="clinical-stage-sub">Temperature-scaled MSP + 20-pass MC Dropout entropy &amp; MI</div>
            </div>
          </div>
          <span className="clinical-stage-tag">Reliability</span>
        </div>
      </div>

      <div className="clinical-dossier-footer" aria-label="Configured Safety Decision States">
        <DecisionBadge decision="ACCEPT" />
        <DecisionBadge decision="MANUAL REVIEW" />
        <DecisionBadge decision="REJECT-UNKNOWN" />
      </div>
    </div>
  );
}

export function SystemWorkflowDiagram() {
  return (
    <div className="workflow-diagram" role="region" aria-label="SAFE-SORT System Workflow Diagram">
      <div className="workflow-track">
        <div className="workflow-node">
          <span className="workflow-node-step">Stage 01</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <FileImage size={17} color="#0F766E" aria-hidden="true" />
            <span className="workflow-node-title">Specimen Upload</span>
          </div>
          <p className="workflow-node-desc">
            Operator submits JPG/PNG/WEBP image; backend validates format, dimensions, and blur thresholds.
          </p>
        </div>

        <div className="workflow-node">
          <span className="workflow-node-step">Stage 02</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Layers size={17} color="#0F766E" aria-hidden="true" />
            <span className="workflow-node-title">EfficientNet-B0</span>
          </div>
          <p className="workflow-node-desc">
            Computes class logits and penultimate features; produces Grad-CAM attention visualization.
          </p>
        </div>

        <div className="workflow-node">
          <span className="workflow-node-step">Stage 03</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Activity size={17} color="#0F766E" aria-hidden="true" />
            <span className="workflow-node-title">OOD &amp; MC Dropout</span>
          </div>
          <p className="workflow-node-desc">
            Evaluates k-NN feature distance, logit energy score, predictive entropy, and mutual information.
          </p>
        </div>

        <div className="workflow-node">
          <span className="workflow-node-step">Stage 04</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Gauge size={17} color="#0F766E" aria-hidden="true" />
            <span className="workflow-node-title">Temperature Scaling</span>
          </div>
          <p className="workflow-node-desc">
            Applies validation-fitted T* calibration to align predicted confidence with real accuracy.
          </p>
        </div>

        <div className="workflow-node workflow-node--highlight">
          <span className="workflow-node-step">Stage 05</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <ShieldCheck size={17} color="#0F766E" aria-hidden="true" />
            <span className="workflow-node-title">Decision Engine</span>
          </div>
          <p className="workflow-node-desc">
            Executes conservative acceptance/rejection rules and writes full audit logs to MySQL.
          </p>
        </div>
      </div>

      <div className="workflow-branches">
        <div className="workflow-branch-card" style={{ borderColor: 'var(--color-success-border)', backgroundColor: 'var(--color-success-bg)' }}>
          <CheckCircle2 size={17} color="#15803D" aria-hidden="true" />
          <div className="workflow-branch-title" style={{ color: 'var(--color-success-text)' }}>
            1. ACCEPT
          </div>
          <p className="workflow-branch-desc">
            Suitable image with strong feature-bank match, calibrated confidence, and low epistemic uncertainty.
          </p>
        </div>

        <div className="workflow-branch-card" style={{ borderColor: 'var(--color-danger-border)', backgroundColor: 'var(--color-danger-bg)' }}>
          <ShieldAlert size={17} color="#DC2626" aria-hidden="true" />
          <div className="workflow-branch-title" style={{ color: 'var(--color-danger-text)' }}>
            2. REJECT-UNKNOWN
          </div>
          <p className="workflow-branch-desc">
            Multi-signal OOD screening and low feature similarity reject non-biomedical or unseen objects.
          </p>
        </div>

        <div className="workflow-branch-card" style={{ borderColor: 'var(--color-uncertain-border)', backgroundColor: 'var(--color-uncertain-bg)' }}>
          <HelpCircle size={17} color="#EA580C" aria-hidden="true" />
          <div className="workflow-branch-title" style={{ color: 'var(--color-uncertain-text)' }}>
            3. REJECT-UNCERTAIN
          </div>
          <p className="workflow-branch-desc">
            Excessive MC Dropout ambiguity blocks automated sorting and isolates uncertain inputs safely.
          </p>
        </div>

        <div className="workflow-branch-card" style={{ borderColor: 'var(--color-warning-border)', backgroundColor: 'var(--color-warning-bg)' }}>
          <Eye size={17} color="#D97706" aria-hidden="true" />
          <div className="workflow-branch-title" style={{ color: 'var(--color-warning-text)' }}>
            4. MANUAL REVIEW
          </div>
          <p className="workflow-branch-desc">
            Borderline or hazard-sensitive case routed to Supervisor verification with Grad-CAM aid.
          </p>
        </div>
      </div>
    </div>
  );
}
