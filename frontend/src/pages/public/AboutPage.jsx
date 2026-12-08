import { ArrowRight, CheckCircle2, Cpu, Info, ShieldCheck, Users } from 'lucide-react';
import { Button, Card, CardContent, CardHeader, CardTitle } from '../../components/ui';

export function AboutPage() {
  return (
    <div style={{ backgroundColor: 'var(--color-bg-page)' }}>
      <section
        style={{
          width: '100%',
          background: 'linear-gradient(125deg, #10243A 0%, #153552 60%, #0F9D91 100%)',
          padding: '56px 0 48px',
          color: '#FFFFFF',
          borderBottom: '1px solid var(--color-navy-800)',
        }}
      >
        <div className="container">
          <div style={{ maxWidth: '860px' }}>
            <div
              className="section-kicker"
              style={{ color: '#61C7E8', marginBottom: '10px' }}
            >
              Project Overview
            </div>
            <h1
              className="section-title"
              style={{
                fontSize: 'clamp(1.85rem, 3.2vw, 2.55rem)',
                color: '#FFFFFF',
                marginBottom: '14px',
              }}
            >
              About SAFE-SORT
            </h1>
            <p
              className="section-description"
              style={{ color: 'rgba(241, 245, 249, 0.92)', maxWidth: '780px' }}
            >
              SAFE-SORT (An Uncertainty-Aware Open-Set Deep Learning Framework for Reliable Biomedical
              Waste Classification and Intelligent Rejection) investigates how computer vision models can
              prioritize safety over forced predictions in biomedical waste sorting workflows.
            </p>
          </div>
        </div>
      </section>

      <section style={{ padding: '44px 0 64px' }}>
        <div className="container">
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
              gap: '20px',
              marginBottom: '28px',
            }}
          >
            <Card>
              <CardHeader>
                <div>
                  <CardTitle as="h2">Research Objective</CardTitle>
                </div>
                <Cpu size={20} color="#0F9D91" aria-hidden="true" />
              </CardHeader>
              <CardContent>
                <p style={{ fontSize: '0.9375rem', color: 'var(--color-text-secondary)', lineHeight: 1.65 }}>
                  Conventional image classifiers assume test images always belong to known training
                  classes. SAFE-SORT combines EfficientNet-B0 with Energy-Based Out-of-Distribution
                  detection, Monte Carlo Dropout uncertainty estimation, and validation-fitted
                  Temperature Scaling to reject unknown or unreliable inputs safely.
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div>
                  <CardTitle as="h2">Role-Based Governance</CardTitle>
                </div>
                <Users size={20} color="#0F9D91" aria-hidden="true" />
              </CardHeader>
              <CardContent>
                <p style={{ fontSize: '0.9375rem', color: 'var(--color-text-secondary)', lineHeight: 1.65 }}>
                  Access is separated across three backend-enforced roles: Biomedical Waste Operators
                  submit images and inspect prediction metrics; Supervisors review uncertain or rejected
                  cases and record verified labels; Administrators manage users, approvals, dataset
                  metadata, and system logs.
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div>
                  <CardTitle as="h2">Explainability &amp; Calibration Discipline</CardTitle>
                </div>
                <ShieldCheck size={20} color="#0F9D91" aria-hidden="true" />
              </CardHeader>
              <CardContent>
                <p style={{ fontSize: '0.9375rem', color: 'var(--color-text-secondary)', lineHeight: 1.65 }}>
                  Temperature Scaling calibrates predicted probabilities on validation data without
                  altering accuracy claims or tuning thresholds on test splits. Grad-CAM overlays provide
                  visual saliency inspection as an explanation aid rather than proof of correctness.
                </p>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <div>
                <CardTitle as="h2">Operational Guarantees &amp; Boundaries</CardTitle>
              </div>
              <Info size={20} color="#0F9D91" aria-hidden="true" />
            </CardHeader>
            <CardContent>
              <ul style={{ display: 'grid', gap: '12px', fontSize: '0.9375rem', color: 'var(--color-text-secondary)' }}>
                <li style={{ display: 'flex', alignItems: 'flex-start', gap: '10px' }}>
                  <CheckCircle2 size={18} color="#0F9D91" style={{ flexShrink: 0, marginTop: '3px' }} />
                  <span>
                    MedBin labels and waste stream mappings are verified directly against actual dataset
                    annotations before training—never invented or simulated.
                  </span>
                </li>
                <li style={{ display: 'flex', alignItems: 'flex-start', gap: '10px' }}>
                  <CheckCircle2 size={18} color="#0F9D91" style={{ flexShrink: 0, marginTop: '3px' }} />
                  <span>
                    Human supervisor corrections are logged with reviewer identity, timestamps, and
                    rationale for curated future retraining, never silently applied online.
                  </span>
                </li>
                <li style={{ display: 'flex', alignItems: 'flex-start', gap: '10px' }}>
                  <CheckCircle2 size={18} color="#0F9D91" style={{ flexShrink: 0, marginTop: '3px' }} />
                  <span>
                    SAFE-SORT is an academic project and is not officially endorsed by WHO or any medical
                    facility.
                  </span>
                </li>
              </ul>

              <div style={{ marginTop: '24px', display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
                <Button to="/register" variant="primary" rightIcon={ArrowRight}>
                  Create an Account
                </Button>
                <Button to="/login" variant="secondary">
                  Sign In to Workspace
                </Button>
              </div>
            </CardContent>
          </Card>
        </div>
      </section>
    </div>
  );
}
