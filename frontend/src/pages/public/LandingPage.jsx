import { useEffect } from 'react';
import { useLocation } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  Check,
  Code2,
  Cpu,
  Database,
  FileImage,
  ScanSearch,
  Server,
  ShieldAlert,
  ShieldCheck,
  Sigma,
  Sparkles,
} from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import { Button } from '../../components/ui';

const HERO_FEATURES = [
  {
    title: 'Intelligent Classification',
    description: 'Identifies biomedical waste categories using deep learning.',
    icon: BrainCircuit,
    tone: 'cyan',
  },
  {
    title: 'Uncertainty Estimation',
    description: 'Estimates prediction uncertainty using Monte Carlo Dropout.',
    icon: Sigma,
    tone: 'teal',
  },
  {
    title: 'Open-Set Detection',
    description: 'Identifies unfamiliar and out-of-distribution samples.',
    icon: ScanSearch,
    tone: 'blue',
  },
  {
    title: 'Intelligent Rejection',
    description: 'Rejects unreliable predictions instead of forcing an incorrect classification.',
    icon: ShieldAlert,
    tone: 'emerald',
  },
];

const ABOUT_POINTS = [
  'Deep learning-based waste recognition',
  'Uncertainty-aware prediction',
  'Open-set unfamiliar object detection',
  'Safety-oriented rejection mechanism',
];

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Image Input',
    description: 'Upload or capture a biomedical waste image.',
    icon: FileImage,
  },
  {
    step: '02',
    title: 'AI Analysis',
    description: 'The deep learning model performs classification and uncertainty analysis.',
    icon: Cpu,
  },
  {
    step: '03',
    title: 'Intelligent Decision',
    description: 'The system accepts reliable predictions or rejects uncertain and unfamiliar inputs.',
    icon: ShieldCheck,
  },
];

const ACTUAL_TECHNOLOGIES = [
  {
    name: 'Python',
    role: 'ML Pipeline & API Runtime',
    icon: Code2,
  },
  {
    name: 'Deep Learning',
    role: 'EfficientNet-B0 Open-Set Classification',
    icon: BrainCircuit,
  },
  {
    name: 'PyTorch',
    role: 'MC Dropout, Energy OOD & Grad-CAM',
    icon: Cpu,
  },
  {
    name: 'React.js',
    role: 'Role-Based Clinical Web Interface',
    icon: Sparkles,
  },
  {
    name: 'Flask',
    role: 'RESTful Inference & RBAC Server',
    icon: Server,
  },
  {
    name: 'MySQL',
    role: 'Audit Logs, Predictions & Reviews',
    icon: Database,
  },
];

export function LandingPage() {
  const location = useLocation();
  const { isAuthenticated, getHomeRouteForUser } = useAuth();

  useEffect(() => {
    if (location.hash) {
      const targetId = location.hash.replace('#', '');
      const el = document.getElementById(targetId);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth' });
      }
    }
  }, [location]);

  function scrollToSection(sectionId) {
    const el = document.getElementById(sectionId);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' });
    }
  }

  return (
    <div className="enterprise-landing">
      {/* 1. FULL-BLEED 100% VIEWPORT HERO SECTION (Zero Outer Card / Side Margins) */}
      <section
        id="home"
        className="hero-fullbleed"
        style={{ backgroundImage: "url('/images/hero-clinical.jpg')" }}
      >
        <div className="hero-fullbleed-scrim" aria-hidden="true" />

        <div className="hero-fullbleed-inner">
          <div className="hero-fullbleed-content">
            <div className="hero-eyebrow-tag">
              <ShieldCheck size={14} aria-hidden="true" />
              <span>SMART BIOMEDICAL WASTE MANAGEMENT</span>
            </div>

            <h1 className="hero-fullbleed-title">
              Smarter Waste Classification.
              <br />
              <span className="hero-title-highlight">Safer Healthcare Environments.</span>
            </h1>

            <p className="hero-fullbleed-description">
              An uncertainty-aware deep learning framework that identifies biomedical waste, detects
              unfamiliar objects and intelligently rejects unreliable predictions for safer waste
              segregation.
            </p>

            <div className="hero-fullbleed-actions">
              <Button
                to={isAuthenticated ? getHomeRouteForUser() : '/login'}
                variant="primary"
                size="lg"
                className="hero-btn-primary"
                rightIcon={ArrowRight}
              >
                Explore SAFE-SORT
              </Button>
              <button
                type="button"
                className="hero-btn-secondary"
                onClick={() => scrollToSection('how-it-works')}
              >
                How It Works
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* 2. FULL-WIDTH 3-HIGHLIGHT ARCHITECTURAL STRIP */}
      <section className="highlights-band" aria-label="Core Framework Highlights">
        <div className="highlights-grid">
          <div className="highlight-band-item">
            <span className="highlight-band-icon" aria-hidden="true">
              <BrainCircuit size={20} />
            </span>
            <div>
              <h2 className="highlight-band-title">Deep Learning Powered</h2>
              <p className="highlight-band-desc">
                EfficientNet-B0 classification across verified MedBin clinical streams.
              </p>
            </div>
          </div>

          <div className="highlight-band-item">
            <span className="highlight-band-icon" aria-hidden="true">
              <Activity size={20} />
            </span>
            <div>
              <h2 className="highlight-band-title">Uncertainty Aware</h2>
              <p className="highlight-band-desc">
                MC Dropout predictive entropy and temperature-calibrated confidence scoring.
              </p>
            </div>
          </div>

          <div className="highlight-band-item">
            <span className="highlight-band-icon" aria-hidden="true">
              <ShieldCheck size={20} />
            </span>
            <div>
              <h2 className="highlight-band-title">Intelligent Rejection</h2>
              <p className="highlight-band-desc">
                Multi-signal open-set detection with immediate supervisor verification escalation.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 3. FOUR HORIZONTAL CORE FEATURE CARDS */}
      <section id="features" className="features-strip-section">
        <div className="container">
          <div className="section-header-wide">
            <div className="editorial-kicker">CORE CAPABILITIES</div>
            <h2 className="editorial-heading">Safety-First Biomedical Waste Intelligence</h2>
          </div>

          <div className="features-strip-grid">
            {HERO_FEATURES.map((feat) => {
              const Icon = feat.icon;
              return (
                <article key={feat.title} className="feature-highlight-card">
                  <div className={`feature-pastel-icon is-${feat.tone}`} aria-hidden="true">
                    <Icon size={20} />
                  </div>
                  <div>
                    <h3 className="feature-highlight-title">{feat.title}</h3>
                    <p className="feature-highlight-desc">{feat.description}</p>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      </section>

      {/* 4. ABOUT SAFE-SORT SECTION (Inspired by "Why Choose Nestoria") */}
      <section id="about" className="editorial-about-section">
        <div className="container editorial-about-grid">
          <div className="editorial-about-copy">
            <div className="editorial-kicker">ABOUT SAFE-SORT</div>
            <h2 className="editorial-heading">Beyond Traditional Waste Classification</h2>
            <p className="editorial-paragraph">
              Biomedical waste misclassification exposes hospital staff and disposal facilities to
              avoidable infection, needle-stick, and contamination risks. Conventional classifiers
              force every upload into a known label—even when images are blurry, damaged, or outside
              training categories. SAFE-SORT unifies calibrated prediction with open-set
              rejection and human verification.
            </p>

            <ul className="editorial-check-list">
              {ABOUT_POINTS.map((point) => (
                <li key={point} className="editorial-check-item">
                  <span className="editorial-check-badge" aria-hidden="true">
                    <Check size={13} strokeWidth={3} />
                  </span>
                  <span>{point}</span>
                </li>
              ))}
            </ul>

            <div style={{ marginTop: '28px' }}>
              <Button
                to="/about"
                variant="navy"
                size="lg"
                className="btn-pill"
                rightIcon={ArrowRight}
              >
                Learn More
              </Button>
            </div>
          </div>

          <div className="editorial-about-media">
            <img
              src="/images/about-waste-segregation.jpg"
              alt="Hospital biomedical waste segregation containers for infectious, general, and hazardous streams"
              className="editorial-about-image"
            />
          </div>
        </div>
      </section>

      {/* 5. HOW IT WORKS (3-STEP CONNECTED PROCESS) */}
      <section id="how-it-works" className="steps-process-section">
        <div className="container">
          <div className="section-center-header">
            <div className="editorial-kicker">HOW IT WORKS</div>
            <h2 className="editorial-heading">Reliable Biomedical Segregation in 3 Steps</h2>
            <p className="editorial-paragraph" style={{ maxWidth: '640px', margin: '0 auto' }}>
              Every uploaded biomedical waste photograph follows a structured inference and safety
              gate before a disposal outcome is committed.
            </p>
          </div>

          <div className="connected-steps-grid">
            {WORKFLOW_STEPS.map((item, idx) => {
              const Icon = item.icon;
              return (
                <article
                  key={item.step}
                  className={`connected-step-card ${idx < WORKFLOW_STEPS.length - 1 ? 'has-connector' : ''}`}
                >
                  <div className="connected-step-icon-wrap" aria-hidden="true">
                    <Icon size={24} />
                  </div>
                  <div className="connected-step-body">
                    <span className="connected-step-num">{item.step}</span>
                    <h3 className="connected-step-title">{item.title}</h3>
                    <p className="connected-step-desc">{item.description}</p>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      </section>

      {/* 6. ACTUAL TECHNOLOGY STACK SECTION */}
      <section id="technology" className="tech-showcase-section">
        <div className="container">
          <div className="section-center-header">
            <div className="editorial-kicker">PLATFORM ARCHITECTURE</div>
            <h2 className="editorial-heading">Technology Behind SAFE-SORT</h2>
            <p className="editorial-paragraph" style={{ maxWidth: '620px', margin: '0 auto' }}>
              Built strictly with proven full-stack software engineering and PyTorch deep learning
              components.
            </p>
          </div>

          <div className="tech-badges-grid">
            {ACTUAL_TECHNOLOGIES.map((tech) => {
              const Icon = tech.icon;
              return (
                <div key={tech.name} className="tech-stack-card">
                  <div className="tech-stack-icon" aria-hidden="true">
                    <Icon size={20} />
                  </div>
                  <div>
                    <div className="tech-stack-name">{tech.name}</div>
                    <div className="tech-stack-role">{tech.role}</div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* 7. FULL-WIDTH FINAL CALL TO ACTION BANNER */}
      <section
        className="cta-banner-full"
        style={{ backgroundImage: "url('/images/hero-clinical.jpg')" }}
      >
        <div className="cta-banner-scrim" aria-hidden="true" />
        <div className="cta-banner-inner">
          <div className="cta-banner-text">
            <div className="cta-banner-icon" aria-hidden="true">
              <ShieldCheck size={24} />
            </div>
            <div>
              <h2 className="cta-banner-title">
                Making Biomedical Waste Classification More Reliable
              </h2>
              <p className="cta-banner-desc">
                Explore an intelligent approach to safer biomedical waste identification and
                rejection.
              </p>
            </div>
          </div>

          <Button
            to={isAuthenticated ? getHomeRouteForUser() : '/register'}
            variant="secondary"
            size="lg"
            className="cta-banner-btn"
            rightIcon={ArrowRight}
          >
            Get Started
          </Button>
        </div>
      </section>
    </div>
  );
}
