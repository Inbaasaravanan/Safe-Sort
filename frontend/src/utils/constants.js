export const ROLES = {
  ADMIN: 'admin',
  OPERATOR: 'operator',
  SUPERVISOR: 'supervisor',
};

export const ROLE_LABELS = {
  [ROLES.ADMIN]: 'Administrator',
  [ROLES.OPERATOR]: 'Biomedical Waste Operator',
  [ROLES.SUPERVISOR]: 'Supervisor / Reviewer',
};

export const ROLE_HOME_ROUTES = {
  [ROLES.ADMIN]: '/admin/dashboard',
  [ROLES.OPERATOR]: '/operator/dashboard',
  [ROLES.SUPERVISOR]: '/supervisor/dashboard',
};

export const DECISION_TYPES = {
  ACCEPT: 'ACCEPT',
  REJECT_UNKNOWN: 'REJECT-UNKNOWN',
  REJECT_UNCERTAIN: 'REJECT-UNCERTAIN',
  HUMAN_REVIEW: 'HUMAN REVIEW',
  MANUAL_REVIEW: 'MANUAL REVIEW',
  LOW_QUALITY: 'LOW QUALITY',
  NO_OBJECTS: 'NO OBJECTS DETECTED',
};

export const DECISION_META = {
  [DECISION_TYPES.ACCEPT]: {
    label: 'ACCEPT',
    variant: 'success',
    description:
      'Image suitable; calibrated confidence, low uncertainty, and training feature similarity support a known class.',
  },
  [DECISION_TYPES.REJECT_UNKNOWN]: {
    label: 'REJECT-UNKNOWN',
    variant: 'danger',
    description:
      'Strong multi-signal OOD evidence and low feature-space similarity indicate input is outside known MedBin classes.',
  },
  [DECISION_TYPES.REJECT_UNCERTAIN]: {
    label: 'MANUAL REVIEW',
    variant: 'warning',
    description:
      'High predictive uncertainty or low calibrated confidence requires manual supervisor review.',
  },
  [DECISION_TYPES.HUMAN_REVIEW]: {
    label: 'MANUAL REVIEW',
    variant: 'warning',
    description:
      'Ambiguity, signal disagreement, close top-2 margin, or hazard cost requires manual verification.',
  },
  [DECISION_TYPES.MANUAL_REVIEW]: {
    label: 'MANUAL REVIEW',
    variant: 'warning',
    description:
      'Ambiguity, signal disagreement, close top-2 margin, or hazard cost requires manual verification.',
  },
  [DECISION_TYPES.LOW_QUALITY]: {
    label: 'LOW QUALITY',
    variant: 'neutral',
    description:
      'Blur, insufficient lighting, clipping, or tiny object crop prevents safe automated sorting. Recapture image.',
  },
  [DECISION_TYPES.NO_OBJECTS]: {
    label: 'NO OBJECTS DETECTED',
    variant: 'neutral',
    description:
      'Spatial detector found no biomedical waste objects in the uploaded frame.',
  },
};

export const ROLE_NAV_ITEMS = {
  [ROLES.ADMIN]: [
    { section: 'Clinical Operations', label: 'Overview', path: '/admin/dashboard', icon: 'LayoutDashboard' },
    { section: 'Clinical Operations', label: 'Inspection Records', path: '/admin/predictions', icon: 'Activity' },
    { section: 'Clinical Operations', label: 'Review Audit Queue', path: '/admin/reviews', icon: 'ClipboardCheck' },
    { section: 'Clinical Operations', label: 'Analytics & Reports', path: '/admin/analytics', icon: 'BarChart3' },
    { section: 'Governance & Model', label: 'User Management', path: '/admin/users', icon: 'Users' },
    { section: 'Governance & Model', label: 'MedBin Dataset', path: '/admin/dataset', icon: 'Database' },
    { section: 'Governance & Model', label: 'Model & Thresholds', path: '/admin/model', icon: 'Cpu' },
    { section: 'Governance & Model', label: 'System & Reports', path: '/admin/settings', icon: 'Settings' },
  ],
  [ROLES.OPERATOR]: [
    { section: 'Inspection Workspace', label: 'Overview', path: '/operator/dashboard', icon: 'LayoutDashboard' },
    { section: 'Inspection Workspace', label: 'Waste Inspection', path: '/operator/upload', icon: 'UploadCloud' },
    { section: 'Inspection Workspace', label: 'Inspection History', path: '/operator/history', icon: 'History' },
    { section: 'Reports', label: 'Analytics & Reports', path: '/operator/analytics', icon: 'BarChart3' },
    { section: 'Account', label: 'Profile & Settings', path: '/operator/profile', icon: 'User' },
  ],
  [ROLES.SUPERVISOR]: [
    { section: 'Verification Queue', label: 'Overview', path: '/supervisor/dashboard', icon: 'LayoutDashboard' },
    { section: 'Verification Queue', label: 'Pending Reviews', path: '/supervisor/pending', icon: 'Clock' },
    { section: 'Verification Queue', label: 'Review History', path: '/supervisor/history', icon: 'CheckSquare' },
    { section: 'Account', label: 'Profile & Settings', path: '/supervisor/profile', icon: 'User' },
  ],
};

export const WHO_WASTE_STREAMS = [
  {
    name: 'Infectious',
    handling: 'Autoclave / biohazard containment',
    examples: 'Masks, gauze, cotton swabs, bloody items, medical gloves, infusion bags',
  },
  {
    name: 'Sharps',
    handling: 'Puncture-proof sharps container',
    examples: 'Syringes, needles, scalpels, surgical blades, glass bottles, pipettes',
  },
  {
    name: 'Pharmaceutical',
    handling: 'Regulated pharmaceutical disposal',
    examples: 'Pills, capsules, drug packaging, unguent tubes',
  },
  {
    name: 'Radioactive',
    handling: 'Shielded nuclear safety containment',
    examples: 'Radioactive-labeled clinical materials',
  },
  {
    name: 'General',
    handling: 'Standard / regulated electronics check',
    examples: 'Paperboard boxes, tweezers, non-hazardous diagnostic housings',
  },
];

export const HOW_IT_WORKS_STEPS = [
  {
    step: '01',
    title: 'Upload biomedical waste image',
    description:
      'Operators submit a waste item photograph through a validated client interface with instant file-type, dimension, and size checks.',
    icon: 'UploadCloud',
  },
  {
    step: '02',
    title: 'Image preprocessing & quality check',
    description:
      'Images undergo format verification, RGB conversion, resolution/blur/clipping audit, deterministic resizing, and normalization.',
    icon: 'Sliders',
  },
  {
    step: '03',
    title: 'EfficientNet-B0 classification',
    description:
      'The fine-tuned EfficientNet-B0 backbone extracts 1280-d embeddings and computes logits across verified biomedical waste categories.',
    icon: 'Cpu',
  },
  {
    step: '04',
    title: 'Open-set and uncertainty analysis',
    description:
      'Cosine k-NN similarity, Energy-based OOD scoring, 20-pass MC Dropout, and Temperature Scaling evaluate reliability and familiarity.',
    icon: 'Activity',
  },
  {
    step: '05',
    title: 'Intelligent acceptance or rejection',
    description:
      'A risk-sensitive decision engine outputs ACCEPT, REJECT-UNKNOWN, or escalates uncertain/disagreeing samples to MANUAL REVIEW.',
    icon: 'ShieldCheck',
  },
  {
    step: '06',
    title: 'Human verification & audit trail',
    description:
      'Flagged borderline items enter the supervisor review queue for expert verification, correction logging, and MySQL traceability.',
    icon: 'UserCheck',
  },
];

export const CORE_FEATURES = [
  {
    title: 'Deep Learning Classification',
    description:
      'EfficientNet-B0 backbone trained on verified MedBin and trusted biomedical waste categories across Indian BMW & WHO streams.',
    icon: 'Layers',
  },
  {
    title: 'Open-Set Recognition',
    description:
      'Penultimate cosine k-NN feature similarity and Energy-based OOD scoring detect unfamiliar or non-biomedical items.',
    icon: 'ScanSearch',
  },
  {
    title: 'Uncertainty Estimation',
    description:
      '20-pass Monte Carlo Dropout (BatchNorm locked in eval mode) quantifies predictive entropy and mutual information.',
    icon: 'Sigma',
  },
  {
    title: 'Confidence Calibration',
    description:
      'Validation-fitted Temperature Scaling aligns model probabilities with empirical accuracy without inflating confidence.',
    icon: 'Gauge',
  },
  {
    title: 'Intelligent Rejection',
    description:
      'Multi-signal rejection rules prevent silent misrouting of blurry, low-resolution, or out-of-distribution waste.',
    icon: 'ShieldAlert',
  },
  {
    title: 'Human Verification',
    description:
      'Dedicated supervisor verification queue records audited labels, reviewer identity, and rationale for future curation.',
    icon: 'ClipboardCheck',
  },
  {
    title: 'Inspection Audit Logs',
    description:
      'Persistent SQLAlchemy (MySQL / SQLite) records store raw metrics, calibrated confidence, Grad-CAM overlays, and decisions.',
    icon: 'Database',
  },
  {
    title: 'Analytics & Reporting',
    description:
      'Live database analytics track category distribution, decision outcomes, uncertainty spread, and daily inspection trends.',
    icon: 'BarChart3',
  },
];
