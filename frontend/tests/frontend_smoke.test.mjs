import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { DECISION_META, ROLES, ROLE_NAV_ITEMS } from '../src/utils/constants.js';
import {
  buildPredictionAnalytics,
  formatPredictedClassLabel,
  getNormalizedDecisionLabel,
  summarizeDetectedObjects,
} from '../src/utils/analyticsHelpers.js';
import { formatDateTime, formatDecimal, formatPercent } from '../src/utils/formatters.js';
import {
  validateEmail,
  validateFullName,
  validateImageFile,
  validatePassword,
} from '../src/utils/validators.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

test('decision badge metadata covers ACCEPT, MANUAL REVIEW, LOW QUALITY, and REJECT-UNKNOWN cleanly', () => {
  assert.equal(DECISION_META.ACCEPT.label, 'ACCEPT');
  assert.equal(DECISION_META.ACCEPT.variant, 'success');

  assert.equal(DECISION_META['HUMAN REVIEW'].label, 'MANUAL REVIEW');
  assert.equal(DECISION_META['HUMAN REVIEW'].variant, 'warning');
  assert.equal(DECISION_META['MANUAL REVIEW'].variant, 'warning');

  assert.equal(DECISION_META['LOW QUALITY'].label, 'LOW QUALITY');
  assert.equal(DECISION_META['LOW QUALITY'].variant, 'neutral');

  assert.equal(DECISION_META['REJECT-UNKNOWN'].label, 'REJECT-UNKNOWN');
  assert.equal(DECISION_META['REJECT-UNKNOWN'].variant, 'danger');

  assert.ok(ROLE_NAV_ITEMS[ROLES.ADMIN].length >= 7);
  assert.ok(ROLE_NAV_ITEMS[ROLES.OPERATOR].length >= 4);
  assert.ok(ROLE_NAV_ITEMS[ROLES.SUPERVISOR].length >= 4);
});

test('validators enforce image MIME types, size caps, email, and password policy', () => {
  assert.equal(validateEmail('operator@hospital.org'), '');
  assert.notEqual(validateEmail('invalid-email'), '');

  assert.equal(validateFullName('Dr. Priya'), '');
  assert.notEqual(validateFullName('A'), '');

  assert.equal(validatePassword('SafePass123'), '');
  assert.notEqual(validatePassword('short1'), '');
  assert.notEqual(validatePassword('allletters'), '');

  assert.equal(validateImageFile({ type: 'image/png', size: 1024 }), '');
  assert.equal(validateImageFile({ type: 'image/jpeg', size: 1024 }), '');
  assert.notEqual(validateImageFile({ type: 'text/plain', size: 128 }), '');
  assert.notEqual(validateImageFile({ type: 'image/png', size: 20 * 1024 * 1024 }), '');
});

test('formatters safely handle missing values and numeric uncertainty metrics', () => {
  assert.equal(formatPercent(0.9206, 1), '92.1%');
  assert.equal(formatPercent(null), '—');
  assert.equal(formatDecimal(0.02134, 4), '0.0213');
  assert.equal(formatDecimal(undefined, 3), '—');
  assert.equal(formatDateTime(null), '—');
});

test('upgraded PredictionResultPage and built dist bundle exist cleanly', () => {
  const resultPage = fs.readFileSync(
    path.join(frontendRoot, 'src/pages/operator/PredictionResultPage.jsx'),
    'utf-8'
  );
  assert.match(resultPage, /top_3_predictions/);
  assert.match(resultPage, /feature_similarity/);
  assert.match(resultPage, /ood_score/);
  assert.match(resultPage, /reliability_score/);
  assert.match(resultPage, /REJECT-UNKNOWN/);
  assert.match(resultPage, /MANUAL REVIEW/);

  const distHtml = path.join(frontendRoot, 'dist/index.html');
  assert.equal(fs.existsSync(distHtml), true);
});

test('analytics helpers aggregate real predictions accurately and include operator analytics route', () => {
  assert.ok(ROLE_NAV_ITEMS[ROLES.OPERATOR].some((i) => i.path === '/operator/analytics'));
  assert.equal(getNormalizedDecisionLabel('HUMAN REVIEW'), 'MANUAL REVIEW');
  assert.equal(getNormalizedDecisionLabel('LOW QUALITY'), 'LOW QUALITY');
  assert.equal(getNormalizedDecisionLabel('REJECT-UNKNOWN'), 'REJECT-UNKNOWN');

  const agg = buildPredictionAnalytics([
    { final_decision: 'ACCEPT', waste_category: 'Pharmaceutical', mutual_information: 0.005, created_at: '2026-12-05T10:00:00Z' },
    { final_decision: 'REJECT-UNKNOWN', waste_category: null, mutual_information: 0.14, created_at: '2026-12-05T11:00:00Z' },
    { final_decision: 'HUMAN REVIEW', waste_category: 'Sharps', mutual_information: 0.31, created_at: '2026-12-06T09:00:00Z' },
    { final_decision: 'LOW QUALITY', waste_category: null, mutual_information: 0.09, created_at: '2026-12-06T10:00:00Z' },
  ]);
  assert.equal(agg.total, 4);
  assert.equal(agg.acceptCount, 1);
  assert.equal(agg.rejectUnknownCount, 1);
  assert.equal(agg.manualReviewCount, 1);
  assert.equal(agg.lowQualityCount, 1);
  assert.equal(agg.dailyTrends.length, 2);

  assert.equal(formatPredictedClassLabel({ predicted_class: 'syringe', final_decision: 'ACCEPT' }), 'syringe');
  assert.equal(formatPredictedClassLabel({ predicted_class: null, final_decision: 'LOW QUALITY' }), 'Withheld (Low Image Quality)');
  assert.equal(formatPredictedClassLabel({ predicted_class: null, final_decision: 'REJECT-UNKNOWN' }), 'Rejected (Unknown / OOD)');
  assert.equal(formatPredictedClassLabel({ predicted_class: null, final_decision: 'HUMAN REVIEW' }), 'Withheld (Manual Review)');
  assert.equal(formatPredictedClassLabel({ predicted_class: null, final_decision: 'NO OBJECTS DETECTED' }), 'No Biomedical Waste Detected');
  assert.equal(getNormalizedDecisionLabel('NO OBJECTS DETECTED'), 'NO OBJECTS DETECTED');
  assert.equal(DECISION_META['NO OBJECTS DETECTED'].label, 'NO OBJECTS DETECTED');

  const multiSummary = summarizeDetectedObjects({
    is_multi_object: true,
    final_decision: 'HUMAN REVIEW',
    detected_objects: [
      { object_number: 1, predicted_class: 'syringe', final_decision: 'ACCEPT', bbox: [10, 10, 100, 100] },
      { object_number: 2, predicted_class: null, final_decision: 'REJECT-UNKNOWN', bbox: [120, 20, 220, 130] },
      { object_number: 3, predicted_class: 'pill', final_decision: 'HUMAN REVIEW', bbox: [240, 30, 310, 110] },
    ],
  });
  assert.equal(multiSummary.totalObjects, 3);
  assert.equal(multiSummary.acceptedCount, 1);
  assert.equal(multiSummary.rejectedCount, 1);
  assert.equal(multiSummary.humanReviewCount, 1);
  assert.equal(multiSummary.isMultiObject, true);
  assert.equal(multiSummary.noObjectsDetected, false);

  const zeroSummary = summarizeDetectedObjects({
    final_decision: 'NO OBJECTS DETECTED',
    object_count: 0,
    detected_objects: [],
  });
  assert.equal(zeroSummary.totalObjects, 0);
  assert.equal(zeroSummary.noObjectsDetected, true);

  const panelSource = fs.readFileSync(
    path.join(frontendRoot, 'src/components/clinical/MultiObjectResultsPanel.jsx'),
    'utf-8'
  );
  assert.match(panelSource, /No biomedical waste objects detected/);
  assert.match(panelSource, /Multi-Object Detection Breakdown/);
});
