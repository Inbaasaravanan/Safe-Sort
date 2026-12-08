/**
 * Pure real-data computation utilities transforming backend prediction arrays
 * into inspection summary counts, waste distributions, uncertainty histograms,
 * daily time trends, and downloadable CSV reports without modifying APIs.
 */

export function getNormalizedDecisionLabel(decision) {
  if (decision === 'ACCEPT') return 'ACCEPT';
  if (decision === 'REJECT-UNKNOWN') return 'REJECT-UNKNOWN';
  if (decision === 'HUMAN REVIEW' || decision === 'MANUAL REVIEW' || decision === 'REJECT-UNCERTAIN') {
    return 'MANUAL REVIEW';
  }
  return decision || 'UNKNOWN';
}

export function formatPredictedClassLabel(record) {
  if (!record) return '—';
  if (record.predicted_class) return record.predicted_class;
  const norm = getNormalizedDecisionLabel(record.final_decision || record.decision_category);
  if (norm === 'REJECT-UNKNOWN') return 'Rejected (Unknown / OOD)';
  if (norm === 'MANUAL REVIEW') return 'Withheld (Manual Review)';
  return 'Rejected / Withheld';
}

export function buildPredictionAnalytics(predictions = []) {
  let acceptCount = 0;
  let rejectUnknownCount = 0;
  let manualReviewCount = 0;
  const categoryMap = new Map();
  const dateMap = new Map();

  const uncertaintyBuckets = [
    { bucket: 'Low (< 0.02)', min: 0, max: 0.02, count: 0 },
    { bucket: 'Guarded (0.02–0.08)', min: 0.02, max: 0.08, count: 0 },
    { bucket: 'Moderate (0.08–0.25)', min: 0.08, max: 0.25, count: 0 },
    { bucket: 'High (>= 0.25)', min: 0.25, max: Infinity, count: 0 },
  ];

  for (const row of predictions) {
    const norm = getNormalizedDecisionLabel(row?.final_decision || row?.decision_category);
    if (norm === 'ACCEPT') acceptCount += 1;
    else if (norm === 'REJECT-UNKNOWN') rejectUnknownCount += 1;
    else manualReviewCount += 1;

    if (row?.waste_category) {
      categoryMap.set(row.waste_category, (categoryMap.get(row.waste_category) || 0) + 1);
    }

    const mi = Number(row?.mutual_information);
    if (!Number.isNaN(mi) && row?.mutual_information !== null && row?.mutual_information !== undefined) {
      const target = uncertaintyBuckets.find((b) => mi >= b.min && mi < b.max) || uncertaintyBuckets[3];
      target.count += 1;
    }

    if (row?.created_at) {
      const parsed = new Date(row.created_at);
      if (!Number.isNaN(parsed.getTime())) {
        const dayKey = parsed.toISOString().slice(0, 10);
        if (!dateMap.has(dayKey)) {
          dateMap.set(dayKey, { date: dayKey, total: 0, accepted: 0, rejectedOrReview: 0 });
        }
        const entry = dateMap.get(dayKey);
        entry.total += 1;
        if (norm === 'ACCEPT') entry.accepted += 1;
        else entry.rejectedOrReview += 1;
      }
    }
  }

  const decisionDistribution = [
    { name: 'ACCEPT', count: acceptCount },
    { name: 'MANUAL REVIEW', count: manualReviewCount },
    { name: 'REJECT-UNKNOWN', count: rejectUnknownCount },
  ].filter((d) => d.count > 0);

  const categoryDistribution = Array.from(categoryMap.entries())
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count);

  const dailyTrends = Array.from(dateMap.values()).sort((a, b) => a.date.localeCompare(b.date));

  return {
    total: predictions.length,
    acceptCount,
    rejectUnknownCount,
    manualReviewCount,
    decisionDistribution,
    categoryDistribution,
    uncertaintyDistribution: uncertaintyBuckets.map(({ bucket, count }) => ({ name: bucket, count })),
    dailyTrends,
  };
}

export function exportPredictionsToCsv(rows = [], filenamePrefix = 'safe_sort_inspections') {
  if (!rows || rows.length === 0) return false;

  const headers = [
    'id',
    'user_id',
    'predicted_class',
    'waste_category',
    'raw_confidence',
    'calibrated_confidence',
    'mutual_information',
    'predictive_entropy',
    'normalized_entropy',
    'energy_score',
    'feature_similarity',
    'ood_score',
    'ood_status',
    'reliability_score',
    'image_quality_status',
    'final_decision',
    'rejection_reason',
    'created_at',
  ];

  const csvLines = [
    headers.join(','),
    ...rows.map((row) =>
      headers
        .map((key) => {
          const val = row?.[key] ?? '';
          const escaped = String(val).replace(/"/g, '""');
          return `"${escaped}"`;
        })
        .join(',')
    ),
  ];

  const blob = new Blob([csvLines.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${filenamePrefix}_${new Date().toISOString().slice(0, 10)}.csv`;
  anchor.click();
  URL.revokeObjectURL(url);
  return true;
}
