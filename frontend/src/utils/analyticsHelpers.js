/**
 * Pure real-data computation utilities transforming backend prediction arrays
 * into inspection summary counts, waste distributions, uncertainty histograms,
 * daily time trends, and downloadable CSV reports without modifying APIs.
 */

export function getNormalizedDecisionLabel(decision) {
  if (decision === 'ACCEPT') return 'ACCEPT';
  if (decision === 'REJECT-UNKNOWN') return 'REJECT-UNKNOWN';
  if (decision === 'LOW QUALITY') return 'LOW QUALITY';
  if (decision === 'NO OBJECTS DETECTED') return 'NO OBJECTS DETECTED';
  if (decision === 'HUMAN REVIEW' || decision === 'MANUAL REVIEW' || decision === 'REJECT-UNCERTAIN') {
    return 'MANUAL REVIEW';
  }
  return decision || 'UNKNOWN';
}

export function formatPredictedClassLabel(record) {
  if (!record) return '—';
  if (record.predicted_class) return record.predicted_class;
  const norm = getNormalizedDecisionLabel(record.final_decision || record.decision_category);
  if (norm === 'NO OBJECTS DETECTED') return 'No Biomedical Waste Detected';
  if (norm === 'REJECT-UNKNOWN') return 'Rejected (Unknown / OOD)';
  if (norm === 'LOW QUALITY') return 'Withheld (Low Image Quality)';
  if (norm === 'MANUAL REVIEW') return 'Withheld (Manual Review)';
  return 'Rejected / Withheld';
}

export function summarizeDetectedObjects(prediction) {
  const objects = Array.isArray(prediction?.detected_objects) ? prediction.detected_objects : [];
  const summaryFromApi = prediction?.detection_summary || prediction?.quality_details?.detection_summary;

  if (prediction?.final_decision === 'NO OBJECTS DETECTED' || prediction?.object_count === 0) {
    return {
      totalObjects: 0,
      acceptedCount: 0,
      rejectedCount: 0,
      humanReviewCount: 0,
      lowQualityCount: 0,
      isMultiObject: false,
      noObjectsDetected: true,
      objects: [],
    };
  }

  let acceptedCount = 0;
  let rejectedCount = 0;
  let humanReviewCount = 0;
  let lowQualityCount = 0;

  for (const obj of objects) {
    const d = obj?.final_decision;
    if (d === 'ACCEPT') acceptedCount += 1;
    else if (d === 'REJECT-UNKNOWN' || d === 'REJECT-UNCERTAIN') rejectedCount += 1;
    else if (d === 'LOW QUALITY') lowQualityCount += 1;
    else humanReviewCount += 1;
  }

  const totalObjects = objects.length || summaryFromApi?.total_objects || (prediction?.object_count ?? 1);
  return {
    totalObjects,
    acceptedCount: objects.length ? acceptedCount : (summaryFromApi?.accepted_count ?? 0),
    rejectedCount: objects.length ? rejectedCount : (summaryFromApi?.rejected_count ?? 0),
    humanReviewCount: objects.length ? humanReviewCount : (summaryFromApi?.human_review_count ?? 0),
    lowQualityCount: objects.length ? lowQualityCount : (summaryFromApi?.low_quality_count ?? 0),
    isMultiObject: Boolean(prediction?.is_multi_object || objects.length >= 2),
    noObjectsDetected: totalObjects === 0,
    objects,
  };
}

export function buildPredictionAnalytics(predictions = []) {
  let acceptCount = 0;
  let rejectUnknownCount = 0;
  let manualReviewCount = 0;
  let lowQualityCount = 0;
  let noObjectsCount = 0;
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
    else if (norm === 'LOW QUALITY') lowQualityCount += 1;
    else if (norm === 'NO OBJECTS DETECTED') noObjectsCount += 1;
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
    { name: 'LOW QUALITY', count: lowQualityCount },
    { name: 'REJECT-UNKNOWN', count: rejectUnknownCount },
    { name: 'NO OBJECTS DETECTED', count: noObjectsCount },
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
    lowQualityCount,
    noObjectsCount,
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
