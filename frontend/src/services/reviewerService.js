import apiClient from './api';

export async function fetchReviewerDashboard() {
  const response = await apiClient.get('/reviewer/dashboard');
  return response.data;
}

export async function fetchPendingReviews() {
  const response = await apiClient.get('/reviewer/pending');
  return response.data;
}

export async function fetchReviewHistory() {
  const response = await apiClient.get('/reviewer/history');
  return response.data;
}

export async function submitReviewDecision(predictionId, payload) {
  const response = await apiClient.post(`/reviewer/review/${predictionId}`, payload);
  return response.data;
}
