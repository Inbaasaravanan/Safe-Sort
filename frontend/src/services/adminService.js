import apiClient from './api';

export async function fetchAdminDashboard() {
  const response = await apiClient.get('/admin/dashboard');
  return response.data;
}

export async function fetchAdminUsers(params = {}) {
  const response = await apiClient.get('/admin/users', { params });
  return response.data;
}

export async function createAdminUser(payload) {
  const response = await apiClient.post('/admin/users', payload);
  return response.data;
}

export async function updateAdminUser(userId, payload) {
  const response = await apiClient.patch(`/admin/users/${userId}`, payload);
  return response.data;
}

export async function fetchAdminPredictions() {
  const response = await apiClient.get('/admin/predictions');
  return response.data;
}

export async function fetchAdminReviews() {
  const response = await apiClient.get('/admin/reviews');
  return response.data;
}

export async function fetchAdminModelStatus() {
  const response = await apiClient.get('/admin/model-status');
  return response.data;
}

export async function fetchAdminDataset() {
  const response = await apiClient.get('/admin/dataset');
  return response.data;
}

export async function updateAdminDataset(payload) {
  const response = await apiClient.patch('/admin/dataset', payload);
  return response.data;
}

export async function fetchAdminLogs() {
  const response = await apiClient.get('/admin/logs');
  return response.data;
}

export async function fetchAdminAnalytics() {
  const response = await apiClient.get('/admin/analytics');
  return response.data;
}
