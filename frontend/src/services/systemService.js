import apiClient from './api';

export async function checkBackendHealth() {
  const response = await apiClient.get('/health');
  return response.data;
}

export async function fetchModelStatus() {
  const response = await apiClient.get('/model/status');
  return response.data;
}

export async function fetchDatasetStatus() {
  const response = await apiClient.get('/dataset/status');
  return response.data;
}
