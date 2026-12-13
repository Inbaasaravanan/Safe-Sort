import apiClient from './api';

export async function fetchOperatorDashboard() {
  const response = await apiClient.get('/operator/dashboard');
  return response.data;
}

export async function fetchOperatorPredictions() {
  const response = await apiClient.get('/operator/predictions');
  return response.data;
}

export async function submitPredictionImage(file, inspectionMode = 'auto') {
  const formData = new FormData();
  formData.append('image', file);
  if (inspectionMode) {
    formData.append('inspection_mode', inspectionMode);
  }
  const response = await apiClient.post('/predictions', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 180000,
  });
  return response.data;
}

export async function fetchPredictionDetail(predictionId) {
  const response = await apiClient.get(`/predictions/${predictionId}`);
  return response.data;
}

export async function fetchPredictionAnalysis(predictionId) {
  const response = await apiClient.get(`/predictions/${predictionId}/analysis`);
  return response.data;
}

export async function requestPredictionReview(predictionId) {
  const response = await apiClient.post(`/predictions/${predictionId}/request-review`);
  return response.data;
}

export async function fetchAuthorizedImageUrl(endpointPath) {
  const response = await apiClient.get(endpointPath, { responseType: 'blob' });
  return URL.createObjectURL(response.data);
}
