import axios from 'axios';

const rawBaseUrl = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000').replace(/\/+$/, '');
const API_BASE_URL = rawBaseUrl.endsWith('/api') ? rawBaseUrl : `${rawBaseUrl}/api`;

const TOKEN_STORAGE_KEY = 'safe_sort_auth_token';
const STORAGE_MODE_KEY = 'safe_sort_storage_mode';

export function getStoredToken() {
  return (
    window.localStorage.getItem(TOKEN_STORAGE_KEY) ||
    window.sessionStorage.getItem(TOKEN_STORAGE_KEY) ||
    null
  );
}

export function saveStoredToken(token, rememberMe = false) {
  clearStoredToken();
  if (!token) return;
  if (rememberMe) {
    window.localStorage.setItem(TOKEN_STORAGE_KEY, token);
    window.localStorage.setItem(STORAGE_MODE_KEY, 'local');
  } else {
    window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    window.localStorage.setItem(STORAGE_MODE_KEY, 'session');
  }
}

export function clearStoredToken() {
  window.localStorage.removeItem(TOKEN_STORAGE_KEY);
  window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  window.localStorage.removeItem(STORAGE_MODE_KEY);
}

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json',
  },
});

apiClient.interceptors.request.use((config) => {
  const token = getStoredToken();
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (!error.response) {
      return Promise.reject(
        new Error(
          `Cannot connect to the SAFE-SORT backend API (${API_BASE_URL}). Verify that the Flask server is running.`
        )
      );
    }

    const message =
      error.response.data?.error ||
      error.response.data?.message ||
      `Request failed with status ${error.response.status}.`;

    const enrichedError = new Error(message);
    enrichedError.status = error.response.status;
    enrichedError.data = error.response.data;
    return Promise.reject(enrichedError);
  }
);

export { API_BASE_URL };
export default apiClient;
