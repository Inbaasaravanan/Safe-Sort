import apiClient from './api';

export async function loginRequest(credentials) {
  const response = await apiClient.post('/auth/login', {
    email: credentials.email.trim(),
    password: credentials.password,
    remember_me: Boolean(credentials.rememberMe),
  });
  return response.data;
}

export async function registerRequest(payload) {
  // Only operator or supervisor_request are permitted from registration;
  // privileged roles and account approval are enforced strictly on the backend.
  const response = await apiClient.post('/auth/register', {
    name: payload.name.trim(),
    email: payload.email.trim(),
    password: payload.password,
    requested_role: payload.requestedRole,
  });
  return response.data;
}

export async function logoutRequest() {
  const response = await apiClient.post('/auth/logout');
  return response.data;
}

export async function fetchCurrentUser() {
  const response = await apiClient.get('/auth/me');
  return response.data;
}

export async function forgotPasswordRequest(email) {
  const response = await apiClient.post('/auth/forgot-password', {
    email: email.trim(),
  });
  return response.data;
}

export async function resetPasswordRequest({ token, password }) {
  const response = await apiClient.post('/auth/reset-password', {
    token,
    password,
  });
  return response.data;
}
