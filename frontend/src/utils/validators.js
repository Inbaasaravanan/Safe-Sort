const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function validateEmail(email) {
  if (!email || !email.trim()) {
    return 'Email address is required.';
  }
  if (!EMAIL_REGEX.test(email.trim())) {
    return 'Please enter a valid email address.';
  }
  return '';
}

export function validatePassword(password, { minLength = 8, requiredOnly = false } = {}) {
  if (!password) {
    return 'Password is required.';
  }
  if (requiredOnly) {
    return '';
  }
  if (password.length < minLength) {
    return `Password must be at least ${minLength} characters long.`;
  }
  if (!/[A-Za-z]/.test(password) || !/[0-9]/.test(password)) {
    return 'Password must contain at least one letter and one number.';
  }
  return '';
}

export function validateFullName(name) {
  if (!name || !name.trim()) {
    return 'Full name is required.';
  }
  if (name.trim().length < 2) {
    return 'Full name must be at least 2 characters.';
  }
  return '';
}

export function validateImageFile(file, maxBytes = 10 * 1024 * 1024) {
  if (!file) {
    return 'Please select an image file.';
  }
  const allowedTypes = ['image/jpeg', 'image/png', 'image/webp'];
  const nameLower = (file.name || '').toLowerCase();
  const hasAllowedExt =
    nameLower.endsWith('.jpg') ||
    nameLower.endsWith('.jpeg') ||
    nameLower.endsWith('.png') ||
    nameLower.endsWith('.webp');
  if (!allowedTypes.includes(file.type) && !(file.type === '' && hasAllowedExt)) {
    return 'Only JPG, PNG, and WEBP image files are supported.';
  }
  if (file.size <= 0) {
    return 'Selected image file is empty (0 bytes).';
  }
  if (file.size > maxBytes) {
    return 'Image file size must not exceed 10 MB.';
  }
  return '';
}
