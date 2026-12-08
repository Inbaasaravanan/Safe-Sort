import { useState } from 'react';
import { AlertCircle, Eye, EyeOff } from 'lucide-react';

export function FormField({
  id,
  label,
  required = false,
  error = '',
  helperText = '',
  children,
}) {
  return (
    <div className="form-field">
      {label && (
        <label htmlFor={id} className="form-label">
          <span>{label}</span>
          {required && <span className="form-required" aria-hidden="true">*</span>}
        </label>
      )}
      {children}
      {error ? (
        <div className="form-error" role="alert">
          <AlertCircle size={14} aria-hidden="true" />
          <span>{error}</span>
        </div>
      ) : (
        helperText && <span className="form-helper">{helperText}</span>
      )}
    </div>
  );
}

export function TextField({
  id,
  name,
  label,
  type = 'text',
  value,
  onChange,
  onBlur,
  placeholder = '',
  required = false,
  disabled = false,
  error = '',
  helperText = '',
  icon: Icon = null,
  autoComplete = '',
  ...rest
}) {
  const inputClasses = [
    'form-input',
    Icon ? 'has-left-icon' : '',
    error ? 'is-invalid' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <FormField
      id={id}
      label={label}
      required={required}
      error={error}
      helperText={helperText}
    >
      <div className="form-input-wrapper">
        {Icon && (
          <span className="form-input-icon" aria-hidden="true">
            <Icon size={16} />
          </span>
        )}
        <input
          id={id}
          name={name || id}
          type={type}
          value={value}
          onChange={onChange}
          onBlur={onBlur}
          placeholder={placeholder}
          disabled={disabled}
          autoComplete={autoComplete}
          aria-invalid={Boolean(error)}
          className={inputClasses}
          {...rest}
        />
      </div>
    </FormField>
  );
}

export function PasswordField({
  id,
  name,
  label,
  value,
  onChange,
  onBlur,
  placeholder = '',
  required = false,
  disabled = false,
  error = '',
  helperText = '',
  icon: Icon = null,
  autoComplete = 'current-password',
}) {
  const [visible, setVisible] = useState(false);

  const inputClasses = [
    'form-input',
    'has-right-action',
    Icon ? 'has-left-icon' : '',
    error ? 'is-invalid' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <FormField
      id={id}
      label={label}
      required={required}
      error={error}
      helperText={helperText}
    >
      <div className="form-input-wrapper">
        {Icon && (
          <span className="form-input-icon" aria-hidden="true">
            <Icon size={16} />
          </span>
        )}
        <input
          id={id}
          name={name || id}
          type={visible ? 'text' : 'password'}
          value={value}
          onChange={onChange}
          onBlur={onBlur}
          placeholder={placeholder}
          disabled={disabled}
          autoComplete={autoComplete}
          aria-invalid={Boolean(error)}
          className={inputClasses}
        />
        <button
          type="button"
          className="form-input-action"
          onClick={() => setVisible((prev) => !prev)}
          aria-label={visible ? 'Hide password' : 'Show password'}
          title={visible ? 'Hide password' : 'Show password'}
        >
          {visible ? <EyeOff size={16} /> : <Eye size={16} />}
        </button>
      </div>
    </FormField>
  );
}

export function SelectField({
  id,
  name,
  label,
  value,
  onChange,
  options = [],
  required = false,
  disabled = false,
  error = '',
  helperText = '',
}) {
  return (
    <FormField
      id={id}
      label={label}
      required={required}
      error={error}
      helperText={helperText}
    >
      <select
        id={id}
        name={name || id}
        value={value}
        onChange={onChange}
        disabled={disabled}
        aria-invalid={Boolean(error)}
        className={`form-select ${error ? 'is-invalid' : ''}`}
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </FormField>
  );
}

export function TextareaField({
  id,
  name,
  label,
  value,
  onChange,
  placeholder = '',
  rows = 3,
  required = false,
  disabled = false,
  error = '',
  helperText = '',
}) {
  return (
    <FormField
      id={id}
      label={label}
      required={required}
      error={error}
      helperText={helperText}
    >
      <textarea
        id={id}
        name={name || id}
        value={value}
        onChange={onChange}
        placeholder={placeholder}
        rows={rows}
        disabled={disabled}
        aria-invalid={Boolean(error)}
        className={`form-textarea ${error ? 'is-invalid' : ''}`}
      />
    </FormField>
  );
}
