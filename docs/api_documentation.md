# SAFE-SORT REST API Documentation

Base URL: `http://127.0.0.1:5000/api`
Authentication: `Authorization: Bearer <jwt_token>`

## System Endpoints
- `GET /api/health` — Public health check verifying database connection (`SELECT 1`) and SQL engine dialect.
- `GET /api/model/status` — Returns real `ModelMetadata`, `weights_present`, `model_ready`, `ood_version`, `feature_bank_samples`, and `verified_class_names`.
- `GET /api/dataset/status` — Returns real `DatasetMetadata`, dataset readiness, verified class count, and processed split status.

## Authentication Endpoints
- `POST /api/auth/register` — Public registration for `operator` (active immediately) or `supervisor` (`pending_approval`). Rejects `admin` (`403`).
- `POST /api/auth/login` — Authenticates active users via email/password and returns signed JWT + sanitized user object.
- `POST /api/auth/logout` — Authenticated endpoint; increments `token_version` to revoke the current JWT immediately.
- `GET /api/auth/me` — Returns current authenticated user profile.
- `POST /api/auth/forgot-password` — Generates a 30-minute SHA-256 hashed reset token without leaking email existence.
- `POST /api/auth/reset-password` — Validates reset token, updates password hash, and invalidates existing JWTs.

## Administrator Endpoints (`role: admin`)
- `GET /api/admin/dashboard` — Live counts (users, pending approvals, predictions, pending reviews, recent logs).
- `GET /api/admin/users` — List users with `role`, `status`, and `search` filters.
- `POST /api/admin/users` — Create user with role and status.
- `PATCH /api/admin/users/:id` — Approve/reject supervisors, activate/deactivate accounts, or update roles (self-demotion/deactivation blocked).
- `GET /api/admin/predictions` — List all predictions with operator details.
- `GET /api/admin/reviews` — List all supervisor review records.
- `GET /api/admin/model-status` — Read-only `ModelMetadata` inspection.
- `GET /api/admin/dataset` & `PATCH /api/admin/dataset` — Inspect/update `DatasetMetadata`.
- `GET /api/admin/logs` — Latest 100 audited `ActivityLog` records.
- `GET /api/admin/analytics` — Real database aggregations for decisions, waste groups, reviews, and roles.

## Operator Endpoints (`role: operator`)
- `GET /api/operator/dashboard` — Personal prediction counts and recent predictions.
- `GET /api/operator/predictions` — Personal prediction history.
- `POST /api/predictions` — Multipart image upload (`image`). Executes file validation, image quality & suitability checks, EfficientNet-B0 inference, penultimate embedding cosine k-NN similarity against the training gallery, Energy OOD scoring, 20-pass MC Dropout uncertainty, Temperature Scaling, Multi-Signal Decision Engine (`ACCEPT` / `MANUAL REVIEW` [`HUMAN REVIEW`] / `REJECT-UNKNOWN`), and Grad-CAM. Returns persisted prediction JSON including `top_3_predictions`, `max_softmax_prob`, `predictive_entropy`, `normalized_entropy`, `mutual_information`, `energy_score`, `ood_score`, `feature_similarity`, `reliability_score`, `image_quality_status`, `signal_disagreement`, `decision_category`, `final_decision`, and `rejection_reason`.
- `POST /api/predictions/:id/request-review` — Escalate own prediction to pending supervisor review queue.
- `GET /api/predictions/:id` — Retrieve full prediction details and review record (operators restricted strictly to their own records).
- `GET /api/predictions/:id/analysis` — Dedicated uncertainty, open-set OOD, feature similarity, top-3 class probabilities, and decision breakdown JSON.
- `GET /api/predictions/:id/image` & `GET /api/predictions/:id/gradcam` — Authorized binary image and Grad-CAM retrieval.

## Supervisor Endpoints (`role: supervisor`)
- `GET /api/reviewer/dashboard` — Pending, approved, corrected, and rejected review counts.
- `GET /api/reviewer/pending` — Pending human verification queue.
- `GET /api/reviewer/history` — Completed reviews history.
- `POST /api/reviewer/review/:id` — Record `approved`, `corrected`, or `rejected` decision, verified class, comments, reviewer ID, and timestamp (stored for curated retraining).
