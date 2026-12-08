import io

from app.extensions import db
from app.models import Prediction, User
from tests.conftest import auth_headers


def _login(client, email: str, password: str):
    return client.post(
        "/api/auth/login",
        json={"email": email, "password": password, "remember_me": False},
    )


def test_health_and_model_status_endpoints(client):
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data["status"] == "ok"
    assert health_data["database"] == "connected"

    model_resp = client.get("/api/model/status")
    assert model_resp.status_code == 200
    model_data = model_resp.get_json()
    assert model_data["model_ready"] is False
    assert model_data["model_status"] == "not_ready"

    ds_resp = client.get("/api/dataset/status")
    assert ds_resp.status_code == 200
    assert "dataset_status" in ds_resp.get_json()


def test_registration_role_controls_and_supervisor_approval(client, admin_user):
    # Cannot self-register as admin
    admin_reg = client.post(
        "/api/auth/register",
        json={
            "name": "Fake Admin",
            "email": "fakeadmin@safesort.test",
            "password": "Password123",
            "requested_role": "admin",
        },
    )
    assert admin_reg.status_code == 403

    # Operator registers as active immediately
    op_reg = client.post(
        "/api/auth/register",
        json={
            "name": "Lab Operator",
            "email": "operator1@safesort.test",
            "password": "Password123",
            "requested_role": "operator",
        },
    )
    assert op_reg.status_code == 201
    assert op_reg.get_json()["user"]["role"] == "operator"
    assert op_reg.get_json()["user"]["account_status"] == "active"

    # Supervisor registers as pending_approval
    sup_reg = client.post(
        "/api/auth/register",
        json={
            "name": "Lab Supervisor",
            "email": "supervisor1@safesort.test",
            "password": "Password123",
            "requested_role": "supervisor",
        },
    )
    assert sup_reg.status_code == 201
    sup_user = sup_reg.get_json()["user"]
    assert sup_user["role"] == "supervisor"
    assert sup_user["account_status"] == "pending_approval"

    # Pending supervisor cannot log in yet
    pending_login = _login(client, "supervisor1@safesort.test", "Password123")
    assert pending_login.status_code == 403

    # Admin logs in and approves supervisor
    admin_login = _login(client, "admin@safesort.test", "AdminPass123")
    assert admin_login.status_code == 200
    admin_token = admin_login.get_json()["token"]

    approve_resp = client.patch(
        f"/api/admin/users/{sup_user['id']}",
        headers=auth_headers(admin_token),
        json={"account_status": "active"},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.get_json()["user"]["account_status"] == "active"

    # Approved supervisor can now log in
    sup_login = _login(client, "supervisor1@safesort.test", "Password123")
    assert sup_login.status_code == 200
    assert sup_login.get_json()["user"]["role"] == "supervisor"


def test_rbac_isolation_and_logout_revocation(client, app, admin_user):
    # Register two operators
    client.post(
        "/api/auth/register",
        json={
            "name": "Operator A",
            "email": "opa@safesort.test",
            "password": "Password123",
            "requested_role": "operator",
        },
    )
    client.post(
        "/api/auth/register",
        json={
            "name": "Operator B",
            "email": "opb@safesort.test",
            "password": "Password123",
            "requested_role": "operator",
        },
    )

    login_a = _login(client, "opa@safesort.test", "Password123").get_json()
    login_b = _login(client, "opb@safesort.test", "Password123").get_json()
    token_a = login_a["token"]
    token_b = login_b["token"]

    # Operator A blocked from admin and reviewer endpoints
    assert client.get("/api/admin/dashboard", headers=auth_headers(token_a)).status_code == 403
    assert client.get("/api/reviewer/pending", headers=auth_headers(token_a)).status_code == 403

    # Insert prediction owned by Operator A to test private isolation
    with app.app_context():
        user_a = User.query.filter_by(email="opa@safesort.test").first()
        pred = Prediction(
            user_id=user_a.id,
            image_path="sample.jpg",
            final_decision="HUMAN REVIEW",
            rejection_reason="Test record",
        )
        db.session.add(pred)
        db.session.commit()
        pred_id = pred.id

    assert (
        client.get(f"/api/predictions/{pred_id}", headers=auth_headers(token_a)).status_code
        == 200
    )
    assert (
        client.get(f"/api/predictions/{pred_id}", headers=auth_headers(token_b)).status_code
        == 403
    )

    # Logout invalidates token immediately
    logout_resp = client.post("/api/auth/logout", headers=auth_headers(token_a))
    assert logout_resp.status_code == 200
    assert client.get("/api/auth/me", headers=auth_headers(token_a)).status_code == 401


def test_prediction_endpoint_honestly_reports_model_not_ready(client):
    client.post(
        "/api/auth/register",
        json={
            "name": "Operator C",
            "email": "opc@safesort.test",
            "password": "Password123",
            "requested_role": "operator",
        },
    )
    token = _login(client, "opc@safesort.test", "Password123").get_json()["token"]

    resp = client.post(
        "/api/predictions",
        headers=auth_headers(token),
        data={"image": (io.BytesIO(b"fake-image-bytes"), "sample.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 503
    assert resp.get_json()["model_ready"] is False


def test_forgot_and_reset_password_flow(client, app):
    client.post(
        "/api/auth/register",
        json={
            "name": "Reset User",
            "email": "resetuser@safesort.test",
            "password": "OldPassword123",
            "requested_role": "operator",
        },
    )

    forgot_resp = client.post(
        "/api/auth/forgot-password",
        json={"email": "resetuser@safesort.test"},
    )
    assert forgot_resp.status_code == 200
    assert "reset_token" not in forgot_resp.get_json()

    # Simulate token generated in server logs via known hash check
    from datetime import datetime, timedelta, timezone
    from app.utils.security import hash_reset_token

    with app.app_context():
        user = User.query.filter_by(email="resetuser@safesort.test").first()
        assert user.reset_token_hash is not None
        raw_token = "test-reset-token-value-123"
        user.reset_token_hash = hash_reset_token(raw_token)
        user.reset_token_expires_at = datetime.now(timezone.utc) + timedelta(minutes=15)
        db.session.commit()

    reset_resp = client.post(
        "/api/auth/reset-password",
        json={"token": raw_token, "password": "NewPassword456"},
    )
    assert reset_resp.status_code == 200

    assert _login(client, "resetuser@safesort.test", "OldPassword123").status_code == 401
    assert _login(client, "resetuser@safesort.test", "NewPassword456").status_code == 200
