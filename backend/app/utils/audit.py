from app.extensions import db
from app.models import ActivityLog


def log_activity(user_id: int | None, action: str, description: str) -> None:
    entry = ActivityLog(
        user_id=user_id,
        action=action,
        description=description,
    )
    db.session.add(entry)
