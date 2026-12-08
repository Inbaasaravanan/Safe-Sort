import argparse
from getpass import getpass

from app import create_app
from app.cli import provision_admin_account


def main():
    parser = argparse.ArgumentParser(
        description="Provision an Administrator account for SAFE-SORT."
    )
    parser.add_argument("--name", help="Administrator full name")
    parser.add_argument("--email", help="Administrator email address")
    parser.add_argument("--password", help="Administrator password")
    args = parser.parse_args()

    name = args.name or input("Administrator full name: ")
    email = args.email or input("Administrator email: ")
    password = args.password
    if not password:
        password = getpass("Administrator password: ")
        confirm = getpass("Confirm password: ")
        if password != confirm:
            raise SystemExit("Error: passwords do not match.")

    app = create_app()
    with app.app_context():
        user = provision_admin_account(name, email, password)
        print(
            f"Administrator ready -> id={user.id}, email={user.email}, role={user.role}, status={user.account_status}"
        )


if __name__ == "__main__":
    main()
