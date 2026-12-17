"""Local-console commands for secure identity bootstrap and password recovery."""
from __future__ import annotations

import argparse
from getpass import getpass

from src.security import auth


def _new_password() -> str:
    first = getpass("New password (12–128 characters): ")
    second = getpass("Repeat new password: ")
    if first != second:
        raise SystemExit("Passwords do not match.")
    try:
        return auth.validate_password(first)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Horizon local identity administration")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bootstrap-platform-admin", help="create the first platform administrator")
    commands.add_parser("reset-password", help="reset one account password from the trusted host console")
    args = parser.parse_args()

    auth.initialize_database()
    if args.command == "bootstrap-platform-admin":
        email = input("Administrator email: ").strip()
        display_name = input("Display name: ").strip()
        password = _new_password()
        try:
            user_id = auth.create_initial_platform_admin(email, display_name, password)
        except (auth.SecurityError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Platform administrator created: {user_id}")
        print("No organization or workspace access is granted implicitly.")
        return 0

    email = input("Account email: ").strip()
    password = _new_password()
    try:
        user_id = auth.reset_user_password(email, password)
    except (auth.SecurityError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Password reset; all existing sessions revoked for user {user_id}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
