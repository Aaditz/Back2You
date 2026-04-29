"""
Run this script once to set an existing user as admin, or create a new admin account.

Usage:
    python make_admin.py <email>

Example:
    python make_admin.py admin@kristujayanti.com
"""

import sys
from werkzeug.security import generate_password_hash
from db import get_db_connection, init_db

def make_admin(email):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    # Check if user exists
    cursor.execute("SELECT * FROM users WHERE email=?", (email,))
    user = cursor.fetchone()

    if user:
        cursor.execute("UPDATE users SET is_admin=1, verified=1 WHERE email=?", (email,))
        conn.commit()
        print(f"✅ User '{email}' is now an admin.")
    else:
        # Create a new admin user (prompt for password)
        password = input(f"User '{email}' not found. Enter a password to create admin account: ").strip()
        if not password:
            print("❌ No password entered. Aborted.")
            conn.close()
            return
        hashed = generate_password_hash(password)
        cursor.execute(
            "INSERT INTO users (email, password, verified, is_admin) VALUES (?,?,1,1)",
            (email, hashed)
        )
        conn.commit()
        print(f"✅ Admin account created for '{email}'.")

    conn.close()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python make_admin.py <email>")
        sys.exit(1)
    make_admin(sys.argv[1])
