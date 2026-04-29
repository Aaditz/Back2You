import sqlite3
import os
import shutil

DB_PATH = "instance/users.db"
UPLOAD_FOLDER = "static/uploads"


def connect():
    return sqlite3.connect(DB_PATH)


# ─────────────────────────────────────────────
# 1. RESET SYSTEM (KEEP ADMIN ONLY)
# ─────────────────────────────────────────────
def reset_system_keep_admin():
    conn = connect()
    cursor = conn.cursor()

    print("⚠️ Resetting system (keeping admin only)...")

    # Delete dependent data first
    cursor.execute("DELETE FROM messages")
    cursor.execute("DELETE FROM matches")
    cursor.execute("DELETE FROM item_images")
    cursor.execute("DELETE FROM items")

    # Delete non-admin users
    cursor.execute("DELETE FROM users WHERE is_admin = 0")

    # Reset auto increment
    tables = ["users", "items", "matches", "messages", "item_images"]
    for table in tables:
        cursor.execute(f"DELETE FROM sqlite_sequence WHERE name='{table}'")

    conn.commit()
    conn.close()

    # Clear uploads folder
    if os.path.exists(UPLOAD_FOLDER):
        shutil.rmtree(UPLOAD_FOLDER)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    print("✅ System reset complete (admin preserved)")


# ─────────────────────────────────────────────
# 2. DELETE ALL POSTS + IMAGES ONLY
# ─────────────────────────────────────────────
def delete_posts_and_images():
    conn = connect()
    cursor = conn.cursor()

    print("⚠️ Deleting all posts and images...")

    cursor.execute("DELETE FROM messages")
    cursor.execute("DELETE FROM matches")
    cursor.execute("DELETE FROM item_images")
    cursor.execute("DELETE FROM items")

    # Reset related tables
    tables = ["items", "matches", "messages", "item_images"]
    for table in tables:
        cursor.execute(f"DELETE FROM sqlite_sequence WHERE name='{table}'")

    conn.commit()
    conn.close()

    # Clear uploads
    if os.path.exists(UPLOAD_FOLDER):
        shutil.rmtree(UPLOAD_FOLDER)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    print("✅ All posts and images deleted (users untouched)")


# ─────────────────────────────────────────────
# 3. FULL WIPE (DELETE EVERYTHING)
# ─────────────────────────────────────────────
def delete_everything():
    conn = connect()
    cursor = conn.cursor()

    print("⚠️ FULL WIPE: Deleting EVERYTHING...")

    cursor.execute("DELETE FROM messages")
    cursor.execute("DELETE FROM matches")
    cursor.execute("DELETE FROM item_images")
    cursor.execute("DELETE FROM items")
    cursor.execute("DELETE FROM users")

    # Reset all IDs
    tables = ["users", "items", "matches", "messages", "item_images"]
    for table in tables:
        cursor.execute(f"DELETE FROM sqlite_sequence WHERE name='{table}'")

    conn.commit()
    conn.close()

    # Clear uploads
    if os.path.exists(UPLOAD_FOLDER):
        shutil.rmtree(UPLOAD_FOLDER)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    print("💀 Database fully wiped")


# ─────────────────────────────────────────────
# MENU
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("""
======== ADMIN CLEANUP MENU ========

1. Reset system (keep admin only)
2. Delete all posts & images only
3. FULL WIPE (delete everything)

===================================
    """)

    choice = input("Enter choice: ")

    if choice == "1":
        confirm = input("Type RESET to confirm: ")
        if confirm == "RESET":
            reset_system_keep_admin()
        else:
            print("❌ Cancelled")

    elif choice == "2":
        confirm = input("Type DELETE to confirm: ")
        if confirm == "DELETE":
            delete_posts_and_images()
        else:
            print("❌ Cancelled")

    elif choice == "3":
        confirm = input("Type WIPE to confirm: ")
        if confirm == "WIPE":
            delete_everything()
        else:
            print("❌ Cancelled")

    else:
        print("❌ Invalid choice")