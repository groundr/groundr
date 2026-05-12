import sqlite3

def fix_db(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN is_verified BOOLEAN DEFAULT 0;")
        conn.commit()
        print(f"Added is_verified column to {db_path}")
    except sqlite3.OperationalError as e:
        if "duplicate column name" in str(e):
            print(f"Column is_verified already exists in {db_path}")
        else:
            print(f"Error: {e}")
    conn.close()

if __name__ == "__main__":
    import sys
    db_path = sys.argv[1] if len(sys.argv) > 1 else "groundr.db"
    fix_db(db_path)
