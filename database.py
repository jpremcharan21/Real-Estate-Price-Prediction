
import sqlite3
import pandas as pd
import hashlib
import secrets
import hmac


def connect_db():
    return sqlite3.connect("real_estate_history.db")


# PASSWORD HASHING
def hash_password(password, salt):

    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        200000
    ).hex()


# CREATE TABLES AND MIGRATE OLD DATABASE
def create_table():

    conn = connect_db()
    cursor = conn.cursor()

    # Create users table if it does not exist
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL DEFAULT '',
            password_hash TEXT,
            salt TEXT
        )
    """)

    # Check existing users columns
    cursor.execute("PRAGMA table_info(users)")
    user_columns = [
        column[1] for column in cursor.fetchall()
    ]

    # Add missing columns without deleting old data
    if "password" not in user_columns:
        cursor.execute("""
            ALTER TABLE users
            ADD COLUMN password TEXT NOT NULL DEFAULT ''
        """)

    if "password_hash" not in user_columns:
        cursor.execute("""
            ALTER TABLE users
            ADD COLUMN password_hash TEXT
        """)

    if "salt" not in user_columns:
        cursor.execute("""
            ALTER TABLE users
            ADD COLUMN salt TEXT
        """)

    # Migrate existing plaintext passwords to hashed passwords
    cursor.execute("""
        SELECT id, password
        FROM users
        WHERE password_hash IS NULL
    """)

    old_users = cursor.fetchall()

    for user_id, old_password in old_users:

        if old_password is not None and old_password != "":

            salt = secrets.token_bytes(16)

            password_hash = hash_password(
                old_password,
                salt
            )

            cursor.execute("""
                UPDATE users
                SET password_hash = ?,
                    salt = ?,
                    password = ''
                WHERE id = ?
            """, (
                password_hash,
                salt.hex(),
                user_id
            ))

    # Create predictions table if missing
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            house_age REAL,
            distance REAL,
            convenience_stores INTEGER,
            estimated_price REAL,
            user_id INTEGER
        )
    """)

    # Add user_id if old predictions table does not have it
    cursor.execute("PRAGMA table_info(predictions)")

    prediction_columns = [
        column[1] for column in cursor.fetchall()
    ]

    if "user_id" not in prediction_columns:

        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN user_id INTEGER
        """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_predictions_user
        ON predictions(user_id)
    """)

    conn.commit()
    conn.close()


# REGISTER USER
def register_user(username, password):

    username = username.strip()

    if not username or len(username) < 3:
        return False, "Username must contain at least 3 characters."

    if len(username) > 30:
        return False, "Username cannot exceed 30 characters."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    salt = secrets.token_bytes(16)

    password_hash = hash_password(
        password,
        salt
    )

    conn = connect_db()
    cursor = conn.cursor()

    try:

        cursor.execute("""
            INSERT INTO users
            (username, password, password_hash, salt)
            VALUES (?, '', ?, ?)
        """, (
            username,
            password_hash,
            salt.hex()
        ))

        conn.commit()

        return True, "Account created successfully!"

    except sqlite3.IntegrityError:

        return False, "Username already exists."

    finally:

        conn.close()


# LOGIN USER
def authenticate_user(username, password):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, username, password_hash, salt
        FROM users
        WHERE username = ?
    """, (username.strip(),))

    user = cursor.fetchone()

    conn.close()

    if user is None:
        return None

    user_id, saved_username, saved_hash, saved_salt = user

    if not saved_hash or not saved_salt:
        return None

    salt = bytes.fromhex(saved_salt)

    entered_hash = hash_password(
        password,
        salt
    )

    if hmac.compare_digest(
        entered_hash,
        saved_hash
    ):

        return {
            "id": user_id,
            "username": saved_username
        }

    return None


# SAVE PREDICTION
def save_prediction(
    user_id,
    house_age,
    distance,
    stores,
    price
):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions
        (
            user_id,
            house_age,
            distance,
            convenience_stores,
            estimated_price
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        user_id,
        house_age,
        distance,
        stores,
        price
    ))

    conn.commit()
    conn.close()


# GET USER PREDICTIONS
def get_predictions(user_id):

    conn = connect_db()

    df = pd.read_sql_query(
        """
        SELECT *
        FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
        """,
        conn,
        params=(user_id,)
    )

    conn.close()

    return df
