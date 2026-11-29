import os
import hmac
import sqlite3
import hashlib

DB_PATH = "usuarios.db"


def _gerar_hash(senha: str, salt: bytes | None = None) -> str:
    if salt is None:
        salt = os.urandom(16)
    chave = hashlib.pbkdf2_hmac("sha256", senha.encode("utf-8"), salt, 100_000)
    return f"{salt.hex()}:{chave.hex()}"


def _verificar_hash(senha: str, hash_armazenado: str) -> bool:
    try:
        salt_hex, chave_hex = hash_armazenado.split(":")
        salt = bytes.fromhex(salt_hex)
        nova_chave = hashlib.pbkdf2_hmac("sha256", senha.encode("utf-8"), salt, 100_000)
        return hmac.compare_digest(nova_chave.hex(), chave_hex)
    except Exception:
        return False


def inicializar_banco():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS usuarios (
            username TEXT PRIMARY KEY,
            senha_hash TEXT NOT NULL,
            perfil TEXT NOT NULL DEFAULT 'usuario'
        )
    """)
    # Cria o admin padrão (lê do .env ou usa admin/123456) se ainda não existir
    admin_user = os.getenv("APP_USER", "admin")
    admin_pass = os.getenv("APP_PASSWORD", "123456")
    c.execute("SELECT 1 FROM usuarios WHERE username = ?", (admin_user,))
    if not c.fetchone():
        c.execute(
            "INSERT INTO usuarios (username, senha_hash, perfil) VALUES (?, ?, ?)",
            (admin_user, _gerar_hash(admin_pass), "admin"),
        )
    conn.commit()
    conn.close()


def autenticar_usuario(username: str, senha: str) -> str | None:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT senha_hash, perfil FROM usuarios WHERE username = ?", (username,))
    row = c.fetchone()
    conn.close()
    if row and _verificar_hash(senha, row[0]):
        return row[1]  # Retorna 'admin' ou 'usuario'
    return None


def criar_usuario(username: str, senha: str, perfil: str = "usuario") -> tuple[bool, str]:
    username = username.strip()
    if not username or not senha:
        return False, "Usuário e senha são obrigatórios."
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO usuarios (username, senha_hash, perfil) VALUES (?, ?, ?)",
            (username, _gerar_hash(senha), perfil),
        )
        conn.commit()
        conn.close()
        return True, f"Usuário '{username}' criado com sucesso."
    except sqlite3.IntegrityError:
        return False, f"O usuário '{username}' já existe."


def listar_usuarios() -> list[tuple[str, str]]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT username, perfil FROM usuarios ORDER BY username")
    rows = c.fetchall()
    conn.close()
    return rows


def excluir_usuario(username: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM usuarios WHERE username = ?", (username,))
    conn.commit()
    conn.close()