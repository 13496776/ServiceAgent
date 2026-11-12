from __future__ import annotations

import os
import re
import sqlite3
import hashlib
import hmac
import json
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS customers (
  id INTEGER PRIMARY KEY AUTOINCREMENT, customer_no TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL, phone TEXT, email TEXT, status TEXT NOT NULL DEFAULT 'active',
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS products (
  id INTEGER PRIMARY KEY AUTOINCREMENT, product_no TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL, category TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
  specifications TEXT NOT NULL DEFAULT '', recommendation_priority INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
  id INTEGER PRIMARY KEY AUTOINCREMENT, order_no TEXT NOT NULL UNIQUE,
  customer_id INTEGER NOT NULL REFERENCES customers(id), product_id INTEGER NOT NULL REFERENCES products(id),
  quantity INTEGER NOT NULL DEFAULT 1 CHECK (quantity > 0),
  status TEXT NOT NULL, total_amount NUMERIC NOT NULL, refundable INTEGER NOT NULL DEFAULT 0,
  placed_at TEXT NOT NULL, eta TEXT, address TEXT
);
CREATE TABLE IF NOT EXISTS shipments (
  id INTEGER PRIMARY KEY AUTOINCREMENT, order_id INTEGER NOT NULL REFERENCES orders(id),
  carrier TEXT NOT NULL, tracking_no TEXT NOT NULL UNIQUE, status TEXT NOT NULL,
  last_location TEXT, eta TEXT, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS refund_requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_no TEXT NOT NULL UNIQUE,
  order_id INTEGER NOT NULL REFERENCES orders(id), customer_id INTEGER NOT NULL REFERENCES customers(id),
  reason TEXT NOT NULL, amount NUMERIC NOT NULL, status TEXT NOT NULL DEFAULT 'pending', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS support_tickets (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_no TEXT NOT NULL UNIQUE,
  customer_id INTEGER NOT NULL REFERENCES customers(id), product_id INTEGER REFERENCES products(id),
  category TEXT NOT NULL, subject TEXT NOT NULL, description TEXT NOT NULL,
  priority TEXT NOT NULL DEFAULT 'normal', status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_documents (
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_no TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
  category TEXT NOT NULL, content TEXT NOT NULL, keywords TEXT NOT NULL DEFAULT '',
  version TEXT NOT NULL DEFAULT '1.0', active INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_profiles (
  user_id TEXT PRIMARY KEY, preferences TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL UNIQUE,
  customer_id INTEGER NOT NULL UNIQUE REFERENCES customers(id),
  password_salt TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  password_iterations INTEGER NOT NULL,
  session_version INTEGER NOT NULL DEFAULT 1,
  identity_verified_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_summaries (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, summary TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS idempotency_records (
  operation TEXT NOT NULL,
  idempotency_key TEXT NOT NULL,
  request_hash TEXT NOT NULL,
  response_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (operation, idempotency_key)
);
"""


_KNOWLEDGE_SQL = re.compile(
    r"^SELECT doc_no, title, category, content FROM knowledge_documents "
    r"WHERE active = 1"
    r"(?: AND \((?P<filters>.+)\))?"
    r"(?: ORDER BY (?P<order_by>doc_no|title|category|updated_at) (?P<direction>ASC|DESC))?"
    r" LIMIT (?P<limit>[1-5])$",
    re.IGNORECASE,
)
_KNOWLEDGE_SQL_FILTER = re.compile(
    r"^(?P<column>title|category|content|keywords) LIKE '(?P<value>(?:''|[^'])*)'$",
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """SQLite implementation; replace this class with a PostgreSQL adapter later."""

    def __init__(self, path: str | None = None, *, initialize: bool = True) -> None:
        self.path = path or os.getenv("DATABASE_URL", "data/customer_service.db")
        if self.path.startswith("sqlite:///"):
            self.path = self.path.removeprefix("sqlite:///")
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        if initialize:
            self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA)
            self._migrate_orders_quantity(conn)
            self._migrate_products(conn)
            self._migrate_accounts(conn)
            self._migrate_memory_summaries(conn)
            self._seed(conn)

    @staticmethod
    def _migrate_orders_quantity(conn: sqlite3.Connection) -> None:
        """Backfill the field for SQLite databases created before quantity existed."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(orders)").fetchall()}
        if "quantity" not in columns:
            conn.execute("ALTER TABLE orders ADD COLUMN quantity INTEGER NOT NULL DEFAULT 1 CHECK (quantity > 0)")

    @staticmethod
    def _migrate_products(conn: sqlite3.Connection) -> None:
        """Add public recommendation fields to databases created before the catalogue."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(products)").fetchall()}
        if "specifications" not in columns:
            conn.execute("ALTER TABLE products ADD COLUMN specifications TEXT NOT NULL DEFAULT ''")
        if "recommendation_priority" not in columns:
            conn.execute("ALTER TABLE products ADD COLUMN recommendation_priority INTEGER NOT NULL DEFAULT 0")

    @staticmethod
    def _migrate_accounts(conn: sqlite3.Connection) -> None:
        """Add session invalidation state to databases created before password login."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(accounts)").fetchall()}
        if "session_version" not in columns:
            conn.execute("ALTER TABLE accounts ADD COLUMN session_version INTEGER NOT NULL DEFAULT 1")

    @staticmethod
    def _migrate_memory_summaries(conn: sqlite3.Connection) -> None:
        """Keep one durable, append-only summary per session.

        Earlier versions inserted a row for every summary attempt while reads
        used only the newest row. Keep that effective value, remove superseded
        rows, then enforce the one-row-per-session invariant.
        """
        conn.execute(
            "DELETE FROM memory_summaries "
            "WHERE id NOT IN (SELECT MAX(id) FROM memory_summaries GROUP BY session_id)"
        )
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_summaries_session ON memory_summaries(session_id)")

    def _seed(self, conn: sqlite3.Connection) -> None:
        now = utc_now()
        conn.execute("INSERT OR IGNORE INTO customers(customer_no,name,phone,email,created_at) VALUES(?,?,?,?,?)", ("CUST-001", "演示客户", "13800000000", "demo@example.com", now))
        conn.execute("INSERT OR IGNORE INTO products(product_no,name,category,description,created_at) VALUES(?,?,?,?,?)", ("PROD-001", "智能客服服务", "software", "用于客服咨询和订单处理的服务产品", now))
        # Public demo catalogue for the recommendation worker. Product lookup is
        # read-only and returns only these public fields.
        for product in (
            ("WARM-001", "基础注水暖水袋", "居家保暖", "适合日常居家保暖，绒布外套触感柔和。", "容量：1.5 L；材质：PVC 内胆、绒布外套；使用方式：手动注水。", 30),
            ("WARM-002", "可拆洗绒布暖水袋", "通勤保暖", "可拆洗绒布套，适合办公室或通勤时使用。", "容量：1.8 L；外套：可拆洗绒布套；使用方式：手动注水。", 20),
            ("WARM-003", "长效热敷暖水袋", "热敷舒缓", "加宽贴合设计，适合居家热敷和局部保暖。", "容量：2.0 L；结构：加宽贴合袋身；使用方式：手动注水。", 10),
        ):
            conn.execute(
                "INSERT OR IGNORE INTO products(product_no,name,category,description,specifications,recommendation_priority,created_at) VALUES(?,?,?,?,?,?,?)",
                (*product, now),
            )
            conn.execute(
                "UPDATE products SET description=?, specifications=?, recommendation_priority=? WHERE product_no=?",
                (product[3], product[4], product[5], product[0]),
            )
        customer = conn.execute("SELECT id FROM customers WHERE customer_no='CUST-001'").fetchone()[0]
        product = conn.execute("SELECT id FROM products WHERE product_no='PROD-001'").fetchone()[0]
        conn.execute("INSERT OR IGNORE INTO orders(order_no,customer_id,product_id,quantity,status,total_amount,refundable,placed_at,eta,address) VALUES(?,?,?,?,?,?,?,?,?,?)", ("1001", customer, product, 1, "运输中", 99.0, 0, now, "2026-10-04", "上海市浦东新区"))
        conn.execute("INSERT OR IGNORE INTO orders(order_no,customer_id,product_id,quantity,status,total_amount,refundable,placed_at,eta,address) VALUES(?,?,?,?,?,?,?,?,?,?)", ("1002", customer, product, 2, "已签收", 199.0, 1, now, "2026-09-28", "上海市浦东新区"))
        order = conn.execute("SELECT id FROM orders WHERE order_no='1001'").fetchone()[0]
        conn.execute("INSERT OR IGNORE INTO shipments(order_id,carrier,tracking_no,status,last_location,eta,updated_at) VALUES(?,?,?,?,?,?,?)", (order, "顺丰", "SF1001001", "运输中", "上海转运中心", "2026-10-04", now))
        conn.execute("INSERT OR IGNORE INTO knowledge_documents(doc_no,title,category,content,keywords,updated_at) VALUES(?,?,?,?,?,?)", ("KB-REFUND-001", "退款规则", "退款售后", "已签收订单在符合售后期限且商品未影响二次销售时，可以提交退款申请；运输中的订单需要先等待物流结果。", "退款,退货,售后,物流,签收", now))
        conn.execute("INSERT OR IGNORE INTO knowledge_documents(doc_no,title,category,content,keywords,updated_at) VALUES(?,?,?,?,?,?)", ("KB-TECH-001", "技术支持流程", "产品技术支持", "遇到产品技术问题时，请提供产品编号、问题现象、复现步骤和截图；客服会创建技术支持工单。", "技术支持,故障,工单,产品", now))

    @staticmethod
    def row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row else None

    def get_order(self, order_no: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT o.*, c.customer_no, p.product_no, p.name AS product_name, s.carrier, s.tracking_no, s.status AS shipment_status, s.last_location FROM orders o JOIN customers c ON c.id=o.customer_id JOIN products p ON p.id=o.product_id LEFT JOIN shipments s ON s.order_id=o.id WHERE o.order_no=?", (order_no,)).fetchone()
            return self.row(row)

    def get_order_for_customer(self, order_no: str, customer_no: str) -> dict[str, Any] | None:
        """Return an order only when its number and owner match in the same query."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT o.*, c.customer_no, p.product_no, p.name AS product_name, "
                "s.carrier, s.tracking_no, s.status AS shipment_status, s.last_location "
                "FROM orders o "
                "JOIN customers c ON c.id=o.customer_id "
                "JOIN products p ON p.id=o.product_id "
                "LEFT JOIN shipments s ON s.order_id=o.id "
                "WHERE o.order_no=? AND c.customer_no=?",
                (order_no, customer_no),
            ).fetchone()
            return self.row(row)

    def list_order_candidates_for_customer(self, customer_no: str) -> dict[str, Any]:
        """Return a customer's order count and small, non-sensitive candidate list."""
        with self.connection() as conn:
            count = conn.execute(
                "SELECT COUNT(*) AS total FROM orders o JOIN customers c ON c.id=o.customer_id WHERE c.customer_no=?",
                (customer_no,),
            ).fetchone()["total"]
            rows = conn.execute(
                "SELECT o.order_no, o.status, o.placed_at, p.name AS product_name "
                "FROM orders o JOIN customers c ON c.id=o.customer_id "
                "JOIN products p ON p.id=o.product_id "
                "WHERE c.customer_no=? ORDER BY o.placed_at DESC, o.id DESC LIMIT 20",
                (customer_no,),
            ).fetchall()
        return {"count": count, "orders": [dict(row) for row in rows]}

    def get_order_by_id(self, order_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT o.*, c.customer_no FROM orders o JOIN customers c ON c.id=o.customer_id WHERE o.id=?",
                (order_id,),
            ).fetchone()
            return self.row(row)

    def get_customer_by_no(self, customer_no: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            return self.row(conn.execute("SELECT * FROM customers WHERE customer_no=?", (customer_no,)).fetchone())

    @staticmethod
    def _password_error(password: str) -> str | None:
        if not 12 <= len(password) <= 128:
            return "密码长度必须为 12 到 128 个字符"
        if not any(char.isalpha() for char in password) or not any(char.isdigit() for char in password):
            return "密码必须同时包含字母和数字"
        return None

    @staticmethod
    def _password_hash(password: str, salt: bytes, iterations: int = 600_000) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()

    @staticmethod
    def _mask_phone(phone: str | None) -> str | None:
        return f"{phone[:3]}****{phone[-4:]}" if phone and len(phone) >= 7 else None

    @staticmethod
    def _mask_email(email: str | None) -> str | None:
        if not email or "@" not in email:
            return None
        local, domain = email.split("@", 1)
        return f"{local[:1]}***@{domain}"

    @classmethod
    def _account_public_view(cls, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "user_id": row["user_id"],
            "customer_no": row["customer_no"],
            "name": row["name"],
            "status": row["status"],
            "phone": cls._mask_phone(row["phone"]),
            "email": cls._mask_email(row["email"]),
            "identity_verified_at": row["identity_verified_at"],
        }

    def get_account_info(self, user_id: str, customer_no: str) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT a.user_id, a.identity_verified_at, c.customer_no, c.name, c.status, c.phone, c.email "
                "FROM accounts a JOIN customers c ON c.id=a.customer_id "
                "WHERE a.user_id=? AND c.customer_no=?",
                (user_id, customer_no),
            ).fetchone()
        return {"found": bool(row), "profile": self._account_public_view(row) if row else None}

    def register_account(self, user_id: str, customer_no: str, password: str) -> dict[str, Any]:
        error = self._password_error(password)
        if error:
            return {"registered": False, "reason": error}
        salt = secrets.token_bytes(16)
        iterations = 600_000
        password_hash = self._password_hash(password, salt, iterations)
        with self.connection() as conn:
            customer = conn.execute("SELECT id FROM customers WHERE customer_no=?", (customer_no,)).fetchone()
            if not customer:
                return {"registered": False, "reason": "认证客户不存在"}
            existing = conn.execute(
                "SELECT 1 FROM accounts WHERE user_id=? OR customer_id=?", (user_id, customer["id"])
            ).fetchone()
            if existing:
                return {"registered": False, "reason": "该用户身份已注册，请验证身份或修改密码"}
            now = utc_now()
            conn.execute(
                "INSERT INTO accounts(user_id,customer_id,password_salt,password_hash,password_iterations,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (user_id, customer["id"], salt.hex(), password_hash, iterations, now, now),
            )
        return {"registered": True, **self.get_account_info(user_id, customer_no)}

    def verify_account_identity(self, user_id: str, customer_no: str, password: str) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT a.password_salt,a.password_hash,a.password_iterations "
                "FROM accounts a JOIN customers c ON c.id=a.customer_id "
                "WHERE a.user_id=? AND c.customer_no=?",
                (user_id, customer_no),
            ).fetchone()
            if not row:
                return {"verified": False, "reason": "尚未注册账户身份"}
            candidate = self._password_hash(password, bytes.fromhex(row["password_salt"]), int(row["password_iterations"]))
            if not hmac.compare_digest(candidate, row["password_hash"]):
                return {"verified": False, "reason": "身份验证未通过"}
            verified_at = utc_now()
            conn.execute(
                "UPDATE accounts SET identity_verified_at=?,updated_at=? "
                "WHERE user_id=?",
                (verified_at, verified_at, user_id),
            )
        return {"verified": True, "profile": self.get_account_info(user_id, customer_no)["profile"]}

    def authenticate_account(self, user_id: str, password: str) -> dict[str, Any] | None:
        """Verify a password for login and return only the authenticated principal data."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT a.user_id,a.password_salt,a.password_hash,a.password_iterations,a.session_version, "
                "c.customer_no,c.status "
                "FROM accounts a JOIN customers c ON c.id=a.customer_id "
                "WHERE a.user_id=?",
                (user_id,),
            ).fetchone()
            if not row or row["status"] != "active":
                return None
            candidate = self._password_hash(password, bytes.fromhex(row["password_salt"]), int(row["password_iterations"]))
            if not hmac.compare_digest(candidate, row["password_hash"]):
                return None
            verified_at = utc_now()
            conn.execute(
                "UPDATE accounts SET identity_verified_at=?,updated_at=? WHERE user_id=?",
                (verified_at, verified_at, user_id),
            )
        return {
            "user_id": row["user_id"],
            "customer_no": row["customer_no"],
            "role": "customer",
            "session_version": int(row["session_version"]),
        }

    def session_principal(self, user_id: str, customer_no: str, session_version: int) -> dict[str, str] | None:
        """Confirm that a signed session still belongs to an active, current account."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT a.user_id,c.customer_no,c.status FROM accounts a "
                "JOIN customers c ON c.id=a.customer_id "
                "WHERE a.user_id=? AND c.customer_no=? AND a.session_version=?",
                (user_id, customer_no, session_version),
            ).fetchone()
        if not row or row["status"] != "active":
            return None
        return {"user_id": row["user_id"], "customer_no": row["customer_no"], "role": "customer"}

    def change_account_password(self, user_id: str, customer_no: str, current_password: str, new_password: str) -> dict[str, Any]:
        error = self._password_error(new_password)
        if error:
            return {"changed": False, "reason": error}
        with self.connection() as conn:
            row = conn.execute(
                "SELECT a.password_salt,a.password_hash,a.password_iterations "
                "FROM accounts a JOIN customers c ON c.id=a.customer_id "
                "WHERE a.user_id=? AND c.customer_no=?",
                (user_id, customer_no),
            ).fetchone()
            if not row:
                return {"changed": False, "reason": "尚未注册账户身份"}
            current_hash = self._password_hash(current_password, bytes.fromhex(row["password_salt"]), int(row["password_iterations"]))
            if not hmac.compare_digest(current_hash, row["password_hash"]):
                return {"changed": False, "reason": "当前密码验证未通过"}
            salt = secrets.token_bytes(16)
            iterations = 600_000
            updated_at = utc_now()
            conn.execute(
                "UPDATE accounts SET password_salt=?,password_hash=?,password_iterations=?,session_version=session_version+1,identity_verified_at=?,updated_at=? "
                "WHERE user_id=?",
                (salt.hex(), self._password_hash(new_password, salt, iterations), iterations, updated_at, updated_at, user_id),
            )
        return {"changed": True}

    def check_refund(self, order_no: str) -> dict[str, Any]:
        order = self.get_order(order_no)
        if not order:
            return {"eligible": False, "reason": "订单不存在"}
        return {"eligible": bool(order["refundable"]), "reason": "订单符合退款条件" if order["refundable"] else "订单仍在运输中，请先等待物流结果"}

    def search_knowledge(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        terms = [term for term in query.replace("，", " ").replace("。", " ").split() if term]
        with self.connection() as conn:
            rows = conn.execute("SELECT doc_no,title,category,content,keywords FROM knowledge_documents WHERE active=1").fetchall()
        results = []
        for row in rows:
            haystack = f"{row['title']} {row['category']} {row['content']} {row['keywords']}"
            keyword_terms = [term.strip() for term in row["keywords"].replace("，", ",").split(",") if term.strip()]
            score = sum(haystack.lower().count(term.lower()) for term in terms)
            score += sum(1 for term in keyword_terms if term.lower() in query.lower())
            if score:
                results.append({"doc_no": row["doc_no"], "title": row["title"], "category": row["category"], "content": row["content"], "score": score})
        return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]

    def execute_knowledge_sql(self, sql: str) -> dict[str, Any]:
        """Execute a model-proposed query after compiling its restricted read-only grammar.

        The model may select only public knowledge-document fields, filter them
        with a small LIKE expression, choose a fixed sort field, and request at
        most five rows. Values are rebound as SQLite parameters; the submitted
        SQL text is never run directly.
        """
        normalized = " ".join(sql.strip().split())
        match = _KNOWLEDGE_SQL.fullmatch(normalized)
        if match is None:
            raise ValueError("query does not match the knowledge read-only SQL grammar")

        parameters: list[Any] = []
        where = "active = 1"
        filters = match.group("filters")
        if filters:
            clauses = re.split(r"\s+OR\s+", filters, flags=re.IGNORECASE)
            if not 1 <= len(clauses) <= 4:
                raise ValueError("knowledge query must contain one to four OR filters")
            compiled_filters: list[str] = []
            for clause in clauses:
                filter_match = _KNOWLEDGE_SQL_FILTER.fullmatch(clause.strip())
                if filter_match is None:
                    raise ValueError("knowledge query uses an unsupported filter")
                column = filter_match.group("column").lower()
                compiled_filters.append(f"{column} LIKE ?")
                parameters.append(filter_match.group("value").replace("''", "'"))
            where += " AND (" + " OR ".join(compiled_filters) + ")"

        order_by = (match.group("order_by") or "updated_at").lower()
        direction = (match.group("direction") or "DESC").upper()
        limit = int(match.group("limit"))
        executed_sql = (
            "SELECT doc_no, title, category, content FROM knowledge_documents "
            f"WHERE {where} ORDER BY {order_by} {direction} LIMIT ?"
        )
        with self.connection() as conn:
            rows = conn.execute(executed_sql, [*parameters, limit]).fetchall()
        return {
            "executed_sql": executed_sql,
            "documents": [dict(row) for row in rows],
        }

    @staticmethod
    def _catalog_terms(text: str) -> list[str]:
        """Create bounded search terms without exposing SQL to an LLM."""
        runs = re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z0-9_-]{2,}", text.lower())
        terms: list[str] = []
        for run in runs:
            if run not in terms:
                terms.append(run)
            if all("\u4e00" <= char <= "\u9fff" for char in run):
                for index in range(len(run) - 1):
                    part = run[index:index + 2]
                    if part not in terms:
                        terms.append(part)
        return terms[:30]

    def search_products(self, query: str, profile_text: str = "", limit: int = 5) -> list[dict[str, Any]]:
        """Rank the public product catalogue with deterministic text matching.

        The caller supplies already-sanitized preference text. This method never
        accepts a query language or arbitrary table/column names.
        """
        query_terms = self._catalog_terms(query)
        profile_terms = self._catalog_terms(profile_text)
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT product_no,name,category,description,specifications,recommendation_priority FROM products ORDER BY product_no"
            ).fetchall()
        ranked: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            haystack = " ".join(str(item[key]).lower() for key in ("product_no", "name", "category", "description", "specifications"))
            query_score = sum(3 if term in item["name"].lower() else 1 for term in query_terms if term in haystack)
            profile_score = sum(1 for term in profile_terms if term in haystack)
            if query_score or profile_score:
                ranked.append({**item, "_score": query_score * 10 + profile_score})
        # Generic recommendation requests have no match terms. Return the
        # curated catalogue order so the agent can still offer three options.
        if not ranked:
            ranked = [{**dict(row), "_score": 0} for row in rows]
        ranked.sort(key=lambda item: (-item["_score"], -item["recommendation_priority"], item["product_no"]))
        return [
            {key: value for key, value in item.items() if key not in {"_score", "recommendation_priority"}}
            for item in ranked[:max(1, min(limit, 10))]
        ]

    def active_knowledge_documents(self) -> list[dict[str, Any]]:
        """Return the canonical documents used to build the vector index."""
        with self.connection() as conn:
            rows = conn.execute("SELECT doc_no,title,category,content,keywords,version,updated_at FROM knowledge_documents WHERE active=1 ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute("SELECT preferences FROM user_profiles WHERE user_id=?", (user_id,)).fetchone()
        return __import__("json").loads(row["preferences"]) if row else {}

    def upsert_user_profile(self, user_id: str, preferences: dict[str, Any]) -> None:
        with self.connection() as conn:
            conn.execute("INSERT INTO user_profiles(user_id,preferences,updated_at) VALUES(?,?,?) ON CONFLICT(user_id) DO UPDATE SET preferences=excluded.preferences,updated_at=excluded.updated_at", (user_id, __import__("json").dumps(preferences, ensure_ascii=False), utc_now()))

    def append_summary(self, session_id: str, summary: str) -> None:
        """Append one summarized batch to the session's single durable summary."""
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO memory_summaries(session_id,summary,created_at) VALUES(?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "summary=memory_summaries.summary || char(10) || char(10) || excluded.summary, "
                "created_at=excluded.created_at",
                (session_id, summary, utc_now()),
            )

    def save_summary(self, session_id: str, summary: str) -> None:
        """Backward-compatible alias for callers that add a summary batch."""
        self.append_summary(session_id, summary)

    def latest_summary(self, session_id: str) -> str | None:
        with self.connection() as conn:
            row = conn.execute("SELECT summary FROM memory_summaries WHERE session_id=? ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
        return row["summary"] if row else None

    def clear_summary(self, session_id: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM memory_summaries WHERE session_id=?", (session_id,))

    def list_rows(self, table: str) -> list[dict[str, Any]]:
        allowed = {"customers", "products", "orders", "shipments", "refund_requests", "support_tickets", "knowledge_documents"}
        if table not in allowed:
            raise ValueError("unsupported table")
        with self.connection() as conn:
            return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY id DESC").fetchall()]

    @staticmethod
    def _allowed_insert_table(table: str) -> None:
        allowed = {"customers", "products", "orders", "refund_requests", "support_tickets", "knowledge_documents"}
        if table not in allowed:
            raise ValueError("unsupported table")

    @staticmethod
    def _prepared_values(table: str, values: dict[str, Any]) -> dict[str, Any]:
        values = dict(values)
        if table == "orders":
            values.setdefault("placed_at", utc_now())
        elif table == "knowledge_documents":
            values.setdefault("updated_at", utc_now())
        else:
            values.setdefault("created_at", utc_now())
        values.pop("id", None)
        for key, value in list(values.items()):
            if hasattr(value, "as_tuple"):  # Decimal
                values[key] = float(value)
            elif isinstance(value, bool):
                values[key] = int(value)
        return values

    @staticmethod
    def _insert_on_connection(conn: sqlite3.Connection, table: str, values: dict[str, Any]) -> dict[str, Any]:
        columns = ",".join(values)
        placeholders = ",".join("?" for _ in values)
        cursor = conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values()))
        row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (cursor.lastrowid,)).fetchone()
        return dict(row)

    def insert(self, table: str, values: dict[str, Any]) -> dict[str, Any]:
        self._allowed_insert_table(table)
        prepared = self._prepared_values(table, values)
        with self.connection() as conn:
            return self._insert_on_connection(conn, table, prepared)

    def insert_idempotent(self, table: str, values: dict[str, Any], operation: str, idempotency_key: str) -> tuple[dict[str, Any], bool]:
        """Atomically create a row once and replay the original response thereafter."""
        self._allowed_insert_table(table)
        if not idempotency_key or len(idempotency_key) > 200:
            raise ValueError("invalid idempotency key")
        # Hash caller input before server-generated timestamps are added, so retries replay.
        payload = json.dumps(values, ensure_ascii=False, sort_keys=True, default=str)
        request_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        prepared = self._prepared_values(table, values)
        with self.connection() as conn:
            saved = conn.execute(
                "SELECT request_hash,response_json FROM idempotency_records WHERE operation=? AND idempotency_key=?",
                (operation, idempotency_key),
            ).fetchone()
            if saved:
                if saved["request_hash"] != request_hash:
                    raise ValueError("idempotency key was already used with a different request")
                return json.loads(saved["response_json"]), True
            created = self._insert_on_connection(conn, table, prepared)
            conn.execute(
                "INSERT INTO idempotency_records(operation,idempotency_key,request_hash,response_json,created_at) VALUES(?,?,?,?,?)",
                (operation, idempotency_key, request_hash, json.dumps(created, ensure_ascii=False, default=str), utc_now()),
            )
            return created, False
