"""Paged, searchable view of the operation JSONL journal."""
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from uuid import NAMESPACE_URL, uuid5

from robot.operation_log import classification, directory


def time_key(value):
    return datetime.fromisoformat(value).astimezone(timezone.utc).isoformat(timespec="milliseconds")


def normalize(row, name, offset):
    if row.get("event_id"):
        return row
    timestamp = row.get("time")
    time_key(timestamp)
    kind = row.get("event", "legacy")
    details = {k: v for k, v in row.items() if k not in ("time", "event", "task_id")}
    return dict(timestamp=timestamp, event_type=kind, task_id=row.get("task_id"),
                event_id=uuid5(NAMESPACE_URL, f"verity:{name}:{offset}").hex,
                session_id=f"legacy:{name.removesuffix('.jsonl')}", parent_event_id=None,
                source=classification(kind, details), level="ERROR" if row.get("error") else "INFO",
                status=None, message=kind, details=details)


class History:
    def __init__(self, folder=None):
        self.folder = folder if folder is not None else directory()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.folder / "operation-index-v1.sqlite"), timeout=5)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS files(name TEXT PRIMARY KEY, offset INTEGER, head TEXT);
            CREATE TABLE IF NOT EXISTS events(
                id TEXT PRIMARY KEY, file TEXT, ts TEXT, task TEXT, parent TEXT,
                source TEXT, level TEXT, kind TEXT, status TEXT, body TEXT);
            CREATE INDEX IF NOT EXISTS event_time ON events(ts, id);
            CREATE INDEX IF NOT EXISTS event_task ON events(task, ts, id);
            CREATE INDEX IF NOT EXISTS event_file ON events(file);
            CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, kind TEXT, status TEXT, ts TEXT);
        """)

    def close(self):
        self.db.close()

    def sync(self, limit=8000):
        paths = {p.name: p for p in self.folder.glob("????-??-??-*.jsonl")}
        remaining = limit
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            existing = {name: (pos, head) for name, pos, head in self.db.execute("SELECT * FROM files")}
            for name in existing.keys() - paths.keys():
                self.db.execute("DELETE FROM events WHERE file=?", (name,))
                self.db.execute("DELETE FROM files WHERE name=?", (name,))
            for name, path in sorted(paths.items(), reverse=True):
                if not remaining:
                    break
                try:
                    stream = path.open("rb")
                except FileNotFoundError:
                    continue
                with stream:
                    end = stream.seek(0, 2)
                    pos, old_head = existing.get(name, (0, ""))
                    stream.seek(0)
                    head = hashlib.sha256(stream.readline()).hexdigest() if end else ""
                    if pos > end or (pos and old_head != head):
                        self.db.execute("DELETE FROM events WHERE file=?", (name,))
                        pos = 0
                    stream.seek(pos)
                    while remaining:
                        offset = stream.tell()
                        line = stream.readline()
                        if not line.endswith(b"\n"):
                            stream.seek(offset)
                            break
                        remaining -= 1
                        try:
                            row = normalize(json.loads(line), name, offset)
                            ts = time_key(row["timestamp"])
                            body = json.dumps(row, ensure_ascii=False)
                        except (ValueError, TypeError, KeyError, AttributeError):
                            continue
                        task = row.get("task_id")
                        self.db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?,?,?,?)",
                                        (row["event_id"], name, ts, task, row.get("parent_event_id"),
                                         row["source"], row["level"], row["event_type"], row.get("status"), body))
                        if task and row["event_type"] in ("task_created", "task_state"):
                            self.db.execute("""INSERT INTO tasks VALUES (?,?,?,?)
                                ON CONFLICT(id) DO UPDATE SET status=excluded.status, ts=excluded.ts
                                WHERE excluded.ts >= tasks.ts""",
                                            (task, row.get("task_type"), row.get("status"), ts))
                    self.db.execute("INSERT OR REPLACE INTO files VALUES (?,?,?)", (name, stream.tell(), head))
            self.db.execute("DELETE FROM tasks WHERE NOT EXISTS (SELECT 1 FROM events WHERE task=tasks.id)")
        return remaining == 0

    def query(self, filters=None, *, limit=None, before=None, newest=False):
        filters = filters or {}
        where, args = [], []
        for key, column in (("task_id", "e.task"), ("event_id", "e.id"), ("level", "e.level"),
                            ("task_type", "t.kind"), ("result", "t.status")):
            if filters.get(key):
                where.append(column + "=?")
                args.append(filters[key])
        if filters.get("task_id"):
            i = where.index("e.task=?")
            where[i] = "(e.task=? OR e.id IN (SELECT parent FROM events WHERE task=? AND parent IS NOT NULL))"
            args.insert(i + 1, filters["task_id"])
        source = filters.get("source")
        if source == "MOTION":
            where.append("e.source IN ('MOTION','SUCTION')")
        elif source:
            where.append("e.source=?")
            args.append(source)
        if filters.get("warnings"):
            where.append("e.level IN ('WARNING','ERROR','CRITICAL')")
        if filters.get("errors"):
            where.append("e.level IN ('ERROR','CRITICAL')")
        for key, op in (("from", ">="), ("to", "<=")):
            if filters.get(key):
                where.append("e.ts" + op + "?")
                args.append(time_key(filters[key]))
        if filters.get("keyword"):
            where.append("instr(lower(e.body),lower(?)) > 0")
            args.append(filters["keyword"])
        if before:
            where.append("(e.ts,e.id)<(?,?)")
            args.extend(before)
        order = "DESC" if newest else "ASC"
        sql = "SELECT e.ts,e.id,e.body FROM events e LEFT JOIN tasks t ON t.id=e.task"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += f" ORDER BY e.ts {order},e.id {order}"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        for ts, identifier, body in self.db.execute(sql, args):
            yield (ts, identifier), json.loads(body)

    def task_summary(self, identifier):
        return self.db.execute("""SELECT t.kind,t.status,
            MIN(CASE WHEN e.kind='task_created' THEN e.ts END),
            MIN(CASE WHEN e.kind='task_state' AND e.status='RUNNING' THEN e.ts END),
            MAX(CASE WHEN e.kind='task_state' AND e.status IN ('SUCCEEDED','FAILED','CANCELLED') THEN e.ts END),
            COUNT(*) FROM tasks t JOIN events e ON e.task=t.id WHERE t.id=? GROUP BY t.id""",
                               (identifier,)).fetchone()


def plain(row):
    fields = ("timestamp", "level", "source", "status", "task_id", "event_id", "parent_event_id",
              "session_id", "task_type", "parent_task_id")
    header = "  ".join(f"{key}={row[key]}" for key in fields if row.get(key) is not None)
    return f"{header}\n{row['message']} ({row['event_type']})\n" + json.dumps(row["details"], ensure_ascii=False)
