"""Read and update only named PyInstaller CArchive and PYZ entries (Python 3.9)."""
import dis
import marshal
from pathlib import Path
import struct
import sys
import types
import zlib

COOKIE = struct.Struct("!8sIIii64s")
ENTRY = struct.Struct("!iIIIBB")
MAGIC = b"MEI\014\013\012\013\016"


class CArchive:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        cookie_offset = self.data.rindex(MAGIC)
        self.cookie = COOKIE.unpack_from(self.data, cookie_offset)
        _, size, table, table_size, version, _ = self.cookie
        self.end = cookie_offset + COOKIE.size
        if version not in (39, 309) or self.end != len(self.data):
            raise ValueError("Expected the unsigned Python 3.9 PyInstaller package.")
        self.start = self.end - size
        at = self.start + table
        end = at + table_size
        self.entries = {}
        while at < end:
            length, offset, compressed, raw, flag, kind = ENTRY.unpack_from(self.data, at)
            name_bytes = self.data[at + ENTRY.size:at + length]
            name = name_bytes.rstrip(b"\0").decode("utf-8")
            if name in self.entries or length < ENTRY.size or at + length > end:
                raise ValueError("Invalid or duplicate CArchive entry.")
            payload = self.data[self.start + offset:self.start + offset + compressed]
            self.entries[name] = (payload, raw, flag, kind, name_bytes)
            at += length
        if at != end or end != cookie_offset:
            raise ValueError("Invalid CArchive table size.")

    def read(self, name):
        payload, length, compressed, _, _ = self.entries[name]
        raw = zlib.decompress(payload) if compressed else payload
        if len(raw) != length:
            raise ValueError("Unexpected entry size for " + name)
        return raw

    def build(self, replacements):
        if not replacements.keys() <= self.entries.keys():
            raise ValueError("Replacement names are missing from the original archive.")
        payloads, table = [], []
        offset = 0
        for name, (payload, size, flag, kind, name_bytes) in self.entries.items():
            if name in replacements:
                new = replacements[name]
                size = len(new)
                payload = zlib.compress(new, 9) if flag else new
            table.append(ENTRY.pack(ENTRY.size + len(name_bytes), offset, len(payload), size, flag, kind) + name_bytes)
            payloads.append(payload)
            offset += len(payload)
        table = b"".join(table)
        return b"".join((self.data[:self.start], *payloads, table,
                         COOKIE.pack(MAGIC, offset + len(table) + COOKIE.size, offset, len(table), *self.cookie[4:])))


class PYZArchive:
    def __init__(self, data):
        if data[:4] != b"PYZ\0" or data[12] != 0:
            raise ValueError("Unsupported or encrypted PYZ.")
        import importlib.util
        if data[4:8] != importlib.util.MAGIC_NUMBER:
            raise ValueError("Run with the matching CPython release.")
        toc_at, = struct.unpack_from("!i", data, 8)
        toc = marshal.loads(data[toc_at:])
        self.entries = {}
        offsets = []
        for name, (kind, offset, length) in toc:
            if name in self.entries or offset + length > toc_at:
                raise ValueError("Invalid or duplicate PYZ entry.")
            self.entries[name] = (kind, data[offset:offset + length])
            if length:
                offsets.append(offset)
        self.header = data[:min(offsets)]

    def read(self, name):
        return zlib.decompress(self.entries[name][1])

    def build(self, replacements, additions):
        if not replacements.keys() <= self.entries.keys() or additions.keys() & self.entries.keys():
            raise ValueError("Invalid PYZ update names.")
        entries = dict(self.entries)
        for name, code in replacements.items():
            entries[name] = (entries[name][0], zlib.compress(code, 6))
        for name, code in additions.items():
            entries[name] = (0, zlib.compress(code, 6))
        offset = len(self.header)
        payloads, table = [], []
        for name, (kind, payload) in entries.items():
            table.append((name, (kind, offset, len(payload))))
            payloads.append(payload)
            offset += len(payload)
        header = self.header[:8] + struct.pack("!i", offset) + self.header[12:]
        return b"".join((header, *payloads, marshal.dumps(table)))


def nested(code, indent=0):
    print(" " * indent, code.co_name, "args", code.co_varnames[:code.co_argcount],
          "uses", code.co_names)
    for child in code.co_consts:
        if isinstance(child, types.CodeType):
            nested(child, indent + 2)


def main():
    package = CArchive(sys.argv[1])
    archive = PYZArchive(package.read("PYZ-00.pyz"))
    for name in sys.argv[2:]:
        if name == "inventory":
            print("CArchive entries:", list(package.entries)[:28])
            print("Vision and robot modules:")
            print(*[item for item in archive.entries if item.startswith(("robot.", "yolov5.")) or any(
                key in item for key in ("xiangqi", "inference_backend", "detect_self"))], sep="\n")
        else:
            module, _, kind = name.partition(":")
            data = package.read(module) if module in package.entries else archive.read(module)
            print("MODULE", module)
            code = marshal.loads(data)
            dis.dis(code) if kind == "dis" else nested(code)


if __name__ == "__main__":
    main()
