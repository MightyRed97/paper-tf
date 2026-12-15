"""Object storage for raw pages and attachments (MinIO in the paper): files named by their SHA-1."""
import hashlib
import os


class Objects:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, oid):
        return os.path.join(self.root, oid[:2], oid)

    def put(self, data):
        """Store bytes and return their id; storing the same bytes twice keeps one copy."""
        if isinstance(data, str):
            data = data.encode("utf-8")
        oid = hashlib.sha1(data).hexdigest()
        p = self._path(oid)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, p)
        return oid

    def get(self, oid):
        with open(self._path(oid), "rb") as f:
            return f.read()

    def exists(self, oid):
        return os.path.exists(self._path(oid))
