"""Read parts of a large public HDF5 file over HTTPS without downloading all of it.

h5py accepts any seekable file-like object; RangeFile fetches only the byte ranges h5py asks
for (HTTP Range requests) and caches them in fixed-size blocks.
"""
import io
import ssl
import urllib.request

try:
    import certifi
    _CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # fall back to the system certificates
    _CTX = ssl.create_default_context()


class RangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTPS that fetches and caches fixed-size blocks on demand."""

    def __init__(self, url, block=8 * 2**20, max_blocks=512):
        """Open url, reading its size with a HEAD request; block is in bytes, max_blocks caps the cache."""
        self.url, self.block, self.max_blocks = url, block, max_blocks
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, context=_CTX) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos, self.cache, self.fetched = 0, {}, 0

    def readable(self):
        """Always True."""
        return True

    def seekable(self):
        """Always True."""
        return True

    def tell(self):
        """Current byte position."""
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        """Move the position (no network access) and return the new position."""
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _get_block(self, i):
        """Bytes of block i, from the cache or fetched with an HTTP Range request (up to 5 attempts)."""
        if i not in self.cache:
            start = i * self.block
            stop = min(start + self.block, self.size) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{stop}"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, context=_CTX, timeout=120) as r:
                        data = r.read()
                    break
                except OSError:
                    if attempt == 4:
                        raise
            # evict the oldest cached block (dicts keep insertion order)
            if len(self.cache) >= self.max_blocks:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = data
            self.fetched += len(data)
        return self.cache[i]

    def readinto(self, buf):
        """Fill buf from the current position, possibly spanning several blocks; return bytes read."""
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out, done = memoryview(buf), 0
        while done < n:
            i, off = divmod(self.pos + done, self.block)
            chunk = self._get_block(i)[off:off + n - done]
            out[done:done + len(chunk)] = chunk
            done += len(chunk)
        self.pos += n
        return n
