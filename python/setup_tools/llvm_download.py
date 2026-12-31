# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Download a pinned LLVM archive without losing progress on interruption."""

import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_CHUNK_SIZE = 1024 * 1024


def llvm_download_url(url):
    """A mirror serves the same revision-specific archive at its base URL."""
    mirror = os.environ.get("FLAGTREE_LLVM_MIRROR", "").strip()
    if not mirror:
        return url
    parts = urllib.parse.urlsplit(mirror)
    if (parts.scheme not in ("http", "https") or not parts.netloc or parts.username is not None or parts.query
            or parts.fragment):
        raise ValueError("FLAGTREE_LLVM_MIRROR must be an HTTP(S) base URL without credentials, query or fragment")
    return mirror.rstrip("/") + "/" + url.rsplit("/", 1)[-1]


def _length(headers):
    value = headers.get("Content-Length")
    return int(value) if value is not None and value.isdecimal() else None


def _strong_etag(headers):
    value = headers.get("ETag", "")
    # The default Azure Blob endpoint also serves bare hexadecimal ETags.
    # Normalize that specific representation for If-Range, not weak ETags
    # or arbitrary malformed values.
    if re.fullmatch(r"0x[0-9a-fA-F]+", value):
        value = f'"{value}"'
    return value if value.startswith('"') and value.endswith('"') else None


def _open(url, headers):
    request = urllib.request.Request(
        url, headers={"User-Agent": "FlagTree LLVM downloader", "Accept-Encoding": "identity", **headers})
    return urllib.request.urlopen(request, timeout=300)


def _progress(size, total, initial, started, stream):
    elapsed = max(time.monotonic() - started, 0.001)
    rate = (size - initial) / elapsed
    message = f"LLVM download: {size / 2**20:.1f} MiB"
    if total is not None:
        percentage = 100 * size / total if total else 100
        message += f" / {total / 2**20:.1f} MiB ({percentage:.1f}%)"
    message += f", {rate / 2**20:.1f} MiB/s"
    if total is not None and rate > 0:
        message += f", ETA {max(0, (total - size) / rate):.0f}s"
    print(message, file=stream, flush=True)


def _resume_state(part, metadata, url):
    try:
        size = part.stat().st_size
        state = json.loads(metadata.read_text())
        if (state["url"] == url and isinstance(state["etag"], str) and state["etag"].startswith('"')
                and state["etag"].endswith('"') and type(state["total"]) is int and 0 < size < state["total"]):
            return size, state["etag"], state["total"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 0, None, None


def _matches_range(response, start, etag, total):
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    return (response.status == 206 and match is not None
            and tuple(map(int, match.groups())) == (start, total - 1, total) and _strong_etag(response.headers) == etag
            and _length(response.headers) in (None, total - start))


def download_llvm_archive(url, cache_dir, *, stream=None):
    """Return a completed archive path; keep a partial file after a failed transfer.

    Resume only if the server offers a strong ETag, a known byte count and a
    matching Content-Range. Otherwise discard the old prefix and start over.
    Extraction is performed by the caller only after the response completes.
    """
    if stream is None:
        stream = sys.stderr
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()
    archive = cache_dir / f"{key}.tar.gz"
    part = cache_dir / f"{key}.part"
    metadata = cache_dir / f"{key}.json"
    if archive.is_file():
        return archive

    start, etag, total = _resume_state(part, metadata, url)
    response = None
    if start:
        try:
            response = _open(url, {"Range": f"bytes={start}-", "If-Range": etag})
        except urllib.error.HTTPError as exc:
            if exc.code != 416:
                raise
            exc.close()
        if response is not None and response.status != 200 and not _matches_range(response, start, etag, total):
            response.close()
            response = None
    if response is None:
        response = _open(url, {})
    with response:
        if response.status == 200:
            start = 0
            etag = _strong_etag(response.headers)
            total = _length(response.headers)
            # Remove the old partial before recording the identity of the new object.
            part.unlink(missing_ok=True)
            metadata.unlink(missing_ok=True)
            metadata.write_text(json.dumps({"url": url, "etag": etag, "total": total}))
        elif not start or not _matches_range(response, start, etag, total):
            raise OSError(f"Unexpected HTTP response {response.status} for LLVM archive")

        size = start
        started = last_report = time.monotonic()
        _progress(size, total, start, started, stream)
        with part.open("ab" if start else "wb") as output:
            while True:
                try:
                    chunk = response.read(_CHUNK_SIZE)
                except http.client.IncompleteRead as exc:
                    output.write(exc.partial)
                    raise
                if not chunk:
                    break
                output.write(chunk)
                size += len(chunk)
                now = time.monotonic()
                if now - last_report >= 1:
                    _progress(size, total, start, started, stream)
                    last_report = now
        if total is not None and size != total:
            raise OSError(f"Incomplete LLVM download: received {size} of {total} bytes")
        _progress(size, total, start, started, stream)
    part.replace(archive)
    metadata.unlink(missing_ok=True)
    return archive
