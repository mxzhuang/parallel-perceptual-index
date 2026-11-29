"""Minimal PNG reading and writing for the tests, standard library and numpy only.

Supports what the bundled test images use: 8 bits per channel, grey, RGB or RGBA (alpha is
dropped), not interlaced. The tests use it so that they do not depend on an imaging library
whose own colour conversion could hide a difference.
"""
import struct
import zlib

import numpy as np

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def read_png(path):
    """Return the image as a uint8 array: (rows, cols) for grey, (rows, cols, 3) for colour."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != SIGNATURE:
        raise ValueError(f"{path}: not a PNG file")
    pos, idat, header = 8, [], None
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        pos += 12 + length
    if header is None:
        raise ValueError(f"{path}: no IHDR chunk")
    cols, rows, depth, colour, _compression, _filter, interlace = header
    channels = {0: 1, 2: 3, 6: 4}.get(colour)
    if depth != 8 or channels is None or interlace != 0:
        raise ValueError(f"{path}: only 8-bit grey, RGB or RGBA without interlacing is supported")
    raw = zlib.decompress(b"".join(idat))
    stride = cols * channels
    out = np.zeros((rows, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int64)
    for r in range(rows):
        start = r * (stride + 1)
        kind = raw[start]
        line = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=start + 1).astype(np.int64)
        if kind == 0:  # None
            cur = line
        elif kind == 1:  # Sub: add the pixel to the left, per channel
            cur = np.cumsum(line.reshape(cols, channels), axis=0).reshape(stride) % 256
        elif kind == 2:  # Up
            cur = (line + prev) % 256
        elif kind in (3, 4):  # Average and Paeth depend on the reconstructed left neighbour
            cur = line.tolist()
            up = prev.tolist()
            for i in range(stride):
                left = cur[i - channels] if i >= channels else 0
                if kind == 3:
                    cur[i] = (cur[i] + ((left + up[i]) >> 1)) & 255
                else:
                    corner = up[i - channels] if i >= channels else 0
                    p = left + up[i] - corner
                    pa, pb, pc = abs(p - left), abs(p - up[i]), abs(p - corner)
                    cur[i] = (cur[i] + (left if pa <= pb and pa <= pc else up[i] if pb <= pc else corner)) & 255
            cur = np.array(cur, dtype=np.int64)
        else:
            raise ValueError(f"{path}: unknown filter type {kind}")
        out[r] = cur
        prev = cur
    img = out.reshape(rows, cols, channels)
    return img[:, :, 0] if channels == 1 else img[:, :, :3]


def write_png(path, img):
    """Write a uint8 array, (rows, cols) grey or (rows, cols, 3) RGB, without filtering."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    rows, cols = img.shape[:2]
    colour = 0 if img.ndim == 2 else 2
    lines = np.concatenate([np.zeros((rows, 1), dtype=np.uint8), img.reshape(rows, -1)], axis=1)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    with open(path, "wb") as f:
        f.write(SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", cols, rows, 8, colour, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(lines.tobytes(), 6)) + chunk(b"IEND", b""))
