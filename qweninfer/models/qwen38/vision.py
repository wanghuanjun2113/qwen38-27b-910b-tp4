"""Static images in Qwen3-VL patch order, plus interleaved language position IDs."""

import base64
import ctypes as ct
import hashlib
import io
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image

from qweninfer.config import LIB_DIR
from qweninfer.engine.scheduler import CONTEXT

PAD = 248056


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return np.ascontiguousarray(((u + 32767 + ((u >> 16) & 1)) >> 16).astype(np.uint16))


@lru_cache(maxsize=1)
def resizer():
    fn = ct.CDLL(str(LIB_DIR / "resize.so")).resize_rgb
    fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] * 2
    return fn


def resize_rgb(image, h, w):
    x = np.asarray(image.convert("RGB"))
    if x.shape[:2] == (h, w):
        return x
    out = np.empty((h, w, 3), dtype=np.uint8)
    if resizer()(x.ctypes.data, *x.shape[:2], out.ctypes.data, h, w):
        raise RuntimeError("invalid image resize")
    return out


def resize(h, w):
    if max(h, w) > 200 * min(h, w):
        raise ValueError("image aspect ratio exceeds 200")
    a, b = round(h / 32) * 32, round(w / 32) * 32
    if a * b > 16777216:
        scale = math.sqrt(16777216 / (h * w))
        a, b = max(1, int(h * scale / 32)) * 32, max(1, int(w * scale / 32)) * 32
    elif a * b < 65536:
        scale = math.sqrt(65536 / (h * w))
        a, b = math.ceil(h * scale / 32) * 32, math.ceil(w * scale / 32) * 32
    if not 0 < a * b <= 16777216:
        raise ValueError("invalid resized image size")
    return a, b


def load(url, root):
    if url.startswith("data:image/") and ";base64," in url:
        return base64.b64decode(url.split(",", 1)[1], validate=True)
    p = urlsplit(url)
    if p.scheme != "file" or p.netloc or root is None:
        raise ValueError(
            "use data:image or a local file inside the configured media directory"
        )
    target = Path(unquote(p.path)).resolve(strict=True)
    if (
        not target.is_relative_to(root.resolve())
        or not target.is_file()
        or target.stat().st_size > 32 << 20
    ):
        raise ValueError("disallowed local media")
    return target.read_bytes()


class Picture(ct.Structure):
    _fields_ = [("patches", ct.c_int)] + [
        (s, ct.c_void_p) for s in ("pixels", "positions", "angles", "features")
    ]


class Span(ct.Structure):
    _fields_ = [("offset", ct.c_int), ("count", ct.c_int), ("values", ct.c_void_p)]


class View(ct.Structure):
    _fields_ = [("count", ct.c_int), ("thw", ct.c_void_p), ("spans", ct.POINTER(Span))]


@dataclass
class ImageInput:
    blob: bytes
    h: int
    w: int
    offset: int
    features: object = None

    def encode(self, positions, lib):
        h, w = self.h, self.w
        n = h * w
        with Image.open(io.BytesIO(self.blob)) as image:
            rgb = resize_rgb(image, h * 16, w * 16)
            x = np.asarray(rgb).reshape(h // 2, 2, 16, w // 2, 2, 16, 3)
            x = x.transpose(0, 3, 1, 4, 6, 2, 5).reshape(n, 3, 1, 16, 16)
            pixels = np.repeat(bf16(x.astype(np.float32) / 127.5 - 1), 2, axis=2)
        ij = (
            np.indices((h, w))
            .reshape(2, h // 2, 2, w // 2, 2)
            .transpose(1, 3, 2, 4, 0)
            .reshape(n, 2)
        )
        angles = ij[:, :, None].astype(np.float32) * 10000.0 ** (
            -np.arange(18, dtype=np.float32) / 18
        )
        phase = angles.reshape(n, 36)
        rot = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
        embed = np.empty((n, 1152), dtype=np.uint16)
        for j in range(0, n, 1024):
            scaled = ij[j : j + 1024].astype(np.float32) * np.array(
                [47 / (h - 1), 47 / (w - 1)], np.float32
            )
            floor = np.minimum(scaled.astype(np.int32), 47)
            ceil = np.minimum(floor + 1, 47)
            dh, dw = (scaled - floor.astype(np.float32)).T
            value = np.zeros((len(dh), 1152), np.float32)
            for a, b, weight in (
                (floor, floor, (1 - dh) * (1 - dw)),
                (floor, ceil, (1 - dh) * dw),
                (ceil, floor, dh * (1 - dw)),
                (ceil, ceil, dh * dw),
            ):
                value += positions[a[:, 0], b[:, 1]] * weight[:, None]
            embed[j : j + len(dh)] = bf16(value)
        self.features = np.empty((n // 4, 5120), np.uint16)
        pic = Picture(
            n,
            pixels.ctypes.data,
            embed.ctypes.data,
            rot.ctypes.data,
            self.features.ctypes.data,
        )
        lib.encode_image(ct.byref(pic))
        self.blob = b""


@dataclass
class Media:
    images: list
    positions: np.ndarray
    delta: int

    def identity(self):
        # Before image encoding discards the source bytes. Placeholder tokens alone
        # cannot distinguish equal-sized images or different patch arrangements.
        return tuple(
            (im.offset, im.h, im.w, hashlib.sha256(im.blob).digest())
            for im in self.images
        )

    def view(self, start, end, runtime):
        spans = []
        for item in self.images:
            lo = max(start, item.offset)
            hi = min(end, item.offset + item.h * item.w // 4)
            if hi <= lo:
                continue
            if item.features is None:
                if runtime.position_table is None:
                    runtime.position_table = np.load(
                        runtime.args.cache / "vision/position.npy", mmap_mode="r"
                    )
                item.encode(runtime.position_table, runtime.lib)
            block = item.features[lo - item.offset : hi - item.offset]
            spans.append(Span(lo - start, hi - lo, block.ctypes.data))
        return View(
            len(spans),
            self.positions[start:end].ctypes.data,
            (Span * len(spans))(*spans),
        )


def prepare_images(ids, urls, root):
    # The template emits one placeholder per image. Expand after tokenization,
    # maintaining independent temporal, vertical and horizontal coordinates.
    if ids.count(PAD) != len(urls):
        raise ValueError("image placeholder mismatch")
    images, output, positions = [], [], []
    cursor = pos = 0
    for url in urls:
        index = ids.index(PAD, cursor)
        output.extend(ids[cursor:index])
        size = index - cursor
        positions.append(
            np.repeat(np.arange(pos, pos + size, dtype=np.int32)[:, None], 3, axis=1)
        )
        pos += size
        blob = load(url, root)
        with Image.open(io.BytesIO(blob)) as image:
            height, width = resize(image.height, image.width)
            # Validate the compressed payload before this request owns any device state.
            image.load()
        h, w = height // 32, width // 32
        if len(output) + h * w >= CONTEXT:
            raise ValueError("too many visual tokens")
        images.append(ImageInput(blob, h * 2, w * 2, len(output)))
        output.extend([PAD] * (h * w))
        coords = np.full((h * w, 3), pos, dtype=np.int32)
        coords[:, 1:] += np.indices((h, w)).reshape(2, -1).T.astype(np.int32)
        positions.append(coords)
        pos += max(h, w)
        cursor = index + 1
    output.extend(ids[cursor:])
    tail = len(ids) - cursor
    positions.append(
        np.repeat(np.arange(pos, pos + tail, dtype=np.int32)[:, None], 3, axis=1)
    )
    return output, Media(images, np.concatenate(positions), pos + tail - len(output))
