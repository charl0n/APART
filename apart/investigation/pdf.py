"""A page of vector graphics written as PDF, without further packages.

Coordinates are pixels from the upper left corner, as in SVG. Arial or Liberation Sans, whose
letters are equally wide, is embedded if the system has it, reduced to the glyphs that occur.
Otherwise the viewer supplies its Helvetica. Characters outside Windows-1252 print as "?".
"""

from __future__ import annotations

import re
import struct
import zlib
from functools import cache
from pathlib import Path

_FOLDERS = (
    "C:/Windows/Fonts",
    "/mnt/c/Windows/Fonts",
    "/usr/share/fonts/truetype/liberation",
    "/usr/share/fonts/truetype/liberation2",
    "/usr/share/fonts/liberation-sans",
    "/usr/share/fonts/truetype/msttcorefonts",
    "/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
)
_FILES = {
    False: ("arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"),
    True: ("arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"),
}
_SCALE = 0.75  # points per pixel


def _encode(text: str) -> bytes:
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text).encode("cp1252", "replace")


class _Font:
    """The parts of a TrueType file that an embedded subset needs."""

    def __init__(self, data: bytes):
        count = struct.unpack_from(">H", data, 4)[0]
        self.tables = {}
        for index in range(count):
            tag, _, offset, length = struct.unpack_from(">4sLLL", data, 12 + 16 * index)
            self.tables[tag] = data[offset : offset + length]
        head, hhea = self.tables[b"head"], self.tables[b"hhea"]
        self.units, wide = struct.unpack_from(">H", head, 18)[0], struct.unpack_from(">h", head, 50)[0]
        self.box = struct.unpack_from(">4h", head, 36)
        self.ascent, self.descent = struct.unpack_from(">2h", hhea, 4)
        self.glyphs = struct.unpack_from(">H", self.tables[b"maxp"], 4)[0]
        offsets = struct.unpack_from(f">{self.glyphs + 1}{'L' if wide else 'H'}", self.tables[b"loca"])
        self.offsets = offsets if wide else [2 * offset for offset in offsets]
        metrics = struct.unpack_from(">H", hhea, 34)[0]
        advances = struct.unpack_from(">" + "Hh" * metrics, self.tables[b"hmtx"])[::2]
        self.glyph_of = self._characters()
        self.widths = {
            code: round(
                advances[min(self.glyph_of.get(ord(bytes([code]).decode("cp1252", "replace")), 0), metrics - 1)]
                * 1000
                / self.units
            )
            for code in range(32, 256)
        }

    def _characters(self) -> dict[int, int]:
        table = self.tables[b"cmap"]
        for index in range(struct.unpack_from(">H", table, 2)[0]):
            platform, encoding, start = struct.unpack_from(">HHL", table, 4 + 8 * index)
            if (platform, encoding) == (3, 1) and struct.unpack_from(">H", table, start)[0] == 4:
                break
        else:
            raise ValueError("the font has no Unicode table")
        segments = struct.unpack_from(">H", table, start + 6)[0] // 2
        ends, starts, deltas, ranges = (
            struct.unpack_from(f">{segments}H", table, start + 14 + part * 2 * segments + (2 if part else 0))
            for part in range(4)
        )
        base, result = start + 16 + 6 * segments, {}
        for number, (first, last, delta, offset) in enumerate(zip(starts, ends, deltas, ranges)):
            for code in range(first, min(last, 0xFFFE) + 1):
                glyph = code
                if offset:
                    glyph = struct.unpack_from(">H", table, base + 2 * number + offset + 2 * (code - first))[0]
                    if not glyph:
                        continue
                result[code] = (glyph + delta) & 0xFFFF
        return result

    def subset(self, codes: set[int]) -> bytes:
        """Font file in which all glyphs but those of the characters are empty."""
        outlines, pending = (
            {},
            {0, *(self.glyph_of.get(ord(bytes([code]).decode("cp1252", "replace")), 0) for code in codes)},
        )
        while pending:
            glyph = pending.pop()
            outline = outlines[glyph] = self.tables[b"glyf"][self.offsets[glyph] : self.offsets[glyph + 1]]
            if outline and struct.unpack_from(">h", outline)[0] < 0:  # composed of other glyphs
                position, more = 10, True
                while more:
                    flags, part = struct.unpack_from(">HH", outline, position)
                    position += (
                        4
                        + (4 if flags & 1 else 2)
                        + (2 if flags & 8 else 4 if flags & 0x40 else 8 if flags & 0x80 else 0)
                    )
                    more = flags & 0x20
                    if part not in outlines:
                        pending.add(part)
        glyf, loca = bytearray(), []
        for glyph in range(self.glyphs):
            loca.append(len(glyf))
            glyf += outlines.get(glyph, b"")
            glyf += bytes(-len(glyf) % 4)
        head = bytearray(self.tables[b"head"])
        struct.pack_into(">h", head, 50, 1)
        tables = {
            tag: self.tables[tag]
            for tag in (b"cmap", b"cvt ", b"fpgm", b"hhea", b"hmtx", b"maxp", b"prep")
            if tag in self.tables
        }
        tables |= {
            b"glyf": bytes(glyf),
            b"head": bytes(head),
            b"loca": struct.pack(f">{len(loca) + 1}L", *loca, len(glyf)),
        }
        power = 1 << (len(tables).bit_length() - 1)
        result = bytearray(
            struct.pack(">LHHHH", 0x10000, len(tables), 16 * power, power.bit_length() - 1, 16 * (len(tables) - power))
        )
        offset, body = 12 + 16 * len(tables), bytearray()
        for tag, content in sorted(tables.items()):
            padded = content + bytes(-len(content) % 4)
            total = sum(struct.unpack(f">{len(padded) // 4}L", padded)) & 0xFFFFFFFF
            result += struct.pack(">4sLLL", tag, total, offset + len(body), len(content))
            body += padded
        return bytes(result + body)


@cache
def _font(bold: bool) -> _Font | None:
    for folder in _FOLDERS:
        for name in _FILES[bold]:
            try:
                return _Font(Path(folder, name).read_bytes())
            except (OSError, ValueError, KeyError, struct.error):  # not there, or not usable
                continue
    return None


def measure(text: str, size: float, bold: bool = False) -> float:
    if font := _font(bold):
        return sum(font.widths[code] for code in _encode(text)) * size / 1000
    narrow, wide = "ijltfr.,:;'|!()[]{}/\\-* ", "mMW@%…"
    return (
        sum(0.34 if item in narrow else 0.98 if item in wide else 0.75 if item.isupper() else 0.6 for item in text)
        * size
    )


class Page:
    def __init__(self, width: float, height: float):
        self.width, self.height = width * _SCALE, height * _SCALE
        self._content = [f"{_SCALE} 0 0 {-_SCALE} 0 {self.height:.2f} cm 1 j"]
        self._used = {False: set(), True: set()}

    def path(
        self,
        commands: str,
        *,
        fill: str | None = None,
        stroke: str | None = None,
        width: float = 1,
        dash: str = "",
    ) -> None:
        """``commands``: SVG path data with absolute coordinates and the commands M, L, H, V, Q, C and Z."""
        result, x, y = [], 0.0, 0.0
        for command, numbers in re.findall(r"([MLHVQCZ])([^MLHVQCZ]*)", commands):
            values = [float(number) for number in re.findall(r"-?\d+(?:\.\d+)?", numbers)]
            if command == "Z":
                result.append("h")
                continue
            if command == "H":
                values = [values[0], y]
            elif command == "V":
                values = [x, values[0]]
            elif command == "Q":  # as a cubic curve
                a, b, c, d = values
                values = [x + (a - x) * 2 / 3, y + (b - y) * 2 / 3, c + (a - c) * 2 / 3, d + (b - d) * 2 / 3, c, d]
            x, y = values[-2:]
            result.append(
                " ".join(f"{value:.2f}" for value in values) + {"M": " m", "Q": " c", "C": " c"}.get(command, " l")
            )
        paint = f"{self._colour(fill)} rg " if fill else ""
        paint += f"{self._colour(stroke)} RG {width} w [{dash}] 0 d " if stroke else ""
        self._content.append(f"{paint}{' '.join(result)} {'B*' if fill and stroke else 'f*' if fill else 'S'}")

    def rectangle(
        self, x: float, y: float, width: float, height: float, radius: float = 0, *, flat: bool = False, **style
    ) -> None:
        """With round corners; ``flat`` leaves the lower ones square."""
        r, low, right, bottom = radius, 0 if flat else radius, x + width, y + height
        self.path(
            f"M{x + r} {y}H{right - r}Q{right} {y} {right} {y + r}"
            f"V{bottom - low}Q{right} {bottom} {right - low} {bottom}"
            f"H{x + low}Q{x} {bottom} {x} {bottom - low}V{y + r}Q{x} {y} {x + r} {y}Z",
            **style,
        )

    def circle(self, x: float, y: float, radius: float, squeeze: float = 1, **style) -> None:
        a, b, k = radius * squeeze, radius, 0.5523
        self.path(
            f"M{x + a} {y}C{x + a} {y + b * k} {x + a * k} {y + b} {x} {y + b}"
            f"C{x - a * k} {y + b} {x - a} {y + b * k} {x - a} {y}"
            f"C{x - a} {y - b * k} {x - a * k} {y - b} {x} {y - b}"
            f"C{x + a * k} {y - b} {x + a} {y - b * k} {x + a} {y}Z",
            **style,
        )

    def text(
        self, x: float, y: float, text: str, size: float, colour: str, *, bold: bool = False, right: bool = False
    ) -> None:
        """``x`` is the left end, or the right one with ``right``."""
        encoded = _encode(text)
        self._used[bold] |= set(encoded)
        x -= measure(text, size, bold) if right else 0
        escaped = re.sub(rb"([\\()])", rb"\\\1", encoded).decode("latin-1")
        self._content.append(
            f"BT /F{int(bold)} {size} Tf {self._colour(colour)} rg 1 0 0 -1 {x:.2f} {y:.2f} Tm ({escaped}) Tj ET"
        )

    @staticmethod
    def _colour(value: str) -> str:
        return " ".join(f"{int(value[start : start + 2], 16) / 255:.3f}" for start in (1, 3, 5))

    def to_bytes(self) -> bytes:
        objects: list[bytes] = []

        def add(content: str, stream: bytes | None = None) -> int:
            if stream is not None:
                packed = zlib.compress(stream, 9)
                content = f"<<{content}/Filter/FlateDecode/Length {len(packed)}>>"
                objects.append(content.encode() + b"\nstream\n" + packed + b"\nendstream")
            else:
                objects.append(content.encode())
            return len(objects)

        names = []
        for bold, codes in self._used.items():
            style, font = "-Bold" if bold else "", _font(bold)
            if not codes:
                continue
            if font is None:
                number = add(f"<</Type/Font/Subtype/Type1/BaseFont/Helvetica{style}/Encoding/WinAnsiEncoding>>")
            else:
                program = font.subset(codes)
                file = add(f"/Length1 {len(program)}", program)
                scale = 1000 / font.units
                box = " ".join(str(round(value * scale)) for value in font.box)
                descriptor = add(
                    f"<</Type/FontDescriptor/FontName/APARTX+Sans{style}/Flags 32/FontBBox[{box}]/ItalicAngle 0"
                    f"/Ascent {round(font.ascent * scale)}/Descent {round(font.descent * scale)}/CapHeight 716"
                    f"/StemV {140 if bold else 80}/FontFile2 {file} 0 R>>"
                )
                widths = " ".join(str(font.widths[code]) for code in range(32, 256))
                number = add(
                    f"<</Type/Font/Subtype/TrueType/BaseFont/APARTX+Sans{style}/Encoding/WinAnsiEncoding"
                    f"/FirstChar 32/LastChar 255"
                    f"/Widths[{widths}]/FontDescriptor {descriptor} 0 R>>"
                )
            names.append(f"/F{int(bold)} {number} 0 R")
        content = add("", "\n".join(self._content).encode("latin-1"))
        page = len(objects) + 1
        add(
            f"<</Type/Page/Parent {page + 1} 0 R/MediaBox[0 0 {self.width:.2f} {self.height:.2f}]"
            f"/Resources<</Font<<{''.join(names)}>>>>/Contents {content} 0 R>>"
        )
        add(f"<</Type/Pages/Kids[{page} 0 R]/Count 1>>")
        add(f"<</Type/Catalog/Pages {page + 1} 0 R>>")
        result, offsets = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n"), []
        for number, content in enumerate(objects, start=1):
            offsets.append(len(result))
            result += f"{number} 0 obj\n".encode() + content + b"\nendobj\n"
        start = len(result)
        result += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
        result += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
        result += f"trailer\n<</Size {len(objects) + 1}/Root {len(objects)} 0 R>>\nstartxref\n{start}\n%%EOF\n".encode()
        return bytes(result)
