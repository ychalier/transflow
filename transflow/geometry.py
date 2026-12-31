import re
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from transflow.config import GeometrySourceConfig
from typing import Callable, Literal
from xml.etree import ElementTree
from xml.etree.ElementTree import Element
from tempfile import mkstemp

import numpy as np

from .config import GeometrySourceConfig
from .types import Flow, Rgb

SVG_NS = "{http://www.w3.org/2000/svg}"
INKSCAPE = "inkscape"


class Point:

    def __init__(self, x: float, y: float, control: bool):
        self.x = x
        self.y = y
        self.control = control

    def __str__(self):
        return f"({self.x}, {self.y}, {'C' if self.control else 'N'})"

    def __repr__(self):
        return f"Point({self.x}, {self.y}, {'C' if self.control else 'N'})"

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, Point):
            return False
        return self.x == value.x and self.y == value.y and self.control == value.control

    def __hash__(self):
        return hash((self.x, self.y, self.control))

    def __add__(self, other) -> "Point":
        if isinstance(other, Point):
            return Point(self.x + other.x, self.y + other.y, self.control)
        raise TypeError()

    def __radd__(self, other):
        if isinstance(other, Point):
            self.x += other.x
            self.y += other.y
        raise TypeError()

    def __sub__(self, other):
        if isinstance(other, Point):
            return Point(self.x - other.x, self.y - other.y, self.control)
        raise TypeError()

    def __rmul__(self, alpha: float):
        return Point(alpha * self.x, alpha * self.y, self.control)

    def __truediv__(self, value: object):
        if isinstance(value, int) or isinstance(value, float):
            return Point(self.x / value, self.y / value, self.control)
        raise TypeError()

    def to_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def copy(self) -> "Point":
        return Point(self.x, self.y, self.control)

    @classmethod
    def from_tokens(cls, tokens: list[str], i: int, control: bool):
        if len(tokens) < i + 2:
            raise IndexError(f"Cannot read token at {i} and {i + 1} when there are {len(tokens)} tokens")
        return cls(float(tokens[i]), float(tokens[i + 1]), control)

    @property
    def norm(self) -> float:
        return (self.x * self.x + self.y * self.y) ** .5

    def normalized(self) -> "Point":
        norm_ = self.norm
        assert norm_ > 0
        return Point(self.x / norm_, self.y / norm_, self.control)

    def distance(self, other: "Point") -> float:
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** .5

    def scale(self, sx: float, sy: float):
        return Point(self.x * sx, self.y * sy, self.control)

    def rotate(self, theta: float):
        cos = math.cos(theta)
        sin = math.sin(theta)
        return Point(self.x * cos - self.y * sin, self.x * sin + self.y * cos, self.control)

    def skew(self, ax: float, ay: float):
        return Point(self.x + self.y * math.tan(ax), self.x * math.tan(ay) + self.y, self.control)


class SvgPathParser:

    COMMANDS = "MLCHVZA"

    def __init__(self, path: str):
        self.path = path
        self.tokens: list[str] = re.split("[ ,]", path)
        self.cursor: Point
        self.i: int

    def _parse_line(self, line: list[Point], rel: bool, offset: int = 0, curve: bool = False):
        n = 0
        while self.i < len(self.tokens) and self.tokens[self.i].upper() not in self.COMMANDS:
            try:
                value = Point.from_tokens(self.tokens, self.i + offset, False)
            except ValueError as err:
                print("ValueError:", err)
                print(self.path)
                left = 0
                for j in range(self.i + offset):
                    left += len(self.tokens[j]) + 1
                print(" " * left + "^")
                exit(1)
            point = self.cursor + value if rel else value
            if curve and n % 3 < 2:
                point.control = True
            else:
                self.cursor = point.copy()
            line.append(point)
            n += 1
            self.i += offset + 2

    def _parse_hv(self, line: list[Point], rel: bool, x: bool):
        while self.i < len(self.tokens) and self.tokens[self.i].upper() not in self.COMMANDS:
            value = float(self.tokens[self.i])
            if x:
                self.cursor.x = self.cursor.x + value if rel else value
            else:
                self.cursor.y = self.cursor.y + value if rel else value
            line.append(self.cursor.copy())
            self.i += 1

    def __call__(self) -> list[list[Point]]:
        lines = []
        line = []
        self.cursor = Point(0, 0, False)
        self.i = 0
        while self.i < len(self.tokens):
            cmd = self.tokens[self.i]
            rel = cmd.lower() == cmd
            self.i += 1
            match cmd.upper():
                case "M":
                    if line:
                        lines.append(line[:])
                    line = []
                    self._parse_line(line, rel)
                case "C":
                    self._parse_line(line, rel, curve=True)
                case "A":
                    self._parse_line(line, rel, 5)
                case "L":
                    self._parse_line(line, rel)
                case "H":
                    self._parse_hv(line, rel, True)
                case "V":
                    self._parse_hv(line, rel, False)
                case "Z":
                    if line:
                        lines.append(line[:])
                        line = []
                case "":
                    pass
                case _:
                    raise NotImplementedError(cmd)
        if line:
            lines.append(line[:])
        return lines


def parse_transform(value: str) -> Callable[[Point], Point]:

    # See
    # https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/transform#transform_functions

    m = re.match(r"^matrix\(([\d\.\-, e]+)\)$", value)
    if m is not None:
        a, b, c, d, e, f = tuple(map(float, re.split(r"[ ,]", m.group(1))))
        return lambda vec: Point(a * vec.x + c * vec.y + e, b * vec.x + d * vec.y + f, False)

    m = re.match(r"^translate\((\-?\d*\.?\d*)(?:[ ,]+(\-?\d*\.?\d*))?\)$", value)
    if m is not None:
        tx = float(m.group(1))
        ty = 0 if m.group(2) is None else float(m.group(2))
        offset = Point(tx, ty, False)
        return lambda vec: vec + offset

    m = re.match(r"^scale\((\-?\d*\.?\d*)(?:[ ,]+(\-?\d*\.?\d*))?\)$", value)
    if m is not None:
        sx = float(m.group(1))
        sy = sx if m.group(2) is None else float(m.group(2))
        offset = Point(sx, sy, False)
        return lambda vec: vec.scale(sx, sy)

    m = re.match(r"^rotate\((\-?\d*\.?\d*)(?:[ ,]+(\-?\d*\.?\d*)[, ]+(\-?\d*\.?\d*))?\)$", value)
    if m is not None:
        alpha = float(m.group(1))
        cx: float | Literal[0] = 0 if m.group(2) is None else float(m.group(2))
        cy = 0 if m.group(3) is None else float(m.group(3))
        c = Point(cx, cy, False)
        return lambda vec: (vec - c).rotate(alpha * math.pi / 180.0) + c

    m = re.match(r"^skewX\((\-?\d*\.?\d*)\)$", value)
    if m is not None:
        ax = float(m.group(1))
        return lambda vec: vec.skew(ax * math.pi / 180.0, 0)

    m = re.match(r"^skewY\((\-?\d*\.?\d*)\)$", value)
    if m is not None:
        ay = float(m.group(1))
        return lambda vec: vec.skew(0, ay * math.pi / 180.0)

    raise ValueError(f"Could not parse transform from '{value}'")


def parse_style(element: Element) -> dict:
    style = {}
    if "style" in element.attrib:
        for rule in element.attrib["style"].split(";"):
                key, rule_value = rule.split(":", 1)
                style[key] = rule_value
    # https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute#presentation_attributes
    for kw in ["fill", "fill-opacity", "fill-rule", "filter", "opacity", "stroke",
        "stroke-dasharray", "stroke-dashoffset", "stroke-linecap", "stroke-linejoin",
        "stroke-miterlimit", "stroke-opacity", "stroke-width"]:
        if kw in element.attrib:
            style[kw] = element.attrib[kw]
    return style


def parse_path(path: Element) -> list[list[Point]]:
    return SvgPathParser(path.attrib["d"])()


def parse_polyline(polyline: Element) -> list[Point]:
    coords = list(map(float, re.split("[ ,]", polyline.attrib["points"])))
    return [Point(x, y, False) for x, y in zip(coords[::2], coords[1::2])]


@dataclass
class Line:
    points: list[Point]
    style: dict | None = None

    def to_element(self) -> Element:
        d = f"M {self.points[0].x} {self.points[0].y} "
        i = 1
        while i < len(self.points):
            if self.points[i].control:
                d += f"C {self.points[i].x} {self.points[i].y} {self.points[i + 1].x} {self.points[i + 1].y} {self.points[i + 2].x} {self.points[i + 2].y} "
                i += 3
            else:
                d += f"L {self.points[i].x} {self.points[i].y} "
                i += 1
        style = "" if self.style is None else ";".join(f"{key}:{value}" for key, value in self.style.items())
        return Element("path", { "d": d, "style": style })


@dataclass
class Rect:
    anchor: Point
    width: float
    height: float

    def contains(self, point: Point) -> bool:
        return point.x >= self.anchor.x\
            and point.y >= self.anchor.y\
            and point.x <= self.anchor.x + self.width\
            and point.y <= self.anchor.y + self.height


def parse_svg_element(parent: Element, parent_transforms: list[Callable] = [], root_style: dict | None = None) -> tuple[list[Line], list[Rect]]:

    lines: list[Line] = []
    rects: list[Rect] = []

    if "transform" in parent.attrib:
        parent_transforms.append(parse_transform(parent.attrib["transform"]))

    parent_style = root_style.copy() if root_style else {}
    parent_style.update(parse_style(parent))

    for child in parent:

        child_transform = parse_transform(child.attrib["transform"]) if "transform" in child.attrib else None

        if child.tag == f"{SVG_NS}path" or child.tag == f"{SVG_NS}polyline":

            child_style = parent_style.copy()
            child_style.update(parse_style(child))

            if child.tag == f"{SVG_NS}path":
                child_lines = parse_path(child)
            else:
                child_lines = [parse_polyline(child)]

            if child_transform is not None:
                for line in child_lines:
                    for i, point in enumerate(line):
                            line[i] = child_transform(point)

            if parent_transforms:
                for line in child_lines:
                    for i, _ in enumerate(line):
                        for t in reversed(parent_transforms):
                            line[i] = t(line[i])

            lines += [Line(points, child_style) for points in child_lines]

        elif child.tag == f"{SVG_NS}rect":

            a = Point(float(child.attrib["x"]), float(child.attrib["y"]), False)
            b = a + Point(float(child.attrib["width"]), float(child.attrib["height"]), False)

            if child_transform is not None:
                a = child_transform(a)
                b = child_transform(b)

            if parent_transforms:
                for t in reversed(parent_transforms):
                    a = t(a)
                    b = t(b)

            rects.append(Rect(Point(min(a.x, b.x), min(a.y, b.y), False), abs(a.x - b.x), abs(a.y - b.y)))

        elif child.tag == f"{SVG_NS}g":

            child_lines, child_rects = parse_svg_element(child, parent_transforms[:], parent_style)
            lines += child_lines
            rects += child_rects

    return lines, rects


class GeometrySource:

    def __init__(
        self,
        lines: list[Line],
        rects: list[Rect],
        config: GeometrySourceConfig,
        box: tuple[float, float, float, float] | None = None,
    ):

        self.lines: list[Line] = lines
        self.rects: list[Rect] = rects
        self.config: GeometrySourceConfig = config

        if box is None:
            xs = []
            ys = []
            for line in lines:
                for point in line.points:
                    xs.append(point.x)
                    ys.append(point.y)
            box = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        self.box = box
        self.box = (self.box[0], self.box[1], round(self.box[2]), round(self.box[3]))
        if self.box[2] % 2 != 0 or self.box[3] % 2 != 0:
            raise ValueError(f"Geometry size {self.box[2:]} is not divisible by 2")

        self.pos = np.zeros((sum(len(line.points) for line in lines), 2), dtype=float)
        i = 0
        edges = set()
        for line in lines:
            for j, point in enumerate(line.points):
                self.pos[i] = [point.x, point.y]
                if j < len(line.points) - 1:
                    edges.add((i, i + 1))
                i += 1
        if self.config.snap is not None:
            for i in range(self.pos.shape[0]):
                for j in range(i + 1, self.pos.shape[0]):
                    d = np.linalg.norm(self.pos[i] - self.pos[j])
                    if d < self.config.snap and (j, i) not in edges:
                        edges.add((i, j))
        self.vel = np.zeros_like(self.pos)
        self.edges = np.array(sorted(edges), dtype=int)
        self.rest_lengths = np.linalg.norm(self.pos[self.edges[:, 1]] - self.pos[self.edges[:, 0]], axis=1)

        self.anchors = {}
        for i in range(self.pos.shape[0]):
            pt = Point(self.pos[i][0], self.pos[i][1], False)
            for rect in self.rects:
                if rect.contains(pt):
                    self.anchors[i] = self.pos[i].copy()

    def write_svg(self, path: str | Path):
        root = Element("svg", {
            "xmlns": SVG_NS[1:-1],
            "viewBox": f"{self.box[0]} {self.box[1]} {self.box[2]} {self.box[3]}"
        })
        i = 0
        for line in self.lines:
            for point in line.points:
                point.x = self.pos[i, 0]
                point.y = self.pos[i, 1]
                i += 1
            root.append(line.to_element())
        svg = ElementTree.tostring(root)
        with open(path, "wb") as file:
            file.write(svg)

    def write_image(self, path: str | Path, dpi: float = 96, background: str = "ffffff"):
        _, svg_name = mkstemp(suffix=".svg")
        svg_path = Path(svg_name)
        try:
            self.write_svg(svg_path)
            subprocess.run([
                INKSCAPE,
                f"--export-background={background}",
                f"--export-type={Path(path).suffix.lower()[1:]}",
                f"--export-dpi={dpi}",
                f"--export-filename={path}",
                svg_path
            ])
        finally:
            svg_path.unlink()

    def render(self, dpi: float = 96, background: str = "ffffff") -> Rgb:
        import PIL.Image
        _, png_name = mkstemp(suffix=".png")
        png_path = Path(png_name)
        try:
            self.write_image(png_path, dpi=dpi, background=background)
            for _ in range(3):
                try:
                    image = PIL.Image.open(png_path)
                    array = np.array(image)
                    image.close()
                    return array[:,:,:3]
                except PIL.UnidentifiedImageError:
                    time.sleep(0.1)
            raise RuntimeError("An error occurred while rendering geometry")
        finally:
            png_path.unlink()

    @classmethod
    def from_config(cls, config: GeometrySourceConfig):
        with open(config.path, "r") as file:
            text = file.read()
        svg = ElementTree.fromstring(text)
        box = None
        viewbox = svg.attrib.get("viewBox")
        if viewbox is not None:
            left, top, width, height = tuple(map(float, viewbox.split(" ")))
            box = left, top, width, height
        lines, rects = parse_svg_element(svg)
        if box is not None:
            for line in lines:
                for point in line.points:
                    point.x -= box[0]
                    point.y -= box[1]
            for rect in rects:
                rect.anchor.x -= box[0]
                rect.anchor.y -= box[1]
            box = 0, 0, box[2], box[3]
        return cls(lines, rects, config, box)

    def update(self, flow: Flow):

        p = self.pos
        v = self.vel

        field_velocity = np.zeros_like(p)
        width, height = self.box[2:]
        for k in range(p.shape[0]):
            field_velocity[k] = flow_at(flow, p[k, 0] / width, p[k, 1] / height)
        field_velocity[:, 0] *= -width
        field_velocity[:, 1] *= -height

        if self.config.spring:

            i = self.edges[:, 0]
            j = self.edges[:, 1]

            dt = 1 / self.config.subsamples

            for _ in range(self.config.subsamples):

                delta = p[j] - p[i]
                lengths = np.linalg.norm(delta, axis=1)
                lengths_safe = np.maximum(lengths, 1e-8)
                directions = delta / lengths_safe[:, None]
                stretch = lengths - self.rest_lengths

                relative_velocity = v[j] - v[i]
                relative_speed = np.sum(relative_velocity * directions, axis=1)

                magnitude = self.config.stiffness * stretch + self.config.spring_damping * relative_speed
                forces = magnitude[:, None] * directions
                acceleration = np.zeros_like(p)
                np.add.at(acceleration, i, forces)
                np.add.at(acceleration, j, -forces)

                v += self.config.flow_strength * (field_velocity - v) * dt
                v += acceleration * dt
                v *= np.exp(-self.config.air_damping * dt)
                p += v * dt

                for index, position in self.anchors.items():
                    p[index] = position
                    v[index] = 0

        else:
            p += field_velocity


def flow_at(flow: Flow, x: float, y: float) -> tuple[float, float]:
    flow_height, flow_width, _ = flow.shape

    i = min(1, max(0, y)) * (flow_height - 2)
    j = min(1, max(0, x)) * (flow_width - 2)

    jleft = int(j)
    jright = jleft + 1
    jalpha = j % 1

    itop = int(i)
    ibottom = itop + 1
    ialpha = i % 1

    d = \
       flow[itop,    jleft]  * (1 - ialpha) * (1 - jalpha) \
     + flow[itop,    jright] * (1 - ialpha) * jalpha       \
     + flow[ibottom, jleft]  * ialpha       * (1 - jalpha) \
     + flow[ibottom, jright] * ialpha       * jalpha

    return d / (flow_width, flow_height)
