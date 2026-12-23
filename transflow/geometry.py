from xml.etree import ElementTree
from xml.etree.ElementTree import Element


class GeometrySource:

    def __init__(self, path: str):
        self.path = path
        with open(self.path, "r", encoding="utf8") as file:
            svg = file.read()
        print(svg)
    
    @classmethod
    def from_args(cls, path: str):
        return cls(path)
