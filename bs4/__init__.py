from __future__ import annotations

from html.parser import HTMLParser


class Tag:
    def __init__(self, name: str, text: str) -> None:
        self.name = name
        self._text = text

    def get_text(self, separator: str = "") -> str:
        if not separator:
            return self._text
        return separator.join(self._text.split())


class _SoupParser(HTMLParser):
    def __init__(self, target_names: set[str]) -> None:
        super().__init__()
        self._target_names = target_names
        self._current_name: str | None = None
        self._text_parts: list[str] = []
        self.tags: list[Tag] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        name = tag.lower()
        if name in self._target_names:
            self._current_name = name
            self._text_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_name is not None:
            self._text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        name = tag.lower()
        if self._current_name == name:
            self.tags.append(Tag(name, "".join(self._text_parts)))
            self._current_name = None
            self._text_parts = []


class BeautifulSoup:
    def __init__(self, markup: str, parser: str) -> None:
        self._markup = markup
        self._parser = parser

    def find_all(self, names: list[str]) -> list[Tag]:
        parser = _SoupParser({name.lower() for name in names})
        parser.feed(self._markup)
        return parser.tags
