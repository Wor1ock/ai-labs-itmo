"""BM25 index over the advising markdown corpus.

The corpus is a flat directory of .md files. A chunk is a piece of one file
with a known line range, so the agent can cite `path:lines`.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import config

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")
HEADING_RE = re.compile(r"^#{1,3} ")

# Short list of Russian endings. It is not a stemmer, but it merges the forms
# that matter for search: стипендия, стипендии, стипендию.
SUFFIXES = (
    "иями", "ями", "ами", "ов", "ев", "ий", "ый", "ая", "ое", "ые", "ых",
    "ам", "ям", "ом", "ем", "ой", "ей", "ую", "юю", "а", "я", "ы", "и",
    "у", "ю", "е", "о",
)


class CorpusError(Exception):
    """Raised when a path or a range is not allowed."""

    def __init__(self, type_, message):
        super().__init__(message)
        self.type = type_
        self.message = message


def tokens(text):
    """Lowercase, replace ё, cut short Russian endings."""
    out = []
    for word in TOKEN_RE.findall(text.lower().replace("ё", "е")):
        if len(word) > 4:
            for suffix in SUFFIXES:
                if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                    word = word[: -len(suffix)]
                    break
        out.append(word)
    return out


@dataclass
class Chunk:
    path: str
    start: int
    end: int
    heading: str
    text: str


def split_chunks(lines, path, max_chars=config.CHUNK_CHARS):
    """Split file lines into chunks of about max_chars, keeping line numbers."""
    sections = []
    cur = {"heading": "", "start": 1, "lines": []}
    for number, line in enumerate(lines, 1):
        if HEADING_RE.match(line):
            if cur["lines"]:
                sections.append(cur)
            cur = {"heading": line.strip("# ").strip(), "start": number, "lines": [line]}
        else:
            if not cur["lines"]:
                cur["start"] = number
            cur["lines"].append(line)
    if cur["lines"]:
        sections.append(cur)

    chunks = []
    for section in sections:
        buf, start = [], section["start"]
        for offset, line in enumerate(section["lines"]):
            buf.append(line)
            if sum(len(x) + 1 for x in buf) >= max_chars and line.strip() == "":
                chunks.append(
                    Chunk(path, start, start + len(buf) - 1, section["heading"], "".join(buf).strip())
                )
                buf, start = [], start + len(buf)
        rest = "".join(buf).strip()
        if rest:
            chunks.append(Chunk(path, start, start + len(buf) - 1, section["heading"], rest))
    return [c for c in chunks if c.text]


class BM25:
    """Okapi BM25 with a small suffix strip for Russian."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.n, 1)
        self.tf = [Counter(d) for d in docs]
        df = Counter()
        for doc in docs:
            df.update(set(doc))
        self.idf = {
            term: math.log(1 + (self.n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def scores(self, query):
        terms = tokens(query)
        out = [0.0] * self.n
        for term in terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * len(self.docs[i]) / self.avgdl)
                out[i] += idf * freq * (self.k1 + 1) / denom
        return out


class Corpus:
    """Flat markdown corpus with a BM25 index and a guarded reader."""

    def __init__(self, root=None, max_chars=config.CHUNK_CHARS):
        self.root = Path(root or config.CORPUS_ROOT).resolve()
        if not self.root.is_dir():
            raise CorpusError("corpus_not_found", f"нет каталога корпуса: {self.root}")
        self.files = sorted(p for p in self.root.glob("*.md") if p.is_file())
        if not self.files:
            raise CorpusError("empty_index", f"в каталоге нет .md файлов: {self.root}")
        self._lines = {}
        self.chunks = []
        for path in self.files:
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            self._lines[path.name] = lines
            self.chunks.extend(split_chunks(lines, path.name, max_chars))
        self.bm25 = BM25([tokens(c.heading + " " + c.text) for c in self.chunks])

    @property
    def stats(self):
        sizes = [len(v) for v in self._lines.values()]
        return {
            "root": str(self.root),
            "files": len(self.files),
            "chunks": len(self.chunks),
            "lines_total": sum(sizes),
            "lines_mean": round(sum(sizes) / len(sizes), 1),
            "chars_total": sum(len("".join(v)) for v in self._lines.values()),
        }

    def search(self, query, top_k=config.TOP_K):
        if not isinstance(query, str) or not query.strip():
            raise CorpusError("invalid_query", "query должен быть непустой строкой")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
            raise CorpusError("invalid_top_k", "top_k должен быть целым от 1 до 10")
        scores = self.bm25.scores(query)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = []
        for i in order[:top_k]:
            if scores[i] <= 0:
                break
            chunk = self.chunks[i]
            hits.append(
                {
                    "path": chunk.path,
                    "lines": f"{chunk.start}-{chunk.end}",
                    "heading": chunk.heading,
                    "score": round(scores[i], 2),
                    "snippet": chunk.text[: config.SNIPPET_CHARS],
                }
            )
        if not hits:
            raise CorpusError("no_hits", "по запросу ничего не найдено, смени формулировку")
        return hits

    def resolve(self, path):
        if not isinstance(path, str) or not path.strip():
            raise CorpusError("invalid_path", "path должен быть непустой строкой")
        candidate = (self.root / path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise CorpusError("path_not_allowed", f"путь вне корпуса: {path}")
        if candidate.suffix != ".md":
            raise CorpusError("path_not_allowed", "читать можно только .md файлы корпуса")
        if not candidate.is_file():
            raise CorpusError("file_not_found", f"файл не найден: {path}")
        return candidate

    def read(self, path, start_line=1, end_line=None):
        file = self.resolve(path)
        lines = self._lines[file.name]
        total = len(lines)
        if isinstance(start_line, bool) or not isinstance(start_line, int):
            raise CorpusError("invalid_range", "start_line должен быть целым числом")
        if end_line is not None and (isinstance(end_line, bool) or not isinstance(end_line, int)):
            raise CorpusError("invalid_range", "end_line должен быть целым числом")
        if start_line < 1:
            raise CorpusError("invalid_range", "start_line должен быть не меньше 1")
        if end_line is None:
            end_line = min(total, start_line + config.MAX_READ_LINES - 1)
        if end_line < start_line:
            raise CorpusError("invalid_range", "нужно 1 <= start_line <= end_line")
        if end_line - start_line + 1 > config.MAX_READ_LINES:
            raise CorpusError("range_too_large", f"не больше {config.MAX_READ_LINES} строк за раз")
        if start_line > total:
            raise CorpusError("invalid_range", f"в файле всего {total} строк")
        end_line = min(end_line, total)
        text = "".join(lines[start_line - 1 : end_line])
        return {
            "path": file.name,
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": total,
            "text": text,
        }

    def contacts(self, path):
        """Extract email and phone lines from one file."""
        file = self.resolve(path)
        text = "".join(self._lines[file.name])
        emails = sorted(set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)))
        phones = sorted(set(re.findall(r"\+7\s?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}", text)))
        if not emails and not phones:
            raise CorpusError("no_contacts", f"в файле {path} нет контактов")
        return {"path": file.name, "emails": emails, "phones": phones}

    def listing(self):
        out = []
        for path in self.files:
            lines = self._lines[path.name]
            title = lines[0].strip("# \n") if lines else ""
            summary = ""
            for line in lines[1:]:
                if line.strip() and not line.startswith(("#", "|", "-", "*", ">")):
                    summary = line.strip()
                    break
            out.append({"path": path.name, "title": title, "summary": summary[:200]})
        return out
