"""Tool schemas and handlers for the advising agent.

Every handler takes JSON-friendly arguments and returns a dict.
A handler raises CorpusError for a bad request; execute() turns it into
a structured tool result, so the model can see the problem and retry.
"""

import json

from .corpus import CorpusError

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Ищет фрагменты в базе знаний по эдвайзингу ИТМО. "
                "Возвращает путь к файлу, номера строк, заголовок и отрывок. "
                "Вызывай первым для любого вопроса."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "поисковый запрос на русском"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_doc",
            "description": (
                "Читает фрагмент markdown-файла корпуса по номерам строк. "
                "Используй путь из результата search_docs. Не больше 60 строк за вызов."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "имя файла из корпуса"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_docs",
            "description": "Показывает список всех разделов корпуса с заголовком и кратким описанием.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_contacts",
            "description": (
                "Достаёт email и телефоны из одного файла корпуса. "
                "Вызывай, когда нужен контакт ответственного подразделения."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "имя файла из корпуса"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
]

ALLOWED_ARGS = {
    tool["function"]["name"]: set(tool["function"]["parameters"]["properties"]) for tool in TOOLS
}


class ToolBox:
    """Handlers plus a small switch to simulate one failing call."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.fail_search_once = False
        self.handlers = {
            "search_docs": self.search_docs,
            "read_doc": self.read_doc,
            "list_docs": self.list_docs,
            "get_contacts": self.get_contacts,
        }

    def search_docs(self, query, top_k=5):
        return {"query": query, "results": self.corpus.search(query, top_k)}

    def read_doc(self, path, start_line=1, end_line=None):
        return self.corpus.read(path, start_line, end_line)

    def list_docs(self):
        docs = self.corpus.listing()
        return {"count": len(docs), "docs": docs}

    def get_contacts(self, path):
        return self.corpus.contacts(path)

    def execute(self, name, raw_arguments):
        """Return (ok, payload). Never raises."""
        if self.fail_search_once and name == "search_docs":
            self.fail_search_once = False
            return False, {
                "error": {
                    "type": "tool_execution_error",
                    "message": "временный сбой поиска, повтори вызов",
                }
            }
        handler = self.handlers.get(name)
        if handler is None:
            return False, {"error": {"type": "unknown_tool", "message": f"нет инструмента {name}"}}

        try:
            args = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return False, {"error": {"type": "invalid_arguments", "message": f"не JSON: {exc}"}}
        if not isinstance(args, dict):
            return False, {"error": {"type": "invalid_arguments", "message": "аргументы должны быть объектом"}}

        extra = set(args) - ALLOWED_ARGS[name]
        if extra:
            return False, {
                "error": {"type": "invalid_arguments", "message": f"лишние аргументы: {sorted(extra)}"}
            }

        try:
            return True, handler(**args)
        except CorpusError as exc:
            return False, {"error": {"type": exc.type, "message": exc.message}}
        except TypeError as exc:
            return False, {"error": {"type": "invalid_arguments", "message": str(exc)}}
        except Exception as exc:
            return False, {"error": {"type": "tool_execution_error", "message": str(exc)}}
