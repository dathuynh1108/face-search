"""Bounded, memory-only multipart parsing and per-operation field contracts."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from enum import StrEnum
from unicodedata import category, normalize
from uuid import UUID

from fastapi import Request
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .domain import Code, Problem, Upload

MIB = 1024 * 1024


class Operation(StrEnum):
    INSPECT = "inspect"
    CREATE = "create"
    APPEND = "append"
    COMPARE = "compare"
    VERIFY = "verify"

    @property
    def is_write(self) -> bool:
        return self in (Operation.CREATE, Operation.APPEND)

    @property
    def field(self) -> str:
        if self.is_write:
            return "photos"
        return "image" if self is Operation.INSPECT else "frames"

    @property
    def fields(self) -> set[str]:
        required = {"consent_confirmed"}
        if self.is_write:
            required.add("same_person_confirmed")
        if self is Operation.CREATE:
            required.add("display_name")
        if self is Operation.VERIFY:
            required.add("person_id")
        return required

    @property
    def limit(self) -> int:
        if self.is_write:
            return 26 * MIB
        return (6 if self is Operation.INSPECT else 4) * MIB

    def openapi(self) -> dict:
        properties = {name: {"type": "string", "enum": ["true"]} for name in self.fields}
        if self is Operation.CREATE:
            properties["display_name"] = {"type": "string", "minLength": 1, "maxLength": 80}
        elif self is Operation.VERIFY:
            properties["person_id"] = {"type": "string", "format": "uuid"}
        binary = {"type": "string", "format": "binary"}
        properties[self.field] = (
            binary
            if self is Operation.INSPECT
            else {
                "type": "array",
                "items": binary,
                "minItems": 1 if self.is_write else 3,
                "maxItems": 5 if self.is_write else 3,
            }
        )
        schema = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
            "required": sorted(properties),
        }
        return {
            "requestBody": {
                "required": True,
                "content": {"multipart/form-data": {"schema": schema}},
            }
        }


@dataclass(slots=True)
class Submission:
    files: list[Upload]
    display_name: str | None = None
    person_id: UUID | None = None


class MemoryParser(MultiPartParser):
    # Greater than every allowed body. No file can roll over to disk.
    spool_max_size = 27 * MIB
    complete = False

    def on_end(self) -> None:
        self.complete = True


async def _bounded_body(request: Request, limit: int) -> AsyncGenerator[bytes]:
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise Problem(Code.PAYLOAD_TOO_LARGE)
        yield chunk


async def submission(request: Request, operation: Operation) -> Submission:
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media != "multipart/form-data":
        raise Problem(Code.UNSUPPORTED_MEDIA)
    try:
        if int(request.headers.get("content-length", "0")) > operation.limit:
            raise Problem(Code.PAYLOAD_TOO_LARGE)
        parser = MemoryParser(
            request.headers,
            _bounded_body(request, operation.limit),
            max_files=5,
            max_fields=5,
            max_part_size=1024,
        )
        form = await parser.parse()
    except (MultiPartException, ValueError, UnicodeError) as exc:
        raise Problem(Code.BAD_MULTIPART) from exc
    try:
        if not parser.complete:
            raise Problem(Code.BAD_MULTIPART)
        fields: dict[str, str] = {}
        files = []
        for name, part in form.multi_items():
            if isinstance(part, UploadFile):
                if name != operation.field:
                    raise Problem(Code.INVALID_INPUT)
                limit = MIB if name == "frames" else 5 * MIB
                if part.size is None or part.size > limit:
                    raise Problem(Code.PAYLOAD_TOO_LARGE, len(files))
                files.append(Upload(await part.read(), part.content_type or ""))
            elif name in operation.fields and name not in fields:
                fields[name] = part
            else:
                raise Problem(Code.INVALID_INPUT)
    finally:
        await form.close()
    for name in operation.fields & {"consent_confirmed", "same_person_confirmed"}:
        if fields.get(name) != "true":
            raise Problem(Code.CONFIRMATION_REQUIRED)
    if fields.keys() != operation.fields:
        raise Problem(Code.INVALID_INPUT)
    if operation.is_write:
        if not 1 <= len(files) <= 5:
            raise Problem(Code.INVALID_INPUT)
    elif len(files) != (1 if operation is Operation.INSPECT else 3):
        raise Problem(Code.INVALID_INPUT)
    result = Submission(files)
    if operation is Operation.CREATE:
        name = normalize("NFC", fields["display_name"]).strip()
        if not 1 <= len(name) <= 80 or any(category(ch) == "Cc" for ch in name):
            raise Problem(Code.INVALID_INPUT)
        result.display_name = name
    if operation is Operation.VERIFY:
        try:
            result.person_id = UUID(fields["person_id"])
        except ValueError as exc:
            raise Problem(Code.INVALID_INPUT) from exc
    return result
