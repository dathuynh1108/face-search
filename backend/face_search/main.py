"""Local HTTP boundary. Exporting the schema never opens the DB or loads models."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import UUID, uuid4

import psycopg
from fastapi import (
    APIRouter,
    FastAPI,
    Header,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import UUID4
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import contracts as dto
from .domain import Code, Mode, Problem, Upload
from .errors import ERRORS, problem_response
from .settings import Settings
from .uploads import MIB, Operation, Submission, submission

if TYPE_CHECKING:
    from .service import Service

logger = logging.getLogger(__name__)
API = "/api/v1"
router = APIRouter(
    prefix=API,
    responses={
        status: {"model": dto.ErrorResponse}
        for status in (400, 401, 403, 404, 409, 413, 415, 422, 429, 500, 503, 504)
    },
)
RequestKey = Annotated[UUID4, Header(alias="Idempotency-Key")]


def check_origin(request: Request | WebSocket, settings: Settings) -> None:
    host = request.headers.get("host", "").lower()
    if host.split(":")[0] not in {"127.0.0.1", "localhost"} and host not in {"[::1]", "[::1]:8100"}:
        raise Problem(Code.ORIGIN_DENIED)
    origins = request.headers.getlist("origin")
    if origins and (len(origins) != 1 or origins[0] not in settings.origins):
        raise Problem(Code.ORIGIN_DENIED)


def authorize(request: Request, settings: Settings) -> None:
    check_origin(request, settings)
    if request.url.path not in ("/health/live", "/health/ready"):
        values = request.headers.getlist("authorization")
        if len(values) != 1 or not hmac.compare_digest(
            values[0].encode(), b"Bearer " + settings.token.encode()
        ):
            raise Problem(Code.UNAUTHORIZED)
    allowed = (
        {"limit", "q", "cursor"}
        if request.method == "GET" and request.url.path == API + "/people"
        else set()
    )
    if any(
        key not in allowed or len(request.query_params.getlist(key)) != 1
        for key in request.query_params
    ):
        raise Problem(Code.INVALID_INPUT)
    if len(request.headers.getlist("idempotency-key")) > 1:
        raise Problem(Code.INVALID_INPUT)


def create_app(service: Service | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from .service import Service

        current = service or Service(Settings.from_env())
        app.state.service = current
        async with current.running():
            yield

    app = FastAPI(
        title="Face Search",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        request.state.request_id = uuid4()
        try:
            authorize(request, request.app.state.service.settings)
            response = await call_next(request)
        except Problem as exc:
            response = problem_response(request, exc)
        except psycopg.Error:
            response = problem_response(request, Problem(Code.STORE_UNAVAILABLE))
        except Exception as exc:
            # Never log exception messages, SQL, file names or request data.
            logger.error("request=%s failure=%s", request.state.request_id, type(exc).__name__)
            response = problem_response(request, Problem(Code.INTERNAL_ERROR))
        response.headers["X-Request-Id"] = str(request.state.request_id)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, _exc):
        return problem_response(request, Problem(Code.INVALID_INPUT))

    @app.exception_handler(StarletteHTTPException)
    async def routing_error(request: Request, exc):
        code = {404: Code.NOT_FOUND, 413: Code.PAYLOAD_TOO_LARGE}.get(
            exc.status_code, Code.INVALID_INPUT
        )
        return problem_response(request, Problem(code))

    @app.get("/health/live")
    async def live() -> dto.Health:
        return dto.Health(status="ok")

    @app.get("/health/ready", responses={503: {"model": dto.Health}})
    def ready(request: Request) -> dto.Health:
        try:
            request.app.state.service.check()
        except (Problem, psycopg.Error):
            return JSONResponse({"status": "unavailable"}, 503)
        return dto.Health(status="ready")

    app.include_router(router)
    return app


@router.get("/gallery")
def gallery(request: Request) -> dto.GalleryStatus:
    return request.app.state.service.gallery()


@router.get("/people")
def people(
    request: Request,
    q: Annotated[str | None, Query(min_length=1, max_length=80)] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    cursor: Annotated[str | None, Query(min_length=1, max_length=1024)] = None,
) -> dto.PersonPage:
    return request.app.state.service.store.list_people(q, limit, cursor)


@router.get("/people/{person_id}")
def person(request: Request, person_id: UUID) -> dto.PersonDetail:
    return request.app.state.service.store.person(person_id)


@router.get(
    "/people/{person_id}/photos/{photo_id}",
    response_class=Response,
    responses={
        200: {
            "content": {
                mime: {"schema": {"type": "string", "format": "binary"}}
                for mime in ("image/jpeg", "image/png")
            }
        }
    },
)
def portrait(request: Request, person_id: UUID, photo_id: UUID) -> Response:
    data = request.app.state.service.store.portrait(person_id, photo_id)
    mime = "image/png" if data.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
    return Response(data, media_type=mime)


@router.delete("/people/{person_id}", status_code=204)
def delete_person(request: Request, person_id: UUID) -> Response:
    request.app.state.service.delete(person_id)
    return Response(status_code=204)


@router.delete("/people/{person_id}/photos/{photo_id}", status_code=204)
def delete_photo(request: Request, person_id: UUID, photo_id: UUID) -> Response:
    request.app.state.service.delete(person_id, photo_id)
    return Response(status_code=204)


async def upload(
    request: Request,
    op: Operation,
    *,
    key: UUID | None = None,
    target: UUID | None = None,
    mode: Mode | None = None,
) -> dict:
    service = request.app.state.service
    async with service.capacity():
        try:
            async with asyncio.timeout(15):
                body = await submission(request, op)
        except TimeoutError as exc:
            raise Problem(Code.TIMEOUT) from exc
        return await service.submit(request, body, key=key, target=target, mode=mode)


@router.post("/photos/inspect", openapi_extra=Operation.INSPECT.openapi())
async def inspect_photo(request: Request) -> dto.Inspection:
    return await upload(request, Operation.INSPECT)


@router.post("/people", status_code=201, openapi_extra=Operation.CREATE.openapi())
async def create_person(request: Request, key: RequestKey) -> dto.WriteResult:
    return await upload(request, Operation.CREATE, key=key)


@router.post("/people/{person_id}/photos", openapi_extra=Operation.APPEND.openapi())
async def append_photos(request: Request, person_id: UUID, key: RequestKey) -> dto.WriteResult:
    return await upload(request, Operation.APPEND, key=key, target=person_id)


@router.post("/search", openapi_extra=Operation.COMPARE.openapi())
async def search(request: Request) -> dto.Results | dto.Empty | dto.Retry:
    return await upload(request, Operation.COMPARE, mode=Mode.SEARCH)


@router.post("/identify", openapi_extra=Operation.COMPARE.openapi())
async def identify(request: Request) -> dto.Match | dto.Unknown | dto.Empty | dto.Retry:
    return await upload(request, Operation.COMPARE, mode=Mode.IDENTIFY)


@router.post("/verify", openapi_extra=Operation.VERIFY.openapi())
async def verify(request: Request) -> dto.Verified | dto.Retry:
    return await upload(request, Operation.VERIFY, mode=Mode.VERIFY)


async def _receive(socket: WebSocket, field: str):
    async with asyncio.timeout(5):
        message = await socket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message["code"])
    if field not in message or message[field] is None:
        raise Problem(Code.INVALID_INPUT)
    return message[field]


async def _authorize_stream(socket: WebSocket, settings: Settings) -> Mode:
    # Auth travels in the first message. URLs and WebSocket protocols never contain it.
    raw = await _receive(socket, "text")
    if len(raw) > 2048:
        raise Problem(Code.INVALID_INPUT)
    try:
        start = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise Problem(Code.INVALID_INPUT) from exc
    if not isinstance(start, dict) or set(start) != {"token", "consent_confirmed", "mode"}:
        raise Problem(Code.INVALID_INPUT)
    token = start["token"]
    if (
        not isinstance(token, str)
        or not token.isascii()
        or not hmac.compare_digest(token, settings.token)
    ):
        raise Problem(Code.UNAUTHORIZED)
    if start["consent_confirmed"] is not True:
        raise Problem(Code.CONFIRMATION_REQUIRED)
    try:
        return Mode(start["mode"])
    except (ValueError, TypeError) as exc:
        raise Problem(Code.INVALID_INPUT) from exc


@router.websocket("/live")
async def live_camera(socket: WebSocket) -> None:
    from .live import LiveSession

    service = socket.app.state.service
    try:
        check_origin(socket, service.settings)
        if not socket.headers.get("origin") or socket.query_params:
            raise Problem(Code.ORIGIN_DENIED)
    except Problem:
        await socket.close()
        return
    await socket.accept()
    try:
        mode = await _authorize_stream(socket, service.settings)
        session = LiveSession(mode)
        await socket.send_json({"ready": True})
        while True:
            frame = await _receive(socket, "bytes")
            if len(frame) > MIB:
                raise Problem(Code.PAYLOAD_TOO_LARGE)
            async with service.capacity():
                response = await service.submit(
                    None,
                    Submission([Upload(frame, "image/jpeg")]),
                    key=None,
                    target=None,
                    mode=None,
                    live=session,
                )
            del frame
            await socket.send_json(dto.LiveFrame.model_validate(response).model_dump(mode="json"))
    except WebSocketDisconnect:
        return
    except Problem as exc:
        await socket.close(code=4000 + ERRORS[exc.code][0], reason=exc.code.value)
    except TimeoutError:
        await socket.close(code=4504, reason=Code.TIMEOUT.value)
    except psycopg.Error:
        await socket.close(code=4503, reason=Code.STORE_UNAVAILABLE.value)
    except Exception as exc:
        logger.error("Live camera failure=%s", type(exc).__name__)
        await socket.close(code=4500, reason=Code.INTERNAL_ERROR.value)


app = create_app()

if __name__ == "__main__":
    spec = app.openapi()
    # WebSocket payloads share generated DTOs with the HTTP client.
    schema = dto.LiveFrame.model_json_schema(ref_template="#/components/schemas/{model}")
    definitions = schema.pop("$defs", {})
    spec["components"]["schemas"].update(definitions, LiveFrame=schema)
    spec["components"]["securitySchemes"] = {"OperatorToken": {"type": "http", "scheme": "bearer"}}
    for route, methods in spec["paths"].items():
        if route.startswith(API + "/"):
            for operation in methods.values():
                operation["security"] = [{"OperatorToken": []}]
    Path("openapi.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
