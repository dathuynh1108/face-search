"""Application operations and bounded scheduling for the single GPU."""

import asyncio
import hmac
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Event
from time import monotonic
from uuid import UUID

import psycopg
import torch
from fastapi import Request

from .artifacts import load_vision
from .calibration import Policies
from .domain import CONSENT_VERSION, MAX_PEOPLE, MAX_PHOTOS, PIPELINE_ID, Code, Mode, Problem
from .live import LiveSession
from .matching import Matcher
from .settings import Settings
from .store import Store
from .uploads import Submission
from .vision import Vision

logger = logging.getLogger(__name__)


class Service:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store(settings.dsn, settings.mac_key)
        self.policies = Policies.load(settings.policy, device=settings.device)
        self.matcher = Matcher(torch.device(settings.device), self.policies)
        self.vision: Vision | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
        self._inflight = 0
        self._worker_lock = asyncio.Lock()

    def _start(self) -> None:
        self.store.check()
        self.store.cleanup()
        self.vision = load_vision(self.settings)

    @asynccontextmanager
    async def running(self):
        try:
            await asyncio.get_running_loop().run_in_executor(self._pool, self._start)
            maintenance = asyncio.create_task(self._maintain())
            try:
                yield
            finally:
                maintenance.cancel()
                await asyncio.gather(maintenance, return_exceptions=True)
        finally:
            await asyncio.to_thread(self._pool.shutdown, wait=True, cancel_futures=True)
            self.matcher.invalidate()
            self.vision = None

    async def _maintain(self) -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                await asyncio.to_thread(self.store.cleanup)
                self.matcher.invalidate()
            except (psycopg.Error, Problem):
                logger.error("Gallery cleanup failed")

    def check(self) -> None:
        self.store.check()
        if self.vision is None:
            raise Problem(Code.MODEL_UNAVAILABLE)

    def gallery(self) -> dict:
        people, photos = self.store.counts()
        unavailable = {"state": "unavailable", "policy_id": None}
        modes = {
            mode.value: self.policies.status(mode, people) if self.vision else unavailable
            for mode in Mode
        }
        return {
            "people_count": people,
            "photo_count": photos,
            "max_people": MAX_PEOPLE,
            "max_photos_per_person": MAX_PHOTOS,
            "pipeline_id": PIPELINE_ID,
            "modes": modes,
        }

    def delete(self, person_id: UUID, photo_id: UUID | None = None) -> None:
        self.store.delete(person_id, photo_id)
        self.matcher.invalidate()

    @asynccontextmanager
    async def capacity(self):
        # Count body parsing as well as inference, before accepting multipart bytes.
        if self._inflight >= 2:
            raise Problem(Code.BUSY)
        self._inflight += 1
        try:
            yield
        finally:
            self._inflight -= 1

    async def submit(
        self,
        request: Request | None,
        body: Submission,
        *,
        key: UUID | None,
        target: UUID | None,
        mode: Mode | None,
        live: LiveSession | None = None,
    ) -> dict:
        budget = 12 if key else 4
        deadline = monotonic() + budget
        stopped = Event()
        acquired = False
        try:
            async with asyncio.timeout(budget):
                while not acquired:
                    if request is not None and await request.is_disconnected():
                        raise Problem(Code.TIMEOUT)
                    try:
                        acquired = await asyncio.wait_for(self._worker_lock.acquire(), 0.1)
                    except TimeoutError:
                        continue
                loop = asyncio.get_running_loop()
                task = loop.run_in_executor(
                    self._pool, self._process, body, key, target, mode, deadline, stopped, live
                )
                task.add_done_callback(self._finished)
                acquired = False  # The running task owns the lock, even if HTTP times out.
                return await asyncio.shield(task)
        except TimeoutError as exc:
            raise Problem(Code.TIMEOUT) from exc
        finally:
            stopped.set()
            if acquired:
                self._worker_lock.release()

    def _finished(self, task: asyncio.Future) -> None:
        self._worker_lock.release()
        if not task.cancelled():
            task.exception()  # Consume errors even if the HTTP client has gone away.

    def _process(
        self,
        body: Submission,
        key: UUID | None,
        target: UUID | None,
        mode: Mode | None,
        deadline: float,
        stopped: Event,
        live: LiveSession | None,
    ) -> dict:
        try:
            if live is not None:
                return self._live(body, live)
            if mode:
                return self._match(body, mode)
            return self._enroll(body, key, target, deadline, stopped)
        except Problem as exc:
            if exc.code is Code.MODEL_UNAVAILABLE:
                self.vision = None
                self.matcher.invalidate()
            raise

    def _request_mac(self, body: Submission, target: UUID | None) -> bytes:
        digest = hmac.new(self.settings.mac_key, digestmod="sha256")
        fields = [
            b"create" if target is None else b"append",
            str(target or body.display_name).encode(),
            CONSENT_VERSION.encode(),
            b"consent=true",
            b"same_person=true",
        ]
        for item in fields + [f.data for f in body.files]:
            digest.update(len(item).to_bytes(8, "big"))
            digest.update(item)
        return digest.digest()

    def _enroll(
        self,
        body: Submission,
        key: UUID | None,
        target: UUID | None,
        deadline: float,
        stopped: Event,
    ) -> dict:
        mac = self._request_mac(body, target)
        if key:
            receipt = self.store.replay(key, mac)
            if receipt is not None:
                return receipt
        if self.vision is None:
            raise Problem(Code.MODEL_UNAVAILABLE)
        images = self.vision.process(body.files, webcam=False)
        faces = []
        for i, image in enumerate(images):
            if isinstance(image, Code):
                raise Problem(image, i)
            faces.append(image)
        if not key:
            self.store.check_duplicate(faces[0].content_mac)
            return {"box": faces[0].box}
        if stopped.is_set() or monotonic() >= deadline:
            raise Problem(Code.TIMEOUT)
        result = self.store.save(key, mac, body.display_name, target, faces)
        self.matcher.invalidate()
        return result

    def _match(self, body: Submission, mode: Mode) -> dict:
        if self.vision is None:
            raise Problem(Code.MODEL_UNAVAILABLE)
        if mode is Mode.VERIFY:
            if body.person_id is None:
                raise Problem(Code.INVALID_INPUT)
            snapshot = self.store.snapshot(person_id=body.person_id)
        else:
            snapshot = self.store.snapshot(cached=self.matcher.cached)
            if snapshot.templates == []:
                self.matcher.invalidate()
                return {"status": "empty"}
        try:
            self.policies.configured(mode)
            faces = self.vision.process(body.files, webcam=True)
            decision = self.matcher.decide(mode, faces, snapshot)
            self.store.validate_snapshot(snapshot)
            return decision
        except (Problem, psycopg.Error):
            self.matcher.invalidate()
            raise

    def _live(self, body: Submission, session: LiveSession) -> dict:
        if self.vision is None:
            raise Problem(Code.MODEL_UNAVAILABLE)
        if session.mode is Mode.VERIFY:
            # Never search the gallery or compute embeddings for a verification preview.
            boxes = self.vision.live(body.files[0], recognize=False)
            return {
                "faces": [
                    {"track_id": i, "box": face.box, "status": "detected"}
                    for i, face in enumerate(boxes, 1)
                ]
            }
        snapshot = self.store.snapshot(cached=self.matcher.cached)
        if snapshot.templates == []:
            self.matcher.invalidate()
        recognize = snapshot.templates != [] and self.policies.enabled(Mode.IDENTIFY)
        observations = self.vision.live(body.files[0], recognize=recognize)
        try:
            result = session.update(observations, self.matcher, snapshot)
            self.store.validate_snapshot(snapshot)
            return result
        except (Problem, psycopg.Error):
            self.matcher.invalidate()
            raise
