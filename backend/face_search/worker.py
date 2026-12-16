"""Bounded admission and execution on a single GPU thread."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Event
from time import monotonic

from .domain import Code, Problem

type DisconnectCheck = Callable[[], Awaitable[bool]]


class GPUWorker:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
        self._lock = asyncio.Lock()
        self._admitted = 0
        self._draining = False
        self._closed = False

    @asynccontextmanager
    async def running(self, start: Callable[[], None]) -> AsyncIterator[None]:
        try:
            await asyncio.get_running_loop().run_in_executor(self._pool, start)
            yield
        finally:
            self._closed = True
            await asyncio.to_thread(self._pool.shutdown, wait=True, cancel_futures=True)

    @asynccontextmanager
    async def capacity(self) -> AsyncIterator[None]:
        # Reserve capacity before reading multipart bytes, including any detached native work.
        if self._closed:
            raise Problem(Code.MODEL_UNAVAILABLE)
        if self._admitted + self._draining >= 2:
            raise Problem(Code.BUSY)
        self._admitted += 1
        try:
            yield
        finally:
            self._admitted -= 1

    async def run[T](
        self,
        process: Callable[[float, Event], T],
        *,
        budget: float,
        disconnected: DisconnectCheck | None = None,
    ) -> T:
        deadline = monotonic() + budget
        stopped = Event()
        try:
            async with asyncio.timeout(budget):
                await self._acquire(disconnected)
                try:
                    if self._closed:
                        raise Problem(Code.MODEL_UNAVAILABLE)
                    loop = asyncio.get_running_loop()
                    task = loop.run_in_executor(self._pool, process, deadline, stopped)
                except BaseException:
                    self._lock.release()
                    raise

                # Only native completion releases the lock, even if the caller leaves.
                task.add_done_callback(self._finished)
                try:
                    return await asyncio.shield(task)
                finally:
                    if not task.done():
                        self._draining = True
        except TimeoutError as exc:
            raise Problem(Code.TIMEOUT) from exc
        finally:
            stopped.set()

    async def _acquire(self, disconnected: DisconnectCheck | None) -> None:
        while True:
            if disconnected is not None and await disconnected():
                raise Problem(Code.TIMEOUT)
            try:
                await asyncio.wait_for(self._lock.acquire(), 0.1)
                return
            except TimeoutError:
                continue

    def _finished(self, task: asyncio.Future) -> None:
        self._draining = False
        self._lock.release()
        if not task.cancelled():
            task.exception()  # Retrieve errors even when the caller has gone away.
