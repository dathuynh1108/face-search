"""Exercise admission and cancellation without models or a database."""

import asyncio
from threading import Event, get_ident

import pytest

from face_search.domain import Code, Problem
from face_search.worker import GPUWorker


class BlockingJob:
    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.finished = Event()

    def __call__(self, deadline, stopped):
        self.stopped = stopped
        self.started.set()
        assert self.release.wait(5), "test did not release native work"
        self.finished.set()
        if stopped.is_set():
            raise Problem(Code.TIMEOUT)
        return "done"


async def submit(worker, job, *, budget=10, disconnected=None):
    async with worker.capacity():
        return await worker.run(job, budget=budget, disconnected=disconnected)


async def test_capacity_includes_parsing_and_recovers_after_rejection():
    worker = GPUWorker()
    async with worker.running(lambda: None), worker.capacity():
        async with worker.capacity():
            with pytest.raises(Problem) as exc:
                async with worker.capacity():
                    pytest.fail("admitted a third upload")
            assert exc.value.code is Code.BUSY
        async with worker.capacity():
            pass


async def test_cancelled_request_holds_capacity_until_native_work_finishes():
    worker = GPUWorker()
    job = BlockingJob()
    expired_ran = Event()
    async with worker.running(lambda: None):
        active = asyncio.create_task(submit(worker, job))
        try:
            assert await asyncio.to_thread(job.started.wait, 5)
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
            assert job.stopped.is_set()
            assert not job.finished.is_set()

            async with worker.capacity():
                with pytest.raises(Problem) as exc:
                    async with worker.capacity():
                        pytest.fail("detached work still owns a slot")
                assert exc.value.code is Code.BUSY
            with pytest.raises(Problem) as exc:
                await submit(worker, lambda *_: expired_ran.set(), budget=0)
            assert exc.value.code is Code.TIMEOUT
        finally:
            job.release.set()

        assert await submit(worker, lambda *_: "next") == "next"
        assert job.finished.is_set()
        assert not expired_ran.is_set()


async def test_cancelled_waiter_and_disconnected_client_never_run():
    worker = GPUWorker()
    job = BlockingJob()
    waiting = asyncio.Event()
    ran = Event()

    async def connected():
        waiting.set()
        return False

    async def disconnected():
        return True

    async with worker.running(lambda: None):
        active = asyncio.create_task(submit(worker, job))
        try:
            assert await asyncio.to_thread(job.started.wait, 5)
            waiter = asyncio.create_task(
                submit(worker, lambda *_: ran.set(), disconnected=connected)
            )
            await asyncio.wait_for(waiting.wait(), 5)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            with pytest.raises(Problem) as exc:
                await submit(worker, lambda *_: ran.set(), disconnected=disconnected)
            assert exc.value.code is Code.TIMEOUT
        finally:
            job.release.set()
        assert await active == "done"
        assert await submit(worker, lambda *_: "next") == "next"
        assert not ran.is_set()


async def test_shutdown_drains_cancelled_work_before_returning():
    worker = GPUWorker()
    job = BlockingJob()
    closing = asyncio.Event()

    async def serve():
        async with worker.running(lambda: None):
            active = asyncio.create_task(submit(worker, job))
            assert await asyncio.to_thread(job.started.wait, 5)
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
            closing.set()
        assert job.finished.is_set()

    server = asyncio.create_task(serve())
    try:
        await asyncio.wait_for(closing.wait(), 5)
        assert not server.done()
        with pytest.raises(Problem) as exc:
            async with worker.capacity():
                pytest.fail("accepted work during shutdown")
        assert exc.value.code is Code.MODEL_UNAVAILABLE
    finally:
        job.release.set()
        await server


async def test_startup_and_processing_use_the_same_dedicated_thread():
    worker = GPUWorker()
    threads = []
    async with worker.running(lambda: threads.append(get_ident())):
        assert await submit(worker, lambda *_: get_ident()) == threads[0]
        assert threads[0] != get_ident()
