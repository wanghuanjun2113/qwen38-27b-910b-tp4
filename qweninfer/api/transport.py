"""Bound HTTP reads and writes without spawning a timeout task per token."""

import asyncio
import socket


class ClientIO:
    def __init__(self, request, timeout):
        self.request = request
        self.loop = asyncio.get_running_loop()
        self.task = asyncio.current_task()
        self.timeout = timeout
        self.deadline = None
        self.timed_out = False
        self.timer = self.loop.call_later(min(timeout, 0.25), self._check)

    def _check(self):
        transport = self.request.transport
        if transport is None or transport.is_closing():
            self.task.cancel()
            return
        if self.deadline is not None and self.loop.time() >= self.deadline:
            self.timed_out = True
            transport.abort()
            self.task.cancel()
            return
        delay = min(self.timeout, 0.25)
        if self.deadline is not None:
            delay = min(delay, self.deadline - self.loop.time())
        self.timer = self.loop.call_later(delay, self._check)

    def streaming(self):
        # A kernel send buffer of several MiB can otherwise hide a stalled
        # reader for minutes before aiohttp's drain() ever blocks.
        transport = self.request.transport
        if transport is None or transport.is_closing():
            raise ConnectionResetError("client disconnected")
        sock = transport.get_extra_info("socket")
        if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 << 10)

    async def send(self, operation):
        self.deadline = self.loop.time() + self.timeout
        try:
            return await operation
        finally:
            self.deadline = None

    def close(self):
        self.timer.cancel()


def terminate(request, reason):
    """The engine must never await a client, including on a fatal failure."""
    while not request.replies.empty():
        request.replies.get_nowait()
    request.replies.put_nowait(([], reason, None, None))
