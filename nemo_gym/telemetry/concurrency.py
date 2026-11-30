# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A concurrency limit whose number of slots can change while it is in use."""

import asyncio
import collections
from typing import Any, Literal


class AdjustableSemaphore:
    """A concurrency limit whose number of slots can change while callers hold and wait for slots.

    It is used like an ``asyncio.Semaphore`` (``async with``, ``acquire``, ``release``) but is none: the base
    class cannot take back slots that are held, so this class keeps its own queue.

    * A higher limit admits waiting callers at once, in the order they came.
    * A lower limit takes effect as slots are released. No holder is interrupted.
    * A limit of zero admits no new caller until it is raised.

    Args:
        limit: The number of slots to start with, zero or more.
        component: The kind of component that owns the limit.
        limit_name: A fixed name for what the limit bounds, such as ``rollouts``.
        server_name: The owning server's configured name, or None outside a server.

    The three names are those of upstream Gym, where the limit also reports its state as metrics.
    """

    def __init__(
        self,
        limit: int,
        *,
        component: str,
        limit_name: str,
        server_name: str | None = None,
    ) -> None:
        if limit < 0:
            raise ValueError(f"A concurrency limit cannot be negative, got {limit} for {limit_name}")
        self._limit = limit
        self._active = 0
        self._queued = 0
        self._waiters: collections.deque[asyncio.Future[None]] = collections.deque()
        self._component = component
        self._limit_name = limit_name
        self._server_name = server_name

    @property
    def limit(self) -> int:
        """The number of slots right now."""
        return self._limit

    @property
    def active(self) -> int:
        """Slots held right now. Above ``limit`` while a lowered limit waits for holders to finish."""
        return self._active

    @property
    def queued(self) -> int:
        """Callers waiting for a slot right now."""
        return self._queued

    def locked(self) -> bool:
        """Whether a caller would have to wait for a slot."""
        return self._active >= self._limit or bool(self._waiters)

    def set_limit(self, limit: int) -> None:
        """Change the number of slots. More slots admit waiting callers at once; fewer hold new callers back."""
        if limit < 0:
            raise ValueError(f"A concurrency limit cannot be negative, got {limit} for {self._limit_name}")
        self._limit = limit
        self._admit_waiters()

    async def acquire(self) -> Literal[True]:
        """Take a slot, waiting in line for one if all are held."""
        if not self.locked():
            self._active += 1
            return True
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        self._queued += 1
        try:
            await waiter
        except asyncio.CancelledError:
            if waiter.done() and not waiter.cancelled():
                # The slot was granted in the turn the caller was cancelled: hand it to the next in line.
                self.release()
            else:
                try:
                    self._waiters.remove(waiter)
                except ValueError:
                    pass
            raise
        finally:
            self._queued -= 1
        return True

    def release(self) -> None:
        """Return a slot; raises ``ValueError`` when no slot is held."""
        if self._active <= 0:
            raise ValueError(f"{self._limit_name}: released more slots than were held")
        self._active -= 1
        self._admit_waiters()

    def _admit_waiters(self) -> None:
        # Every change of state happens here and in acquire without suspending, so a cancelled caller can neither
        # keep a slot nor lose one.
        while self._waiters and self._active < self._limit:
            waiter = self._waiters.popleft()
            if not waiter.done():
                self._active += 1
                waiter.set_result(None)

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, *exc_info: Any) -> None:
        self.release()
