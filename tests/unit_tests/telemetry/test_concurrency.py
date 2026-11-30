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
"""A concurrency limit whose number of slots changes while callers hold and wait for slots."""

import asyncio

import pytest

from nemo_gym.telemetry.concurrency import AdjustableSemaphore


def _adjustable_limit(limit: int) -> AdjustableSemaphore:
    return AdjustableSemaphore(limit, component="rollout_driver", limit_name="rollouts")


async def _settle() -> None:
    """Let every task that can run do so."""
    for _ in range(5):
        await asyncio.sleep(0)


class _Callers:
    """Numbered tasks that take a slot of one limit, in order, and hold it until told to finish."""

    def __init__(self, semaphore: AdjustableSemaphore) -> None:
        self.semaphore = semaphore
        self.holding: list[int] = []
        self.finish: dict[int, asyncio.Event] = {}
        self.tasks: list[asyncio.Task] = []

    async def _call(self, number: int) -> None:
        async with self.semaphore:
            self.holding.append(number)
            try:
                await self.finish[number].wait()
            finally:
                self.holding.remove(number)

    async def start(self, count: int) -> None:
        for number in range(len(self.tasks), len(self.tasks) + count):
            self.finish[number] = asyncio.Event()
            self.tasks.append(asyncio.create_task(self._call(number)))
        await _settle()

    async def end(self, *numbers: int) -> None:
        for number in numbers:
            self.finish[number].set()
        await _settle()

    async def cancel(self, number: int) -> None:
        self.tasks[number].cancel()
        await _settle()

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


@pytest.fixture
async def callers():
    created: list[_Callers] = []

    def create(limit: int) -> _Callers:
        created.append(_Callers(_adjustable_limit(limit)))
        return created[-1]

    yield create
    for each in created:
        await each.close()


async def test_an_adjustable_limit_admits_callers_in_the_order_they_came(callers):
    work = callers(2)
    await work.start(5)
    assert work.holding == [0, 1]
    assert (work.semaphore.active, work.semaphore.queued) == (2, 3)

    await work.end(0)

    assert work.holding == [1, 2]
    assert (work.semaphore.active, work.semaphore.queued) == (2, 2)


async def test_a_higher_limit_admits_waiting_callers_at_once(callers):
    work = callers(2)
    await work.start(6)

    work.semaphore.set_limit(5)
    await _settle()

    assert work.holding == [0, 1, 2, 3, 4]
    assert (work.semaphore.limit, work.semaphore.active, work.semaphore.queued) == (5, 5, 1)


async def test_a_lower_limit_interrupts_no_holder_and_admits_again_once_enough_finished(callers):
    work = callers(4)
    await work.start(6)

    work.semaphore.set_limit(2)
    await _settle()
    assert work.holding == [0, 1, 2, 3], "the holders keep their slots"
    assert work.semaphore.active == 4, "more slots are held than the limit has until holders finish"

    await work.end(0, 1)
    assert work.holding == [2, 3], "two finished, and a limit of two admits no other yet"

    await work.end(2)
    assert work.holding == [3, 4]


async def test_a_limit_of_zero_admits_no_caller_until_it_is_raised(callers):
    work = callers(0)
    await work.start(3)
    assert work.holding == []
    assert work.semaphore.queued == 3

    work.semaphore.set_limit(1)
    await _settle()

    assert work.holding == [0]


async def test_a_cancelled_waiter_neither_keeps_nor_loses_a_slot(callers):
    work = callers(1)
    await work.start(3)

    await work.cancel(1)
    await work.end(0)

    assert work.holding == [2]
    assert (work.semaphore.active, work.semaphore.queued) == (1, 0)


async def test_a_caller_cancelled_in_the_turn_it_got_its_slot_hands_the_slot_on(callers):
    work = callers(1)
    await work.start(3)

    work.finish[0].set()  # caller 0 will release, which grants the slot to caller 1 ...
    await asyncio.sleep(0)
    work.tasks[1].cancel()  # ... which is cancelled before it runs again
    await _settle()

    assert work.holding == [2]
    assert (work.semaphore.active, work.semaphore.queued) == (1, 0)


async def test_a_cancelled_holder_frees_its_slot(callers):
    work = callers(1)
    await work.start(2)

    await work.cancel(0)

    assert work.holding == [1]
    assert work.semaphore.active == 1


def test_an_adjustable_limit_rejects_negative_numbers_and_releases_without_a_slot():
    with pytest.raises(ValueError, match="cannot be negative"):
        _adjustable_limit(-1)
    semaphore = _adjustable_limit(0)
    with pytest.raises(ValueError, match="cannot be negative"):
        semaphore.set_limit(-1)
    with pytest.raises(ValueError, match="released more slots than were held"):
        semaphore.release()
