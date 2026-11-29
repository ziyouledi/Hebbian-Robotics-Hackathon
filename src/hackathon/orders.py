"""First-in-first-out drink order queue with one worker thread.

Phones and the operator HUD both enqueue here; the worker makes one drink at a time by
calling `executor(order)` (in production: the item's steps, e.g. steep_tea_bag then
pour_milk_until, through the RUA station). Items with no steps complete without the arm.

A failed order pauses the queue: the arm may have stopped mid-skill holding a tea bag or a
scoop, so nothing else runs until the operator has checked it and calls `resume()`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import itertools
import threading
import time
from typing import Callable, Literal

from hackathon.menu import MenuItem

Status = Literal["queued", "making", "done", "failed"]


@dataclass
class Order:
    id: int
    item: MenuItem
    source: str  # "menu" | "voice" | "hud"
    heard: str | None = None
    status: Status = "queued"
    result: str | None = None
    created_at: float = field(default_factory=time.time)

    def public(self, position: int | None = None) -> dict:
        return {
            "order_id": self.id,
            "item": self.item.public(),
            "source": self.source,
            "heard": self.heard,
            "status": self.status,
            "result": self.result,
            "position": position,  # drinks ahead of this one; None once it is being made
        }


class OrderQueue:
    def __init__(self, executor: Callable[[Order], str]) -> None:
        self._executor = executor
        self._ids = itertools.count(1)
        self._lock = threading.Condition()
        self._pending: deque[Order] = deque()
        self._all: dict[int, Order] = {}
        self._current: Order | None = None
        self._paused: str | None = None  # why the worker is holding; None = running
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="order-worker", daemon=True)

    def start(self) -> "OrderQueue":
        self._thread.start()
        return self

    def stop(self) -> None:
        with self._lock:
            self._stop = True
            self._lock.notify_all()

    def pause(self, reason: str) -> None:
        with self._lock:
            self._paused = reason

    def resume(self) -> None:
        with self._lock:
            self._paused = None
            self._lock.notify_all()

    def submit(self, item: MenuItem, *, source: str, heard: str | None = None) -> Order:
        with self._lock:
            order = Order(id=next(self._ids), item=item, source=source, heard=heard)
            self._all[order.id] = order
            self._pending.append(order)
            self._lock.notify_all()
            return order

    def get(self, order_id: int) -> dict | None:
        with self._lock:
            order = self._all.get(order_id)
            if order is None:
                return None
            return order.public(self._position(order))

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "making": self._current.public() if self._current else None,
                "paused": self._paused,
                "queued": [o.public(i) for i, o in enumerate(self._pending)],
            }

    def _position(self, order: Order) -> int | None:
        if order.status != "queued":
            return None
        ahead = list(self._pending).index(order)
        return ahead + (1 if self._current is not None else 0)

    def _loop(self) -> None:
        while True:
            with self._lock:
                while (not self._pending or self._paused is not None) and not self._stop:
                    self._lock.wait()
                if self._stop:
                    return
                order = self._pending.popleft()
                order.status = "making"
                self._current = order
            try:
                if not order.item.steps:
                    result = "nothing for the arm to do"
                else:
                    result = self._executor(order)
                status: Status = "done"
            except Exception as exc:  # noqa: BLE001 — a failed pour must not kill the worker
                result, status = f"{type(exc).__name__}: {exc}", "failed"
            with self._lock:
                order.status, order.result = status, result
                self._current = None
                if status == "failed":
                    self._paused = f"order #{order.id} {order.item.name} failed: {result}"
