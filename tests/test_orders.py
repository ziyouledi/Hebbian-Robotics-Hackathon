import threading
import time

from hackathon.menu import MenuItem, load_menu
from hackathon.orders import OrderQueue

MENU = load_menu()


def wait(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_fifo_one_at_a_time_and_positions():
    gate = threading.Event()
    made = []

    def pour(order):
        made.append(order.id)
        gate.wait(2)
        return "ok"

    q = OrderQueue(pour).start()
    a = q.submit(MENU.get("teh_c"), source="menu")
    assert wait(lambda: q.get(a.id)["status"] == "making")
    b = q.submit(MENU.get("teh_c_more_milk"), source="voice", heard="teh c more milk")
    c = q.submit(MENU.get("teh_c_less_milk"), source="menu")
    assert q.get(b.id)["position"] == 1 and q.get(c.id)["position"] == 2
    gate.set()
    assert wait(lambda: q.get(c.id)["status"] == "done")
    assert made == [a.id, b.id, c.id]
    q.stop()


WATER = MenuItem(id="water", name="Water", description="", target_fill_ratio=None, aliases=())  # no steps


def test_item_without_steps_skips_the_arm():
    calls = []
    q = OrderQueue(lambda order: calls.append(order.item.id) or "ok").start()
    o = q.submit(WATER, source="menu")
    good = q.submit(MENU.get("teh_c"), source="menu")
    assert wait(lambda: q.get(good.id)["status"] == "done")
    assert q.get(o.id)["status"] == "done" and calls == ["teh_c"]
    q.stop()


def test_a_failed_order_pauses_the_queue_until_resume():
    calls = []

    def pour(order):
        calls.append(order.item.id)
        if order.item.id == "teh_c":
            raise RuntimeError("gripper slipped")
        return "ok"

    q = OrderQueue(pour).start()
    bad = q.submit(MENU.get("teh_c"), source="menu")
    nxt = q.submit(MENU.get("teh_c_more_milk"), source="menu")
    assert wait(lambda: q.get(bad.id)["status"] == "failed")
    assert "gripper slipped" in q.get(bad.id)["result"]
    time.sleep(0.3)  # the worker must not pick up the next order on its own
    assert calls == ["teh_c"] and q.get(nxt.id)["status"] == "queued"
    assert "gripper slipped" in q.snapshot()["paused"]
    q.resume()
    assert wait(lambda: q.get(nxt.id)["status"] == "done")
    assert q.snapshot()["paused"] is None and calls == ["teh_c", "teh_c_more_milk"]
    q.stop()


def test_pause_holds_queued_orders_until_resume():
    calls = []
    q = OrderQueue(lambda order: calls.append(order.id) or "ok").start()
    q.pause("emergency stop")
    o = q.submit(MENU.get("teh_c"), source="menu")
    time.sleep(0.3)
    assert calls == [] and q.snapshot()["paused"] == "emergency stop"
    q.resume()
    assert wait(lambda: q.get(o.id)["status"] == "done")
    q.stop()
