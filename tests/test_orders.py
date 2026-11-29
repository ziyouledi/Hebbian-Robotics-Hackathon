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


def test_item_without_steps_skips_the_arm_and_failures_do_not_stop_the_worker():
    calls = []

    def pour(order):
        calls.append(order.item.id)
        if order.item.id == "teh_c":
            raise RuntimeError("gripper slipped")
        return "ok"

    q = OrderQueue(pour).start()
    o = q.submit(WATER, source="menu")
    bad = q.submit(MENU.get("teh_c"), source="menu")
    good = q.submit(MENU.get("teh_c_more_milk"), source="menu")
    assert wait(lambda: q.get(good.id)["status"] == "done")
    assert q.get(o.id)["status"] == "done" and q.get(bad.id)["status"] == "failed"
    assert "gripper slipped" in q.get(bad.id)["result"]
    assert calls == ["teh_c", "teh_c_more_milk"]  # the step-less item never reached the arm
    q.stop()
