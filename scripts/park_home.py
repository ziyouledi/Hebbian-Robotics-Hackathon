"""Park the empty arm out of the overview view: straight up to z 180, then home (200, 0, 220) at <= 15 deg/s. --dry-run = previews."""
import sys, math
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import taught_cup_to_plate as T
T.LOGF = open("/tmp/rua-agent/taught/home_log.txt", "a")
DRY = "--dry-run" in sys.argv
def rad(x, y, az=-0.3):
    ux, uy = x - 38.8, y; n = math.hypot(ux, uy); h = math.sqrt(1 - az * az)
    return {"approach": [h * ux / n, h * uy / n, az], "jaw_yaw_degrees": 90.0}
p = T.pos()
path = [([p[0], p[1], 180.0], rad(p[0], p[1]), 12, "up 180"), ([200.0, 0.0, 220.0], rad(200.0, 0.0), 15, "home")]
for q, o, s, t in path: T.preview(q, o, t)
if not DRY:
    for q, o, s, t in path: T.move(q, o, s, t)
print("HOME", T.pos())
