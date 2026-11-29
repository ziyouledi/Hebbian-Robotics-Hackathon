"""step.py FWD_MM [DZ_MM] [DLAT_MM] [--yaw Y] [--speed S]: relative move along radial approach, then snapshot+detect."""
import json, math, subprocess, sys, argparse, cv2, numpy as np, os
RUA = os.path.expanduser("~/tools/rua-0.1.11")
def H(*a):
    print("$ hebbian-rua " + " ".join(a), flush=True)
    p = subprocess.run(["uvx","--from","hebbian-rua==0.1.11","hebbian-rua",*a], cwd=RUA, capture_output=True, text=True)
    try: return json.loads(p.stdout)
    except Exception: print(p.stdout[:300], p.stderr[:300]); return {}
ap = argparse.ArgumentParser(); ap.add_argument("fwd", type=float); ap.add_argument("dz", type=float, nargs="?", default=0)
ap.add_argument("dlat", type=float, nargs="?", default=0); ap.add_argument("--yaw", type=float, default=0); ap.add_argument("--speed", default="10")
ap.add_argument("--tag", default="s")
a = ap.parse_args()
st = H("state")["arms"][0]; p = st["tool"]["position_mm"]
dx, dy = p[0]-38.8, p[1]; n = math.hypot(dx, dy); ux, uy = dx/n, dy/n
q = [p[0]+a.fwd*ux - a.dlat*uy, p[1]+a.fwd*uy + a.dlat*ux, p[2]+a.dz]
if a.fwd or a.dz or a.dlat:
    d = H("move-pose","arm","--position-mm",",".join(f"{v:.1f}" for v in q),"--approach",f"{ux:.4f},{uy:.4f},0","--jaw-yaw-degrees",f"{a.yaw:g}",
          "--speed-degrees-per-second",a.speed,"--expected-revision","arm=0")
    c = d.get("completion", {}); print("  ->", c.get("outcome"), c.get("detail"), "at", d.get("achieved",{}).get("position_mm"), "limited" if d.get("pose_limited") else "")
out = f"/tmp/rua-agent/{a.tag}.jpg"; H("camera","snapshot","wrist","--out",out)
im = cv2.imread(out); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
m = cv2.inRange(hsv, np.array((40,40,60)), np.array((86,255,255)))
m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5,5),np.uint8)), cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))
k, _, s, c = cv2.connectedComponentsWithStats(m); c_ = [i for i in range(1,k) if s[i,4] >= 1500]
if c_:
    i = max(c_, key=lambda j: s[j,4]); x,y,w,h,ar = s[i]
    print(f"  green: centre=({c[i][0]:.0f},{c[i][1]:.0f}) box x{x}-{x+w} y{y}-{y+h} w={w} h={h} area={ar}")
    cv2.rectangle(im,(x,y),(x+w,y+h),(0,0,255),3)
else: print("  green: NOT FOUND")
cv2.imwrite(f"/tmp/rua-agent/{a.tag}_s.jpg", cv2.resize(im,(640,360)))
