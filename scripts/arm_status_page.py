"""Live arm status page: proxies the RUA station (/state, /cameras/<name>) so the browser avoids CORS.

Usage: python scripts/arm_status_page.py [--port 8090] [--station http://127.0.0.1:8792]
Read-only: it only issues GET requests to the station.
"""
from __future__ import annotations

import argparse
import http.server
import urllib.request

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>SO-101 status</title>
<style>body{font:14px -apple-system,monospace;background:#111;color:#ddd;margin:20px}
h1{font-size:18px}.mode{font-size:28px;font-weight:bold;padding:4px 12px;border-radius:6px;display:inline-block}
.disabled{background:#444}.holding{background:#1d6b2f}.moving{background:#1d4f8b}.fault,.unavailable{background:#8b1d1d}
table{border-collapse:collapse;margin:10px 0}td,th{padding:4px 12px;border-bottom:1px solid #333;text-align:right}
th{color:#888}.warn{color:#f66}.row{display:flex;gap:30px;flex-wrap:wrap}img{max-width:480px;border:1px solid #333}
#err{color:#f66}</style></head><body>
<h1>SO-101 live status <span id="age"></span></h1><div id="err"></div>
<div class="row"><div>
<div><span id="mode" class="mode">…</span></div>
<table><tr><th>joint</th><th>measured°</th><th>commanded°</th><th>err°</th><th>vel°/s</th><th>effort</th></tr><tbody id="j"></tbody></table>
<table><tr><th>tool x mm</th><th>y mm</th><th>z mm</th><th>gripper</th></tr><tr id="t"></tr></table>
<pre id="extra"></pre></div>
<div><div>3D model (solid = measured, ghost = commanded)</div><div id="view3d" style="width:520px;height:420px;border:1px solid #333"></div><div>wrist camera</div><img id="cam"></div></div>
<script type="importmap">{"imports":{"three":"https://esm.sh/three@0.160.0","three/":"https://esm.sh/three@0.160.0/","urdf-loader":"https://esm.sh/urdf-loader@0.12.4?deps=three@0.160.0"}}</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';
const el=document.getElementById('view3d'),scene=new THREE.Scene();scene.background=new THREE.Color(0x181818);
const cam=new THREE.PerspectiveCamera(45,el.clientWidth/el.clientHeight,0.01,10);cam.up.set(0,0,1);cam.position.set(0.55,0.45,0.4);
const r=new THREE.WebGLRenderer({antialias:true});r.setSize(el.clientWidth,el.clientHeight);el.appendChild(r.domElement);
const ctl=new OrbitControls(cam,r.domElement);ctl.target.set(0.1,0,0.12);ctl.update();
scene.add(new THREE.HemisphereLight(0xffffff,0x333333,1.2));const dl=new THREE.DirectionalLight(0xffffff,1.2);dl.position.set(1,1,2);scene.add(dl);
const grid=new THREE.GridHelper(0.8,16,0x555555,0x333333);grid.rotation.x=Math.PI/2;scene.add(grid);scene.add(new THREE.AxesHelper(0.1));
const J=["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll"];let solid=null,ghost=null;
function load(mat,cb){const l=new URDFLoader();l.load('/api/model/robot.urdf',robot=>{robot.traverse(o=>{if(o.isMesh)o.material=mat});scene.add(robot);cb(robot)})}
load(new THREE.MeshStandardMaterial({color:0xd9a441,metalness:0.1,roughness:0.6}),x=>solid=x);
load(new THREE.MeshStandardMaterial({color:0x4fa3ff,transparent:true,opacity:0.25,depthWrite:false}),x=>{ghost=x;ghost.visible=false});
const GC=-0.1425,GO=1.979;
window.addEventListener('armstate',e=>{const a=e.detail;if(!a)return;
 if(solid&&a.measured_joints){J.forEach((n,i)=>solid.setJointValue(n,a.measured_joints[i]));if(a.gripper_opening!=null)solid.setJointValue('gripper',GC+a.gripper_opening*(GO-GC))}
 if(ghost){ghost.visible=!!a.commanded_joints;if(a.commanded_joints)J.forEach((n,i)=>ghost.setJointValue(n,a.commanded_joints[i]))}});
(function anim(){requestAnimationFrame(anim);r.render(scene,cam)})();
</script>
<script>
const names=["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll"],d=r=>(r*180/Math.PI).toFixed(1);
async function tick(){try{const s=await (await fetch('/api/state',{cache:'no-store'})).json();
const a=s.arms[0];document.getElementById('err').textContent='';window.dispatchEvent(new CustomEvent('armstate',{detail:a}));
const m=document.getElementById('mode');m.textContent=a.mode;m.className='mode '+a.mode;
const mj=a.measured_joints||[],cj=a.commanded_joints,v=a.measured_joint_velocities||[],e=a.measured_joint_efforts||[];
document.getElementById('j').innerHTML=names.map((n,i)=>{const er=cj?(mj[i]-cj[i])*180/Math.PI:null;
return `<tr><td>${n}</td><td>${mj[i]!=null?d(mj[i]):'-'}</td><td>${cj?d(cj[i]):'-'}</td><td class="${er!=null&&Math.abs(er)>3?'warn':''}">${er!=null?er.toFixed(1):'-'}</td><td>${v[i]!=null?d(v[i]):'-'}</td><td>${e[i]!=null?e[i].toFixed(2):'-'}</td></tr>`}).join('');
const p=a.tool?a.tool.position:null;document.getElementById('t').innerHTML=p?p.map(x=>`<td>${(x*1000).toFixed(0)}</td>`).join('')+`<td>${a.gripper_opening!=null?(a.gripper_opening*100).toFixed(0)+'% open':'-'}</td>`:'<td colspan=4>-</td>';
const skip=new Set(['measured_joints','commanded_joints','measured_joint_velocities','measured_joint_efforts','tool','arm','mode','base_pose']);
const ex={};for(const k in a)if(!skip.has(k))ex[k]=a[k];document.getElementById('extra').textContent=JSON.stringify(ex,null,1);
document.getElementById('age').textContent=new Date().toLocaleTimeString();
}catch(err){document.getElementById('err').textContent='station unreachable: '+err}}
setInterval(tick,200);tick();
setInterval(()=>{document.getElementById('cam').src='/api/camera?'+Date.now()},500);
</script></body></html>"""


def make_handler(station: str, camera: str):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                if self.path == "/":
                    return self._send(200, "text/html; charset=utf-8", PAGE.encode())
                if self.path.startswith("/api/state"):
                    with urllib.request.urlopen(f"{station}/state", timeout=2) as r:
                        return self._send(200, "application/json", r.read())
                if self.path.startswith("/api/model/"):
                    asset = self.path[len("/api/model/"):].split("?")[0]
                    with urllib.request.urlopen(f"{station}/model/arm/{asset}", timeout=5) as r:
                        return self._send(200, r.headers.get("Content-Type", "application/octet-stream"), r.read())
                if self.path.startswith("/api/camera"):
                    with urllib.request.urlopen(f"{station}/cameras/{camera}", timeout=3) as r:
                        return self._send(200, r.headers.get("Content-Type", "image/jpeg"), r.read())
                self._send(404, "text/plain", b"not found")
            except Exception as e:  # station down / camera missing
                self._send(502, "text/plain", str(e).encode())

    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--station", default="http://127.0.0.1:8792")
    ap.add_argument("--camera", default="wrist")
    a = ap.parse_args()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.station, a.camera))
    print(f"Arm status page: http://127.0.0.1:{a.port}/")
    srv.serve_forever()
