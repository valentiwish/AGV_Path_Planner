"""Optional RDS WiFi adapter. One in-memory scheduling domain per process."""
import argparse
import json
import logging
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode, urlsplit, parse_qs
from urllib.request import build_opener, ProxyHandler, Request, HTTPRedirectHandler
from uuid import uuid4

from .api import Planner, _header, prepare_dispatch
from .contract import check_data, require, name
from .model import same_steps, unpack

log = logging.getLogger("rds")
TOPIC = "robot_nav_info"
BUSY = ("busy", "timeout", "interrupted", "failed")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Gateway:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rds = cfg["rds_url"].rstrip("/")
        for url in (self.rds, cfg["hub_url"]):
            u = urlsplit(url)
            require(u.scheme in ("http","https") and u.hostname and not u.username
                    and not u.query and not u.fragment, "无效的 RDS 或 Hub 地址")
        require(cfg.get("callback_format","json") in ("json","form"),"回调格式无效")
        self.planner = Planner(cfg.get("parameters"),allow_wait_steps=cfg.get("allow_wait_steps",False))
        self.lock = threading.RLock()
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.sync = threading.Event()
        self.frame = self.runtime = self.sub = None
        self.version = -1
        self.retired = set()
        self.acknowledged = deque(maxlen=512)
        self.waiting = None
        self.boot = cfg.get("remaining")
        self.subscribed = False
        self.error = ""
        self.phase = "IDLE"
        self.last = {}
        # Separate from the solver lock: RDS can GET the manifest synchronously
        # while the planner worker is waiting for the result callback to return.
        self.manifests = {}
        self.stream_generation=0
        self.pending_generation=None
        self.check={}
        self.retry_count=0
        self.protection = None

    def order_status(self, body):
        with self.cv:
            require(set(body)=={"taskId","runtimeId","version","protecting","progressing"}
                    and name(body["taskId"]) and name(body["runtimeId"])
                    and type(body["version"]) is int and body["version"]>=0
                    and type(body["protecting"]) is bool and type(body["progressing"]) is bool,
                    "执行保护状态格式错误")
            tid=body["taskId"]
            require(self.subscribed and self.runtime==body["runtimeId"] and tid in self.manifests
                    and self.version<=body["version"]<=self.version+1, "执行保护状态与当前快照不匹配")
            self.protection=(tid,self.runtime,body["version"],time.monotonic()) if (
                body["protecting"] and body["progressing"]) else None

    def protected_task(self, f):
        with self.cv:
            if self.protection:
                tid,rid,v,at=self.protection
                if (rid==f["runtimeId"] and f["version"]==v and
                        time.monotonic()-at<=2.5 and self.subscribed):
                    return tid
        return None

    def health(self):
        return dict(service="path-planner",version="2.7.4",phase=self.phase,
                    subscribed=self.subscribed,frameVersion=self.version,
                    lastError=self.error,last=self.last,precheck=self.check,retryCount=self.retry_count)

    def active(self, body):
        if not self.lock.acquire(blocking=False):
            return dict(status="failed",info="已有规划会话")
        try:
            if self.waiting:
                # An invalid request must not discard pending queue confirmation.
                probe = Planner(self.planner.config,allow_wait_steps=self.planner.allow_wait_steps)
                verdict = probe.accept_active(body)
                if verdict["status"] != "success":
                    return verdict
                # A subsequent full business request supersedes unconfirmed
                # history. Do not report a database receipt as an applied queue.
                self.planner.finish(self.waiting[0],applied=False)
                self.waiting = None
            receipt = self.planner.accept_active(body)
            if receipt["status"]=="success":
                self.phase = "AWAIT_ACTIVE_ACK"
                self.boot = None
            return receipt
        finally:
            self.lock.release()

    def ack(self, a):
        tid = a.get("taskId")
        if tid in self.acknowledged:
            return
        with self.lock:
            if tid in self.acknowledged:
                return
            j = self.planner._job
            require(j and j["mode"]=="active" and tid==j["task"], "ACK 不匹配")
            status = a.get("status")
            if status not in ("accepted","duplicate"):
                require(status in BUSY+("rejected",),"未知 ACK")
                self.planner.plan(a)
                self.phase = "IDLE"
            else:
                self.acknowledged.append(tid)
                self.phase = "ACTIVE"
                threading.Thread(target=self.active_worker,args=(a,),daemon=True).start()

    def active_worker(self, a):
        with self.lock:
            try:
                self.deliver(self.planner.plan(a))
            except Exception as exc:
                self.abort(exc)

    def abort(self, exc):
        self.error = str(exc)
        log.warning("session stopped: %s",exc)
        job = self.planner._job
        if job:
            self.planner.finish(job["task"],applied=False)
        self.waiting = None
        self.phase = "IDLE"

    def send(self, endpoint, body):
        form = endpoint=="getPathPlanningTask" and self.cfg.get("callback_format")=="form"
        raw = (urlencode(body) if form else json.dumps(body,ensure_ascii=False,allow_nan=False)).encode()
        content = "application/x-www-form-urlencoded" if form else "application/json"
        req = Request(self.rds+"/pathPlanning/"+endpoint, data=raw,
                      headers={"Content-Type":content+"; charset=UTF-8"})
        with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=3.3) as r:
            answer = json.load(r)
            require(isinstance(answer,dict),"RDS 未返回对象")
            return answer

    def deliver(self, result):
        p = self.planner
        tid = result["taskId"]
        if result["status"]=="success":
            with self.cv:
                self.protection=None
                self.manifests[tid]=p.visit_order(tid)
                while len(self.manifests)>2:
                    self.manifests.pop(next(iter(self.manifests)))
        for attempt in range(3):
            try:
                reply = self.send("getPathPlanningTask",result)
                break
            except (OSError,ValueError):
                if attempt==2:
                    raise
                self.stop.wait(.15*(2**attempt))
        require(reply.get("code") in (200,"200"),"RDS 未接受回调 "+str(reply.get("code")))
        diag = p.diagnostics
        solver = diag.get("solver",{})
        self.last = dict(taskId=tid,mode=diag["mode"],robotIds=p._job["ids"],
                         status=result["status"],totalMs=diag.get("totalMs"),
                         scopeMs=diag.get("scopeMs"),initial=solver.get("initial"),
                         score=solver.get("score"),retainedInitial=solver.get("retainedInitial"))
        if solver.get("incremental"):
            self.last.update(newIds=solver["newIds"],predicted=solver["predicted"],
                             solveIds=solver["solveIds"],fixedIds=solver.get("fixedIds",p._job["ids"]),
                             scopeMs=solver["scopeMs"],changed=solver.get("changed",[]),
                             reusedPreview=bool(solver.get("reusedPreview")))
        if diag["mode"]=="passive":
            self.last.update(fixedRepair=bool(diag.get("fixedRepair")),
                             baseVersion=self.check.get("baseVersion"),checkVersion=self.check.get("checkVersion"))
        self.last.update(failureCode=diag.get('failureCode'),reason=diag.get('reason'),
                         outsideIds=diag.get('outsideIds'),resource=diag.get('resource'))
        self.error = diag.get("reason","")
        log.info("callback stored %s",self.last)
        if result["status"]=="success":
            self.waiting = (tid,self.version,time.monotonic())
            self.phase = "AWAIT_QUEUE"
        else:
            p.finish(tid,applied=False)
            if diag["mode"]=="passive":
                self.retry_count+=1
                self.phase="RETRY_NEXT_FRAME"
            else:self.phase="IDLE"

    def reconcile(self,f):
        # The mirror can prove consistency with the proposed suffix, not
        # transactional application. Never overwrite the RDS navigation queue.
        tid,version,since = self.waiting
        if f["version"]<=version:
            return False
        d = f["data"]
        check_data(d)
        agents = {a["robotName"]:a for a in d["agents"]}
        matched = True
        for n,(path,goals,priority) in self.planner._job["updates"].items():
            a = agents.get(n)
            if not a or a["endPoint"]!=path[-1][1]:
                matched = False
                break
            q = tuple(map(unpack,d["navTaskQueueMap"].get(n,[])))
            k = len(path)-len(q)
            if k<0 or not same_steps(q,path[k:]) or a["startPoint"]!=(q[0][0] if q else path[-1][1]):
                matched = False
                break
        if not matched:
            detail=dict(robot=n,version=f['version'],expectedGoal=path[-1][1],
                actualGoal=a and a['endPoint'],queued=len(d['navTaskQueueMap'].get(n,[])),
                issued=len(d['runningTaskMap'].get(n,[])),
                held=sorted(v for v,owner in d['lockedStations'].items() if owner==n),
                reason='AGENT_MISSING' if not a else
                       'GOAL_CHANGED' if a['endPoint']!=path[-1][1] else 'QUEUE_OR_BOUNDARY_MISMATCH')
            if self.last.get('confirmation',{}).get('reason')!=detail['reason']:
                log.warning('queue unconfirmed %s %s',tid,detail)
            self.last.update(queueMatched=False,confirmation=detail)
            if time.monotonic()-since>60:
                self.abort(ValueError("60 秒内未观察到一致的队列，请核对应用状态"))
            return False
        self.planner.finish(tid,applied=True)
        self.waiting = None
        self.phase = "IDLE"
        self.last = dict(self.last,queueMatched=True,confirmation=None)
        return True

    def receive(self, f):
        with self.cv:
            if not self.subscribed:
                return
            try:
                rid,v = f["runtimeId"],f["version"]
                require(name(rid) and type(v) is int and v>=0,"快照标识无效")
                if rid in self.retired or (rid==self.runtime and v<=self.version):
                    return
                if self.runtime and self.runtime!=rid:
                    self.retired.add(self.runtime)
                self.runtime,self.version = rid,v
                self.frame = None
                if f["status"]=="READY":
                    _header(f)
                    self.frame = f
            except Exception as exc:
                self.frame = None
                self.error = str(exc)
            if self.frame is None:self.stream_generation+=1
            self.cv.notify_all()
            self.sync.set()

    def latest(self):
        with self.cv:
            f = self.frame
            _header(f)
            return f

    def passive(self,f):
        p = self.planner
        generation=self.stream_generation
        if generation!=self.pending_generation:p._proposal=None
        self.pending_generation=generation
        notice = p.select_scope(f,protected_task=self.protected_task(f))
        diag=p.diagnostics
        self.check=dict(baseVersion=diag.get("scope",{}).get("baseVersion",f["version"]),
                        checkVersion=diag.get("checkVersion"),recomputed=diag.get("recomputed",False),
                        failureCode=diag.get("failureCode",diag.get("status") if diag.get("reason") else None),
                        reason=diag.get("reason"),resource=diag.get("scope",{}).get("resource"),
                        holder=diag.get("scope",{}).get("holder"),goals=diag.get("scope",{}).get("goals"),
                        isolation=diag.get("isolation",{}),
                        advancedRobots=diag.get("advancedRobots",[]),progressRobots=diag.get("progressRobots",[]),
                        changedRobots=diag.get("changedRobots",[]),scopeMs=diag.get("scopeMs"),
                        status=diag.get("status",diag.get("scope",{}).get("status")))
        if generation!=self.stream_generation:
            p._proposal=None
            if notice:p.finish(notice["taskId"],applied=False)
            self.phase="NO_FRAME"
            return
        if not notice:
            self.phase = p.diagnostics.get("status",p.diagnostics.get("scope",{}).get("status","IDLE"))
            return
        self.phase = "START_SENT"
        tid = notice["taskId"]
        for attempt in range(4):
            try:
                latest=self.latest()
                if (self.stream_generation!=generation or latest["runtimeId"]!=p._runtime or
                    (latest["version"]>p._job["version"] and not p.recheck_scope(latest)) or
                    time.monotonic()>=p._job["start"]+2.45):
                    p.finish(tid,applied=False)
                    self.phase="RETRY_NEXT_FRAME"
                    return
                a = self.send("startPathPlanning",notice)
                require(a.get("taskId")==tid,"错误的 ACK taskId")
                if a.get("status") in ("accepted","duplicate"):
                    break
                p.plan(a)
                if a["status"]=="rejected":
                    self.retry_count+=1
                    self.phase = "REJECTED"
                    return
            except OSError:
                if attempt==3:
                    raise
            if time.monotonic()-p._job["start"]+.12*(2**attempt)>2.20:
                raise ValueError("通知未在预算内确认")
            self.stop.wait(.12*(2**attempt))
        else:
            raise ValueError("同一通知未受理")
        p._job["accepted"] = True
        self.phase = "REFINING"
        # A new full event can arrive while the HTTP ACK is in flight.
        # Validate it against the witness before waiting for yet another frame.
        with self.cv:
            baseline = p._job['version']
            self.cv.wait_for(lambda:self.version!=baseline or not self.subscribed,
                             timeout=max(0,min(1.65,p._job["start"]+2.30-time.monotonic())))
            frozen = self.frame if self.version>baseline else None
        self.deliver(p.plan(a,frozen,latest=self.latest))

    def monitor(self):
        seen = None
        while not self.stop.is_set():
            self.sync.wait(.25)
            self.sync.clear()
            with self.lock:
                p = self.planner
                if p._job and not self.waiting:
                    if self.phase=="AWAIT_ACTIVE_ACK" and time.monotonic()-p._job["start"]>60:
                        self.abort(ValueError("主动 ACK 超时"))
                    continue
                f = self.frame
                if not f or f is seen:
                    continue
                seen = f
                try:
                    _header(f)
                    if p._runtime and f["runtimeId"]!=p._runtime:
                        if self.waiting:
                            self.abort(ValueError("RDS 进程已变化"))
                        p.reset()
                    if self.waiting and not self.reconcile(f):
                        continue
                    if p._runtime==f["runtimeId"] and f["version"]<=p._version:
                        # plan() may have consumed this event while monitor() was busy.
                        continue
                    if self.boot is not None:
                        p.bind_remaining(f,self.boot)
                        self.boot = None
                    self.passive(f)
                except Exception as exc:
                    if self.waiting:
                        self.error = str(exc)
                    else:
                        self.abort(exc)

    def disconnected(self):
        with self.cv:
            self.subscribed = False
            self.stream_generation+=1
            self.protection = None
            self.frame = None
            self.sub = None
            self.cv.notify_all()

    def listen(self):
        import socketio
        delay = .5
        while not self.stop.is_set():
            c = socketio.Client(reconnection=False,request_timeout=3)
            def subscribed(a):
                if (isinstance(a,dict) and a.get("requestId")==self.sub and self.sub
                        and a.get("topics")==[TOPIC] and a.get("success") is True
                        and a.get("action")=="subscribe"):
                    self.subscribed=True
            c.on("subscription_ack",subscribed)
            c.on("robot_navigation_snapshot",self.receive)
            c.on("disconnect",lambda *args:self.disconnected())
            try:
                c.connect(self.cfg["hub_url"],transports=["websocket"],wait_timeout=3)
                while c.connected and not self.stop.is_set():
                    if not self.subscribed:
                        self.sub=uuid4().hex
                        c.emit(self.cfg.get("subscribe_event","subscribe"),dict(action="subscribe",topics=[TOPIC],requestId=self.sub))
                        for _ in range(30):
                            if self.subscribed or self.stop.wait(.1):
                                break
                        if not self.subscribed:
                            break
                        delay=.5
                    self.stop.wait(.15)
            except Exception as exc:
                log.warning("Hub unavailable: %s",exc)
            finally:
                self.disconnected()
                if c.connected:
                    c.disconnect()
            self.stop.wait(delay)
            delay=min(5,2*delay)


def serve(cfg):
    import socketio  # Check optional dependencies before binding.
    gateway=Gateway(cfg)

    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data=None):
            raw=b"" if data is None else json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json; charset=UTF-8")
            self.send_header("Content-Length",str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            url=urlsplit(self.path)
            if url.path=="/dispatch/order":
                task=parse_qs(url.query).get("taskId",[])
                if len(task)!=1:return self.reply(400)
                with gateway.cv:
                    order=gateway.manifests.get(task[0])
                return self.reply(200,order) if order else self.reply(404)
            if self.path=="/health":
                return self.reply(200,gateway.health())
            self.reply(404)

        def do_POST(self):
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=cfg.get("max_body_bytes",16777216):
                    return self.reply(413)
                self.connection.settimeout(5)
                body=json.loads(self.rfile.read(size).decode("utf-8"))
                require(isinstance(body,dict),"请求须为 JSON 对象")
            except (ValueError,TypeError,OSError):
                return self.reply(400)
            if self.path=="/dispatch/order/status":
                try:
                    gateway.order_status(body)
                    return self.reply(200,dict(received=True))
                except (ValueError,TypeError,KeyError) as exc:
                    return self.reply(409,dict(error=str(exc)))
            if self.path=="/dispatch/prepare":
                try:
                    prepared,business=prepare_dispatch(body)
                    return self.reply(200,dict(request=prepared,business=business))
                except (ValueError,KeyError,TypeError) as exc:
                    return self.reply(422,dict(error=str(exc)))
            if self.path=="/dispatch/preview":
                if not gateway.lock.acquire(blocking=False):return self.reply(409)
                try:
                    return self.reply(200,gateway.planner.precheck_active(body))
                except (ValueError,KeyError,TypeError) as exc:
                    return self.reply(422,dict(error=str(exc)))
                finally:
                    gateway.lock.release()
            if self.path=="/pathPlanningTask":
                return self.reply(200,gateway.active(body))
            if self.path=="/pathPlanning/ack":
                try:
                    gateway.ack(body)
                except (ValueError,TypeError):
                    return self.reply(409)
                return self.reply(200)
            self.reply(404)

    server=ThreadingHTTPServer((cfg.get("bind","127.0.0.1"),cfg.get("port",8011)),Handler)
    for worker in (gateway.listen,gateway.monitor):
        threading.Thread(target=worker,daemon=True).start()
    log.info("WiFi planner listening on %s",server.server_address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        gateway.stop.set()
        server.server_close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="config.json")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    serve(json.loads(Path(args.config).read_text(encoding="utf-8-sig")))


if __name__=="__main__":
    main()
