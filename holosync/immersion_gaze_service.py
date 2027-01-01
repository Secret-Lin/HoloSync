"""Private local dashboard and a read-only movie channel with observation answers."""
import asyncio
import base64
from contextlib import asynccontextmanager
from http import HTTPStatus
import ipaddress
from pathlib import Path
import secrets

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .immersion_gaze import COUNT, HEADSET_ORIGINS, Session, packed, require, writing
from .immersion_service import decode


class Bridge:
    def __init__(self, session: Session):
        self.session = session
        self.admin_key = secrets.token_urlsafe(24)
        self.viewer = None
        self.warning = ""

    def pair(self, uri):
        return dict(version=4, slot=self.session.slot, code=self.session.code, uri=uri)

    def save_config(self, uri):
        path = self.session.store.private/("pair_"+self.session.slot+".json")
        with writing(path) as f:
            f.write(packed(self.pair(uri)))
        return path

    async def headset(self, sock):
        s = self.session
        try:
            hello=decode(await asyncio.wait_for(sock.recv(),12))
            code=hello.pop("code",None)
            require(isinstance(code,str) and secrets.compare_digest(s.code.encode(),code.encode()),
                    "Pairing failed")
            if self.viewer is not None:
                await sock.send(packed(dict(type="busy")))
                return
            self.viewer=sock
            await sock.send(packed(s.connect(hello)))
            self.warning=""
            cache = None
            async for raw in sock:
                msg = decode(raw,65536)
                require(msg.get("type") in ("poll","frames","begin","alternate","result"),
                        "Only observation messages are accepted")
                reply=s.process(msg)
                if reply["type"]=="frames":
                    stage,offset=reply["stage"],reply["offset"]
                    if not offset:
                        cache=await asyncio.to_thread(s.store.bank.frames,s.entry,stage)
                    require(cache is not None, "Missing preload")
                    chunk=cache[offset:offset+4]
                    reply["images"]=[base64.b64encode(frame).decode("ascii") for frame in chunk]
                    if offset+len(chunk)==len(cache):
                        cache=None
                await sock.send(packed(reply))
        except (ValueError,TypeError,OverflowError,TimeoutError,RecursionError,KeyError) as exc:
            if self.viewer is sock:
                self.warning="观察端提交未通过校验，请检查配对、名额和协议版本。"
                with s.db:
                    s.store.event(s.slot,"protocol_error",reason=str(exc)[:140])
            try:
                await sock.send(packed(dict(type="error",message="Check the study, slot and trial on PC.")))
                await sock.close(1008,"Invalid observer state")
            except ConnectionClosed:
                pass
        except ConnectionClosed:
            pass
        finally:
            if self.viewer is sock:
                s.network=False
                s.revision+=1
                self.viewer=None

    def export(self):
        try:
            self.session.store.export()
            self.warning=""
        except OSError:
            self.warning="记录已保存在数据库中。请关闭打开的 CSV 后重新导出。"

    async def admin(self,sock):
        try:
            async for raw in sock:
                try:
                    msg=decode(raw)
                    key=msg.get("key")
                    if not isinstance(key,str) or not secrets.compare_digest(key.encode(),self.admin_key.encode()):
                        await sock.close(1008,"Invalid operator key")
                        return
                    action=msg.get("action")
                    if action=="export":
                        self.export()
                    elif action!="status":
                        require(msg.get("revision")==self.session.revision,"State changed, reload")
                        self.session.operator(action)
                    state=dict(ok=True,**self.session.status(),warning=self.warning)
                except (TypeError,OverflowError,ValueError):
                    state=dict(ok=False,error="请刷新状态，核对头显已连接。")
                await sock.send(packed(state))
        except ConnectionClosed:
            pass


def local_page(conn,request):
    if request.headers.get("Upgrade","").lower()=="websocket":
        return None
    if request.path not in ("/","/index.html"):
        return conn.respond(HTTPStatus.NOT_FOUND,"")
    response=conn.respond(HTTPStatus.OK,Path(__file__).with_name("immersion_gaze_console.html").read_text(encoding="utf8"))
    del response.headers["Content-Type"]
    response.headers["Content-Type"]="text/html; charset=utf-8"
    response.headers["Cache-Control"]="no-store"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["Content-Security-Policy"]="default-src 'none'; frame-ancestors 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src ws://127.0.0.1:*"
    return response


@asynccontextmanager
async def endpoints(bridge, host="127.0.0.1",port=0,admin_port=0):
    addr=ipaddress.IPv4Address(host)
    require(addr.is_private and not (addr.is_unspecified or addr.is_multicast), "Use a specific local IPv4 address")
    require(bridge.session.store.origin in HEADSET_ORIGINS or addr.is_loopback,"Simulations are local only")
    opt=dict(compression=None,close_timeout=2,max_queue=6)
    async with serve(bridge.headset,host,port,origins=[None],max_size=65536,**opt) as view:
        async with serve(bridge.admin,"127.0.0.1",admin_port,process_request=local_page,max_size=16384,
                         origins=[None,f"http://127.0.0.1:{admin_port}"],**opt) as admin:
            yield (f"ws://{host}:{view.sockets[0].getsockname()[1]}",
                   f"ws://127.0.0.1:{admin.sockets[0].getsockname()[1]}")


async def live(store,slot,host,port,admin_port,pairing=None):
    require(port!=admin_port and all(1024<=p<=65535 and p!=8765 for p in (port,admin_port)),
            "Choose separate observer and operator ports, excluding Stack9 port 8765")
    bridge=Bridge(Session(store,slot))
    async with endpoints(bridge,host,port,admin_port) as (url,dashboard):
        config=bridge.save_config(url)
        status=bridge.session.status()
        if pairing is not None:
            require(store.origin=="selftest" and status["completed"]<COUNT,
                    "USB pairing requires an unfinished self-test slot.")
            print(await asyncio.to_thread(pairing,store.root,slot),flush=True)
        if store.origin == "selftest":
            print("SELF-TEST | All blocks open. Start each trial with the right trigger. Separate from pilot data.")
        print(f"Observer study v4 | {slot} | {'banner' if status['banner'] else 'plain'} | order {status['order']} | "
              f"{status['completed']}/21 | {url}\nPC console   {dashboard.replace('ws:','http:')}/#{bridge.admin_key}"
              f"\nPairing file {config}\nCtrl+C exports saved trials.",flush=True)
        last=None
        while True:
            flag=(bridge.session.network,bridge.session.count)
            if flag!=last:
                if last is not None and flag[1]!=last[1]:
                    bridge.export()
                print(f"Quest {'online' if flag[0] else 'offline'}  {slot}  {flag[1]}/21",flush=True)
                last=flag
            await asyncio.sleep(.5)
