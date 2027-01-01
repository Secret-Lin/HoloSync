"""Two separate WebSocket endpoints. A local operator releases a single observer slot."""
import asyncio
from contextlib import asynccontextmanager
from http import HTTPStatus
import ipaddress
import json
from pathlib import Path
import secrets

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .immersion_session import Session, SCALES, packed, writing


def decode(raw,limit=8192):
    if not isinstance(raw,str) or len(raw)>limit:
        raise ValueError("Invalid packet")
    msg=json.loads(raw)
    if not isinstance(msg, dict):
        raise ValueError("Expected object")
    packed(msg)  # reject non-finite values
    return msg


class Bridge:
    def __init__(self,session:Session,code=None):
        self.session=session
        self.code=code or secrets.token_hex(12)
        self.admin_key=secrets.token_urlsafe(24)
        self.viewer=None
        self.version=0
        self.saved_error=""

    def snapshot(self):
        try:
            self.session.store.export()
            self.saved_error=""
        except OSError as exc:
            # The transactional record is already committed. Opening a CSV in Excel must
            # not invalidate a trial or remove its acknowledgement.
            self.saved_error=f"CSV pending. Close open files and export again. {exc}"

    async def headset(self,sock):
        try:
            hello=decode(await asyncio.wait_for(sock.recv(),10))
            supplied=hello.pop('code','')
            if (hello.get("type")!='hello' or not isinstance(supplied,str) or
                  not secrets.compare_digest(supplied.encode(),self.code.encode())):
                raise ValueError("Invalid session code")
            if self.viewer is not None:
                raise ValueError("Headset already connected")
            self.viewer=sock
            message=self.session.process(hello)
            await sock.send(packed(message))
            async for raw in sock:
                msg=decode(raw,131072)
                if msg.get('type') not in ('poll','result','began','presented','choice'):
                    raise ValueError("Not a study message")
                response=self.session.process(msg)
                if response is not None:
                    await sock.send(packed(response))
                if msg.get('type')=='result' and response['type']!='trial' and self.session.store.mode!='simulated':
                    self.snapshot()
        except (ValueError,TimeoutError,TypeError,OverflowError,RecursionError):
            try:
                await sock.send(packed(dict(type='error',message='Check session, pairing code and trial state on the PC.')))
                await sock.close(1008,'Invalid study request')
            except ConnectionClosed:
                pass
        except ConnectionClosed:
            pass
        finally:
            if self.viewer is sock:
                self.session.hello_info=None
                self.viewer=None

    async def admin(self,sock):
        try:
            async for raw in sock:
                try:
                    req=decode(raw)
                    key=req.get("key")
                    if not isinstance(key,str) or not secrets.compare_digest(key.encode(),self.admin_key.encode()):
                        await sock.close(1008,'Missing operator key')
                        return
                    action=req.get("action")
                    if action=='export':
                        self.snapshot()
                    elif action!='status':
                        if req.get("revision")!=self.session.data['revision']:
                            raise ValueError("状态刚刚更新，请核对后重试")
                        self.session.operator(action,req.get('values'))
                        if self.session.store.mode!='simulated':
                            self.snapshot()
                    state=dict(ok=True,**self.session.status(),warning=self.saved_error)
                except (ValueError,TypeError,OverflowError,AttributeError):
                    state=dict(ok=False,error='请核对当前阶段、量表范围及连接状态。')
                await sock.send(packed(state))
        except ConnectionClosed:
            pass


def local_page(conn,request):
    if request.headers.get('Upgrade','').lower()=='websocket':
        return None
    if request.path not in ('/','/index.html'):
        return conn.respond(HTTPStatus.NOT_FOUND,'')
    html=(Path(__file__).parent/'immersion_console.html').read_text(encoding='utf8')
    reply=conn.respond(HTTPStatus.OK,html.replace('/*SCALES*/',packed(SCALES)))
    del reply.headers["Content-Type"]
    reply.headers['Content-Type']='text/html; charset=utf-8'
    reply.headers['Cache-Control']='no-store'
    reply.headers['Referrer-Policy']='no-referrer'
    reply.headers['Content-Security-Policy']="default-src 'none'; frame-ancestors 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src ws://127.0.0.1:*"
    return reply


@asynccontextmanager
async def endpoints(bridge, host='127.0.0.1', port=0, admin_port=0):
    address=ipaddress.IPv4Address(host)
    if not address.is_private or address.is_unspecified or address.is_multicast:
        raise ValueError("Use a specific private IPv4 address")
    opts=dict(max_queue=8, compression=None, close_timeout=2)
    async with serve(bridge.headset,host,port,origins=[None],max_size=131072,**opts) as observer:
        async with serve(bridge.admin,'127.0.0.1',admin_port,process_request=local_page,max_size=16384,
                         origins=[None,f'http://127.0.0.1:{admin_port}'],**opts) as control:
            yield (f'ws://{host}:{observer.sockets[0].getsockname()[1]}',
                   f'ws://127.0.0.1:{control.sockets[0].getsockname()[1]}')


async def run_session(record,slot,host,port,admin_port):
    bridge=Bridge(Session(record,slot))
    local=record.root/'private'/('pair_'+slot+'.json')
    if not (1024<=port<=65535 and 1024<=admin_port<=65535 and port!=admin_port):
        raise ValueError("Use two distinct nonprivileged ports")
    async with endpoints(bridge,host,port,admin_port) as (viewer,dashboard):
        template=dict(uri=viewer,slot=slot,code=bridge.code)
        if local.exists():
            prior=json.loads(local.read_text(encoding='utf8'))
            if prior.get('uri')==viewer and prior.get('slot')==slot:
                template['code']=bridge.code=prior['code']
        with writing(local) as f:
            json.dump(template,f,indent=2)
        print(f"{record.mode} | {slot} | {viewer}",flush=True)
        print("Researcher's local console (keep private): "+dashboard.replace('ws:','http:')+'/#'+bridge.admin_key)
        print(f"Pairing template: {local}\nCtrl+C exports recorded data and exits.",flush=True)
        bridge.snapshot()
        try:
            await asyncio.Future()
        finally:
            bridge.snapshot()
