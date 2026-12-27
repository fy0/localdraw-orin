"""LocalDraw Orin HTTP server & worker supervisor.

Cross-platform (Windows PC + Linux / Jetson Orin board).
No torch or CUDA imports in the supervisor process.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

CORE_DIR = Path(__file__).resolve().parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from memory import MemoryMonitor
import settings

STATIC_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.ico': 'image/x-icon',
    '.json': 'application/json; charset=utf-8',
}


def worker_process(args: list[str], env: dict[str, str] | None = None, **kwargs):
    """Spawn a worker cleanly on both Windows (venv launcher) and Linux (process group)."""
    run_env = dict(os.environ if env is None else env)
    exe = settings.WORKER_PYTHON or sys.executable
    if sys.platform == 'win32':
        if not settings.WORKER_PYTHON and hasattr(sys, '_base_executable') and sys.prefix != sys.base_prefix:
            run_env['__PYVENV_LAUNCHER__'] = sys.executable
            exe = sys._base_executable
        kwargs.setdefault('creationflags', subprocess.CREATE_NO_WINDOW)
    else:
        kwargs.setdefault('start_new_session', True)
    return subprocess.Popen([exe, *args], env=run_env, **kwargs)


def spawn_worker():
    env = dict(
        os.environ,
        CUDA_MODULE_LOADING='LAZY',
        OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'),
        CUBLAS_WORKSPACE_CONFIG=':4096:2',
        HF_HUB_OFFLINE='1',
        PYTHONUTF8='1',
        PYTHONDONTWRITEBYTECODE='1',
        PYTORCH_CUDA_ALLOC_CONF=os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''),
    )
    cwd = settings.COMFY if settings.COMFY.is_dir() else CORE_DIR
    return worker_process(
        ['-Bu', str(CORE_DIR / 'worker.py')],
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )


def _terminate_proc(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    if sys.platform != 'win32':
        with suppress(OSError):
            os.killpg(p.pid, signal.SIGKILL)
    with suppress(OSError):
        p.kill()
    with suppress(subprocess.TimeoutExpired, OSError):
        p.wait(timeout=10)


class RequestRefused(RuntimeError):
    """The worker rejected one request and remains reusable."""


class Engine:
    def __init__(self, memory_fn=None, start=spawn_worker, models_fn=None, encoders_fn=None, moss_lora_fn=None):
        self.memory_fn = memory_fn or MemoryMonitor().snapshot
        self.start = start
        self.models_fn = models_fn or settings.models
        self.encoders_fn = encoders_fn or settings.encoders
        self.moss_lora_fn = moss_lora_fn or settings.has_moss_lora
        self.state = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.encoder: str | None = None
        self.model: str | None = None
        self.busy = False
        self.abort = ''
        self.progress: dict | None = None

    def drop(self, msg: str = '') -> None:
        with self.state:
            if msg:
                self.abort = msg
            p = self.proc
            self.proc = None
            self.encoder = None
            self.model = None
            self.progress = None
            if p is not None:
                _terminate_proc(p)
                for stream in (p.stdin, p.stdout):
                    if stream is not None:
                        with suppress(OSError):
                            stream.close()

    def close(self) -> None:
        self.drop()

    def status(self, auth_required: bool = False) -> dict:
        with self.state:
            loaded = bool(self.proc and self.proc.poll() is None and self.encoder)
            snap = self.memory_fn()
            avail_models = self.models_fn()
            avail_encoders = self.encoders_fn()
            why = ''
            if not avail_models:
                why = '未检测到可用模型权重，请检查 LOCALDRAW_MODELS_DIR / config.json'
            prog = None
            if self.busy and self.progress:
                prog = dict(self.progress)
                prog['elapsed'] = round(max(0.0, time.monotonic() - prog.pop('_t0', time.monotonic())), 1)
            return {
                'ok': True,
                'ready': not why,
                'busy': self.busy,
                'loaded': loaded,
                'unload_policy': 'manual',
                'active_model': self.model if loaded else None,
                'encoder': self.encoder if loaded else None,
                'encoders': avail_encoders,
                'models': avail_models,
                'moss_lora': bool(self.moss_lora_fn()),
                'model': settings.MODEL_TAG,
                'reason': why,
                'progress': prog,
                'auth_required': auth_required,
                'paths': settings.path_diagnostics(),
                **snap,
            }

    def draw(self, q: dict) -> tuple[bytes, dict]:
        with self.state:
            if self.busy:
                raise BlockingIOError('当前正在生图，请等待完成或先中止')
            if self.proc and self.proc.poll() is not None:
                self.drop()
            if self.encoder and (self.encoder != q['encoder'] or self.model != q['model']):
                self.drop()
            if not self.proc:
                self.proc = self.start()
            p = self.proc
            self.busy = True
            self.abort = ''
            self.progress = {
                'stage': 'loading',
                'step': 0,
                'total': q.get('steps', 0),
                'model': q['model'],
                '_t0': time.monotonic(),
            }
        try:
            assert p.stdin is not None and p.stdout is not None
            p.stdin.write(json.dumps(q).encode('utf-8') + b'\n')
            p.stdin.flush()

            res = None
            while True:
                line = p.stdout.readline(8192)
                if not line:
                    raise RuntimeError('推理子进程已退出')
                msg = json.loads(line)
                ev = msg.get('event')
                if ev == 'stage':
                    with self.state:
                        if self.progress is not None:
                            self.progress['stage'] = msg.get('stage', 'running')
                    continue
                if ev == 'progress':
                    with self.state:
                        if self.progress is not None:
                            self.progress['stage'] = 'sampling'
                            self.progress['step'] = msg.get('step', 0)
                            self.progress['total'] = msg.get('total', self.progress.get('total', 0))
                    continue
                res = msg
                break

            if res.get('retryable') and self.model and res.get('error'):
                raise RequestRefused(res['error'])
            if res.get('error'):
                raise RuntimeError(res['error'])

            n = res['n']
            if not 8 <= n <= 16 * 1024 * 1024:
                raise RuntimeError('输出图像长度异常')
            png = p.stdout.read(n)
            if len(png) != n or not png.startswith(b'\x89PNG\r\n\x1a\n'):
                raise RuntimeError('未完整返回 PNG 图像')

            with self.state:
                if self.proc is not p:
                    raise RuntimeError('推理已终止')
                self.encoder = q['encoder']
                self.model = q['model']
            return png, res.get('timing', {})
        except RequestRefused:
            raise
        except Exception as e:
            self.drop()
            raise RuntimeError(
                self.abort or (str(e) if isinstance(e, RuntimeError) else '推理进程异常，已自动卸载')
            ) from e
        finally:
            with self.state:
                self.busy = False
                self.progress = None


def _is_loopback(ip: str) -> bool:
    return ip in ('127.0.0.1', '::1', '::ffff:127.0.0.1')


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format, *args):
        pass

    def _send_bytes(self, code: int, body: bytes | dict, kind: str = 'application/json; charset=utf-8', headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if code >= 400:
            self.send_header('Connection', 'close')
            self.close_connection = True
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _ip_allowed(self) -> bool:
        allow_ips = getattr(self.server, 'allow_ips', set())
        if not allow_ips:
            return True
        ip = self.client_address[0]
        return _is_loopback(ip) or ip in allow_ips

    def _same_origin_ok(self) -> bool:
        origin = self.headers.get('Origin')
        if not origin:
            return True
        host = self.headers.get('Host', '')
        parsed = urlparse(origin)
        return bool(parsed.netloc and host and parsed.netloc.lower() == host.lower())

    def _key_ok(self) -> bool:
        api_key = getattr(self.server, 'api_key', '')
        if not api_key:
            return True
        supplied = self.headers.get('X-LocalDraw-Key', '')
        if not supplied:
            auth = self.headers.get('Authorization', '')
            if auth.lower().startswith('bearer '):
                supplied = auth[7:].strip()
        return hmac.compare_digest(supplied.encode('utf-8'), api_key.encode('utf-8'))

    def _serve_static(self, rel_path: str):
        web_dir: Path | None = getattr(self.server, 'web_dir', settings.WEB_DIR)
        if web_dir is None or not web_dir.is_dir():
            return self._send_bytes(404, {'error': '未启用绘图页面'})
        target = (web_dir / rel_path).resolve()
        try:
            target.relative_to(web_dir.resolve())
        except ValueError:
            return self._send_bytes(403, {'error': '非法路径'})
        if not target.is_file():
            return self._send_bytes(404, {'error': '文件不存在'})
        mime = STATIC_TYPES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
        self._send_bytes(200, target.read_bytes(), mime)

    def do_GET(self):
        if not self._ip_allowed():
            return self._send_bytes(403, {'error': '来源 IP 不在允许列表中'})
        path = urlparse(self.path).path

        # Static web UI routes (always readable so browser can load the UI & prompt for key)
        if path in ('/', '/draw', '/draw/'):
            return self._serve_static('index.html')
        if path.startswith('/assets/'):
            return self._serve_static(path[len('/assets/'):])

        if path in ('/health', '/api/health'):
            auth_req = bool(getattr(self.server, 'api_key', ''))
            if auth_req and not self._key_ok():
                return self._send_bytes(401, {'ok': False, 'auth_required': True, 'error': '需要访问密钥'})
            try:
                return self._send_bytes(200, self.server.engine.status(auth_required=auth_req))
            except RuntimeError as e:
                return self._send_bytes(503, {'ok': False, 'ready': False, 'error': str(e)})

        self._send_bytes(404, {'error': '未找到接口'})

    def do_POST(self):
        if not self._ip_allowed():
            return self._send_bytes(403, {'error': '来源 IP 不在允许列表中'})
        if not self._same_origin_ok():
            return self._send_bytes(403, {'error': '拒绝跨源写请求'})
        if not self._key_ok():
            return self._send_bytes(401, {'ok': False, 'auth_required': True, 'error': '访问密钥无效或缺失'})

        self.connection.settimeout(30)
        path = urlparse(self.path).path
        engine: Engine = self.server.engine
        try:
            if path in ('/free', '/interrupt', '/api/free', '/api/interrupt'):
                n = int(self.headers.get('Content-Length', '0'))
                if 0 < n <= 65536:
                    self.rfile.read(n)
                is_free = path.endswith('/free')
                with engine.state:
                    if engine.busy and is_free:
                        raise BlockingIOError('当前正在生图，请先中止')
                    engine.drop('操作已中断' if engine.busy else '')
                return self._send_bytes(200, {'ok': True, 'loaded': False})

            if path not in ('/generate', '/api/generate'):
                return self._send_bytes(404, {'error': '未找到接口'})

            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 131072:
                raise ValueError('请求体为空或过大')
            raw = self.rfile.read(n)
            q = settings.validate(
                json.loads(raw),
                available_models=engine.models_fn(),
                available_encoders=engine.encoders_fn(),
                moss_lora_available=bool(engine.moss_lora_fn()),
            )
            data, times = engine.draw(q)
            self._send_bytes(
                200,
                data,
                'image/png',
                {
                    'X-Seed': str(q['seed']),
                    'X-Model': str(q['model']),
                    'X-Timing': json.dumps(times, ensure_ascii=False),
                },
            )
        except ValueError as e:
            self._send_bytes(400, {'error': str(e)})
        except BlockingIOError as e:
            self._send_bytes(409, {'error': str(e)})
        except RuntimeError as e:
            self._send_bytes(503, {'error': str(e)})
        except OSError:
            return


def create_server(
    host: str | None = None,
    port: int | None = None,
    *,
    engine: Engine | None = None,
    api_key: str | None = None,
    allow_ips: set[str] | None = None,
    serve_web: bool = True,
) -> ThreadingHTTPServer:
    bind_host = settings.HOST if host is None else host
    bind_port = settings.PORT if port is None else port
    srv = ThreadingHTTPServer((bind_host, bind_port), Handler)
    srv.daemon_threads = True
    srv.engine = engine or Engine()
    srv.api_key = settings.API_KEY if api_key is None else api_key
    srv.allow_ips = settings.ALLOW_IPS if allow_ips is None else allow_ips
    srv.web_dir = settings.WEB_DIR if serve_web else None
    return srv


def main():
    parser = argparse.ArgumentParser(description='LocalDraw Orin headless image generation service')
    parser.add_argument('--host', default=settings.HOST, help='Bind host (default: 127.0.0.1, board LAN: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=settings.PORT, help='Listen port (default: 18257)')
    parser.add_argument('--no-web', action='store_true', help='Disable built-in drawing web page')
    parser.add_argument('--api-key', default=settings.API_KEY, help='Optional API key for access control')
    parser.add_argument('--allow-ips', default='', help='Optional comma-separated LAN IP allowlist')
    args = parser.parse_args()

    allow_ips = settings.ALLOW_IPS
    if args.allow_ips.strip():
        allow_ips = {ip.strip() for ip in args.allow_ips.split(',') if ip.strip()}

    srv = create_server(
        args.host,
        args.port,
        api_key=args.api_key,
        allow_ips=allow_ips,
        serve_web=not args.no_web,
    )
    info = srv.engine.status(auth_required=bool(args.api_key))
    print(
        f"LocalDraw Orin listening on http://{args.host}:{args.port}/ "
        f"(platform={info['platform']}, models={info['models'] or 'none'})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        srv.engine.close()


if __name__ == '__main__':
    main()
