"""Loopback contract tests for MOSS SFT & Anima with an isolated fake worker (no GPU required)."""
from __future__ import annotations

import http.client
import json
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'core'))

from server import Engine, create_server, worker_process
from settings import validate

FAKE_WORKER = r"""
import sys, json, time
for line in sys.stdin.buffer:
    q = json.loads(line)
    if q['prompt'] == 'refuse':
        sys.stdout.buffer.write(json.dumps({'error': 'oom', 'retryable': True}).encode() + b'\n')
        sys.stdout.buffer.flush()
        continue
    if q['prompt'] == 'sleep':
        sys.stdout.buffer.write(json.dumps({'event': 'stage', 'stage': 'sampling'}).encode() + b'\n')
        sys.stdout.buffer.write(json.dumps({'event': 'progress', 'step': 2, 'total': q['steps']}).encode() + b'\n')
        sys.stdout.buffer.flush()
        time.sleep(10)
    sys.stdout.buffer.write(json.dumps({'event': 'stage', 'stage': 'sampling'}).encode() + b'\n')
    sys.stdout.buffer.write(json.dumps({'event': 'progress', 'step': 1, 'total': q['steps']}).encode() + b'\n')
    sys.stdout.buffer.write(json.dumps({'event': 'stage', 'stage': 'vae'}).encode() + b'\n')
    image = b'\x89PNG\r\n\x1a\nfake-png-payload'
    sys.stdout.buffer.write(json.dumps({'n': len(image), 'timing': {'sample': 0.5, 'vae': 0.2, 'total': 0.7}}).encode() + b'\n')
    sys.stdout.buffer.write(image)
    sys.stdout.buffer.flush()
"""

SUPPORTED_MODELS = ['moss', 'anima']
SUPPORTED_ENCODERS = ['0.8b', '2b', '9b']


class LocalDrawServiceTest(unittest.TestCase):
    def setUp(self):
        self.mem = {
            'platform': 'orin-unified',
            'unified_memory': True,
            'gpu_name': 'Jetson Orin (Unified)',
            'free_commit_gib': 18.0,
            'free_ram_gib': 14.5,
            'total_ram_gib': 30.6,
            'free_vram_mib': 14848,
            'total_vram_mib': 31334,
        }
        self.has_lora = True

        def start():
            return worker_process(['-Bu', '-c', FAKE_WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        self.engine = Engine(
            memory_fn=lambda: dict(self.mem),
            start=start,
            models_fn=lambda: list(SUPPORTED_MODELS),
            encoders_fn=lambda: list(SUPPORTED_ENCODERS),
            moss_lora_fn=lambda: self.has_lora,
        )
        self.server = create_server('127.0.0.1', 0, engine=self.engine, api_key='', allow_ips=set(), serve_web=True)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.engine.close()

    def req(self, method: str, path: str, body=None, headers: dict | None = None):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=8)
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode('utf-8')
            hdrs.setdefault('Content-Type', 'application/json')
        conn.request(method, path, raw, hdrs)
        res = conn.getresponse()
        data = res.read()
        resp_headers = dict(res.getheaders())
        conn.close()
        if data.startswith(b'\x89PNG'):
            return res.status, data, resp_headers
        ctype = resp_headers.get('Content-Type', '')
        if 'application/json' in ctype:
            return res.status, json.loads(data), resp_headers
        return res.status, data, resp_headers

    def test_static_web_and_security(self):
        code, body, hdrs = self.req('GET', '/')
        self.assertEqual(code, 200)
        self.assertIn('text/html', hdrs.get('Content-Type', ''))
        self.assertIn(b'LocalDraw', body)

        for asset in ('/assets/style.css', '/assets/app.js'):
            c, b, _ = self.req('GET', asset)
            self.assertEqual(c, 200)
            self.assertTrue(len(b) > 200)

        c, _, _ = self.req('GET', '/assets/../core/server.py')
        self.assertIn(c, (403, 404))

        host = f'127.0.0.1:{self.server.server_port}'
        c, _, _ = self.req('POST', '/free', {}, {'Origin': 'http://evil.example', 'Host': host})
        self.assertEqual(c, 403)
        c, _, _ = self.req('POST', '/free', {}, {'Origin': f'http://{host}', 'Host': host})
        self.assertEqual(c, 200)

    def test_health_and_supported_models(self):
        code, health, _ = self.req('GET', '/health')
        self.assertEqual(code, 200)
        self.assertTrue(health['ready'])
        self.assertFalse(health['loaded'])
        self.assertTrue(health['unified_memory'])
        self.assertEqual(health['models'], ['moss', 'anima'])

        base = dict(prompt='sunlit teacup on stone table', width=832, height=1216)
        self.assertEqual(self.req('POST', '/generate', dict(base, model='unknown'))[0], 400)
        self.assertEqual(self.req('POST', '/generate', dict(base, model='moss', steps=8))[0], 400)
        self.assertEqual(self.req('POST', '/generate', dict(base, height=123))[0], 400)
        self.assertEqual(self.req('POST', '/generate', dict(base, width=1216))[0], 400)

        # MOSS SFT 4-step fast
        code, png, hdrs = self.req('POST', '/generate', dict(base, model='moss', spectrum=True))
        self.assertEqual(code, 200)
        self.assertTrue(png.startswith(b'\x89PNG'))
        self.assertEqual(hdrs.get('X-Model'), 'moss')
        self.assertEqual(self.req('GET', '/health')[1]['active_model'], 'moss')

        # Anima native 28-step
        code, png, hdrs = self.req('POST', '/generate', dict(base, model='anima', steps=28))
        self.assertEqual(code, 200)
        self.assertTrue(png.startswith(b'\x89PNG'))
        self.assertEqual(hdrs.get('X-Model'), 'anima')
        self.assertEqual(self.req('GET', '/health')[1]['active_model'], 'anima')

        self.assertEqual(self.req('POST', '/free', {})[0], 200)
        self.assertFalse(self.req('GET', '/health')[1]['loaded'])

    def test_spectrum28_and_anima_modes(self):
        q_anima = dict(model='anima', prompt='test', steps=28, spectrum=False, negative_prompt='lowres')
        parsed = validate(
            q_anima,
            available_models=SUPPORTED_MODELS,
            available_encoders=SUPPORTED_ENCODERS,
            moss_lora_available=True,
        )
        self.assertEqual(parsed['cfg'], 4.0)
        self.assertEqual(self.req('POST', '/generate', q_anima)[0], 200)
        for steps in (16, 20, 28):
            self.assertEqual(self.req('POST', '/generate', {**q_anima, 'steps': steps})[0], 200)
        for bad in (dict(steps=8), dict(spectrum=True), dict(cfg=31), dict(sampler='er_sde'), dict(scheduler='karras')):
            self.assertEqual(self.req('POST', '/generate', {**q_anima, **bad})[0], 400)

        q28 = dict(model='moss', encoder='2b', steps=28, spectrum=True, spectrum_mode='safe', lora=False, prompt='test')
        for m in ('moss', 'anima'):
            for mode in ('safe', 'speed'):
                self.assertEqual(self.req('POST', '/generate', dict(q28, model=m, spectrum_mode=mode))[0], 200)
        for bad in (dict(encoder='9b'), dict(steps=25), dict(lora=True), dict(spectrum=False)):
            self.assertEqual(self.req('POST', '/generate', {**q28, **bad})[0], 400)

        # Without optional MOSS 4-step LoRA, 4-step fails cleanly while 28-step native succeeds
        self.has_lora = False
        self.assertEqual(self.req('POST', '/generate', dict(model='moss', prompt='test', steps=4, lora=True))[0], 400)
        self.assertEqual(self.req('POST', '/generate', dict(model='moss', encoder='2b', prompt='test', steps=28, lora=False, cfg=3, sampler='euler'))[0], 200)

    def test_live_progress_and_interrupt(self):
        res = []
        t = threading.Thread(target=lambda: res.append(self.req('POST', '/generate', dict(prompt='sleep'))))
        t.start()
        seen_progress = None
        for _ in range(80):
            h = self.req('GET', '/health')[1]
            if h['busy'] and h.get('progress') and h['progress'].get('step') == 2:
                seen_progress = h['progress']
                break
            time.sleep(0.025)
        self.assertIsNotNone(seen_progress)
        self.assertEqual(seen_progress['stage'], 'sampling')
        self.assertEqual(self.req('POST', '/generate', dict(prompt='another'))[0], 409)
        self.assertEqual(self.req('POST', '/free', {})[0], 409)
        self.assertEqual(self.req('POST', '/interrupt', {})[0], 200)
        t.join(5)
        self.assertEqual(res[0][0], 503)
        self.assertFalse(self.req('GET', '/health')[1]['busy'])

    def test_retryable_refusal_keeps_worker(self):
        self.assertEqual(self.req('POST', '/generate', dict(prompt='ok', encoder='2b'))[0], 200)
        worker = self.engine.proc
        self.assertEqual(self.req('POST', '/generate', dict(prompt='refuse', encoder='2b'))[0], 503)
        self.assertIs(self.engine.proc, worker)
        self.assertEqual(self.req('POST', '/generate', dict(prompt='ok2', encoder='2b'))[0], 200)
        self.assertIs(self.engine.proc, worker)

    def test_api_key_auth(self):
        self.server.api_key = 'secret-board-token'
        self.assertEqual(self.req('GET', '/')[0], 200)
        self.assertEqual(self.req('GET', '/health')[0], 401)
        self.assertEqual(self.req('POST', '/free', {})[0], 401)
        self.assertEqual(self.req('GET', '/health', headers={'X-LocalDraw-Key': 'secret-board-token'})[0], 200)
        self.assertEqual(self.req('POST', '/free', {}, {'Authorization': 'Bearer secret-board-token'})[0], 200)

    def test_tcx_kernel_sources_and_prebuilt_cubins(self):
        from tcx import build87, build_x

        for arch, key in ((87, 'quant'), (87, 'ref'), (87, 'prevbw'), (87, 'aw'), (89, 'quant'), (89, 'aw')):
            src, opts = build_x.unit(arch, key, 2048 if key != 'quant' else 0, 'fp')
            self.assertTrue(len(src) > 100)
            self.assertTrue(any(f'sm_{arch}' in o for o in opts))

        src_rot, _ = build87.source('rotate')
        self.assertIn('PAIR(256,2,2)', src_rot)
        src_bpw, _ = build87.source('bpw', 2048)
        self.assertIn('void fused(', src_bpw)

        # Precompiled SM87 & SM89 CUBINs must load directly without NVRTC
        for key, k in (('rotate', 0), ('bpw', 2048), ('ref', 0), ('ref8', 0), ('aw', 3072)):
            raw = build87.load_prebuilt(key, k)
            self.assertIsNotNone(raw, f'missing prebuilt tc87 cubin: {key} k={k}')
            self.assertTrue(raw.startswith(b'\x7fELF'))

        for arch, key, k, dt in (
            (87, 'quant', 0, 'fp'),
            (87, 'ref', 0, 'fp'),
            (87, 'aw', 3072, 'fp'),
            (89, 'quant', 0, 'fp'),
            (89, 'aw', 3072, 'bf'),
            (89, 'aw', 2048, 'fp'),
        ):
            raw = build_x.load_prebuilt(arch, key, k, dt)
            self.assertIsNotNone(raw, f'missing prebuilt tcx cubin: sm{arch} {key} {dt} {k}')
            self.assertTrue(raw.startswith(b'\x7fELF'))


if __name__ == '__main__':
    unittest.main()
