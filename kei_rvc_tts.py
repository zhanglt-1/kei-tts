#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""柯伊（Kei）原声 RVC 变声 TTS：高质量载体语音 + 柯伊专属 RVC 声线模型，纯 CPU。

用法：
    python kei_rvc_tts.py "老师，晚上好" out.wav
    python kei_rvc_tts.py --server          # 启动本地网页服务 http://127.0.0.1:8769
"""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
RVC = os.path.join(HERE, "kei_rvc")
sys.path.insert(0, RVC)
torch.set_num_threads(5)

CKPT = os.path.join(RVC, "kei_best.pth")
HUBERT_DIR = os.path.join(RVC, "rvc_base", "hubert", "hubert_base")
RMVPE_PATH = os.path.join(RVC, "rvc_base", "rmvpe", "rmvpe.pt")
INDEX_CACHE = os.path.join(RVC, "kei_index.npz")
NEUTRAL_REF = os.path.join(RVC, "neutral_ref.wav")
CACHE_DIR = os.path.join(RVC, "carrier_cache")
REF_DIR = os.path.join(HERE, "kei_ref", "all")
os.makedirs(CACHE_DIR, exist_ok=True)

SR_IN = 16000
SR_OUT = 24000
WINDOW = 160
PAD_SEC = 0.10
F0_MIN, F0_MAX = 50.0, 1100.0
F0_MEL_MIN = 1127.0 * np.log(1 + F0_MIN / 700.0)
F0_MEL_MAX = 1127.0 * np.log(1 + F0_MAX / 700.0)

CARRIERS = {
    "zh": [
        ("zh-CN-XiaoxiaoNeural", "晓晓（自然女声）"),
        ("zh-CN-XiaoyiNeural", "晓伊（甜美少女）"),
        ("zh-CN-liaoning-XiaobeiNeural", "晓北（活泼）"),
    ],
    "ja": [
        ("ja-JP-NanamiNeural", "Nanami（温柔女声）"),
        ("ja-JP-AoiNeural", "Aoi（清亮女声）"),
    ],
}
# 实测 100 段柯伊真实游戏语音：F0 中位数 264.5Hz（平静对话 240~300Hz，激动时 400~600Hz）
# 各载体语音实测基频，按目标 270Hz 换算移调半音数，避免把声音拔高成尖细的卡通音
TARGET_F0 = 270.0
CARRIER_F0 = {
    "zh-CN-XiaoxiaoNeural": 286.0,
    "zh-CN-XiaoyiNeural": 330.0,
    "zh-CN-liaoning-XiaobeiNeural": 235.0,
    "ja-JP-NanamiNeural": 271.0,
    "ja-JP-AoiNeural": 260.0,
    "local": 258.0,
}
VOICE_F0_KEY = {k: int(round(12.0 * math.log2(TARGET_F0 / v))) for k, v in CARRIER_F0.items()}

_bh, _ah = signal.butter(N=5, Wn=48, btype="high", fs=SR_IN)


def brighten(y, sr, peak_db=3.0, shelf_db=2.0):
    """补偿 RVC 输出在 1~3kHz 中高频与 8kHz 以上空气感的缺失，贴近柯伊清亮原声。"""
    sos_hp = signal.butter(2, 85, btype="high", fs=sr, output="sos")
    y = signal.sosfilt(sos_hp, y)
    w0 = 2 * np.pi * 2000.0 / sr
    A = 10 ** (peak_db / 20)
    alpha = np.sin(w0) / (2 * 1.0)
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    y = signal.lfilter(b / a[0], a / a[0], y)
    w0 = 2 * np.pi * 6000.0 / sr
    A = 10 ** (shelf_db / 20)
    alpha = np.sin(w0) / 2 * np.sqrt((A + 1 / A) * (1 / 1.0 - 1) + 2)
    b = np.array([A * ((A + 1) + (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha),
                  -2 * A * ((A - 1) + (A + 1) * np.cos(w0)),
                  A * ((A + 1) + (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha)])
    a = np.array([(A + 1) - (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha,
                  2 * ((A - 1) - (A + 1) * np.cos(w0)),
                  (A + 1) - (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha])
    return signal.lfilter(b / a[0], a / a[0], y).astype(np.float32)


def resample(a, src, dst):
    if src == dst:
        return a.astype(np.float32)
    g = math.gcd(src, dst)
    return signal.resample_poly(a, dst // g, src // g).astype(np.float32)


def edge_synth(text, voice, rate="+0%", pitch="+0Hz"):
    key = hashlib.sha1((text + "|" + voice + "|" + rate + "|" + pitch).encode("utf-8")).hexdigest()
    cache = os.path.join(CACHE_DIR, key + ".wav")
    if os.path.isfile(cache):
        a, sr = sf.read(cache, dtype="float32")
        if sr == SR_IN and len(a) > 0:
            return a
    import edge_tts

    async def run():
        out = bytearray()
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                out += chunk["data"]
        return bytes(out)

    last_err = None
    for _ in range(2):
        try:
            mp3 = asyncio.run(asyncio.wait_for(run(), timeout=12))
            if len(mp3) > 500:
                break
            last_err = RuntimeError("载体语音为空")
        except Exception as e:
            last_err = e
    else:
        raise last_err or RuntimeError("载体语音生成失败")
    a, sr = sf.read(io.BytesIO(mp3), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    a = resample(a, sr, SR_IN)
    try:
        sf.write(cache, a, SR_IN, subtype="PCM_16")
    except Exception:
        pass
    return a


_local_carrier = None


def local_carrier(text):
    """微软服务不可用时，用本机 pocket-tts + 中性参考生成载体语音（完全离线）。"""
    global _local_carrier
    if _local_carrier is None:
        sys.path.insert(0, HERE)
        from kei_local_tts import KeiLocalTTS
        _local_carrier = KeiLocalTTS(ref_path=NEUTRAL_REF)
    a = _local_carrier.synth(text)
    return resample(a, 24000, SR_IN)


def split_text(text, max_len=55):
    parts = re.split(r"(?<=[。！？!?；;\n])", text.strip())
    out, buf = [], ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(buf) + len(p) > max_len and buf:
            out.append(buf)
            buf = p
        else:
            buf += p
    if buf:
        out.append(buf)
    return out or [text.strip()]


class KeiRVCEngine:
    def __init__(self, index_rate=0.35):
        from infer.module.models import SynthesizerTrnMs768NSFsid
        from infer.rmvpe import RMVPE
        from transformers import HubertModel
        import torch.nn as nn

        class HubertModelWithFinalProj(HubertModel):
            def __init__(self, config):
                super().__init__(config)
                self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

        t = time.time()
        cpt = torch.load(CKPT, map_location="cpu", weights_only=False)
        cfg = list(cpt["config"])
        cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]
        self.tgt_sr = int(cfg[-1])
        self.sid = 0
        self.net_g = SynthesizerTrnMs768NSFsid(*cfg, is_half=False)
        ret = self.net_g.load_state_dict(cpt["weight"], strict=False)
        bad = [k for k in ret.missing_keys if not k.startswith("enc_q.")]
        if bad or ret.unexpected_keys:
            raise RuntimeError(f"生成器权重不匹配: missing={bad[:3]} unexpected={ret.unexpected_keys[:3]}")
        del self.net_g.enc_q
        self.net_g.eval()

        self.hubert = HubertModelWithFinalProj.from_pretrained(
            HUBERT_DIR, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        self.rmvpe = RMVPE(RMVPE_PATH, is_half=False, device="cpu")

        self.index_vectors = None
        self.index_rate = float(index_rate)
        if os.path.exists(INDEX_CACHE):
            z = np.load(INDEX_CACHE)
            self.index_vectors = z["vec"]
        print(f"[RVC] 模型加载完成 {time.time()-t:.1f}s, tgt_sr={self.tgt_sr}, index={self.index_vectors is not None}", flush=True)

    def build_index(self):
        """用柯伊真实游戏语音的 HuBERT 特征建立检索库（把音色往本人拉）。"""
        if not os.path.isdir(REF_DIR):
            return 0
        files = sorted(f for f in os.listdir(REF_DIR) if f.endswith(".wav"))
        vecs = []
        with torch.no_grad():
            for name in files:
                try:
                    a, sr = sf.read(os.path.join(REF_DIR, name), dtype="float32")
                except Exception:
                    continue
                if a.ndim > 1:
                    a = a.mean(axis=1)
                a = resample(a, sr, SR_IN)
                if len(a) < SR_IN // 2:
                    continue
                a = signal.filtfilt(_bh, _ah, a).astype(np.float32)
                x = torch.from_numpy(a).unsqueeze(0)
                f = self.hubert(input_values=x, output_hidden_states=False).last_hidden_state[0].numpy()
                vecs.append(f.astype(np.float32))
        if not vecs:
            return 0
        v = np.concatenate(vecs, axis=0)
        np.savez_compressed(INDEX_CACHE, vec=v)
        self.index_vectors = v
        print(f"[RVC] 检索库建立: {len(v)} 帧 from {len(vecs)} 段", flush=True)
        return len(v)

    def _retrieve(self, feats, rate):
        if self.index_vectors is None or rate <= 0:
            return feats
        lib = self.index_vectors
        # 余弦相似度检索（归一化后点积），取 top-8 加权融合
        q = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6)
        l = lib / (np.linalg.norm(lib, axis=1, keepdims=True) + 1e-6)
        # 分块避免大内存
        out = np.empty_like(feats)
        for s in range(0, len(q), 256):
            qb = q[s : s + 256]
            sim = qb @ l.T
            idx = np.argpartition(-sim, kth=min(7, len(l) - 1), axis=1)[:, :8]
            top = np.take_along_axis(sim, idx, axis=1)
            w = np.exp((top - top.max(axis=1, keepdims=True)) * 12.0)
            w /= w.sum(axis=1, keepdims=True)
            out[s : s + 256] = np.einsum("ij,ijk->ik", w, lib[idx])
        return (feats * (1 - rate) + out * rate).astype(np.float32)

    def convert(self, wav16k, f0_up_key=0, index_rate=None, protect=0.5):
        rate = self.index_rate if index_rate is None else float(index_rate)
        a = signal.filtfilt(_bh, _ah, wav16k).astype(np.float32)
        pad = int(PAD_SEC * SR_IN)
        a_pad = np.pad(a, (pad, pad), mode="reflect")
        t_pad_tgt = int(PAD_SEC * self.tgt_sr)

        # F0
        f0 = self.rmvpe.infer_from_audio(a_pad, thred=0.03)
        uv = f0 == 0
        if np.any(~uv) and np.any(uv):
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        f0 = f0 * (2.0 ** (f0_up_key / 12.0))
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - F0_MEL_MIN) * 254.0 / (F0_MEL_MAX - F0_MEL_MIN) + 1.0
        f0_mel[f0_mel <= 1] = 1.0
        f0_mel[f0_mel > 255] = 255.0
        pitch = np.rint(f0_mel).astype(np.int32)

        # HuBERT 特征
        with torch.no_grad():
            feats = self.hubert(input_values=torch.from_numpy(a_pad).unsqueeze(0)).last_hidden_state
        f = feats[0].numpy().astype(np.float32)
        f = self._retrieve(f, rate)
        if protect < 0.5:
            f_orig = feats[0].numpy().astype(np.float32)
        feats = F.interpolate(torch.from_numpy(f).permute(1, 0).unsqueeze(0), scale_factor=2).permute(0, 2, 1)
        p_len = min(a_pad.shape[0] // WINDOW, feats.shape[1])
        feats = feats[:, :p_len]
        pitch_t = torch.from_numpy(pitch[:p_len]).unsqueeze(0).long()
        pitchf_t = torch.from_numpy(f0[:p_len]).unsqueeze(0).float()
        if protect < 0.5:
            ff = pitchf_t.clone()
            ff[pitchf_t > 0] = 1.0
            ff[pitchf_t < 1] = protect
            fo = F.interpolate(torch.from_numpy(f_orig).permute(1, 0).unsqueeze(0), scale_factor=2).permute(0, 2, 1)[:, :p_len]
            feats = feats * ff.unsqueeze(-1) + fo * (1 - ff.unsqueeze(-1))

        with torch.no_grad():
            out = self.net_g.infer(feats, torch.tensor([p_len]).long(), pitch_t, pitchf_t, torch.LongTensor([self.sid]))[0][0, 0]
        y = out.data.cpu().float().numpy()
        if len(y) > 2 * t_pad_tgt:
            y = y[t_pad_tgt:-t_pad_tgt]
        # 响度匹配载体
        rms_src = float(np.sqrt(np.mean(wav16k ** 2)) + 1e-6)
        rms_out = float(np.sqrt(np.mean(y ** 2)) + 1e-6)
        y = y * min(3.0, max(0.3, rms_src / rms_out))
        y = resample(y, self.tgt_sr, SR_OUT)
        return brighten(y, SR_OUT)

    def synth(self, text, voice=None, rate="+0%", pitch="+0Hz", f0_up_key=None, index_rate=None, protect=0.5):
        parts = split_text(text)
        if not voice:
            voice = "ja-JP-NanamiNeural" if any("\u3040" <= c <= "\u30ff" for c in text) else "zh-CN-XiaoxiaoNeural"
        default_key = VOICE_F0_KEY.get(voice, 0)
        chunks = []
        for p in parts:
            used = voice
            try:
                carrier = edge_synth(p, voice, rate, pitch)
            except Exception:
                try:
                    alt = "zh-CN-XiaoxiaoNeural" if voice.startswith("zh") else "ja-JP-NanamiNeural"
                    carrier = edge_synth(p, alt, rate, pitch)
                    used = alt
                except Exception:
                    carrier = local_carrier(p)
                    used = "local"
            if len(carrier) == 0:
                continue
            # 无论走哪个载体，都按该载体实测基频对齐到柯伊真实音域（270Hz）
            key = VOICE_F0_KEY.get(used, 0) if f0_up_key is None else f0_up_key + (VOICE_F0_KEY.get(used, 0) - default_key)
            chunks.append(self.convert(carrier, f0_up_key=key, index_rate=index_rate, protect=protect))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        gap = np.zeros(int(0.06 * SR_OUT), dtype=np.float32)
        out = np.concatenate([x for i, c in enumerate(chunks) for x in ((gap if i else np.zeros(0, dtype=np.float32)), c)])
        peak = float(np.max(np.abs(out)))
        if peak > 0.95:
            out = out * (0.95 / peak)
        return out.astype(np.float32)


def wav_bytes(a, sr=SR_OUT):
    buf = io.BytesIO()
    sf.write(buf, a, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def start_server(port, engine):
    html_path = os.path.join(HERE, "kei-rvc.html")

    class Handler(BaseHTTPRequestHandler):
        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, open(html_path, "rb").read(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._send(200, json.dumps({
                    "ok": True, "sr": engine.tgt_sr,
                    "index": engine.index_vectors is not None,
                    "index_frames": 0 if engine.index_vectors is None else len(engine.index_vectors),
                    "carriers": CARRIERS,
                }, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            else:
                self._send(404, b"Not Found", "text/plain")

        def do_POST(self):
            if self.path != "/api/tts":
                return self._send(404, b"Not Found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                d = json.loads(self.rfile.read(n).decode("utf-8"))
                text = str(d.get("text", "")).strip()
                if not text:
                    return self._send(400, json.dumps({"error": "请输入台词"}, ensure_ascii=False).encode(), "application/json; charset=utf-8")
                t0 = time.perf_counter()
                a = engine.synth(
                    text,
                    voice=d.get("voice") or None,
                    rate=d.get("rate", "+0%"),
                    pitch=d.get("pitch", "+0Hz"),
                    f0_up_key=None if d.get("f0_up_key") in (None, "") else float(d["f0_up_key"]),
                    index_rate=d.get("index_rate", None),
                    protect=float(d.get("protect", 0.5)),
                )
                print(f"[TTS] {len(text)}字 -> {len(a)/SR_OUT:.2f}s, {time.perf_counter()-t0:.2f}s", flush=True)
                self._send(200, wav_bytes(a), "audio/wav")
            except Exception as e:
                print("[ERR]", repr(e), flush=True)
                self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[RVC] 服务已启动: http://127.0.0.1:{port}/", flush=True)
    srv.serve_forever()


def main():
    p = argparse.ArgumentParser(description="柯伊原声 RVC 变声 TTS（纯本地 CPU）")
    p.add_argument("text", nargs="?", help="要合成的文字")
    p.add_argument("out", nargs="?", help="输出 WAV 路径")
    p.add_argument("--voice", default="", help="载体语音 ShortName")
    p.add_argument("--rate", default="+0%", help="语速，如 +10%% / -10%%")
    p.add_argument("--pitch", default="+0Hz", help="载体音高")
    p.add_argument("--f0-up", type=float, default=None, help="变声移调（半音，默认按载体自动对齐柯伊音域）")
    p.add_argument("--index-rate", type=float, default=0.35, help="特征检索强度 0~1")
    p.add_argument("--build-index", action="store_true", help="用柯伊游戏语音重建检索库")
    p.add_argument("--server", action="store_true", help="启动本地网页服务")
    p.add_argument("--port", type=int, default=8769)
    args = p.parse_args()

    engine = KeiRVCEngine(index_rate=args.index_rate)
    if args.build_index:
        engine.build_index()
    if args.server:
        start_server(args.port, engine)
        return
    if not args.text:
        p.print_help()
        return
    a = engine.synth(args.text, voice=args.voice or None, rate=args.rate,
                     pitch=args.pitch, f0_up_key=args.f0_up, index_rate=args.index_rate)
    out = args.out or os.path.join(HERE, "kei_rvc_out.wav")
    sf.write(out, a, SR_OUT, subtype="PCM_16")
    print(f"完成: {out} ({len(a)/SR_OUT:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
