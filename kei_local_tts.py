#!/usr/bin/env python3
"""完全本地、免 Key、免联网的柯伊音色零样本克隆 TTS。

模型：pocket-tts int8 ONNX（224MB，纯 CPU，CC BY-NC 4.0 非商用）
参考音频：kei_ref/ 下多组柯伊真实游戏语音（8s 精炼 / 12~18s 完整 / 5s 默认）

用法：
  python kei_local_tts.py "老师，晚上好" out.wav
  python kei_local_tts.py --ref kei_ref/kei_ref_gentle_8s.wav "老师，晚上好" out.wav
  python kei_local_tts.py --server          # 本地网页 http://127.0.0.1:8768/

说明：模型支持中文/英文文本（中文按拼音建模），日语假名不在词表内。
      合成完全在本机完成，不上传任何文本或音频，无需 API Key。
      仅供个人学习娱乐，请勿商用。
"""
import argparse
import json
import os
import re
import sys
import threading
import time

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_DIR = os.path.join(HERE, "kei_local")
sys.path.insert(0, LOCAL_DIR)

from demo import PinyinTokenizer, load_reference, resolve  # noqa: E402
from step_runtime import StepRuntime  # noqa: E402

DEFAULT_REF = os.path.join(HERE, "kei_ref", "kei_reference_5s.wav")
REF_DIR = os.path.join(HERE, "kei_ref")
SR = 24000
_DIGITS = "零一二三四五六七八九"

# 网页可选项（相对 HERE 的路径 -> 显示名）
REF_OPTIONS = {
    "kei_ref/kei_ref_mix_8s.wav": "综合均衡 · 8 秒（推荐）",
    "kei_ref/kei_ref_gentle_8s.wav": "温柔日常 · 8 秒",
    "kei_ref/kei_ref_lively_8s.wav": "傲娇活泼 · 8 秒",
    "kei_ref/kei_ref_calm_8s.wav": "冷静沉稳 · 8 秒",
    "kei_ref/kei_reference_5s.wav": "原声精选 · 5 秒（最快）",
    "kei_ref/kei_ref_gentle_15s.wav": "温柔日常 · 15 秒",
    "kei_ref/kei_ref_lively_12s.wav": "傲娇活泼 · 12 秒",
    "kei_ref/kei_ref_calm_16s.wav": "冷静沉稳 · 16 秒",
    "kei_ref/kei_ref_mix_18s.wav": "综合均衡 · 18 秒",
    "kei_ref/kei_reference_16s.wav": "原声精选 · 16 秒",
    "kei_ref/kei_reference_20s.wav": "原声精选 · 20 秒",
}
COMPARE_REFS = [
    "kei_ref/kei_ref_gentle_8s.wav",
    "kei_ref/kei_ref_lively_8s.wav",
    "kei_ref/kei_ref_calm_8s.wav",
]

# 对比生成结果缓存（仅内存，最多保留 30 条）
_RESULTS = {}

# 润色滤波器（24kHz）
_HP = butter(2, 65, btype="highpass", fs=SR, output="sos")
_PRES = butter(2, [2600, 6200], btype="bandpass", fs=SR, output="sos")
_SIB = butter(2, 6200, btype="highpass", fs=SR, output="sos")
_LP = butter(2, 8500, btype="lowpass", fs=SR, output="sos")


def num_to_zh(nStr):
    if len(nStr) == 1:
        return _DIGITS[int(nStr)]
    if len(nStr) <= 4:
        out, zero = "", False
        units = ["", "十", "百", "千"]
        for i, ch in enumerate(nStr):
            d = int(ch)
            pos = len(nStr) - 1 - i
            if d == 0:
                zero = True
            else:
                if zero and out:
                    out += "零"
                zero = False
                out += ("" if (d == 1 and pos == 3) else _DIGITS[d]) + units[pos]
        return out
    return "".join(_DIGITS[int(c)] for c in nStr)


def normalize_text(text):
    text = re.sub(r"\d+", lambda m: num_to_zh(m.group()), text)
    return text.strip()


def split_sentences(text, max_len=55):
    parts = re.split(r"(?<=[。！？；.!?\n])", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        while len(p) > max_len:
            cut = max_len
            for sep in ["，", ",", "、", " "]:
                i = p.rfind(sep, 0, max_len)
                if i > max_len // 2:
                    cut = i + 1
                    break
            out.append(p[:cut])
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def enhance(audio, mode="natural"):
    """轻柔后处理，改善小模型的干涩与电子感；mode=off 时原样返回。"""
    a = np.asarray(audio, dtype=np.float32)
    if mode == "off" or len(a) < SR // 5:
        return a
    a = a - float(np.mean(a))
    a = sosfiltfilt(_HP, a).astype(np.float32)          # 去低频隆隆
    a = sosfilt(_LP, a).astype(np.float32)              # 柔化刺耳极高频

    if mode == "natural":
        # 轻微提亮中高频，让年轻女声更通透
        a = a + 0.10 * sosfiltfilt(_PRES, a).astype(np.float32)
        # 动态去齿音：高频分量超过阈值时局部压低
        hi = sosfilt(_SIB, a).astype(np.float32)
        env = np.abs(hi)
        k = 480  # 20ms 平滑窗口
        if len(a) > k:
            smooth = np.convolve(env, np.ones(k, dtype=np.float32) / k, mode="same")
            gain = np.clip(1.0 - np.maximum(0.0, smooth - 0.012) * 22.0, 0.45, 1.0)
            a = a - hi * (1.0 - gain)
        # 极短早期反射，消除纯干声的机械感
        wet = np.zeros_like(a)
        for ms, g in [(14, 0.045), (29, 0.030), (47, 0.018)]:
            d = int(ms * SR / 1000)
            wet[d:] += a[:-d] * g
        a = a + wet
    elif mode == "warm":
        a = a + 0.06 * sosfiltfilt(_PRES, a).astype(np.float32)
        wet = np.zeros_like(a)
        for ms, g in [(22, 0.075), (48, 0.055), (83, 0.035)]:
            d = int(ms * SR / 1000)
            wet[d:] += a[:-d] * g
        a = a + wet

    # 响度对齐到柯伊游戏语音水平（RMS≈0.13，峰值不超过 0.78）
    rms = float(np.sqrt(np.mean(a ** 2)))
    peak = float(np.max(np.abs(a)))
    gain = min(0.13 / max(rms, 1e-6), 0.78 / max(peak, 1e-6), 2.0)
    a = a * gain
    if float(np.max(np.abs(a))) > 0.92:
        a = np.tanh(a / 0.95) * 0.95
    return a.astype(np.float32)


class KeiLocalTTS:
    def __init__(self, threads=6, ref_path=DEFAULT_REF):
        self.tok = PinyinTokenizer(resolve("tokens.txt"), resolve("chn_jpn_yue_eng_ko_spectok.bpe.model"))
        self.rt = StepRuntime(resolve("step_onnx_int8"), intra_op_num_threads=threads)
        self.ref = load_reference(ref_path)
        self.cfg = self.rt.config

    def set_ref(self, path):
        self.ref = load_reference(path)

    def synth_one(self, text, temp=0.0, seed=0):
        text = normalize_text(text)
        ids = self.tok.text_to_ids(text)
        if not ids:
            return np.zeros(0, dtype=np.float32)
        max_frames = int(np.ceil(
            (len(ids) / self.cfg.tokens_per_second_estimate + self.cfg.gen_seconds_padding)
            * self.cfg.frame_rate
        ))
        gen = self.rt.stream(ids, self.ref, temp=temp, max_frames=max_frames, seed=seed)
        frames = list(gen)
        return np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)

    def synth(self, text, temp=0.0, seed=0, mode="natural"):
        sents = split_sentences(text)
        gap = np.zeros(int(0.16 * SR), dtype=np.float32)
        chunks = [a for s in sents for a in (self.synth_one(s, temp, seed), gap) if len(a)]
        return enhance(np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32), mode)


def wav_bytes(audio):
    import io
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def resolve_ref(rel):
    """把网页传来的相对路径安全解析到工作目录内，避免 ../ 越界。"""
    if os.path.isabs(rel):
        raise RuntimeError("参考音频请使用相对路径，例如 kei_ref/kei_ref_mix_8s.wav")
    path = os.path.normpath(os.path.join(HERE, rel.replace("\\", "/")))
    root = os.path.normcase(os.path.abspath(HERE))
    if not os.path.normcase(os.path.abspath(path)).startswith(root + os.sep):
        raise RuntimeError("参考音频路径超出工作目录：" + rel)
    if not os.path.isfile(path):
        raise RuntimeError("找不到参考音频：" + rel)
    return path


def start_server(port, engine):
    html_path = os.path.join(HERE, "kei-local-clone.html")
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            # 允许直接双击本地 HTML（file://, Origin: null）访问本服务
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._send(204, b"", "text/plain; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                if os.path.exists(html_path):
                    self._send(200, open(html_path, "rb").read(), "text/html; charset=utf-8")
                else:
                    self._send(404, b"html missing", "text/plain; charset=utf-8")
            elif self.path == "/api/status":
                self._send(200, json.dumps({
                    "ok": True, "model": "pocket-tts-int8", "local": True,
                    "refs": REF_OPTIONS, "compare": COMPARE_REFS,
                }, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            elif self.path.startswith("/api/ref?"):
                try:
                    from urllib.parse import urlparse, parse_qs
                    q = parse_qs(urlparse(self.path).query)
                    rel = (q.get("file") or [""])[0]
                    path = resolve_ref(rel)
                    with open(path, "rb") as f:
                        self._send(200, f.read(), "audio/wav")
                except Exception as e:
                    self._send(400, json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
                               "application/json; charset=utf-8")
            elif self.path.startswith("/api/result?"):
                from urllib.parse import urlparse, parse_qs
                q = parse_qs(urlparse(self.path).query)
                rid = (q.get("id") or [""])[0]
                blob = _RESULTS.get(rid)
                if blob is None:
                    self._send(404, b"result expired", "text/plain; charset=utf-8")
                else:
                    self._send(200, blob, "audio/wav")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")

        def _tts_one(self, text, temp, ref, mode):
            with lock:
                if ref:
                    engine.set_ref(resolve_ref(ref))
                try:
                    return engine.synth(text, temp=temp, mode=mode)
                finally:
                    if ref:
                        engine.set_ref(DEFAULT_REF)

        def do_POST(self):
            if self.path != "/api/tts":
                return self._send(404, b"not found", "text/plain; charset=utf-8")
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                text = (data.get("text") or "").strip()
                if not text:
                    raise RuntimeError("请输入要朗读的文本")
                if len(text) > 1500:
                    raise RuntimeError("单次文本请控制在 1500 字以内")
                t0 = time.perf_counter()
                temp = float(data.get("temp", 0.1))
                mode = data.get("mode", "natural")
                ref = data.get("ref")
                compare = data.get("compare")
                if compare:
                    out = []
                    for i, r in enumerate(COMPARE_REFS):
                        a = self._tts_one(text, temp, r, mode)
                        if len(a) == 0:
                            raise RuntimeError("文本中没有可合成的内容（目前仅支持中文/英文）")
                        rid = f"c{int(time.time())}_{i}"
                        _RESULTS[rid] = wav_bytes(a)
                        if len(_RESULTS) > 30:
                            for k in list(_RESULTS)[:len(_RESULTS) - 30]:
                                _RESULTS.pop(k, None)
                        out.append({"ref": r, "label": REF_OPTIONS.get(r, r),
                                    "url": "/api/result?id=" + rid})
                    self._send(200, json.dumps({"items": out}, ensure_ascii=False).encode("utf-8"),
                               "application/json; charset=utf-8")
                    print(f"[COMPARE] {len(text)}字 x{len(COMPARE_REFS)}, {time.perf_counter()-t0:.2f}s", flush=True)
                    return
                audio = self._tts_one(text, temp, ref, mode)
                if len(audio) == 0:
                    raise RuntimeError("文本中没有可合成的内容（目前仅支持中文/英文）")
                print(f"[TTS] {len(text)}字 ref={ref or 'default'} mode={mode} -> "
                      f"{len(audio)/SR:.2f}s, 耗时 {time.perf_counter()-t0:.2f}s", flush=True)
                self._send(200, wav_bytes(audio), "audio/wav")
            except Exception as e:
                self._send(400, json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"柯伊本地克隆服务已启动：http://127.0.0.1:{port}/  （完全离线，Ctrl+C 退出）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main():
    p = argparse.ArgumentParser(description="柯伊音色完全本地克隆 TTS（免 Key / 离线）")
    p.add_argument("text", nargs="?", help="要合成的文本（中文/英文）")
    p.add_argument("output", nargs="?", default="kei_local_out.wav", help="输出 WAV")
    p.add_argument("--ref", default=DEFAULT_REF, help="参考音频路径（建议 5~8 秒）")
    p.add_argument("--threads", type=int, default=6, help="CPU 线程数（默认 6）")
    p.add_argument("--temp", type=float, default=0.1, help="采样温度（0=最稳定，0.1~0.2 更自然）")
    p.add_argument("--mode", choices=["natural", "warm", "off"], default="natural", help="音质润色档位")
    p.add_argument("--server", nargs="?", const=8768, type=int, metavar="PORT",
                   help="启动本地网页服务（默认 8768）")
    args = p.parse_args()

    t0 = time.perf_counter()
    engine = KeiLocalTTS(threads=args.threads, ref_path=args.ref)
    print(f"模型加载完成：{time.perf_counter()-t0:.2f}s", flush=True)
    if args.server:
        start_server(args.server, engine)
        return
    if not args.text:
        p.error("请输入要合成的文本，或使用 --server")
    t1 = time.perf_counter()
    audio = engine.synth(args.text, temp=args.temp, mode=args.mode)
    sf.write(args.output, audio, SR)
    dur = len(audio) / SR
    print(f"已生成：{os.path.abspath(args.output)}（{dur:.2f}s，耗时 {time.perf_counter()-t1:.2f}s）")


if __name__ == "__main__":
    main()
