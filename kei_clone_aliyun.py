#!/usr/bin/env python3
"""《蔚蓝档案》柯伊（Kei）原声克隆 TTS — 阿里云百炼 CosyVoice v3.5。

原理：用柯伊真实游戏语音作为参考音频，在阿里云创建复刻音色（创建免费），
再用该音色朗读任意中文/日语台词。国内直连、无需显卡、无需翻墙。

准备（只需一个免费 Key）：
  1. 打开 https://bailian.console.aliyun.com/ 用支付宝/手机号登录
  2. 在「API Key 管理」创建并复制 sk- 开头的 Key
  3. 新用户有免费额度；复刻音色创建本身免费

用法：
  set DASHSCOPE_API_KEY=你的Key
  python kei_clone_aliyun.py "老师，晚上好" out.mp3
  python kei_clone_aliyun.py --lang ja "先生、お久しぶりです" jp.mp3
  python kei_clone_aliyun.py --server            # 启动本地网页服务 http://127.0.0.1:8767

参考音频：kei_ref/kei_reference_20s.wav（优先）/ kei_reference_16s.wav
仅用于个人学习娱乐，版权归《蔚蓝档案》官方与声优所有，请勿商用。
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REF_CANDIDATES = [
    os.path.join(HERE, "kei_ref", "kei_reference_20s.wav"),
    os.path.join(HERE, "kei_ref", "kei_reference_16s.wav"),
]
VOICE_CACHE = os.path.join(HERE, ".kei_voice_id")
DEFAULT_BASE = "https://dashscope.aliyuncs.com/api/v1"
TARGET_MODEL = "cosyvoice-v3.5-flash"  # 支持中/日跨语言复刻，比 v3.5-plus 更省额度
PREFIX = "kei"


def pick_ref(custom=None):
    if custom:
        return custom
    for p in REF_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def api(base_url, payload, key, timeout=120):
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            msg = json.loads(body).get("message", body)
        except Exception:
            msg = body
        raise RuntimeError(f"HTTP {e.code}：{msg}") from e


def customization(base_url, inp, key, timeout=120):
    return api(base_url + "/services/audio/tts/customization",
               {"model": "voice-enrollment", "input": inp}, key, timeout)


def data_uri(path):
    with open(path, "rb") as f:
        return "data:audio/wav;base64," + base64.b64encode(f.read()).decode("ascii")


def find_or_create_voice(base_url, key, ref_path, prefix=PREFIX, preprocess=True):
    # 先看是否已有缓存音色
    cached = ""
    if os.path.exists(VOICE_CACHE):
        cached = open(VOICE_CACHE, encoding="utf-8").read().strip()
    if cached:
        try:
            q = customization(base_url, {"action": "query_voice", "voice_id": cached}, key)
            if q.get("output", {}).get("status") == "OK":
                return cached
        except Exception:
            pass

    # 列出账号中已有 kei 前缀音色，避免重复创建
    try:
        lst = customization(base_url, {"action": "list_voice", "prefix": prefix,
                                       "page_size": 10, "page_index": 0}, key)
        for v in lst.get("output", {}).get("voice_list", []):
            if v.get("status") == "OK" and str(v.get("voice_id", "")).startswith(TARGET_MODEL):
                open(VOICE_CACHE, "w", encoding="utf-8").write(v["voice_id"])
                return v["voice_id"]
    except Exception:
        pass

    if not ref_path or not os.path.exists(ref_path):
        raise RuntimeError("找不到柯伊参考音频，请检查 kei_ref 目录")
    print("正在用柯伊真实语音创建复刻音色（创建免费，约需 10~30 秒）…", flush=True)
    inp = {
        "action": "create_voice",
        "target_model": TARGET_MODEL,
        "prefix": prefix,
        "audio": data_uri(ref_path),
        "language_hints": ["ja"],          # 参考音频为日配原声
        "max_prompt_audio_length": 20.0,
        "enable_preprocess": preprocess,   # 游戏语音带 BGM，降噪增强更贴音色
    }
    res = customization(base_url, inp, key)
    voice_id = res["output"]["voice_id"]
    for _ in range(60):
        q = customization(base_url, {"action": "query_voice", "voice_id": voice_id}, key)
        status = q.get("output", {}).get("status")
        if status == "OK":
            open(VOICE_CACHE, "w", encoding="utf-8").write(voice_id)
            print(f"音色已就绪：{voice_id}", flush=True)
            return voice_id
        if status not in ("DEPLOYING", None):
            raise RuntimeError("音色状态异常：" + str(status))
        time.sleep(1)
    raise TimeoutError("音色创建超时，请稍后重试")


def detect_lang(text):
    ja = sum(1 for c in text if "\u3040" <= c <= "\u30ff")
    return "ja" if ja > 0 else "zh"


def synthesize(base_url, key, voice_id, text, output, rate=1.0, pitch=1.0,
               instruction="", lang=None, fmt="mp3"):
    lang = lang or detect_lang(text)
    inp = {
        "text": text,
        "voice": voice_id,
        "format": fmt,
        "sample_rate": 24000,
        "rate": rate,
        "pitch": pitch,
        "language_hints": [lang],
    }
    if instruction:
        inp["instruction"] = instruction
    res = api(base_url + "/services/audio/tts/SpeechSynthesizer",
              {"model": TARGET_MODEL, "input": inp}, key, timeout=180)
    url = res.get("output", {}).get("audio", {}).get("url")
    if not url:
        raise RuntimeError("接口未返回音频地址：" + json.dumps(res, ensure_ascii=False)[:400])
    with urllib.request.urlopen(url, timeout=120) as resp:
        audio = resp.read()
    with open(output, "wb") as f:
        f.write(audio)
    return audio


def start_server(port, key, workspace, ref_path):
    html_path = os.path.join(HERE, "kei-voice-clone.html")
    base_url = (f"https://{workspace}.cn-beijing.maas.aliyuncs.com/api/v1"
                if workspace else DEFAULT_BASE)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                if os.path.exists(html_path):
                    self._send(200, open(html_path, "rb").read(), "text/html; charset=utf-8")
                else:
                    self._send(404, b"kei-voice-clone.html missing", "text/plain; charset=utf-8")
            elif self.path == "/api/status":
                self._send(200, json.dumps({
                    "ok": True, "model": TARGET_MODEL,
                    "key_from_env": bool(key), "ref": os.path.basename(ref_path or ""),
                    "voice_id_cached": os.path.exists(VOICE_CACHE),
                }).encode(), "application/json; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self):
            if self.path != "/api/tts":
                return self._send(404, b"not found", "text/plain; charset=utf-8")
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                k = (data.get("api_key") or key or "").strip()
                if not k:
                    raise RuntimeError("请先填写阿里云百炼 API Key")
                text = (data.get("text") or "").strip()
                if not text:
                    raise RuntimeError("请输入要朗读的文本")
                if len(text) > 1200:
                    raise RuntimeError("单次文本请控制在 1200 字以内")
                voice_id = data.get("voice_id") or find_or_create_voice(base_url, k, ref_path)
                audio = synthesize(
                    base_url, k, voice_id, text, os.path.join(HERE, ".last_output.mp3"),
                    rate=float(data.get("rate", 1.0)),
                    pitch=float(data.get("pitch", 1.0)),
                    instruction=(data.get("instruction") or "").strip(),
                    lang=data.get("lang") or None,
                )
                self._send(200, audio, "audio/mpeg")
            except Exception as e:
                self._send(400, json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"柯伊原声服务已启动：http://127.0.0.1:{port}/  （Ctrl+C 退出）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main():
    p = argparse.ArgumentParser(description="柯伊（蔚蓝档案）原声克隆 TTS — 阿里云百炼")
    p.add_argument("text", nargs="?", help="要合成的文本")
    p.add_argument("output", nargs="?", default="kei_clone.mp3", help="输出文件（默认 kei_clone.mp3）")
    p.add_argument("--workspace", help="百炼业务空间 ID（可省略，省略时走通用域名）")
    p.add_argument("--ref", default=None, help="参考音频路径")
    p.add_argument("--voice-id", help="已创建的音色 ID（跳过创建）")
    p.add_argument("--voice-only", action="store_true", help="只创建并保存音色 ID")
    p.add_argument("--api-key", help="DASHSCOPE_API_KEY（也可设环境变量）")
    p.add_argument("--rate", type=float, default=1.0, help="语速 0.5~2.0（默认 1.0）")
    p.add_argument("--pitch", type=float, default=1.0, help="音调 0.5~2.0（默认 1.0）")
    p.add_argument("--lang", choices=["zh", "ja"], help="目标语言（默认自动识别）")
    p.add_argument("--instruction", default="", help="情感/风格指令，如「温柔地」")
    p.add_argument("--server", nargs="?", const=8767, type=int, metavar="PORT",
                   help="启动本地网页服务（默认端口 8767）")
    args = p.parse_args()

    key = args.api_key or os.environ.get("DASHSCOPE_API_KEY", "")
    ref = pick_ref(args.ref)
    if args.server:
        start_server(args.server, key, args.workspace, ref)
        return
    if not key:
        p.error("请设置 DASHSCOPE_API_KEY 环境变量或使用 --api-key")
    base_url = (f"https://{args.workspace}.cn-beijing.maas.aliyuncs.com/api/v1"
                if args.workspace else DEFAULT_BASE)
    voice_id = args.voice_id or find_or_create_voice(base_url, key, ref)
    if args.voice_only:
        print("音色 ID：" + voice_id)
        return
    if not args.text:
        p.error("请输入要合成的文本")
    synthesize(base_url, key, voice_id, args.text, args.output,
               rate=args.rate, pitch=args.pitch, instruction=args.instruction, lang=args.lang)
    print(f"已生成：{os.path.abspath(args.output)}（{os.path.getsize(args.output)} 字节）")


if __name__ == "__main__":
    main()
