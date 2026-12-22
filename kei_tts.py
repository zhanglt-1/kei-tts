#!/usr/bin/env python3
"""柯伊（蔚蓝档案 / Blue Archive）文本转语音 — Fish Audio TTS 命令行工具。

用法：
    免费领取 API Key：https://fish.audio/app/api-keys/ （无需绑卡）
    set FISH_API_KEY=你的Key
    python kei_tts.py "老师，晚上好" out.mp3          # 默认 s3-pro-free，$0 免费
    python kei_tts.py --voice jp "先生、お久しぶりです" jp.mp3
    python kei_tts.py --server            # 启动本地服务，浏览器打开 http://127.0.0.1:8765
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API_URL = "https://api.fish.audio/v1/tts"
VOICES = {
    "zh": "97bee0f65b4f42bf8b9f1886526dc921",  # 蔚蓝档案 凯伊（中文）
    "jp": "1d8a578390dd455ab00ae0573f6aeb86",  # 天童凯伊（日语，游戏语音提取）
    "jp2": "5a43bf9a9a5544218211f98448cd8022",  # Kei（日语备选）
}

def synthesize(text, api_key, reference_id, speed=1.0, model="s3-pro-free", fmt="mp3"):
    payload = json.dumps({
        "text": text,
        "reference_id": reference_id,
        "format": fmt,
        "speed": speed,
    }).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "model": model,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read(), resp.headers.get("Content-Type", "audio/mpeg")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Fish Audio HTTP {e.code}: {body}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"网络错误: {e.reason}") from None


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Fish-Key")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_POST(self):
        if self.path != "/tts":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            key = data.get("api_key") or self.headers.get("X-Fish-Key") or os.environ.get("FISH_API_KEY", "")
            if not key:
                raise ValueError("缺少 Fish Audio API Key")
            audio, ctype = synthesize(
                data["text"], key, data.get("reference_id", VOICES["zh"]),
                float(data.get("speed", 1.0)), data.get("model", "s3-pro-free"),
            )
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)
        except Exception as e:
            msg = json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8")
            self.send_response(400)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)

    def log_message(self, fmt, *args):
        pass


def main():
    p = argparse.ArgumentParser(description="柯伊（蔚蓝档案）文本转语音")
    p.add_argument("text", nargs="?", help="要合成的文本；留空则从标准输入读取")
    p.add_argument("output", nargs="?", default="kei.mp3", help="输出 MP3 文件路径（默认 kei.mp3）")
    p.add_argument("--voice", choices=list(VOICES), default="zh", help="音色：zh=中文凯伊，jp=日语天童凯伊，jp2=日语 Kei")
    p.add_argument("--reference-id", help="直接指定 Fish Audio 模型 ID（覆盖 --voice）")
    p.add_argument("--speed", type=float, default=1.0, help="语速 0.5-2.0（默认 1.0）")
    p.add_argument("--model", default="s3-pro-free", help="生成模型（默认 s3-pro-free 免费；备选 s2.1-pro-free）")
    p.add_argument("--api-key", help="Fish Audio API Key（也可设 FISH_API_KEY 环境变量）")
    p.add_argument("--server", action="store_true", help="启动本地代理服务 http://127.0.0.1:8765")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    if args.server:
        print(f"本地服务已启动：http://127.0.0.1:{8765 if args.port==8765 else args.port}/tts （Ctrl+C 退出）")
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
        return

    key = args.api_key or os.environ.get("FISH_API_KEY", "")
    if not key:
        p.error("请设置 FISH_API_KEY 环境变量或使用 --api-key 参数")
    text = args.text if args.text is not None else sys.stdin.read().strip()
    if not text:
        p.error("请输入要合成的文本")

    ref = args.reference_id or VOICES[args.voice]
    try:
        audio, _ = synthesize(text, key, ref, args.speed, args.model)
    except RuntimeError as e:
        print("生成失败：" + str(e), file=sys.stderr)
        sys.exit(1)
    with open(args.output, "wb") as f:
        f.write(audio)
    print(f"已生成：{os.path.abspath(args.output)}（{len(audio)} 字节）")


if __name__ == "__main__":
    main()
