#!/usr/bin/env python3
"""免 Key、免注册的文本转语音本地服务（基于微软 Edge 神经语音）。

运行：python kei_edge_tts.py
然后浏览器打开：http://127.0.0.1:8766
"""
import asyncio
import json
import os
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import edge_tts

VOICES = [
    {"id": "zh-CN-XiaoxiaoNeural", "name": "晓晓（中文 · 年轻活泼）", "tag": "中文推荐"},
    {"id": "zh-CN-XiaoyiNeural", "name": "晓伊（中文 · 温柔）", "tag": "中文备选"},
    {"id": "ja-JP-NanamiNeural", "name": "Nanami（日语 · 年轻女声）", "tag": "日语"},
]

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kei · 免 Key 文本转语音（Edge 神经语音）</title>
<style>
  :root{--bg:#f6f4f8;--card:#fff;--ink:#241d2b;--muted:#746b7d;--line:#e7dfec;--accent:#9c3b7a;--accent-soft:#f9eaf3;--accent-2:#6d47b8;--ok:#2c8a5b;--err:#c0394b;--shadow:0 8px 30px rgba(60,32,70,.07)}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:"PingFang SC","Microsoft YaHei",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;line-height:1.6}
  .wrap{max-width:980px;margin:0 auto;padding:32px 20px 60px}
  header{display:flex;align-items:center;gap:16px;margin-bottom:24px}
  .avatar{width:52px;height:52px;border-radius:16px;background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;display:grid;place-items:center;font-size:22px;font-weight:700;box-shadow:0 6px 18px rgba(156,59,122,.25)}
  h1{margin:0;font-size:22px}
  .sub{color:var(--muted);font-size:13px;margin-top:2px}
  .badge{margin-left:auto;font-size:12px;color:var(--ok);background:#eef8f2;border:1px solid #cfe9da;padding:5px 12px;border-radius:999px;white-space:nowrap}
  .grid{display:grid;grid-template-columns:290px 1fr;gap:20px;align-items:start}
  @media(max-width:780px){.grid{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:var(--shadow)}
  .card h2{font-size:14px;margin:0 0 14px;color:var(--muted);font-weight:600}
  .voice{display:block;width:100%;text-align:left;border:1.5px solid var(--line);background:#fff;border-radius:12px;padding:12px 14px;margin-bottom:10px;cursor:pointer;font:inherit;color:inherit}
  .voice:hover{border-color:#d8b8cd}
  .voice.active{border-color:var(--accent);background:#fdf5fa}
  .vt{font-weight:650;font-size:14px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .tag{font-size:11px;font-weight:600;color:var(--accent);background:var(--accent-soft);padding:1px 7px;border-radius:6px}
  label{display:block;font-size:13px;font-weight:600;margin:0 0 7px}
  textarea{width:100%;min-height:170px;resize:vertical;padding:14px;border:1.5px solid var(--line);border-radius:12px;font:inherit;font-size:15px;color:var(--ink);background:#fcfbfd}
  textarea:focus{outline:none;border-color:var(--accent)}
  .chips{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px}
  .chip{font-size:12px;border:1px solid var(--line);background:#fff;color:var(--muted);padding:4px 10px;border-radius:999px;cursor:pointer;font:inherit}
  .chip:hover{border-color:var(--accent);color:var(--accent)}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}
  @media(max-width:560px){.row{grid-template-columns:1fr}}
  .slider{display:flex;align-items:center;gap:10px}
  .slider input{flex:1;accent-color:var(--accent)}
  .slider span{font-size:13px;color:var(--accent);font-weight:650;min-width:40px;text-align:right}
  .actions{display:flex;align-items:center;gap:10px;margin-top:18px;flex-wrap:wrap}
  .btn{background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;border:none;border-radius:11px;padding:12px 22px;font:inherit;font-size:15px;font-weight:650;cursor:pointer;box-shadow:0 6px 18px rgba(156,59,122,.24)}
  .btn:hover{filter:brightness(1.06)}
  .btn:disabled{opacity:.6;cursor:not-allowed}
  .btn.ghost{background:#fff;color:var(--accent);border:1.5px solid #e5c6d9;box-shadow:none;font-size:13px;padding:9px 14px}
  .counter{font-size:12px;color:var(--muted);margin-left:auto}
  .result{margin-top:18px;padding:16px;border-radius:12px;background:#f8f5fa;border:1px solid var(--line);display:none}
  .result.show{display:block}
  audio{width:100%;height:40px}
  .msg{margin-top:12px;padding:11px 13px;border-radius:10px;font-size:13px;display:none}
  .msg.show{display:block}
  .msg.err{background:#fdf0f2;color:var(--err);border:1px solid #f5d3d9}
  .msg.ok{background:#eef8f2;color:var(--ok);border:1px solid #cfe9da}
  .hint{font-size:12px;color:var(--muted);margin-top:8px}
  .foot{margin-top:20px;font-size:12px;color:var(--muted)}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="avatar">Kei</div>
    <div><h1>柯伊 · 免 Key 文本转语音</h1><div class="sub">微软 Edge 神经语音 · 免费、无需注册、可导出 MP3</div></div>
    <span class="badge">无需 API Key</span>
  </header>
  <div class="grid">
    <section class="card">
      <h2>选择声线</h2>
      <div id="voices"></div>
      <div class="hint">这是最接近柯伊的现成年轻女声，并非角色本人原声。想要真正的柯伊音色，需在 Fish Audio 网络可用时配合免费 Key 使用 <code>kei-tts.html</code> 的「柯伊原声」模式。</div>
    </section>
    <section class="card">
      <h2>输入台词</h2>
      <textarea id="text" placeholder="输入想朗读的文字…"></textarea>
      <div class="chips">
        <button class="chip" data-sample="老师，晚上好。现在这个时间，已经是凌晨一点多了，您该不会又是刚忙完手头的事才想起来找我吧？">中文 · 关心老师</button>
        <button class="chip" data-sample="怎、怎么了吗……？有什么事就说出来啊！别一直盯着我看啦……">中文 · 傲娇</button>
        <button class="chip" data-sample="先生がこの世界を見捨てないというのなら、私もどんな手を使ってでも生き残ってやるつもりですから。">日语 · 台词</button>
        <button class="chip" data-sample="な、何を見てるんですか？私の顔に何かついていますか…？">日语 · 紧张</button>
      </div>
      <div class="row">
        <div><label for="speed">语速</label><div class="slider"><input id="speed" type="range" min="0.5" max="2" step="0.05" value="1"><span id="speedVal">1.00×</span></div></div>
        <div><label for="pitch">音调</label><div class="slider"><input id="pitch" type="range" min="0.6" max="1.6" step="0.05" value="1.10"><span id="pitchVal">1.10</span></div></div>
      </div>
      <div class="actions">
        <button class="btn" id="go">生成语音</button>
        <button class="btn ghost" id="download" style="display:none">下载 MP3</button>
        <span class="counter" id="counter">0 字</span>
      </div>
      <div class="msg" id="msg"></div>
      <div class="result" id="result"><audio id="player" controls></audio></div>
    </section>
  </div>
  <div class="foot">完全免费，请求发往本机 <code>127.0.0.1:8766</code>，由本地服务调用微软语音生成 MP3；关闭本服务后网页即不可用。</div>
</div>
<script>
const VOICES = __VOICES__;
let selected = VOICES[0].id, audioUrl = null;
const $ = id => document.getElementById(id);
function showMsg(t,c){ const e=$("msg"); e.textContent=t; e.className="msg show "+c; }
$("voices").innerHTML = VOICES.map(v=>`
  <button class="voice ${v.id===selected?'active':''}" data-id="${v.id}">
    <div class="vt">${v.name}<span class="tag">${v.tag}</span></div>
  </button>`).join("");
document.querySelectorAll("#voices .voice").forEach(el=>el.onclick=()=>{selected=el.dataset.id;
  document.querySelectorAll("#voices .voice").forEach(x=>x.classList.toggle("active",x.dataset.id===selected));});
$("speed").oninput=e=>$("speedVal").textContent=Number(e.target.value).toFixed(2)+"×";
$("pitch").oninput=e=>$("pitchVal").textContent=Number(e.target.value).toFixed(2);
$("text").oninput=e=>$("counter").textContent=e.target.value.length+" 字";
document.querySelectorAll(".chip").forEach(b=>b.onclick=()=>{$("text").value=b.dataset.sample;$("text").dispatchEvent(new Event("input"));});
$("go").onclick=async()=>{
  const text=$("text").value.trim();
  if(!text) return showMsg("请先输入文字。","err");
  $("go").disabled=true; $("go").textContent="生成中…"; $("msg").className="msg";
  try{
    const resp=await fetch("/tts",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({text,voice:selected,speed:Number($("speed").value),pitch:Number($("pitch").value)})});
    if(!resp.ok){ let d=""; try{d=(await resp.json()).error;}catch(_){d=await resp.text();} throw new Error(d||"生成失败"); }
    const blob=await resp.blob();
    if(audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl=URL.createObjectURL(blob);
    $("player").src=audioUrl; $("result").classList.add("show"); $("download").style.display="inline-block";
    showMsg("生成成功，可试听或下载 MP3。","ok");
  }catch(e){ showMsg("生成失败："+e.message,"err"); }
  finally{ $("go").disabled=false; $("go").textContent="生成语音"; }
};
$("download").onclick=()=>{ if(!audioUrl)return; const a=document.createElement("a"); a.href=audioUrl;
  a.download="kei_"+new Date().toISOString().replace(/[:.]/g,"-").slice(0,19)+".mp3"; a.click(); };
</script>
</body>
</html>""".replace("__VOICES__", json.dumps(VOICES, ensure_ascii=False))


def synth(text, voice, speed, pitch):
    rate = f"{int(round((speed - 1) * 100)):+d}%"
    pitch_hz = f"{int(round((pitch - 1) * 40)):+d}Hz"
    return edge_tts.Communicate(text, voice, rate=rate, pitch=pitch_hz).stream()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/tts":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            text = data.get("text", "").strip()
            voice = data.get("voice", VOICES[0]["id"])
            speed = float(data.get("speed", 1.0))
            pitch = float(data.get("pitch", 1.0))
            if not text:
                raise ValueError("文本不能为空")
            if len(text) > 5000:
                raise ValueError("单次最多 5000 字，请分段生成")
            chunks = []
            async def collect():
                async for chunk in synth(text, voice, speed, pitch):
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
            asyncio.run(collect())
            audio = b"".join(chunks)
            if not audio:
                raise RuntimeError("未收到音频数据，请检查网络")
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)
        except Exception as e:
            msg = json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)

    def log_message(self, fmt, *args):
        pass


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    port = int(args[0]) if args else 8766
    url = f"http://127.0.0.1:{port}/"
    print(f"网页已就绪：{url}  （Ctrl+C 关闭）")
    if "--no-browser" not in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
