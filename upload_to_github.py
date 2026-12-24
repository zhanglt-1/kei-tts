#!/usr/bin/env python3
"""通过 GitHub REST Contents API 把柯伊 TTS 代码与网页上传到指定仓库。

仅上传源代码与 HTML（约 100KB），不上传模型权重（224MB）与柯伊游戏语音素材（54MB，
涉及版权与 GitHub 单文件 100MB 限制）。

用法：
    set GITHUB_TOKEN=ghp_xxx
    python upload_to_github.py --owner 你的用户名 --repo kei-tts
    python upload_to_github.py --owner 你的用户名 --repo kei-tts --private
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

API = "https://api.github.com"
HERE = os.path.dirname(os.path.abspath(__file__))

# "本地文件:仓库路径"；kei-tts.html 同时作为 Pages 首页 index.html
FILES = [
    "kei-rvc.html",
    "kei_rvc_tts.py",
    "kei-local-clone.html",
    "kei-tts.html",
    "kei-tts.html:index.html",
    "kei-voice-clone.html",
    "kei_local_tts.py",
    "kei_clone_aliyun.py",
    "kei_edge_tts.py",
    "kei_tts.py",
    "upload_to_github.py",
    ".gitignore",
]

IGNORE = """# 本地大模型权重（约 224MB + RVC 底座约 430MB，需另行下载）
kei_local/
kei_rvc/
# 柯伊游戏语音素材与参考音频（版权归官方与声优所有）
kei_ref/
*.wav
*.mp3
# 本地缓存与配置
__pycache__/
*.pyc
.workbuddy/
"""


def req(method, path, token, body=None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    last = None
    for attempt in range(4):
        r = urllib.request.Request(
            API + path,
            data=data,
            method=method,
            headers={
                "Authorization": "Bearer " + token,
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "kei-tts-uploader",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            try:
                detail = json.loads(detail).get("message", detail)
            except Exception:
                pass
            raise RuntimeError(f"GitHub API {method} {path} -> HTTP {e.code}: {detail}")
        except (TimeoutError, OSError) as e:
            last = e
            print(f"    重试 {attempt+1}/4：{method} {path}", flush=True)
    raise RuntimeError(f"GitHub API 网络超时：{method} {path} ({last})")


def main():
    p = argparse.ArgumentParser(description="用 GitHub REST API 上传柯伊 TTS 代码")
    p.add_argument("--owner", required=True, help="GitHub 用户名或组织名")
    p.add_argument("--repo", required=True, help="仓库名")
    p.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""), help="Personal Access Token（建议用环境变量）")
    p.add_argument("--private", action="store_true", help="新建仓库时设为私有")
    p.add_argument("--pages", action="store_true", help="启用 GitHub Pages（以 main 根目录为源）")
    args = p.parse_args()

    if not args.token:
        p.error("请先设置 GITHUB_TOKEN 环境变量，或用 --token 传入")

    # 确保 .gitignore 存在
    gi = os.path.join(HERE, ".gitignore")
    if not os.path.exists(gi):
        with open(gi, "w", encoding="utf-8") as f:
            f.write(IGNORE)

    # 检查/创建仓库
    try:
        repo = req("GET", f"/repos/{args.owner}/{args.repo}", args.token)
        print(f"仓库已存在：{repo['html_url']}", flush=True)
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            raise
        repo = req("POST", "/user/repos", args.token, {
            "name": args.repo,
            "private": args.private,
            "auto_init": False,
            "description": "Kei (Blue Archive) local TTS / voice cloning toolkit",
        })
        print(f"仓库已创建：{repo['html_url']}", flush=True)

    branch = repo.get("default_branch") or "main"
    for item in FILES:
        local, remote = (item.split(":", 1) + [item])[:2] if ":" in item else (item, item)
        path = os.path.join(HERE, local)
        if not os.path.isfile(path):
            print(f"  跳过（不存在）：{local}", flush=True)
            continue
        content = open(path, "rb").read()
        blob_sha = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        endpoint = f"/repos/{args.owner}/{args.repo}/contents/{remote}"
        sha = None
        for attempt in range(3):
            try:
                cur = req("GET", endpoint + f"?ref={branch}&_={hashlib.md5(content).hexdigest()[:8]}", args.token)
                sha = cur.get("sha")
                if sha == blob_sha:
                    print(f"  已是最新：{remote}", flush=True)
                    break
            except RuntimeError as e:
                if "HTTP 404" not in str(e):
                    raise
                sha = None
            payload = {"message": f"upload {remote}", "content": base64.b64encode(content).decode("ascii"), "branch": branch}
            if sha:
                payload["sha"] = sha
            try:
                req("PUT", endpoint, args.token, payload)
                print(f"  已上传：{remote} ({len(content)} B)", flush=True)
                break
            except RuntimeError as e:
                if "HTTP 409" in str(e) and attempt < 2:
                    print(f"  冲突，刷新 SHA 重试：{remote}", flush=True)
                    continue
                raise

    if args.pages:
        try:
            req("GET", f"/repos/{args.owner}/{args.repo}/pages", args.token)
            print("  GitHub Pages 已启用", flush=True)
        except RuntimeError as e:
            if "HTTP 404" not in str(e):
                raise
            req("POST", f"/repos/{args.owner}/{args.repo}/pages", args.token,
                {"source": {"branch": branch, "path": "/"}})
            print("  GitHub Pages 已启用", flush=True)

    print(f"\n完成：{repo['html_url']}", flush=True)


if __name__ == "__main__":
    main()
