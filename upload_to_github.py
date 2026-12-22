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
import json
import os
import sys
import urllib.error
import urllib.request

API = "https://api.github.com"
HERE = os.path.dirname(os.path.abspath(__file__))

FILES = [
    "kei-local-clone.html",
    "kei-tts.html",
    "kei-voice-clone.html",
    "kei_local_tts.py",
    "kei_clone_aliyun.py",
    "kei_edge_tts.py",
    "kei_tts.py",
    "upload_to_github.py",
    ".gitignore",
]

IGNORE = """# 本地大模型权重（约 224MB，需另行下载）
kei_local/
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
        with urllib.request.urlopen(r, timeout=30) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        try:
            detail = json.loads(detail).get("message", detail)
        except Exception:
            pass
        raise RuntimeError(f"GitHub API {method} {path} -> HTTP {e.code}: {detail}")


def main():
    p = argparse.ArgumentParser(description="用 GitHub REST API 上传柯伊 TTS 代码")
    p.add_argument("--owner", required=True, help="GitHub 用户名或组织名")
    p.add_argument("--repo", required=True, help="仓库名")
    p.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""), help="Personal Access Token（建议用环境变量）")
    p.add_argument("--private", action="store_true", help="新建仓库时设为私有")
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
    for name in FILES:
        path = os.path.join(HERE, name)
        if not os.path.isfile(path):
            print(f"  跳过（不存在）：{name}", flush=True)
            continue
        content = open(path, "rb").read()
        encoded = base64.b64encode(content).decode("ascii")
        endpoint = f"/repos/{args.owner}/{args.repo}/contents/{name}"
        sha = None
        try:
            cur = req("GET", endpoint + f"?ref={branch}", args.token)
            sha = cur.get("sha")
        except RuntimeError as e:
            if "HTTP 404" not in str(e):
                raise
        payload = {"message": f"upload {name}", "content": encoded, "branch": branch}
        if sha:
            payload["sha"] = sha
        req("PUT", endpoint, args.token, payload)
        print(f"  已上传：{name} ({len(content)} B)", flush=True)

    print(f"\n完成：{repo['html_url']}", flush=True)


if __name__ == "__main__":
    main()
