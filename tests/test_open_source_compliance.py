"""开源合规回归测试：确保仓库里没有凭据、内部路径与内部域名。

这些测试只读文件、不加载模型，可在 CPU 与 CI 上直接跑。
注意：本文件绝不以任何形式（含分片拼接、摘要指纹）写入具体的凭据或内部账号 ID——
仓库对外开源后，内置历史凭据的指纹等于公开承认泄露过什么，且便于离线比对确认。
这里只按通用模式匹配，用于拦截新引入的密钥。
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SELF = pathlib.Path(__file__).resolve()

TEXT_SUFFIXES = {'.py', '.sh', '.md', '.txt', '.yaml', '.yml', '.json', '.toml', '.cfg', '.ini'}
SKIP_DIRS = {'.git', '__pycache__', 'checkpoints', 'out', 'outputs', 'node_modules', '.pytest_cache'}

# 通用敏感模式（不含任何具体内部标识符或凭据值）
GENERIC_FORBIDDEN_PATTERNS = [
    ('云密钥前缀 AKID/AKIA/LTAI', r'\b(?:AKID|AKIA|LTAI)[A-Za-z0-9]{12,}'),
    ('OpenAI/DashScope 风格 key', r'\bsk-[A-Za-z0-9]{20,}'),
    ('HuggingFace User Token',    r'\bhf_[A-Za-z0-9]{20,}'),
    ('AWS ARN',                   r'arn:aws[a-z-]*:[a-z0-9-]+:\d{12}:'),
    ('ECR 私有镜像地址',          r'\b\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com'),
    ('集群内部挂载路径',          r'/(?:fsx|apdcephfs)/[A-Za-z0-9_.-]+'),
    ('私钥块',                    r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    ('内部源码共享协议残留',      r'内部源码共享协议|Internal Source Sharing License'),
]


def _iter_text_files():
    for path in REPO_ROOT.rglob('*'):
        if not path.is_file() or path.resolve() == SELF:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        yield path


@pytest.mark.parametrize('name,pattern', GENERIC_FORBIDDEN_PATTERNS,
                         ids=[p[0] for p in GENERIC_FORBIDDEN_PATTERNS])
def test_no_generic_secret_pattern(name, pattern):
    regex = re.compile(pattern)
    hits = []
    for path in _iter_text_files():
        text = path.read_text(encoding='utf-8', errors='ignore')
        for lineno, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                hits.append(f'{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()[:100]}')
    assert not hits, f'检测到疑似敏感内容 [{name}]:\n' + '\n'.join(hits)


def test_no_share_link_download_mechanism():
    """权重统一走 Hugging Face Hub；仓库内不应残留任何基于文件分享链接的下载脚本。"""
    leftovers = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / 'scripts').iterdir()
        if p.is_file() and ('share' in p.name.lower() and 'fetch' in p.name.lower())
    ]
    assert not leftovers, f'仍存在分享链接下载脚本: {leftovers}'


def test_demo_videos_are_distributed():
    """演示视频随仓库分发，且每个文件都必须低于 GitHub 的 100 MiB 单文件硬上限。"""
    ignore = (REPO_ROOT / '.gitignore').read_text(encoding='utf-8')
    rules = [ln.strip() for ln in ignore.splitlines() if ln.strip() and not ln.strip().startswith('#')]
    assert 'assets/videos/' not in rules, '演示视频应随仓库分发，不应被 .gitignore 排除'
    videos = sorted((REPO_ROOT / 'assets' / 'videos').glob('*.mp4'))
    # 不写死数量：外部贡献者增删演示视频不应让 CI 变红，真正要守住的是「有」且「不超限」。
    assert videos, '未找到任何演示视频'
    oversized = [
        f'{v.name}: {v.stat().st_size / 1048576:.1f} MiB'
        for v in videos if v.stat().st_size > 100 * 1048576
    ]
    assert not oversized, f'超过 100 MiB 单文件上限: {oversized}'


def test_demo_players_and_hd_links():
    """演示区块使用「内嵌播放器 + 仓库内 1080p 链接」。

    播放器只能指向 GitHub 附件地址（`https://github.com/user-attachments/assets/…`）：仓库内相对路径的
    `<video>` 在 GitHub 上不会渲染。1080p 链接必须指向仓库内真实存在的视频，且随仓库分发的每个视频都被链接到。
    """
    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    players = re.findall(r'<video src="([^"]+)"', readme)
    assert players, 'README 未找到内嵌播放器（<video>…</video>）'
    bad = [src for src in players if not src.startswith('https://github.com/user-attachments/assets/')]
    assert not bad, f'播放器必须使用 GitHub 附件地址，仓库内相对路径不会渲染: {bad}'
    ignore = (REPO_ROOT / '.gitignore').read_text(encoding='utf-8')
    rules = [ln.strip() for ln in ignore.splitlines() if ln.strip() and not ln.strip().startswith('#')]
    assert 'assets/videos/' not in rules, '演示视频应随仓库分发，不应被 .gitignore 排除'
    videos = sorted((REPO_ROOT / 'assets' / 'videos').glob('*.mp4'))
    assert videos, '未找到任何演示视频'
    for video in videos:
        assert f'assets/videos/{video.name}' in readme, f'README 未链接 1080p 视频 {video.name}'
    for name in re.findall(r'assets/videos/([^\s"<>)]+\.mp4)', readme):
        assert (REPO_ROOT / 'assets' / 'videos' / name).is_file(), f'README 链接的视频不存在: {name}'
    assert 'YOUR_VIDEO_HOST' not in readme, 'README 仍残留视频托管占位符'


def test_no_unreplaced_release_placeholders():
    """发布占位符只能在明确标注处出现，且不得以 HTML 注释形式隐藏。"""
    offenders = []
    for path in _iter_text_files():
        text = path.read_text(encoding='utf-8', errors='ignore')
        if 'TODO(open-source)' in text:
            offenders.append(f'{path.relative_to(REPO_ROOT)}: 残留 TODO(open-source)')
        if '<org>' in text:
            offenders.append(f'{path.relative_to(REPO_ROOT)}: 残留 <org> 占位符')
    assert not offenders, '\n'.join(offenders)


def test_license_is_apache_2():
    lic = (REPO_ROOT / 'LICENSE').read_text(encoding='utf-8')
    assert 'Apache License' in lic and 'Version 2.0' in lic
    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    assert '内部源码共享协议' not in readme


def test_runtime_model_licenses_match_declared_specs():
    """THIRD_PARTY_LICENSES.md 的运行时依赖许可必须与 check_model_licenses.SPECS 一致。

    许可证是外部事实，手写进文档后会悄悄过期。SPECS 是唯一声明来源，这条测试保证
    文档没有漂移；上游是否改变声明由 scripts/check_model_licenses.py 联网核对。
    """
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))
    import check_model_licenses

    doc = (REPO_ROOT / 'THIRD_PARTY_LICENSES.md').read_text(encoding='utf-8')
    assert check_model_licenses.check_docs(doc) == []


def test_license_check_offline_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / 'scripts' / 'check_model_licenses.py'), '--offline'],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
