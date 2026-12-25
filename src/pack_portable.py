"""Re-package updated voice2text (code, config, cached model, ffmpeg) into clean migration ZIPs."""

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import yaml

TOOL_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = TOOL_ROOT / "config" / "settings.yaml"
MODELS_DIR = TOOL_ROOT / "models"
BIN_DIR = TOOL_ROOT / "bin"
DIST_DIR = TOOL_ROOT / "dist"

STORE_EXTENSIONS = {".bin", ".exe", ".dll", ".onnx", ".safetensors", ".pt"}


def get_configured_model_slug() -> str:
    model_name = "large-v3-turbo"
    if CONFIG_PATH.is_file():
        try:
            cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
            model_name = cfg.get("model", {}).get("name", model_name) or model_name
        except Exception:
            pass
    if model_name.startswith("faster-whisper-"):
        return model_name
    return f"faster-whisper-{model_name}"


def sync_model_to_portable_dir(model_slug: str, force_refresh: bool = False) -> bool:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    dest = MODELS_DIR / model_slug

    if (dest / "model.bin").is_file() and not force_refresh:
        size_mb = (dest / "model.bin").stat().st_size / (1024 * 1024)
        print(f"[1/3 模型] 便携目录已就绪: {dest.name} (model.bin: {size_mb:.1f} MB)")
        return True

    if not hf_hub.is_dir():
        print(f"[1/3 模型] 未找到本机 HuggingFace 缓存 ({hf_hub})，跳过离线模型内置。")
        return False

    short_name = model_slug.replace("faster-whisper-", "")
    candidates = sorted(hf_hub.glob(f"models--*{short_name}*"))
    snapshot_dir = None
    for repo_dir in candidates:
        snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").is_dir() else []
        for s in snaps:
            if (s / "model.bin").is_file():
                snapshot_dir = s
                break
        if snapshot_dir:
            break

    if not snapshot_dir:
        print(f"[1/3 模型] 本机缓存中尚未下载 {model_slug}，将仅打包轻量代码版（新电脑联网首次运行会自动下载）。")
        return False

    print(f"[1/3 模型] 正在同步离线模型到 {dest} ...")
    dest.mkdir(parents=True, exist_ok=True)
    for item in snapshot_dir.iterdir():
        if item.is_file():
            target = dest / item.name
            shutil.copy2(item.resolve(), target)
            size_mb = target.stat().st_size / (1024 * 1024)
            print(f"           已同步 {item.name} ({size_mb:.2f} MB)")
    return True


def _test_ffmpeg(exe: Path) -> bool:
    try:
        proc = subprocess.run(
            [str(exe), "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def sync_ffmpeg_to_portable_dir() -> bool:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    dest = BIN_DIR / "ffmpeg.exe"

    if dest.is_file():
        if _test_ffmpeg(dest):
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[2/3 FFmpeg] 便携目录已内置独立 ffmpeg.exe ({size_mb:.1f} MB)")
            return True
        print(f"[2/3 FFmpeg] 现有 {dest} 缺少外部 DLL 无法独立运行，已移除。")
        dest.unlink(missing_ok=True)

    sys_ffmpeg = shutil.which("ffmpeg")
    if not sys_ffmpeg:
        print("[2/3 FFmpeg] 未检测到系统 ffmpeg.exe（仅转录 WAV 时无需；如需离线解码 MP3/M4B/FLAC，可将静态单文件 ffmpeg.exe 放入 bin\\ 目录后重新打包）。")
        return False

    src = Path(sys_ffmpeg)
    shutil.copy2(src, dest)
    if _test_ffmpeg(dest):
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[2/3 FFmpeg] 已复制并验证独立版 ffmpeg.exe ({size_mb:.1f} MB)")
        return True

    dest.unlink(missing_ok=True)
    print(
        "[2/3 FFmpeg] 当前系统 PATH 中的 ffmpeg 依赖所在软件目录的外部 DLL，为避免拷到新电脑报错已跳过内置。\n"
        f"             提示：可下载静态单文件版 ffmpeg.exe 放入 {BIN_DIR}，再次运行打包即可一并封入。"
    )
    return False


def iter_clean_project_files(include_heavy_assets: bool):
    """枚举需要打入迁移包的干净文件（自动剔除本机运行日志 logs/*.log、__pycache__ 与 dist 自身）。"""
    # 根目录文件
    for p in sorted(TOOL_ROOT.iterdir()):
        if p.is_file() and p.suffix.lower() in {".bat", ".txt", ".md"}:
            yield p, Path("voice2text") / p.name

    # config 目录
    cfg_dir = TOOL_ROOT / "config"
    if cfg_dir.is_dir():
        for p in sorted(cfg_dir.rglob("*")):
            if p.is_file():
                yield p, Path("voice2text") / p.relative_to(TOOL_ROOT)

    # src 源码目录（排除 __pycache__ / .pyc）
    src_dir = TOOL_ROOT / "src"
    if src_dir.is_dir():
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() != ".pyc":
                yield p, Path("voice2text") / p.relative_to(TOOL_ROOT)

    # 占位目录（确保空目录结构完整，但不拷贝本机历史 .log）
    for placeholder in ("logs/.gitkeep", "bin/.gitkeep", "models/.gitkeep"):
        ph = TOOL_ROOT / placeholder
        if ph.is_file():
            yield ph, Path("voice2text") / placeholder

    if include_heavy_assets:
        for asset_dir in (BIN_DIR, MODELS_DIR):
            if asset_dir.is_dir():
                for p in sorted(asset_dir.rglob("*")):
                    if p.is_file() and p.name != ".gitkeep":
                        yield p, Path("voice2text") / p.relative_to(TOOL_ROOT)


def build_zip(zip_path: Path, include_heavy_assets: bool) -> float:
    t0 = time.time()
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(".zip.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    with zipfile.ZipFile(tmp_path, mode="w") as zf:
        for src_file, arc_name in iter_clean_project_files(include_heavy_assets):
            # 对 1.5GB 模型权重与 exe 采用 ZIP_STORED 免重复压缩，几秒内即可封包完成
            compress_type = (
                zipfile.ZIP_STORED
                if src_file.suffix.lower() in STORE_EXTENSIONS
                else zipfile.ZIP_DEFLATED
            )
            zf.write(src_file, arcname=str(arc_name).replace("\\", "/"), compress_type=compress_type)

    if zip_path.exists():
        zip_path.unlink()
    tmp_path.rename(zip_path)
    return time.time() - t0


def has_any_bundled_model() -> bool:
    if not MODELS_DIR.is_dir():
        return False
    return any(MODELS_DIR.rglob("model.bin"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="重新打包 voice2text 跨电脑迁移分发包")
    parser.add_argument("--lite-only", action="store_true", help="仅生成轻量代码配置包（不含 1.6GB 模型）")
    parser.add_argument("--full", action="store_true", help="无需询问，直接生成轻量包 + 含离线模型的全量包")
    parser.add_argument("--refresh-model", action="store_true", help="强制从缓存重新覆盖复制模型文件")
    args = parser.parse_args(argv)

    print("=" * 64)
    print("  voice2text 迁移重打包工具（自动剔除本机运行日志与临时缓存）")
    print("=" * 64)
    print()

    slug = get_configured_model_slug()
    sync_model_to_portable_dir(slug, force_refresh=args.refresh_model)
    print()
    sync_ffmpeg_to_portable_dir()
    print()

    # 始终生成一份干净的最新轻量包（最新代码 + 最新 settings.yaml + 启动器 + 迁移指南）
    lite_zip = DIST_DIR / "voice2text-lite.zip"
    print(f"[3/3 封包] 正在生成最新轻量迁移包: {lite_zip} ...")
    dt_lite = build_zip(lite_zip, include_heavy_assets=False)
    lite_kb = lite_zip.stat().st_size / 1024
    print(f"           已生成 {lite_zip.name} ({lite_kb:.1f} KB，耗时 {dt_lite:.1f}s)")

    if args.lite_only:
        build_full = False
    elif args.full:
        build_full = has_any_bundled_model()
    elif has_any_bundled_model():
        print()
        print("检测到 models\\ 目录已包含离线语音模型，是否同时封包「全量离线迁移包 (.zip，约 1.5 GB)」？")
        print("  [1] 是，同时生成全量离线包（推荐 U 盘/局域网拷到无网或免下载电脑，仅需 3~6 秒）")
        print("  [2] 否，仅保留上方生成的轻量包（新电脑可联网自动下载模型）")
        try:
            ans = input("请选择 [默认 1]: ").strip() or "1"
        except EOFError:
            ans = "1"
        build_full = ans == "1"
    else:
        build_full = False

    full_zip = DIST_DIR / "voice2text-offline-full.zip"
    if build_full:
        print()
        print(f"[全量封包] 正在生成含离线模型的完整迁移包: {full_zip} ...")
        dt_full = build_zip(full_zip, include_heavy_assets=True)
        full_mb = full_zip.stat().st_size / (1024 * 1024)
        print(f"           已生成 {full_zip.name} ({full_mb:.1f} MB，耗时 {dt_full:.1f}s)")

    print()
    print("=" * 64)
    print(f"重新打包完成！分发文件已输出至: {DIST_DIR}")
    print(f"  - 轻量代码配置包: {lite_zip.name}（适合网盘/聊天发送）")
    if build_full and full_zip.is_file():
        print(f"  - 完整离线全量包: {full_zip.name}（含离线模型，解压装好依赖即用）")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
