"""Build portable archives from the configured model and a project allowlist."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml

TOOL_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = TOOL_ROOT / "config" / "settings.yaml"
MODELS_DIR = TOOL_ROOT / "models"
BIN_DIR = TOOL_ROOT / "bin"
DIST_DIR = TOOL_ROOT / "dist"
PROJECT_FILES = (
    "docs/evaluation.md",
    "README.md", "使用与迁移指南.md", "requirements.txt", "requirements-cuda.txt",
    "启动界面.bat", "一键转录.bat", "安装依赖.bat", "打包便携资产.bat",
    "logs/.gitkeep", "bin/.gitkeep", "models/.gitkeep", "config/lexicon.example.txt",
)
REQUIRED_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json")
OPTIONAL_MODEL_FILES = ("preprocessor_config.json", "vocabulary.json", "vocabulary.txt")


def model_files(directory: Path) -> list[Path]:
    """Require local tokenizer and vocabulary to prevent implicit downloads."""
    names = list(REQUIRED_MODEL_FILES)
    names.extend(n for n in OPTIONAL_MODEL_FILES if (directory / n).is_file())
    if not any(n.startswith("vocabulary.") for n in names):
        raise ValueError(f"{directory} 缺少 vocabulary.json 或 vocabulary.txt")
    for name in names:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"模型文件缺失或为空 {path}")
        if path.suffix == ".json":
            try:
                contents = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise ValueError(f"模型文件解析失败 {path}") from exc
            expected_type = list if name == "vocabulary.json" else dict
            if not isinstance(contents, expected_type) or not contents:
                raise ValueError(f"模型文件内容无效 {path}")
    with (directory / "model.bin").open("rb") as model:
        if model.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"{directory} 中的 model.bin 是 Git LFS 指针，请先获取完整模型")
    return [directory / name for name in names]


def _cached_model(name: str) -> Path:
    from .transcriber import resolve_cached_model_path

    path = resolve_cached_model_path(name)
    if not path:
        raise ValueError(f"本地未找到可用模型 {name}，请先下载该模型。")
    return path


def _sync_model(source: Path, dest: Path, refresh: bool) -> None:
    files = model_files(source)
    if dest.exists():
        allowed = REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES
        if not refresh or dest.is_symlink() or not dest.is_dir() or any(
            f.name not in allowed or not f.is_file() for f in dest.iterdir()
        ):
            raise ValueError(f"已保留原模型目录 {dest}，请检查后再用 --refresh-model 同步")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS_DIR) as temp:
        stage = Path(temp) / "new"
        stage.mkdir()
        for path in files:
            shutil.copy2(path, stage / path.name)
        model_files(stage)
        # Keep the old directory intact until the complete copy has been validated.
        backup = None
        if dest.exists():
            backup = Path(temp).with_suffix(".backup")
            dest.rename(backup)
        try:
            stage.rename(dest)
        except OSError:
            if backup is not None:
                backup.rename(dest)
            raise
        if backup is not None:
            for old in backup.iterdir():
                old.unlink()
            backup.rmdir()


def prepare_model(name: str, refresh: bool = False) -> Path:
    from .transcriber import resolve_local_model_path

    local = resolve_local_model_path(name)
    custom = "/" in name or "\\" in name or bool(Path(name).drive)
    if local is not None and (not refresh or custom):
        model_files(local)
        return local
    if custom:
        # Custom paths are read-only sources. Never join them into a write target.
        if Path(name).drive or "\\" in name or name.startswith((".", "/")):
            raise ValueError(f"找不到指定的本地模型目录 {name}")
        source = _cached_model(name)
        model_files(source)
        return source

    alias = name.removeprefix("faster-whisper-")
    source = _cached_model(alias)
    dest = MODELS_DIR / f"faster-whisper-{alias}"
    _sync_model(source, dest, refresh)
    return dest


def prepare_ffmpeg(configured_path: str = "") -> Path | None:
    from .audio_loader import find_ffmpeg

    located = find_ffmpeg(configured_path)
    if not located:
        return None
    source = Path(located)
    dest = BIN_DIR / "ffmpeg.exe"
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    # Test an isolated copy so a missing DLL never causes deletion of the user's copy.
    with tempfile.TemporaryDirectory(dir=BIN_DIR) as temp:
        candidate = Path(temp) / "ffmpeg.exe"
        shutil.copy2(source, candidate)
        try:
            result = subprocess.run(
                [str(candidate), "-version"], cwd=temp, timeout=10,
                env={**os.environ, "PATH": ""},
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode:
            return None
        if not dest.exists():
            candidate.rename(dest)
            return dest
    return source


def iter_clean_project_files():
    for name in PROJECT_FILES:
        path = TOOL_ROOT / name
        if path.is_file():
            yield path
    for path in sorted((TOOL_ROOT / "src").rglob("*.py")):
        if path.is_file() and "__pycache__" not in path.parts:
            yield path


def build_zip(zip_path: Path, config: dict, model: Path | None = None, ffmpeg: Path | None = None) -> None:
    """Publish only after ZIP close succeeds, leaving the previous archive on failure."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=zip_path.parent, suffix=".zip.tmp", delete=False) as f:
        tmp_path = Path(f.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in iter_clean_project_files():
                archive.write(path, "voice2text/" + path.relative_to(TOOL_ROOT).as_posix())
            if model is not None:
                name = config.get("model", {}).get("name", "large-v3-turbo")
                if "/" in name or "\\" in name or Path(name).drive:
                    # A machine-specific path cannot be reused on the destination PC.
                    slug = "custom-model"
                    config = {**config, "model": {**config["model"], "name": f"models/{slug}"}}
                else:
                    slug = "faster-whisper-" + name.removeprefix("faster-whisper-")
                for path in model_files(model):
                    how = zipfile.ZIP_STORED if path.suffix == ".bin" else zipfile.ZIP_DEFLATED
                    archive.write(path, f"voice2text/models/{slug}/{path.name}", compress_type=how)
                if ffmpeg is not None:
                    archive.write(ffmpeg, "voice2text/bin/ffmpeg.exe", compress_type=zipfile.ZIP_STORED)
                if config.get("audio", {}).get("ffmpeg_path"):
                    config = {**config, "audio": {**config["audio"], "ffmpeg_path": ""}}
            # Keep local hints and personal dictionary paths out of both packages.
            config = {k: v for k, v in config.items() if k != "lexicon_file"}
            if "transcription" in config:
                if not isinstance(config["transcription"], dict):
                    raise ValueError("settings.yaml 中的 transcription 应是配置表")
                config["transcription"] = {
                    k: v for k, v in config["transcription"].items() if k not in ("initial_prompt", "hotwords")
                }
            archive.writestr(
                "voice2text/config/settings.yaml",
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
            )
        tmp_path.replace(zip_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"已生成 {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.2f} MB)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="重新打包 voice2text 跨电脑迁移分发包")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lite-only", action="store_true", help="仅生成代码配置包，不处理模型和 FFmpeg")
    group.add_argument("--full", action="store_true", help="生成轻量包和当前配置模型的离线包")
    parser.add_argument("--refresh-model", action="store_true", help="用本地精确匹配的缓存更新内置模型")
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        if not isinstance(config, dict) or not isinstance(config.get("model", {}), dict):
            raise ValueError("settings.yaml 中的 model 配置格式错误")
        if not isinstance(config.get("audio", {}), dict) or not isinstance(
            config.get("audio", {}).get("ffmpeg_path", ""), str
        ):
            raise ValueError("settings.yaml 中的 audio.ffmpeg_path 必须是字符串")
        name = config.get("model", {}).get("name", "large-v3-turbo")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("settings.yaml 中的 model.name 必须是非空字符串")
        build_zip(DIST_DIR / "voice2text-lite.zip", config)
        if args.lite_only:
            return 0
        if not args.full and not args.refresh_model:
            try:
                choice = input(f"是否同时生成含 {name} 模型的离线包？ [1] 是（默认） [2] 否 ").strip()
            except EOFError:
                choice = "1"
            if choice == "2":
                return 0
        model = prepare_model(name, args.refresh_model)
        print(f"离线模型 {name} 取自 {model}")
        ffmpeg = prepare_ffmpeg(config.get("audio", {}).get("ffmpeg_path", ""))
        if ffmpeg is None:
            print("提示：未发现可单独运行的 FFmpeg，解码 MP3/M4B 等格式时需另行安装。")
        build_zip(DIST_DIR / "voice2text-offline-full.zip", config, model, ffmpeg)
        return 0
    except (OSError, ValueError, ImportError, yaml.YAMLError, zipfile.LargeZipFile) as exc:
        print(f"打包失败，未更新离线全量包。{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
