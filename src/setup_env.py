"""One-click dependency installer for migrating voice2text to a new PC."""

import shutil
import site
import subprocess
import sys
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent.parent
REQ_BASE = TOOL_ROOT / "requirements.txt"
REQ_CUDA = TOOL_ROOT / "requirements-cuda.txt"
CONFIG_PATH = TOOL_ROOT / "config" / "settings.yaml"


def has_nvidia_gpu() -> bool:
    if not shutil.which("nvidia-smi"):
        return False
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def run_pip(args: list) -> int:
    cmd = [sys.executable, "-m", "pip", "install"]
    if sys.prefix == sys.base_prefix and site.ENABLE_USER_SITE:
        cmd.append("--user")
    cmd.extend(args)
    print(">>>", " ".join(cmd))
    return subprocess.call(cmd)


def save_default_device(device: str) -> None:
    import yaml

    from .storage import write_atomic

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("model", {}), dict):
        raise ValueError("settings.yaml 中的 model 配置格式错误")
    model = cfg.setdefault("model", {})
    if model.get("device") == device:
        return
    model["device"] = device
    write_atomic(CONFIG_PATH, yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))


def verify_and_configure(device: str) -> int:
    try:
        from .transcriber import register_nvidia_dlls

        register_nvidia_dlls()
        import ctranslate2
        import faster_whisper
        import scipy.signal  # noqa: F401

        print(f"faster-whisper {faster_whisper.__version__}，CTranslate2 {ctranslate2.__version__}")
        if device == "auto":
            try:
                if ctranslate2.get_cuda_device_count() < 1:
                    raise RuntimeError("未检测到可用的 CUDA 设备")
                print("CUDA 支持的计算精度", sorted(ctranslate2.get_supported_compute_types("cuda")))
            except (RuntimeError, OSError) as exc:
                print(f"CUDA 检测未通过，自动模式将尝试使用 CPU。{exc}")
        else:
            print("CPU 支持的计算精度", sorted(ctranslate2.get_supported_compute_types("cpu")))
        save_default_device(device)
    except Exception as exc:
        print(f"依赖验证或配置保存失败。{exc}")
        return 1
    print(f"默认设备已设为 {device}，可以双击「启动界面.bat」或「一键转录.bat」开始使用。")
    return 0


def main() -> int:
    print("=" * 60)
    print("  voice2text 一键依赖安装程序")
    print("=" * 60)
    print(f"当前 Python: {sys.executable} ({sys.version.split()[0]})")

    gpu_detected = has_nvidia_gpu()
    if gpu_detected:
        print("硬件检测: 已检测到 NVIDIA 独立显卡（推荐安装 GPU 加速版）")
    else:
        print("硬件检测: 未检测到 NVIDIA 显卡（将使用 CPU 模式）")

    print()
    print("请选择安装模式:")
    print("  [1] NVIDIA GPU 加速版（推荐，需 NVIDIA 显卡，额外下载约 1.3 GB CUDA 运行库）")
    print("  [2] 仅 CPU 轻量版（无 N 卡电脑用，下载体积小，但转录较慢）")
    default_choice = "1" if gpu_detected else "2"
    try:
        choice = input(f"请输入选项 [默认 {default_choice}]: ").strip() or default_choice
    except EOFError:
        choice = default_choice
    if choice not in ("1", "2"):
        print("无效选项，请重新运行安装程序并选择 1 或 2。")
        return 1

    print()
    print("正在安装基础依赖 (requirements.txt)...")
    rc = run_pip(["-r", str(REQ_BASE)])
    if rc != 0:
        print("基础依赖安装失败，请检查网络连接或 pip 配置。")
        return rc

    if choice == "1":
        print()
        print("正在安装 NVIDIA CUDA 12 运行库 (requirements-cuda.txt)...")
        rc = run_pip(["-r", str(REQ_CUDA)])
        if rc != 0:
            print("CUDA 运行库安装失败，你仍可在界面中将设备切换为 cpu 使用。")
            return rc

    print()
    print("正在验证运行环境并保存默认设备...")
    # The initial installation may have just created the user site-packages directory.
    # Verify with the import paths that will actually be used by the launchers.
    device = "auto" if choice == "1" else "cpu"
    return subprocess.call(
        [sys.executable, "-X", "utf8", "-m", "src.setup_env", "--verify", device],
        cwd=TOOL_ROOT,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify" and sys.argv[2] in ("auto", "cpu"):
        sys.exit(verify_and_configure(sys.argv[2]))
    sys.exit(main())
