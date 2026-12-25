"""One-click dependency installer for migrating voice2text to a new PC."""

import shutil
import subprocess
import sys
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent.parent
REQ_BASE = TOOL_ROOT / "requirements.txt"
REQ_CUDA = TOOL_ROOT / "requirements-cuda.txt"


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
    cmd = [sys.executable, "-m", "pip", "install", "--user"] + args
    print(">>>", " ".join(cmd))
    return subprocess.call(cmd)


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
    print("正在验证依赖导入...")
    try:
        import faster_whisper  # noqa: F401
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        import yaml  # noqa: F401
        print("全部依赖验证通过！现在可以双击「启动界面.bat」或「一键转录.bat」开始使用。")
        if choice != "1":
            print("提示：CPU 模式下请在界面中将「设备」选为 cpu（或在 config\\settings.yaml 改为 device: cpu, compute_type: int8）。")
        return 0
    except Exception as exc:
        print(f"导入验证失败: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
