import argparse
import datetime
import logging
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from .audio_loader import load_audio_16k_mono
from .transcriber import LocalWhisperTranscriber
from .writers import write_combined_txt, write_lrc, write_srt, write_txt

TOOL_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = TOOL_ROOT / "config" / "settings.yaml"
LOG_DIR = TOOL_ROOT / "logs"

SKIP_DIR_NAMES = {"transcripts", "logs", "dist", "models", "bin", "__pycache__", ".git"}


def natural_sort_key(path: Path) -> Tuple:
    """Sort paths naturally by directory and numeric tokens (e.g. #2 before #10)."""
    parts = []
    for seg in path.parts:
        tokens = re.split(r"(\d+)", seg.lower())
        parts.append(tuple(int(t) if t.isdigit() else t for t in tokens))
    return tuple(parts)


def setup_logger() -> Tuple[logging.Logger, Path]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"run_{ts}.log"

    logger = logging.getLogger("voice2text")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger, log_file


def load_config(config_path: Path) -> Dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def collect_audio_files(target: Path, extensions: List[str]) -> Tuple[Path, List[Path]]:
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}

    if target.is_file():
        if target.suffix.lower() not in ext_set:
            raise ValueError(f"不支持的音频格式: {target.suffix}")
        return target.parent, [target]

    if not target.is_dir():
        raise FileNotFoundError(f"目标路径不存在: {target}")

    found: List[Path] = []
    for p in target.rglob("*"):
        if not p.is_file():
            continue
        if any(part.lower() in SKIP_DIR_NAMES for part in p.relative_to(target).parts[:-1]):
            continue
        if p.suffix.lower() in ext_set:
            found.append(p)

    found.sort(key=natural_sort_key)
    return target, found


def should_skip(audio_path: Path, txt_path: Path, out_cfg: Dict) -> bool:
    if not out_cfg.get("skip_existing", True):
        return False
    checks: List[Path] = []
    if out_cfg.get("write_lrc", True):
        checks.append(audio_path.with_suffix(".lrc"))
    if out_cfg.get("write_srt", True):
        checks.append(audio_path.with_suffix(".srt"))
    if out_cfg.get("write_txt", True):
        checks.append(txt_path)
    return bool(checks) and all(p.is_file() and p.stat().st_size > 0 for p in checks)


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voice2text",
        description="离线本地日语广播剧 / ASMR 批量语音转录工具（输出 LRC / SRT / TXT）",
    )
    parser.add_argument("targets", nargs="*", help="目标广播剧文件夹或音频文件路径（留空则进入交互提示）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="配置文件路径 (YAML)")
    parser.add_argument("--force", action="store_true", help="忽略已有文件，强制全部重新转录")
    parser.add_argument("--model", default=None, help="覆盖配置中的模型名，例如 large-v3-turbo")
    parser.add_argument("--language", default=None, help="覆盖识别语言，例如 ja / zh / en / auto")
    parser.add_argument("--device", default=None, help="覆盖计算设备: cuda / cpu")
    parser.add_argument("--no-lrc", action="store_true", help="不生成 .lrc")
    parser.add_argument("--no-srt", action="store_true", help="不生成 .srt")
    parser.add_argument("--no-txt", action="store_true", help="不生成单轨 .txt")
    parser.add_argument("--no-combined", action="store_true", help="不生成汇总合集 .txt")
    parser.add_argument("--no-normalize", action="store_true", help="关闭 ASMR 响度归一化")
    args = parser.parse_args(argv)

    logger, log_file = setup_logger()
    cfg = load_config(Path(args.config))

    model_cfg = cfg.get("model", {})
    trans_cfg = cfg.get("transcription", {})
    audio_cfg = cfg.get("audio", {})
    out_cfg = cfg.get("output", {})
    hallucination_patterns = cfg.get("hallucination_patterns", [])

    if args.force:
        out_cfg["skip_existing"] = False
    if args.model:
        model_cfg["name"] = args.model
    if args.language:
        trans_cfg["language"] = args.language
    if args.device:
        model_cfg["device"] = args.device
    if args.no_lrc:
        out_cfg["write_lrc"] = False
    if args.no_srt:
        out_cfg["write_srt"] = False
    if args.no_txt:
        out_cfg["write_txt"] = False
    if args.no_combined:
        out_cfg["write_combined_txt"] = False
    if args.no_normalize:
        audio_cfg["normalize_loudness"] = False

    targets = list(args.targets)
    if not targets:
        print("=" * 60)
        print("  voice2text - 本地离线日语广播剧批量转录工具 (LRC/SRT/TXT)")
        print("=" * 60)
        print()
        print("[使用方法]")
        print("  1. 直接将广播剧文件夹或音频文件拖拽到 一键转录.bat 图标上；")
        print("  2. 或将文件夹/文件拖入此窗口后按回车：")
        print()
        try:
            user_input = input("请输入或拖入目标文件夹/音频路径: ").strip()
        except EOFError:
            user_input = ""
        user_input = user_input.strip('"').strip("'").strip()
        if not user_input:
            print("未输入路径，已退出。")
            return 0
        targets = [user_input]

    exit_code = 0
    for target_str in targets:
        rc = process_target(
            Path(target_str).resolve(),
            logger=logger,
            log_file=log_file,
            model_cfg=model_cfg,
            trans_cfg=trans_cfg,
            audio_cfg=audio_cfg,
            out_cfg=out_cfg,
            hallucination_patterns=hallucination_patterns,
        )
        if rc != 0:
            exit_code = rc
    return exit_code


def process_target(
    target_path: Path,
    logger: logging.Logger,
    log_file: Path,
    model_cfg: Dict,
    trans_cfg: Dict,
    audio_cfg: Dict,
    out_cfg: Dict,
    hallucination_patterns: List[str],
) -> int:
    try:
        root_dir, audio_files = collect_audio_files(
            target_path,
            audio_cfg.get("extensions", [".wav", ".flac", ".mp3", ".m4a", ".m4b"]),
        )
    except Exception as exc:
        logger.error(f"扫描音频失败: {exc}")
        return 1

    if not audio_files:
        logger.warning(f"在 {target_path} 中未找到任何支持的音频文件。")
        return 0

    logger.info("=" * 60)
    logger.info(f"目标路径: {target_path}")
    logger.info(f"发现音频: {len(audio_files)} 个")
    logger.info(
        f"模型配置: {model_cfg.get('name', 'large-v3-turbo')} | "
        f"设备={model_cfg.get('device', 'cuda')} ({model_cfg.get('compute_type', 'float16')}) | "
        f"语言={trans_cfg.get('language', 'ja')}"
    )
    logger.info(f"日志文件: {log_file}")
    logger.info("=" * 60)

    transcriber = LocalWhisperTranscriber(
        model_name=model_cfg.get("name", "large-v3-turbo"),
        device=model_cfg.get("device", "cuda"),
        compute_type=model_cfg.get("compute_type", "float16"),
        prefer_local_cache=model_cfg.get("prefer_local_cache", True),
        hallucination_patterns=hallucination_patterns,
    )
    logger.info(f"模型加载完成 ({transcriber.resolved_source})，耗时 {transcriber.load_seconds:.1f}s")

    transcripts_root = root_dir / "transcripts"
    txt_entries: List[Tuple[str, Path]] = []

    t_all = time.time()
    n_done = 0
    n_skip = 0
    n_fail = 0
    total_cues = 0
    total_audio_sec = 0.0

    for idx, audio_path in enumerate(audio_files, start=1):
        rel_path = audio_path.relative_to(root_dir)
        rel_no_ext = rel_path.with_suffix("")
        txt_path = transcripts_root / rel_path.with_suffix(".txt")
        track_label = str(rel_no_ext).replace("\\", " / ")
        txt_entries.append((track_label, txt_path))

        if should_skip(audio_path, txt_path, out_cfg):
            logger.info(f"[{idx}/{len(audio_files)}] 跳过（已存在）: {rel_path}")
            n_skip += 1
            continue

        logger.info(f"[{idx}/{len(audio_files)}] 正在转录: {rel_path}")
        t0 = time.time()
        try:
            audio_16k = load_audio_16k_mono(
                audio_path,
                normalize_loudness=audio_cfg.get("normalize_loudness", True),
                target_p99=float(audio_cfg.get("target_p99", 0.25)),
                max_gain=float(audio_cfg.get("max_gain", 316.0)),
                ffmpeg_path=audio_cfg.get("ffmpeg_path", ""),
            )
            cues, raw_count, duration = transcriber.transcribe(
                audio_16k,
                language=trans_cfg.get("language", "ja"),
                beam_size=int(trans_cfg.get("beam_size", 5)),
                vad_filter=bool(trans_cfg.get("vad_filter", False)),
                condition_on_previous_text=bool(trans_cfg.get("condition_on_previous_text", False)),
                no_speech_threshold=float(trans_cfg.get("no_speech_threshold", 0.5)),
                compression_ratio_threshold=float(trans_cfg.get("compression_ratio_threshold", 2.0)),
                log_prob_threshold=float(trans_cfg.get("log_prob_threshold", -0.8)),
                word_timestamps=bool(trans_cfg.get("word_timestamps", True)),
                hallucination_silence_threshold=float(
                    trans_cfg.get("hallucination_silence_threshold", 2.0)
                ),
            )

            if out_cfg.get("write_lrc", True):
                write_lrc(
                    cues,
                    audio_path.with_suffix(".lrc"),
                    title=audio_path.stem,
                    silence_clear_sec=float(out_cfg.get("lrc_silence_clear_sec", 1.5)),
                )
            if out_cfg.get("write_srt", True):
                write_srt(cues, audio_path.with_suffix(".srt"))
            if out_cfg.get("write_txt", True):
                write_txt(cues, txt_path, track_label=track_label)

            elapsed = time.time() - t0
            rtf = duration / elapsed if elapsed > 0 else 0.0
            n_done += 1
            total_cues += len(cues)
            total_audio_sec += duration
            logger.info(
                f"[{idx}/{len(audio_files)}] 完成: {rel_path} | 时长={duration:.1f}s | "
                f"台词={len(cues)}条 (原始={raw_count}) | 耗时={elapsed:.1f}s ({rtf:.1f}x 实时)"
            )
        except Exception as exc:
            n_fail += 1
            logger.error(f"[{idx}/{len(audio_files)}] 失败: {rel_path} -> {exc}")

    if out_cfg.get("write_combined_txt", True) and target_path.is_dir():
        combined_path = root_dir / f"{root_dir.name}_原文合集.txt"
        count = write_combined_txt(txt_entries, combined_path)
        if count > 0:
            logger.info(f"已生成合集文本: {combined_path} ({count} 轨)")

    total_elapsed = time.time() - t_all
    logger.info("=" * 60)
    logger.info(
        f"全部任务结束 | 新转录={n_done} | 跳过={n_skip} | 失败={n_fail} | "
        f"新提取台词={total_cues}条 | 总耗时={total_elapsed:.1f}s"
    )
    logger.info("=" * 60)
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
