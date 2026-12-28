import argparse
import datetime
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from .audio_loader import iter_audio_chunks_16k_mono, probe_audio_duration
from .transcriber import Cue, LocalWhisperTranscriber
from .writers import format_short_time, write_combined_txt, write_lrc, write_srt, write_txt

TOOL_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = TOOL_ROOT / "config" / "settings.yaml"
LOG_DIR = TOOL_ROOT / "logs"
CHECKPOINT_DIR = LOG_DIR / "checkpoints"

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


def _audio_digest(audio_path: Path) -> str:
    st = audio_path.stat()
    sig = f"{str(audio_path.resolve())}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]


def _get_checkpoint_paths(audio_path: Path) -> Tuple[Path, Path]:
    digest = _audio_digest(audio_path)
    return (
        CHECKPOINT_DIR / f"{digest}.part.json",
        CHECKPOINT_DIR / f"{digest}.done.json",
    )


def _load_checkpoint(
    ckpt_path: Path, model_name: str, language: str, normalize: bool
) -> Tuple[float, List[Tuple[float, float, str]]]:
    if not ckpt_path.is_file():
        return 0.0, []
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (
            data.get("model") == model_name
            and data.get("language") == language
            and bool(data.get("normalize")) == bool(normalize)
            and float(data.get("resume_sec", 0.0)) > 0.0
            and isinstance(data.get("raw_items"), list)
        ):
            items = [(float(a), float(b), str(c)) for a, b, c in data["raw_items"]]
            return float(data["resume_sec"]), items
    except Exception:
        pass
    return 0.0, []


def _save_json_atomic(path: Path, payload: dict) -> None:
    try:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        pass


def _prune_done_caches(max_keep: int = 8) -> None:
    try:
        if not CHECKPOINT_DIR.is_dir():
            return
        done_files = sorted(
            CHECKPOINT_DIR.glob("*.done.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_p in done_files[max_keep:]:
            old_p.unlink(missing_ok=True)
    except Exception:
        pass


def _clean_raw_items_standalone(
    raw_items: Sequence[Tuple[float, float, str]],
    hallucination_patterns: Sequence[str],
) -> List[Cue]:
    compiled = [re.compile(p) for p in (hallucination_patterns or [])]
    cleaned: List[Cue] = []
    prev_text: Optional[str] = None
    repeat_count = 0

    for raw_start, raw_end, raw_text in raw_items:
        text = (raw_text or "").strip()
        if not text or any(pat.match(text) for pat in compiled):
            continue
        if text == prev_text:
            repeat_count += 1
            if repeat_count >= 2:
                continue
        else:
            prev_text = text
            repeat_count = 0

        start = max(0.0, float(raw_start))
        if cleaned and start < cleaned[-1].start:
            start = cleaned[-1].start
        end = float(raw_end)
        if end <= start:
            end = start + 0.1
        cleaned.append(Cue(start=start, end=end, text=text))
    return cleaned


def _write_requested_outputs(
    cues: Sequence[Cue],
    audio_path: Path,
    txt_path: Path,
    track_label: str,
    out_cfg: Dict,
) -> List[Path]:
    written: List[Path] = []
    if out_cfg.get("write_lrc", True):
        lrc_out = audio_path.with_suffix(".lrc")
        write_lrc(
            cues,
            lrc_out,
            title=audio_path.stem,
            silence_clear_sec=float(out_cfg.get("lrc_silence_clear_sec", 1.5)),
        )
        written.append(lrc_out)
    if out_cfg.get("write_srt", True):
        srt_out = audio_path.with_suffix(".srt")
        write_srt(cues, srt_out)
        written.append(srt_out)
    if out_cfg.get("write_txt", True):
        write_txt(cues, txt_path, track_label=track_label)
        written.append(txt_path)
    return written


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
        description="离线本地日语广播剧 / ASMR / 有声书批量语音转录工具（输出 LRC / SRT / TXT）",
    )
    parser.add_argument("targets", nargs="*", help="目标广播剧文件夹或音频文件路径（留空则进入交互提示）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="配置文件路径 (YAML)")
    parser.add_argument("--force", action="store_true", help="忽略已有文件与缓存，强制全部重新转录")
    parser.add_argument("--skip-existing", action="store_true", help="跳过已存在输出并启用断点续传")
    parser.add_argument("--model", default=None, help="覆盖配置中的模型名，例如 large-v3-turbo")
    parser.add_argument("--language", default=None, help="覆盖识别语言，例如 ja / zh / en / auto")
    parser.add_argument("--device", default=None, help="覆盖计算设备: cuda / cpu")
    parser.add_argument("--lrc", action="store_true", help="生成 .lrc")
    parser.add_argument("--no-lrc", action="store_true", help="不生成 .lrc")
    parser.add_argument("--srt", action="store_true", help="生成 .srt")
    parser.add_argument("--no-srt", action="store_true", help="不生成 .srt")
    parser.add_argument("--txt", action="store_true", help="生成单轨 .txt")
    parser.add_argument("--no-txt", action="store_true", help="不生成单轨 .txt")
    parser.add_argument("--combined", action="store_true", help="生成汇总合集 .txt")
    parser.add_argument("--no-combined", action="store_true", help="不生成汇总合集 .txt")
    parser.add_argument("--normalize", action="store_true", help="开启 ASMR 响度归一化")
    parser.add_argument("--no-normalize", action="store_true", help="关闭 ASMR 响度归一化")
    args = parser.parse_args(argv)

    logger, log_file = setup_logger()
    cfg = load_config(Path(args.config))

    model_cfg = cfg.get("model", {})
    trans_cfg = cfg.get("transcription", {})
    audio_cfg = cfg.get("audio", {})
    out_cfg = cfg.get("output", {})
    hallucination_patterns = cfg.get("hallucination_patterns", [])

    if args.skip_existing:
        out_cfg["skip_existing"] = True
    if args.force:
        out_cfg["skip_existing"] = False
    if args.model:
        model_cfg["name"] = args.model
    if args.language:
        trans_cfg["language"] = args.language
    if args.device:
        model_cfg["device"] = args.device

    if args.lrc:
        out_cfg["write_lrc"] = True
    if args.no_lrc:
        out_cfg["write_lrc"] = False
    if args.srt:
        out_cfg["write_srt"] = True
    if args.no_srt:
        out_cfg["write_srt"] = False
    if args.txt:
        out_cfg["write_txt"] = True
    if args.no_txt:
        out_cfg["write_txt"] = False
    if args.combined:
        out_cfg["write_combined_txt"] = True
    if args.no_combined:
        out_cfg["write_combined_txt"] = False
    if args.normalize:
        audio_cfg["normalize_loudness"] = True
    if args.no_normalize:
        audio_cfg["normalize_loudness"] = False

    # 兼容未关闭重开的旧版 GUI 窗口（旧版仅传 --no-* 负向参数，若 settings.yaml 中对应项为 false 会导致输出全关）
    if not (out_cfg.get("write_lrc") or out_cfg.get("write_srt") or out_cfg.get("write_txt")):
        any_neg_passed = args.no_lrc or args.no_srt or args.no_txt
        if any_neg_passed and not (args.no_lrc and args.no_srt and args.no_txt):
            if not args.no_lrc:
                out_cfg["write_lrc"] = True
            if not args.no_srt:
                out_cfg["write_srt"] = True
            if not args.no_txt:
                out_cfg["write_txt"] = True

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
    active_fmts: List[str] = []
    if out_cfg.get("write_lrc", True):
        active_fmts.append(".lrc")
    if out_cfg.get("write_srt", True):
        active_fmts.append(".srt")
    if out_cfg.get("write_txt", True):
        active_fmts.append(".txt")
    if not active_fmts:
        logger.error("未启用任何输出格式（.lrc / .srt / .txt 均未勾选），已停止。请至少勾选一种输出格式！")
        return 1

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
    logger.info(f"发现音频: {len(audio_files)} 个 | 输出格式: {', '.join(active_fmts)}")
    logger.info(
        f"模型配置: {model_cfg.get('name', 'large-v3-turbo')} | "
        f"设备={model_cfg.get('device', 'cuda')} ({model_cfg.get('compute_type', 'float16')}) | "
        f"语言={trans_cfg.get('language', 'ja')}"
    )
    logger.info(f"日志文件: {log_file}")
    logger.info("=" * 60)

    transcriber: Optional[LocalWhisperTranscriber] = None

    def _ensure_transcriber() -> LocalWhisperTranscriber:
        nonlocal transcriber
        if transcriber is None:
            transcriber = LocalWhisperTranscriber(
                model_name=model_cfg.get("name", "large-v3-turbo"),
                device=model_cfg.get("device", "cuda"),
                compute_type=model_cfg.get("compute_type", "float16"),
                prefer_local_cache=model_cfg.get("prefer_local_cache", True),
                hallucination_patterns=hallucination_patterns,
            )
            logger.info(
                f"模型加载完成 ({transcriber.resolved_source})，耗时 {transcriber.load_seconds:.1f}s"
            )
        return transcriber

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

        t0 = time.time()
        try:
            chunk_seconds = float(audio_cfg.get("chunk_seconds", 600.0))
            normalize_flag = bool(audio_cfg.get("normalize_loudness", True))
            model_name_used = model_cfg.get("name", "large-v3-turbo")
            lang_used = trans_cfg.get("language", "ja")
            ffmpeg_cfg_path = audio_cfg.get("ffmpeg_path", "")

            part_ckpt_path, done_cache_path = _get_checkpoint_paths(audio_path)

            # 若上次已完成同模型转录但当时未勾选某种新格式（如先出了 .lrc 后补出 .srt），直接秒级导出
            if out_cfg.get("skip_existing", True) and done_cache_path.is_file():
                cached_dur, cached_items = _load_checkpoint(
                    done_cache_path, model_name_used, lang_used, normalize_flag
                )
                if cached_items:
                    logger.info(f"[{idx}/{len(audio_files)}] 正在转录: {rel_path}")
                    cues = _clean_raw_items_standalone(cached_items, hallucination_patterns)
                    written = _write_requested_outputs(
                        cues, audio_path, txt_path, track_label, out_cfg
                    )
                    for wp in written:
                        logger.info(f"  ↳ 已输出文件: {wp}")
                    elapsed = time.time() - t0
                    n_done += 1
                    total_cues += len(cues)
                    total_audio_sec += cached_dur
                    logger.info(
                        f"[{idx}/{len(audio_files)}] 完成 (命中转录缓存秒级导出): {rel_path} | "
                        f"台词={len(cues)}条 | 耗时={elapsed:.2f}s"
                    )
                    continue

            tr = _ensure_transcriber()
            logger.info(f"[{idx}/{len(audio_files)}] 正在转录: {rel_path}")

            est_duration = probe_audio_duration(audio_path, ffmpeg_path=ffmpeg_cfg_path) or 0.0
            is_long_audio = est_duration > (chunk_seconds + 90.0)

            resume_sec = 0.0
            initial_raw_items: List[Tuple[float, float, str]] = []
            if out_cfg.get("skip_existing", True):
                resume_sec, initial_raw_items = _load_checkpoint(
                    part_ckpt_path, model_name_used, lang_used, normalize_flag
                )
                if est_duration > 0 and resume_sec >= est_duration - 5.0:
                    resume_sec = 0.0
                    initial_raw_items = []

            if is_long_audio:
                logger.info(
                    f"  ↳ 音频总长 {format_short_time(est_duration)} ({est_duration:.0f}s)，"
                    f"已启用低内存流式分段转录（每段约 {chunk_seconds / 60.0:.0f} 分钟，支持中断续传）"
                )
            if resume_sec > 0.0:
                logger.info(
                    f"  ↳ 检测到上次未完成的长音频断点，从 {format_short_time(resume_sec)} 处继续转录 "
                    f"（已恢复 {len(initial_raw_items)} 条原始分段）"
                )

            t_infer = time.time()

            def _log_sub_progress(pos_sec: float, count_so_far: int) -> None:
                if est_duration <= 0:
                    return
                pct = min(99.9, max(0.1, (pos_sec / est_duration) * 100.0))
                elapsed_now = max(0.1, time.time() - t_infer)
                done_this_run = max(0.1, pos_sec - resume_sec)
                spd = done_this_run / elapsed_now
                rem_wall = max(0.0, (est_duration - pos_sec) / spd) if spd > 0 else 0.0
                eta_str = (
                    f"~{rem_wall / 60.0:.1f} 分钟"
                    if rem_wall >= 60.0
                    else f"~{rem_wall:.0f} 秒"
                )
                logger.info(
                    f"  ↳ 进度 {pct:5.1f}% [{format_short_time(pos_sec)} / {format_short_time(est_duration)}] | "
                    f"累计分段={count_so_far} | 速度={spd:.1f}x 实时 | 预计剩余 {eta_str}"
                )

            last_raw_snapshot: List[Tuple[float, float, str]] = []

            def _on_chunk_done(
                _c_idx: int,
                _c_start: float,
                c_end: float,
                items_so_far: List[Tuple[float, float, str]],
            ) -> None:
                nonlocal last_raw_snapshot
                last_raw_snapshot = items_so_far
                if is_long_audio:
                    if est_duration <= 0 or c_end < est_duration - 5.0:
                        _save_json_atomic(
                            part_ckpt_path,
                            {
                                "audio_name": audio_path.name,
                                "model": model_name_used,
                                "language": lang_used,
                                "normalize": bool(normalize_flag),
                                "resume_sec": round(float(c_end), 3),
                                "raw_items": items_so_far,
                            },
                        )
                    _log_sub_progress(c_end, len(items_so_far))

            chunk_stream = iter_audio_chunks_16k_mono(
                audio_path,
                chunk_seconds=chunk_seconds,
                start_sec=resume_sec,
                normalize_loudness=normalize_flag,
                target_p99=float(audio_cfg.get("target_p99", 0.25)),
                max_gain=float(audio_cfg.get("max_gain", 316.0)),
                ffmpeg_path=ffmpeg_cfg_path,
            )

            cues, raw_count, duration = tr.transcribe_chunks(
                chunk_stream,
                language=lang_used,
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
                initial_raw_items=initial_raw_items,
                on_progress=_log_sub_progress if est_duration >= 180.0 else None,
                on_chunk_done=_on_chunk_done,
            )
            if est_duration > duration:
                duration = est_duration

            written = _write_requested_outputs(
                cues, audio_path, txt_path, track_label, out_cfg
            )
            for wp in written:
                logger.info(f"  ↳ 已输出文件: {wp}")

            if duration >= 180.0 and last_raw_snapshot:
                _save_json_atomic(
                    done_cache_path,
                    {
                        "audio_name": audio_path.name,
                        "model": model_name_used,
                        "language": lang_used,
                        "normalize": bool(normalize_flag),
                        "resume_sec": round(float(duration), 3),
                        "raw_items": last_raw_snapshot,
                    },
                )
                _prune_done_caches(max_keep=8)

            if part_ckpt_path.is_file():
                part_ckpt_path.unlink(missing_ok=True)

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
