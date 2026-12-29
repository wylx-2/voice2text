import argparse
import datetime
import logging
import re
import sys
import time
from pathlib import Path

import yaml

from .batch import Batch, gui_event, read_queue
from .job_control import JobCancelled, JobControl
from .lexicon import load_hotwords
from .outputs import Track, collect_audio_files, track_names
from .recognition import RecognitionSession
from .settings import PRESETS, resolve_config
from .storage import clear_recording_cache
from .writers import render_txt, write_combined_txt

TOOL_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = TOOL_ROOT / "config" / "settings.yaml"
LOG_DIR = TOOL_ROOT / "logs"
CHECKPOINT_DIR = LOG_DIR / "checkpoints"

FORMATS = {
    "lrc": ("write_lrc", "LRC 歌词"),
    "srt": ("write_srt", "SRT 字幕"),
    "txt": ("write_txt", "单轨 TXT"),
    "combined": ("write_combined_txt", "合集 TXT"),
    "review": ("write_review", "待校对清单"),
    "diagnostics": ("write_diagnostics", "转录检查"),
}


def setup_logger() -> tuple[logging.Logger, Path]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_file = LOG_DIR / f"run_{ts}.log"
    logger = logging.getLogger("voice2text")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger, log_file


def load_config(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice2text", description="本地离线广播剧 / ASMR / 有声书批量转录")
    parser.add_argument("targets", nargs="*", help="音频文件或文件夹路径")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML 配置文件")
    mode = parser.add_mutually_exclusive_group()
    for flag, value, help_text in (
        ("force", "force", "重新识别并覆盖已选格式"),
        ("skip-existing", "skip", "保留已有文件，仅补导缺少的格式"),
        ("reexport", "reexport", "仅使用匹配的识别缓存，重新断句并覆盖已选格式"),
        ("clear-cache", "clear", "只清理指定音频的新版缓存和断点，保留字幕"),
    ):
        mode.add_argument("--" + flag, dest="mode", action="store_const", const=value, help=help_text)
    parser.add_argument("--model", help="模型名称或目录")
    parser.add_argument("--language", help="识别语言，例如 ja / zh / en / auto")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), help="计算设备")
    parser.add_argument("--preset", choices=PRESETS, help="识别预设")
    parser.add_argument("--stable", action=argparse.BooleanOptionalAction, help="固定解码温度，限制重复词串")
    parser.add_argument("--retry", action=argparse.BooleanOptionalAction, help="对低置信片段做局部复识")
    parser.add_argument("--lexicon", help="UTF-8 词表路径，每行一词，空字符串关闭")
    for option, (_, label) in FORMATS.items():
        parser.add_argument("--" + option, action=argparse.BooleanOptionalAction, help="生成" + label)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, help="轻声响度归一化")
    parser.add_argument("--smart-split", action=argparse.BooleanOptionalAction, help="按词时间、标点和停顿断句")
    parser.add_argument("--gui-events", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--control-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--queue-file", type=Path, help=argparse.SUPPRESS)
    return parser


def configure(args) -> dict:
    cfg = resolve_config(load_config(args.config), args.preset)
    for section, option, value in (
        ("model", "name", args.model), ("model", "device", args.device),
        ("transcription", "language", args.language),
        ("transcription", "stable_decode", args.stable),
        ("transcription", "retry_low_confidence", args.retry),
        ("audio", "normalize_loudness", args.normalize), ("quality", "smart_split", args.smart_split),
    ):
        if value is not None:
            cfg[section][option] = value
    for flag, (key, _) in FORMATS.items():
        if getattr(args, flag) is not None:
            cfg["output"][key] = getattr(args, flag)
    lexicon = args.lexicon if args.lexicon is not None else cfg.get("lexicon_file")
    cfg["transcription"].pop("hotwords", None)
    if lexicon and args.mode != "clear":
        path = Path(lexicon).expanduser()
        if args.lexicon is None:
            path = args.config.parent / path
        cfg["lexicon_file"] = str(path.resolve())
        hints = load_hotwords(path)
        if hints:
            cfg["transcription"]["hotwords"] = hints
    else:
        cfg["lexicon_file"] = ""
    for pattern in cfg.get("hallucination_patterns") or []:
        re.compile(pattern)
    return cfg


def process_target(target: Path, cfg: dict, mode: str, session: RecognitionSession,
                   logger: logging.Logger, gui_events: bool = False, *, batch: Batch | None = None) -> int:
    extensions = cfg["audio"]["extensions"]
    root, files = collect_audio_files(target, extensions, check=batch.check if batch else None)
    if not files:
        logger.warning("在 %s 中未找到支持的音频文件。", target)
        if batch:
            batch.record("failed", error="未找到支持的音频文件")
        return 1
    if mode == "clear":
        count = sum(clear_recording_cache(CHECKPOINT_DIR, path) for path in files)
        logger.info("已为 %d 个音频清理 %d 个缓存或断点文件", len(files), count)
        return 0

    output = cfg["output"]
    protect = mode == "skip"
    names = track_names(target, files, extensions, batch.names_by_dir if batch else None)
    combined = root / f"{target.name}_原文合集.txt"
    build_combined = output["write_combined_txt"]
    if build_combined and protect and combined.is_file() and combined.stat().st_size:
        logger.info("保留已有合集 %s", combined)
        build_combined = False

    parts = []
    clock = batch.clock if batch else time.monotonic
    started = clock()
    done = cached = skipped = failed = total_cues = review = 0
    logger.info("目标路径 %s | 发现音频 %d 个", target, len(files))

    for idx, path in enumerate(files, start=1):
        if batch:
            batch.check()
        rel = str(path.relative_to(root))
        tag = f"[{idx}/{len(files)}]"
        t0 = clock()

        def event(fraction: float, detail: str = "", status: str = "正在转录"):
            if gui_events:
                data = dict(index=idx, total=len(files), fraction=fraction, name=rel, status=status, detail=detail)
                if batch:
                    batch.emit(kind="progress", **data)
                else:
                    gui_event(**data)

        try:
            base = names[path]
            if base == path:
                logger.info("%s 同名音轨保留扩展名以区分输出 %s", tag, rel)
            track = Track.plan(root, base, output)
            pending = track.pending(protect)
            # A queue may include both a directory and a file inside it. Keep each
            # target's own TXT tree and collection, but never overwrite an earlier
            # output twice or run inference twice just because the scopes overlap.
            repeated = batch is not None and path in batch.exported
            if repeated:
                pending = {k: p for k, p in pending.items() if p not in batch.exported[path] or not p.is_file()}
            if not pending and not build_combined:
                logger.info("%s 跳过（已存在） %s", tag, rel)
                skipped += 1
                if batch:
                    batch.record("skipped", path, track.paths)
                event(1, status="已跳过")
                continue
            event(0, status="正在处理")
            logger.info("%s 正在处理 %s", tag, rel)
            recognition_mode = "skip" if repeated and mode == "force" else mode
            cues, duration, from_cache = session.recognize(path, recognition_mode, event)
            if batch:
                batch.check()
            def diagnostic_report():
                from .diagnostics import analyze, render_diagnostics, speech_spans

                event(0.999, "正在检查字幕间隙", "转录检查")
                spans = speech_spans(path, cfg["audio"], batch.check if batch else None)
                findings = analyze(cues, duration, spans)
                logger.info("  ↳ 转录检查共 %d 处提示，其中疑似漏识别 %d 处",
                            len(findings), sum(f.kind == "possible_miss" for f in findings))
                return render_diagnostics(findings, track.label)

            for written in track.write(pending, cues, protect, output["lrc_silence_clear_sec"],
                                       diagnostic_report=diagnostic_report):
                logger.info("  ↳ 已输出文件 %s", written)
            if build_combined:
                parts.append(render_txt(cues, track.label))
            n_review = sum(bool(c.review_reason) for c in cues)
            total_cues += len(cues)
            review += n_review
            cached += int(from_cache)
            done += int(not from_cache)
            label = "缓存导出" if from_cache else "转录完成"
            elapsed = max(0.001, clock() - t0)
            speed = "" if from_cache else f" ({duration / elapsed:.1f}x 实时)"
            logger.info("%s %s %s | 时长=%.2fs | 台词=%d 条 | 待校对=%d 条 | 耗时=%.2fs%s",
                        tag, label, rel, duration, len(cues), n_review, elapsed, speed)
            if batch:
                batch.record("cached" if from_cache else "done", path, track.paths, cues=cues, duration=duration)
            event(1, status=label)
        except JobCancelled:
            raise
        except Exception as exc:
            failed += 1
            logger.error("%s 失败 %s → %s", tag, rel, exc)
            if batch:
                batch.record("failed", path, error=str(exc))
            event(1, status="失败")

    if build_combined:
        if failed:
            logger.warning("有 %d 轨失败，未生成或替换合集，避免漏轨。", failed)
        else:
            if batch:
                batch.check()
            replace_empty = combined.is_file() and combined.stat().st_size == 0
            write_combined_txt(parts, combined, overwrite=not protect or replace_empty)
            logger.info("已生成合集文本 %s (%d 轨)", combined, len(parts))
    if batch and output["write_combined_txt"] and not failed and combined.is_file():
        batch.record("collection", outputs={"combined": combined})
    logger.info("全部任务结束 | 新转录=%d | 缓存导出=%d | 跳过=%d | 失败=%d | 台词=%d | 待校对=%d | 耗时=%.1fs",
                done, cached, skipped, failed, total_cues, review, clock() - started)
    return 2 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.queue_file:
        try:
            args.targets.extend(read_queue(args.queue_file))
        except (ValueError, OSError) as exc:
            print(f"无法读取任务队列，{exc}")
            return 1
    if not args.targets:
        if args.mode == "clear" or args.control_stdin:
            print("请明确指定音频文件或目录。")
            return 1
        try:
            target = input("请输入或拖入目标文件夹/音频路径，然后按回车：").strip().strip('"').strip("'")
        except EOFError:
            return 0
        if not target:
            return 0
        args.targets = [target]

    logger, log_file = setup_logger()
    control = None
    batch = None
    status = "failed"
    try:
        cfg = configure(args)
        mode = args.mode or ("skip" if cfg["output"]["skip_existing"] else "force")
        formats = [label for key, label in FORMATS.values() if cfg["output"][key]]
        if mode != "clear" and not formats:
            logger.error("请至少选择一种输出格式。")
            return 1
        logger.info("日志文件 %s", log_file)
        if mode != "clear":
            logger.info("模型 %s | 设备 %s | 语言 %s | 预设 %s | 输出 %s",
                        cfg["model"]["name"], cfg["model"]["device"], cfg["transcription"]["language"],
                        PRESETS[cfg["preset"]], "、".join(formats))
            opts = cfg["transcription"]
            logger.info("解码 %s | 束宽 %d | 局部复识 %s | 词表 %s",
                        "稳定" if opts["stable_decode"] else "自动", opts["beam_size"],
                        "开启" if opts["retry_low_confidence"] else "关闭",
                        "开启" if opts.get("hotwords") else "关闭")
        targets = [str(p) for p in dict.fromkeys(Path(name).resolve() for name in args.targets)]
        if args.control_stdin:
            control = JobControl()
            control.listen(sys.stdin)
        if mode != "clear":
            batch = Batch(log_file, targets, cfg, mode, args.gui_events, control)
        session = RecognitionSession(cfg, CHECKPOINT_DIR, logger, control=control)
        result = 0
        for index, name in enumerate(targets, 1):
            if batch:
                batch.begin(index, name)
            try:
                rc = process_target(Path(name), cfg, mode, session, logger, args.gui_events, batch=batch)
            except JobCancelled:
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                logger.error("处理目标 %s 失败，%s", name, exc)
                if batch:
                    batch.record("failed", error=str(exc))
                rc = 1
            if batch:
                batch.emit(kind="end", code=rc, counts=batch.finished_tracks)
            result = max(result, rc)
        status = "done" if result == 0 else "failed"
        return result
    except (JobCancelled, KeyboardInterrupt):
        status = "cancelled"
        logger.info("任务已停止，保留已完成文件和分块断点。")
        return 3
    except (OSError, ValueError, AttributeError, TypeError, re.error, yaml.YAMLError) as exc:
        logger.error("配置错误，请检查 %s。%s", args.config, exc)
        return 1
    finally:
        if control:
            control.close()
        if batch:
            batch.finish(status)
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    sys.exit(main())
