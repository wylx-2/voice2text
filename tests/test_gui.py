import io
import json
import queue
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from src import gui


class Variable:
    """Minimal Tk variable substitute. These tests don't need a display."""

    def __init__(self, value):
        self.set(value)

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def event(**kwargs):
    info = dict(index=1, total=2, fraction=0.5, name="录音.wav", status="处理中", detail="剩余 2 秒")
    return gui.EVENT_PREFIX + json.dumps({**info, **kwargs}) + "\n"


class GuiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.target = Path(temp.name) / "单轨 01.wav"
        self.target.touch()
        self.app = app = gui.Voice2TextApp.__new__(gui.Voice2TextApp)
        app.cfg = {}
        with patch.multiple(gui.tk, StringVar=Variable, BooleanVar=Variable):
            app._init_vars()
        app.var_target.set(str(self.target))
        app.is_running = app._cancelled = False
        app._launch = Mock()
        app._append_log = Mock()
        app.pbar = {"value": 0}
        app.root = Mock()
        app.log_queue = queue.Queue()
        app.btn_start, app.btn_stop, app.btn_save, app.btn_pack, app.btn_reexport = (Mock() for _ in range(5))
        dialogs = patch.object(gui, "messagebox")
        self.addCleanup(dialogs.stop)
        self.dialogs = dialogs.start()

    def test_default_arguments(self):
        self.app._start_job()
        flags = self.app._launch.call_args.args[0]
        for expected in ("--gui-events", "--skip-existing", "--lrc", "--srt", "--no-txt",
                         "--no-combined", "--no-review", "--normalize", "--smart-split"):
            self.assertIn(expected, flags)
        self.assertEqual(flags[flags.index("--device") + 1], "auto")
        self.assertEqual(flags[flags.index("--preset") + 1], "custom")
        self.dialogs.askyesno.assert_not_called()

    def test_cli_round_trip_skips_matching_outputs_without_loading_a_model(self):
        from src import cli

        self.target.with_suffix(".lrc").write_text("手工歌词", encoding="utf-8")
        self.target.with_suffix(".srt").write_text("手工字幕", encoding="utf-8")
        self.app._start_job()
        command = self.app._launch.call_args.args[0]
        config = self.target.with_suffix(".yaml")
        config.write_text("{}", encoding="utf-8")
        args = cli.build_parser().parse_args(command[1:] + ["--config", str(config)])
        session = Mock()
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            result = cli.process_target(
                Path(args.targets[0]), cli.configure(args), args.mode, session, Mock(), args.gui_events
            )
        self.assertEqual(result, 0)
        session.recognize.assert_not_called()
        percent, count, status = gui.progress_from_line(stdout.getvalue())
        self.assertEqual((percent, count), (100, "1 / 1"))
        self.assertIn("跳过", status)

    def test_combined_or_review_alone(self):
        app = self.app
        app.var_lrc.set(False)
        app.var_srt.set(False)
        app._start_job()
        self.dialogs.showwarning.assert_called_once()
        app._launch.assert_not_called()
        for flag, var in (("--combined", app.var_combined), ("--review", app.var_review)):
            var.set(True)
            app._start_job()
            self.assertIn(flag, app._launch.call_args.args[0])
            var.set(False)

    def test_asmr_defaults_and_manual_override_are_saved(self):
        app = self.app
        app.var_norm.set(False)
        app.var_preset.set(gui.PRESETS["asmr"])
        app._on_preset_changed(None)
        self.assertTrue(app.var_norm.get())
        app.var_norm.set(False)
        app.var_smart_split.set(False)
        app.var_review.set(True)
        app._start_job()
        flags = app._launch.call_args.args[0]
        self.assertIn("--no-normalize", flags)
        self.assertIn("--no-smart-split", flags)
        self.assertEqual(flags[flags.index("--preset") + 1], "asmr")
        with patch.object(gui, "CONFIG_PATH", self.target.with_suffix(".yaml")):
            app._save_settings()
            config = gui.load_yaml_config()
        self.assertEqual(config["preset"], "asmr")
        self.assertTrue(config["output"]["write_review"])
        self.assertFalse(config["quality"]["smart_split"])
        self.assertFalse(config["audio"]["normalize_loudness"])

    def test_overwrite_modes_require_confirmation_and_are_exclusive(self):
        for skip, reexport, expected in ((True, True, "--reexport"), (False, True, "--reexport"),
                                         (False, False, "--force")):
            self.app.var_skip.set(skip)
            self.app._launch.reset_mock()
            self.dialogs.askyesno.return_value = False
            self.app._start_job(reexport)
            self.app._launch.assert_not_called()
            self.dialogs.askyesno.return_value = True
            self.app._start_job(reexport)
            args = self.app._launch.call_args.args[0]
            self.assertEqual(set(args) & {"--force", "--skip-existing", "--reexport"}, {expected})

    def test_partial_progress_and_invalid_events(self):
        percent, count, label = gui.progress_from_line(event(index=2))
        self.assertEqual((percent, count), (75.0, "1 / 2"))
        self.assertIn("剩余 2 秒", label)
        self.assertIn("录音.wav", label)
        for invalid in ("[1/1] 跳过（已存在）: 录音.wav", "@@V2T@@{", event(fraction=float("nan")),
                        event(fraction=1.01), event(index=0), event(total=0), event(index=3)):
            self.assertIsNone(gui.progress_from_line(invalid))

    def test_skip_cache_and_terminal_progress(self):
        app = self.app
        app._current_job_kind = "reexport"
        app._set_running(True)
        app.btn_reexport.configure.assert_called_with(state=gui.tk.DISABLED)
        app.log_queue.put(("line", "普通日志\n"))
        app.log_queue.put(("line", event(status="跳过", fraction=1)))
        app._poll_queue()
        self.assertEqual(app.pbar["value"], 50)
        app.log_queue.put(("line", event(index=2, fraction=1, status="读取缓存完成")))
        app._poll_queue()
        self.assertEqual(app.pbar["value"], 100)
        self.assertEqual(app.var_progress_text.get(), "2 / 2")
        app.log_queue.put(("done", 0))
        app._poll_queue()
        self.assertIn("缓存重导完成", app.var_status.get())
        app._append_log.assert_called_once_with("普通日志\n")
        self.assertFalse(app.is_running)
        app.btn_reexport.configure.assert_called_with(state=gui.tk.NORMAL)

    def test_failure_and_cancel_status(self):
        for job, expected in (("pack", "模型"), ("reexport", "缓存"), ("transcribe", "退出码")):
            self.app._current_job_kind = job
            self.app._finish_job(1)
            self.assertIn(expected, self.app.var_status.get())
        self.app._cancelled = True
        self.app._finish_job(1)
        self.assertIn("手动停止", self.app.var_status.get())

    def test_queue_progress_and_pause_confirmation(self):
        app = self.app
        app.workspace, app.proc, app.btn_pause = Mock(), Mock(), Mock()
        app.proc.poll.return_value = None
        app._handle_line(event(batch_index=2, batch_total=4))
        self.assertEqual(app.pbar["value"], 31.25)
        app._toggle_pause()
        self.assertEqual(app._pause_state, "pausing")
        app.proc.stdin.write.assert_called_once_with("pause\n")
        app._handle_line('@@V2T@@{"control":"paused"}')
        self.assertEqual(app._pause_state, "paused")
        app._toggle_pause()
        app.proc.stdin.write.assert_called_with("resume\n")
        app._handle_line('@@V2T@@{"control":"running"}')
        self.assertEqual(app._pause_state, "running")
        app.is_running = True
        app._stop_job()
        app.proc.stdin.write.assert_called_with("stop\n")
        app.proc.terminate.assert_not_called()
        app.root.after.assert_called_once()

    def test_restored_queue_never_implicitly_overwrites(self):
        app = self.app
        app.var_skip.set(False)
        app._apply_options(dict(preset="drama", model="medium", device="cpu", language="zh",
                                normalize=False, smart_split=False, formats=["write_srt", "write_review"]))
        self.assertTrue(app.var_skip.get())
        self.assertEqual(app._selected_lang_code(), "zh")
        self.assertEqual(app._selected_preset(), "drama")
        self.assertEqual(app.var_model.get(), "medium")
        self.assertEqual(app.var_device.get(), "cpu")
        self.assertFalse(app.var_norm.get())
        self.assertEqual([key for key, _, var in app._formats() if var.get()], ["srt", "review"])

    def test_manifest_is_ordered_and_removed_after_worker_exit(self):
        observed = {}
        names = [str(self.target.parent / f"临时音频 {i}.wav") for i in range(800)]
        proc = Mock(stdout=[], stdin=io.StringIO())
        proc.wait.return_value = 0

        def launch(cmd, **kwargs):
            path = Path(cmd[cmd.index("--queue-file") + 1])
            observed.update(path=path, names=json.loads(path.read_text("utf8")), stdin=kwargs["stdin"])
            return unittest.mock.MagicMock(__enter__=Mock(return_value=proc))

        with patch("src.gui.subprocess.Popen", side_effect=launch):
            self.app._run_worker(["python", "-m", "src.cli"], {}, names)
        self.assertEqual(observed["names"], names)
        self.assertFalse(observed["path"].exists())
        self.assertEqual(observed["stdin"], gui.subprocess.PIPE)
        self.assertEqual(self.app.log_queue.get_nowait(), ("ready", None))
        self.assertEqual(self.app.log_queue.get_nowait(), ("done", 0))

    def test_missing_history_files_and_ambiguous_audio(self):
        from src.workspace import matching_audio, unique_paths

        name = self.target.with_suffix(".srt")
        self.assertEqual(matching_audio(name), self.target)
        second = self.target.with_suffix(".mp3")
        second.touch()
        self.assertIsNone(matching_audio(name))
        self.assertEqual(matching_audio(Path(str(second) + ".srt")), second)
        self.assertEqual(unique_paths([second, self.target, second]), [second, self.target])

    def test_manual_txt_open_finds_only_the_matching_nested_report(self):
        from src.workspace import TaskWorkspace, matching_review

        root = self.target.parent
        rel = Path("CD2/01.wav.txt")
        txt = root / "transcripts" / rel
        report = root / "reviews" / rel
        for path in (txt, report, root / "reviews" / rel.name):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with patch("src.workspace.filedialog.askopenfilename", return_value=str(txt)), \
                patch("src.editor.open_editor") as open_editor:
            TaskWorkspace.open_file(Mock())
            self.assertEqual(open_editor.call_args.kwargs["review_path"], report)
        self.assertIsNone(matching_review(report))
        self.assertIsNone(matching_review(root / rel.name))
        self.assertIsNone(matching_review(txt.with_name("02.txt")))

    def test_result_passes_timed_indices_to_the_editor(self):
        from src.workspace import TaskWorkspace

        panel = Mock()
        panel._selected_result.return_value = {
            "outputs": {"txt": str(self.target.with_suffix(".txt"))},
            "review_indices": [2], "review_times": [4.5],
        }
        with patch("src.editor.open_editor") as open_editor:
            TaskWorkspace.open_result(panel, "txt")
        self.assertEqual(open_editor.call_args.kwargs["review_indices"], [2])
        self.assertEqual(open_editor.call_args.kwargs["review_times"], [4.5])

if __name__ == "__main__":
    unittest.main()
