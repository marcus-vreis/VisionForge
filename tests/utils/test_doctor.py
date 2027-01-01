"""Tests for visionforge.utils.doctor — all subprocess calls are mocked."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from visionforge.utils.doctor import (
    build_install_command,
    check_python,
    checkout_version,
    detect_driver_cuda,
    package_in_checkout,
    probe_torch,
    run_doctor,
    select_wheel_tag,
    torch_swap_steps,
)

# ---------------------------------------------------------------------------
# select_wheel_tag
# ---------------------------------------------------------------------------


class TestSelectWheelTag:
    @pytest.mark.parametrize(
        ("driver_ver", "expected_tag"),
        [
            ("12.6", "cu126"),
            ("12.7", "cu126"),  # between 12.6 and 12.8 → cu126
            ("12.8", "cu128"),
            ("12.9", "cu128"),
            ("13.0", "cu130"),
            ("13.3", "cu130"),  # above highest supported → clamp to cu130
            # Any CUDA 12 driver runs cu126 by minor version compatibility; the
            # cu118/cu121/cu124 extras are gone (ADR-209).
            ("12.5", "cu126"),
            ("12.4", "cu126"),
            ("12.1", "cu126"),
            ("12.0", "cu126"),  # edge: the first CUDA 12 driver
            ("11.8", "cpu"),  # a CUDA 11 driver has no extra left → cpu
            ("11.2", "cpu"),
            (None, "cpu"),  # no GPU detected → cpu
        ],
    )
    def test_mapping(self, driver_ver: str | None, expected_tag: str) -> None:
        assert select_wheel_tag(driver_ver) == expected_tag

    def test_blackwell_drivers_get_cu128_not_an_older_wheel(self) -> None:
        """RTX 50-series is compute capability 12.0, and no wheel before cu128
        ships an sm_120 kernel.

        An earlier build imports fine and reports the GPU, then fails at the
        first kernel launch — exactly the silent misconfiguration doctor exists
        to prevent, so the mapping must not stop below cu128.
        """
        assert select_wheel_tag("12.8") == "cu128"
        assert select_wheel_tag("12.9") == "cu128"
        assert select_wheel_tag("13.0") == "cu130"


# ---------------------------------------------------------------------------
# detect_driver_cuda
# ---------------------------------------------------------------------------


class TestDetectDriverCuda:
    def _make_result(self, stdout: str, returncode: int = 0) -> MagicMock:
        r = MagicMock()
        r.stdout = stdout
        r.returncode = returncode
        return r

    def test_parses_cuda_version_from_smi_header(self) -> None:
        output = (
            "+-----------------------------------------------------------------------------------------+\n"
            "| NVIDIA-SMI 560.35.03              Driver Version: 560.35.03      CUDA Version: 12.4     |\n"
            "+-----------------------------------------------------------------------------------------+\n"
        )
        with patch("subprocess.run", return_value=self._make_result(output)):
            assert detect_driver_cuda() == "12.4"

    def test_returns_none_on_file_not_found(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert detect_driver_cuda() is None

    def test_returns_none_on_nonzero_exit(self) -> None:
        with patch("subprocess.run", return_value=self._make_result("", returncode=1)):
            assert detect_driver_cuda() is None

    def test_returns_none_on_empty_output(self) -> None:
        with patch("subprocess.run", return_value=self._make_result("")):
            assert detect_driver_cuda() is None

    def test_returns_none_on_malformed_output(self) -> None:
        with patch(
            "subprocess.run",
            return_value=self._make_result("no version info here at all"),
        ):
            assert detect_driver_cuda() is None

    def test_parses_umd_version_from_driver_6xx_header(self) -> None:
        """Driver 6xx renamed the field, which used to read as "no GPU at all"."""
        output = (
            "+-----------------------------------------------------------------------------------------+\n"
            "| NVIDIA-SMI 610.74                 KMD Version: 610.74        CUDA UMD Version: 13.3     |\n"
            "+-----------------------------------------------------------------------------------------+\n"
        )
        with patch("subprocess.run", return_value=self._make_result(output)):
            assert detect_driver_cuda() == "13.3"

    def test_driver_6xx_still_selects_a_cuda_wheel(self) -> None:
        """The bug's real cost: a CUDA machine being told to install cpu torch."""
        assert select_wheel_tag("13.3") == "cu130"

    def test_parses_version_with_single_digit_minor(self) -> None:
        output = (
            "| NVIDIA-SMI 500.00    Driver Version: 500.00    CUDA Version: 11.8 |\n"
        )
        with patch("subprocess.run", return_value=self._make_result(output)):
            assert detect_driver_cuda() == "11.8"


# ---------------------------------------------------------------------------
# build_install_command
# ---------------------------------------------------------------------------


class TestBuildInstallCommand:
    """The fix has to replace the torch that is already here (ADR-107).

    Since ADR-106 the first install always brings a torch — `ultralytics` pulls
    one from PyPI, and on Windows PyPI only has CPU builds. The old advice,
    `pip install "visionforge-studio[cu128]" --index-url …/cu128`, then printed
    "Requirement already satisfied: torch>=2.3" and changed nothing, so a GPU
    user who answered `y` to `--fix` kept training on the CPU.
    """

    @pytest.mark.parametrize("tag", ["cpu", "cu126", "cu128", "cu130"])
    def test_removes_then_installs_from_that_index(self, tag: str) -> None:
        commands, url = build_install_command(tag)

        assert url == f"https://download.pytorch.org/whl/{tag}"
        assert commands == [
            "pip uninstall -y torch torchvision",
            f"pip install torch torchvision --index-url {url}",
        ]

    def test_never_reinstalls_the_package_itself(self) -> None:
        """It is already installed — that is how doctor is running — and it is
        not on the PyTorch index, so naming it there could only fail."""
        commands, _ = build_install_command("cu128")

        assert not any("visionforge" in line for line in commands)

    def test_one_command_per_line(self) -> None:
        """Windows PowerShell 5.1 has no `&&`, so a chained line would fail
        exactly where most of these users are."""
        commands, _ = build_install_command("cu128")

        assert not any("&&" in line for line in commands)


class TestTorchSwapSteps:
    """What `--fix` actually executes, and into which environment."""

    def test_uses_this_interpreters_pip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Not whatever `pip` is first on PATH: with the venv not activated that
        is another Python, and the CUDA build lands where nothing imports it."""
        monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())

        uninstall, install = torch_swap_steps("cu128")

        assert uninstall[:3] == [sys.executable, "-m", "pip"]
        assert uninstall[3:] == ["uninstall", "-y", "torch", "torchvision"]
        assert install[:3] == [sys.executable, "-m", "pip"]
        assert install[-2:] == ["--index-url", "https://download.pytorch.org/whl/cu128"]

    def test_falls_back_to_uv_where_there_is_no_pip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`uv venv` makes environments without pip; the dev checkout is one."""
        monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
        monkeypatch.setattr("shutil.which", lambda _name: "C:/bin/uv.exe")

        uninstall, install = torch_swap_steps("cu128")

        assert uninstall[:3] == ["C:/bin/uv.exe", "pip", "uninstall"]
        assert uninstall[-2:] == ["--python", sys.executable]
        assert install[-2:] == ["--python", sys.executable]
        assert "--index-url" in install

    def test_uninstall_runs_first_and_the_install_decides_the_exit_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from visionforge.utils import doctor

        calls: list[list[str]] = []

        def fake_run(argv: list[str], check: bool) -> MagicMock:
            calls.append(argv)
            result = MagicMock()
            # A torch that is not there to remove is fine; the install failing
            # is what the caller has to hear about.
            result.returncode = 1 if "uninstall" in argv else 0
            return result

        monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())
        monkeypatch.setattr(doctor.subprocess, "run", fake_run)

        code = doctor._run_install("cu128")

        assert code == 0
        assert "uninstall" in calls[0]
        assert "install" in calls[1]
        assert "uninstall" not in calls[1]

    @pytest.mark.parametrize("install_code", [0, 1])
    def test_a_failed_fix_is_not_exit_zero(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        install_code: int,
    ) -> None:
        """The torch worked before: uninstalled and not replaced, it is now gone."""
        from visionforge.utils import doctor

        monkeypatch.setattr(doctor, "detect_driver_cuda", lambda: "13.0")
        monkeypatch.setattr(doctor, "mps_available", lambda: False)
        monkeypatch.setattr(
            doctor,
            "probe_torch",
            lambda: {
                "importable": True,
                "version": "2.7.0+cu126",
                "cuda_available": True,
                "cuda_build": "12.6",
            },
        )
        ran: list[str] = []

        def fake_run(argv: list[str], check: bool) -> MagicMock:
            step = "uninstall" if "uninstall" in argv else "install"
            ran.append(step)
            return MagicMock(returncode=install_code if step == "install" else 0)

        monkeypatch.setattr(doctor.subprocess, "run", fake_run)

        code = run_doctor(fix=True, confirm_fn=lambda _prompt: True)

        assert ran == ["uninstall", "install"]
        assert code == install_code
        last = capsys.readouterr().out.strip().splitlines()[-1]
        assert last.startswith("[FAIL]") == bool(install_code)

    def test_the_distribution_name_is_not_the_import_name(self) -> None:
        """Plain `visionforge` on PyPI is an unrelated project; pointing users
        at it would install someone else's package."""
        from visionforge.utils.doctor import _DIST_NAME

        assert _DIST_NAME == "visionforge-studio"


# ---------------------------------------------------------------------------
# probe_torch
# ---------------------------------------------------------------------------


class TestProbeTorch:
    def test_torch_not_importable(self) -> None:
        with patch("importlib.util.find_spec", return_value=None):
            result = probe_torch()
        assert result["importable"] is False
        assert result["version"] == "unknown"
        assert result["cuda_available"] is False

    def test_torch_importable_cuda_not_available(self) -> None:
        fake_torch = MagicMock()
        fake_torch.__version__ = "2.3.0"
        fake_torch.cuda.is_available.return_value = False

        fake_spec = MagicMock()
        with (
            patch("importlib.util.find_spec", return_value=fake_spec),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            result = probe_torch()

        assert result["importable"] is True
        assert result["version"] == "2.3.0"
        assert result["cuda_available"] is False

    def test_torch_importable_cuda_available(self) -> None:
        fake_torch = MagicMock()
        fake_torch.__version__ = "2.4.0+cu124"
        fake_torch.cuda.is_available.return_value = True

        fake_spec = MagicMock()
        with (
            patch("importlib.util.find_spec", return_value=fake_spec),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            result = probe_torch()

        assert result["importable"] is True
        assert result["cuda_available"] is True


# ---------------------------------------------------------------------------
# check_python
# ---------------------------------------------------------------------------


class TestCheckPython:
    def test_reports_a_version_string(self) -> None:
        result = check_python()
        assert isinstance(result["version"], str)
        assert isinstance(result["ok"], bool)
        assert result["version"]

    def test_python_311_reports_not_ok(self) -> None:
        with patch.object(sys, "version_info", (3, 11, 9, "final", 0)):
            result = check_python()
        assert result["ok"] is False
        assert "3.11" in result["version"]

    def test_python_312_reports_ok(self) -> None:
        with patch.object(sys, "version_info", (3, 12, 0, "final", 0)):
            result = check_python()
        assert result["ok"] is True

    def test_python_313_reports_ok(self) -> None:
        with patch.object(sys, "version_info", (3, 13, 0, "final", 0)):
            result = check_python()
        assert result["ok"] is True

    def test_the_floor_matches_pyproject(self) -> None:
        # The doctor and the installer must refuse the same interpreters: a
        # doctor that says "OK" on a Python pip would refuse is worse than none.
        import tomllib
        from pathlib import Path

        from visionforge.utils.doctor import MIN_PYTHON

        root = Path(__file__).resolve().parents[2]
        spec = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        floor = spec["project"]["requires-python"]
        assert floor == f">={MIN_PYTHON[0]}.{MIN_PYTHON[1]}"

    def test_the_doctor_fails_below_the_floor_and_names_it(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with (
            patch.object(sys, "version_info", (3, 11, 9, "final", 0)),
            patch("subprocess.run", side_effect=FileNotFoundError),
            patch("importlib.util.find_spec", return_value=None),
        ):
            code = run_doctor(fix=False)
        out = capsys.readouterr().out
        assert "[FAIL] Python 3.11.9" in out
        assert "(requires >=3.12)" in out
        assert code == 1


# ---------------------------------------------------------------------------
# run_doctor
# ---------------------------------------------------------------------------


class TestRunDoctor:
    def _make_smi_output(self, ver: str) -> MagicMock:
        r = MagicMock()
        r.stdout = (
            f"| NVIDIA-SMI 560.00  Driver Version: 560.00  CUDA Version: {ver} |\n"
        )
        r.returncode = 0
        return r

    def test_cuda_11_driver_is_told_to_update_not_just_cpu(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """With the CUDA 11 extras gone (ADR-209), a GPU on an old driver gets
        the CPU wheel; the report must say why and what brings the GPU back."""
        with (
            patch("subprocess.run", return_value=self._make_smi_output("11.8")),
            patch("importlib.util.find_spec", return_value=None),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())

        out = capsys.readouterr().out
        assert "Recommended wheel: cpu" in out
        assert "[WARN] CUDA driver 11.8 is older than CUDA 12" in out
        assert "525.60" in out

    def test_cuda_12_driver_gets_no_update_warning(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.0")),
            patch("importlib.util.find_spec", return_value=None),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())

        out = capsys.readouterr().out
        assert "Recommended wheel: cu126" in out
        assert "older than CUDA 12" not in out

    def test_fix_false_never_calls_confirm_or_install(self) -> None:
        confirm = MagicMock()
        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.4")),
            patch("importlib.util.find_spec", return_value=None),
            patch("visionforge.utils.doctor._run_install") as mock_install,
        ):
            run_doctor(fix=False, confirm_fn=confirm)

        confirm.assert_not_called()
        mock_install.assert_not_called()

    def test_fix_true_confirm_yes_calls_install(self) -> None:
        confirm = MagicMock(return_value=True)
        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.4")),
            patch("importlib.util.find_spec", return_value=None),
            patch("visionforge.utils.doctor._run_install") as mock_install,
        ):
            run_doctor(fix=True, confirm_fn=confirm)

        confirm.assert_called_once()
        mock_install.assert_called_once()
        # A CUDA 12.4 driver gets cu126 (minor version compatibility, ADR-209)
        call_args = mock_install.call_args
        assert "cu126" in call_args[0][0]

    def test_fix_true_confirm_no_does_not_install(self) -> None:
        confirm = MagicMock(return_value=False)
        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.4")),
            patch("importlib.util.find_spec", return_value=None),
            patch("visionforge.utils.doctor._run_install") as mock_install,
        ):
            run_doctor(fix=True, confirm_fn=confirm)

        confirm.assert_called_once()
        mock_install.assert_not_called()

    def test_report_always_prints_install_command(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The install command must appear in the report even without --fix
        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.6")),
            patch("importlib.util.find_spec", return_value=None),
            patch("visionforge.utils.doctor._run_install"),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())

        out = capsys.readouterr().out
        assert "cu126" in out
        assert "pip install" in out
        assert "https://download.pytorch.org/whl/cu126" in out

    def test_no_gpu_recommends_cpu(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            patch("subprocess.run", side_effect=FileNotFoundError),
            patch("importlib.util.find_spec", return_value=None),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())

        out = capsys.readouterr().out
        assert "Recommended wheel: cpu" in out

    def test_verdict_gpu_driver_but_cpu_torch_is_not_ok(self) -> None:
        """CUDA driver present but torch.cuda.is_available() False → exit code 1."""
        fake_torch = MagicMock()
        fake_torch.__version__ = "2.3.0+cpu"
        fake_torch.cuda.is_available.return_value = False
        fake_spec = MagicMock()

        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.4")),
            patch("importlib.util.find_spec", return_value=fake_spec),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            exit_code = run_doctor(fix=False, confirm_fn=MagicMock())

        assert exit_code == 1

    def test_verdict_gpu_driver_but_cpu_torch_prints_reinstall_warning(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Report must flag the CPU-torch-on-GPU-machine mismatch."""
        fake_torch = MagicMock()
        fake_torch.__version__ = "2.3.0+cpu"
        fake_torch.cuda.is_available.return_value = False
        fake_spec = MagicMock()

        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.4")),
            patch("importlib.util.find_spec", return_value=fake_spec),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())

        out = capsys.readouterr().out
        # Must flag the mismatch and recommend reinstalling with GPU extra
        assert (
            "reinstall" in out.lower()
            or "gpu extra" in out.lower()
            or "mismatch" in out.lower()
        )

    @staticmethod
    def _cuda_torch(version: str, build: str) -> MagicMock:
        fake = MagicMock()
        fake.__version__ = version
        fake.cuda.is_available.return_value = True
        fake.version.cuda = build
        return fake

    def test_a_right_install_is_never_told_to_uninstall(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The fix now starts with `pip uninstall` (ADR-107). Printing that to
        someone whose CUDA build is already the one this driver calls for would
        be advice to break a working setup."""
        with (
            patch("subprocess.run", return_value=self._make_smi_output("13.3")),
            patch("importlib.util.find_spec", return_value=MagicMock()),
            patch.dict(
                sys.modules, {"torch": self._cuda_torch("2.14.1+cu130", "13.0")}
            ),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())

        out = capsys.readouterr().out
        assert "keep the current install" in out
        assert "uninstall" not in out

    def test_an_older_cuda_build_still_gets_the_commands(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """ "Runs on GPU" is not enough: an older build on an RTX 50 imports,
        reports the GPU, and fails at the first kernel launch."""
        with (
            patch("subprocess.run", return_value=self._make_smi_output("13.3")),
            patch("importlib.util.find_spec", return_value=MagicMock()),
            patch.dict(sys.modules, {"torch": self._cuda_torch("2.4.0+cu124", "12.4")}),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())

        out = capsys.readouterr().out
        assert "Recommended wheel: cu130" in out
        assert "--index-url https://download.pytorch.org/whl/cu130" in out

    def test_all_ok_returns_zero(self) -> None:
        fake_torch = MagicMock()
        fake_torch.__version__ = "2.4.0+cu124"
        fake_torch.cuda.is_available.return_value = True
        fake_spec = MagicMock()

        with (
            patch("subprocess.run", return_value=self._make_smi_output("12.4")),
            patch("importlib.util.find_spec", return_value=fake_spec),
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch.object(sys, "version_info", (3, 13, 0, "final", 0)),
        ):
            exit_code = run_doctor(fix=False, confirm_fn=MagicMock())

        assert exit_code == 0


# ---------------------------------------------------------------------------
# CLI dispatch
# ---------------------------------------------------------------------------


class TestDoctorCLIDispatch:
    def test_doctor_subcommand_wired(self) -> None:
        """Calling main() with 'doctor' must not raise and must not shell out."""
        from visionforge.__main__ import main

        with (
            patch("sys.argv", ["visionforge", "doctor"]),
            patch("subprocess.run", return_value=MagicMock(stdout="", returncode=1)),
            patch("importlib.util.find_spec", return_value=None),
            patch("visionforge.utils.doctor._run_install") as mock_install,
            pytest.raises(SystemExit) as exc_info,
        ):
            main()

        mock_install.assert_not_called()
        # exit code 0 or 1 are both valid; what matters is we reached sys.exit()
        assert exc_info.value.code in (0, 1)

    def test_doctor_fix_confirm_no_does_not_install(self) -> None:
        """--fix with user declining must not run the install."""
        from visionforge.__main__ import main

        with (
            patch("sys.argv", ["visionforge", "doctor", "--fix"]),
            patch("subprocess.run", return_value=MagicMock(stdout="", returncode=1)),
            patch("importlib.util.find_spec", return_value=None),
            patch("visionforge.utils.doctor._run_install") as mock_install,
            # Patch the confirm helper that __main__ passes in
            patch("visionforge.utils.doctor._default_confirm", return_value=False),
            pytest.raises(SystemExit),
        ):
            main()

        mock_install.assert_not_called()


class TestGpuDetectedWithoutNvidiaSmi:
    """nvidia-smi is simply absent from PATH on plenty of working GPU machines.

    doctor used to derive its whole recommendation from that one probe, so it
    told a researcher with a functioning RTX card to install the CPU wheel —
    and then printed "environment looks good" underneath. The torch probe knows
    better and is now consulted first.
    """

    def _run(self, capsys: pytest.CaptureFixture[str]) -> str:
        run_doctor(fix=False)
        out: str = capsys.readouterr().out
        return out

    def test_reports_the_gpu_and_keeps_the_working_install(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("visionforge.utils.doctor.detect_driver_cuda", lambda: None)
        monkeypatch.setattr(
            "visionforge.utils.doctor.probe_torch",
            lambda: {
                "importable": True,
                "version": "2.11.0+cu128",
                "cuda_available": True,
                "cuda_build": "12.8",
            },
        )
        out = self._run(capsys)
        assert "GPU usable via torch" in out
        assert "keep the current install" in out
        # The bug in one line: never send a working GPU user to the CPU wheel.
        assert '".[cpu]"' not in out

    def test_still_recommends_cpu_when_there_is_no_gpu_at_all(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("visionforge.utils.doctor.detect_driver_cuda", lambda: None)
        monkeypatch.setattr(
            "visionforge.utils.doctor.probe_torch",
            lambda: {
                "importable": True,
                "version": "2.11.0+cpu",
                "cuda_available": False,
                "cuda_build": None,
            },
        )
        out = self._run(capsys)
        assert "No CUDA-capable GPU detected" in out
        assert "Recommended wheel: cpu" in out


class TestCheckoutDetection:
    """A checkout is a checkout, whatever metadata Python finds first.

    Running the GUI with ``src`` on ``sys.path`` (``uvicorn --app-dir src``) made a
    stale ``src/visionforge_studio.egg-info`` shadow the editable install's
    metadata; the GUI then thought it was a PyPI install, offered the update
    button, and the update replaced the checkout's environment.
    """

    @staticmethod
    def _layout(root: Path, project_name: str) -> Path:
        package = root / "src" / "visionforge"
        package.mkdir(parents=True)
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "{project_name}"\nversion = "0.1.0"\n', encoding="utf-8"
        )
        return package

    def test_a_package_under_our_checkout_is_from_source(self, tmp_path: Path) -> None:
        assert package_in_checkout(self._layout(tmp_path, "visionforge-studio"))

    def test_another_project_around_it_does_not_count(self, tmp_path: Path) -> None:
        assert not package_in_checkout(self._layout(tmp_path, "something-else"))

    def test_an_installed_package_is_not_from_source(self, tmp_path: Path) -> None:
        package = tmp_path / "Lib" / "site-packages" / "visionforge"
        package.mkdir(parents=True)
        assert not package_in_checkout(package)

    def test_the_checkout_wins_over_metadata_without_the_editable_flag(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import visionforge.utils.doctor as doctor

        monkeypatch.setattr(doctor, "_editable_metadata", lambda: False)
        monkeypatch.setattr(doctor, "package_in_checkout", lambda path=None: True)
        assert doctor.installed_from_source()


class TestCheckoutVersion:
    """A checkout reports the version of its own pyproject.toml.

    The installed metadata is written at ``pip install -e .`` time and goes stale
    as soon as the checkout is bumped or pulled; the GUI then compared the old
    number against PyPI and offered "update available, git pull" forever.
    """

    @staticmethod
    def _layout(root: Path, version: str, name: str = "visionforge-studio") -> Path:
        package = root / "src" / "visionforge"
        package.mkdir(parents=True)
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "{version}"\n'
            '\n[tool.bumpversion]\ncurrent_version = "9.9.9"\n',
            encoding="utf-8",
        )
        return package

    def test_reads_the_version_of_the_checkout_pyproject(self, tmp_path: Path) -> None:
        assert checkout_version(self._layout(tmp_path, "0.15.0")) == "0.15.0"

    def test_ignores_another_project_and_installed_packages(
        self, tmp_path: Path
    ) -> None:
        assert (
            checkout_version(
                self._layout(tmp_path / "other", "1.2.3", name="something-else")
            )
            is None
        )
        installed = tmp_path / "Lib" / "site-packages" / "visionforge"
        installed.mkdir(parents=True)
        assert checkout_version(installed) is None

    def test_a_pyproject_without_a_static_version_gives_none(
        self, tmp_path: Path
    ) -> None:
        package = self._layout(tmp_path, "0.1.0")
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "visionforge-studio"\ndynamic = ["version"]\n',
            encoding="utf-8",
        )
        assert checkout_version(package) is None

    def test_the_running_checkout_reports_its_own_pyproject(self) -> None:
        import visionforge

        expected = checkout_version()
        if expected is not None:
            assert visionforge.__version__ == expected


class TestDoctorNamesHiddenGpu:
    """A CUDA_VISIBLE_DEVICES that hides the card must be named in the GPU line."""

    @staticmethod
    def _run(capsys: pytest.CaptureFixture[str]) -> str:
        with (
            patch("subprocess.run", side_effect=FileNotFoundError),
            patch("importlib.util.find_spec", return_value=None),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())
        out: str = capsys.readouterr().out
        return out

    def test_minus_one_is_named(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
        assert "CUDA_VISIBLE_DEVICES" in self._run(capsys)

    def test_empty_is_named(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert "CUDA_VISIBLE_DEVICES" in self._run(capsys)

    def test_unset_is_not_mentioned(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert "CUDA_VISIBLE_DEVICES" not in self._run(capsys)

    def test_not_named_when_torch_still_sees_the_gpu(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """On Windows an empty CUDA_VISIBLE_DEVICES hides nothing: torch still
        reports CUDA. Blaming the variable then would point at the wrong cause."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        fake_torch = MagicMock()
        fake_torch.__version__ = "2.14.1+cu130"
        fake_torch.version.cuda = "13.0"
        fake_torch.cuda.is_available.return_value = True
        with (
            patch("subprocess.run", side_effect=FileNotFoundError),
            patch("importlib.util.find_spec", return_value=MagicMock()),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            run_doctor(fix=False, confirm_fn=MagicMock())
        assert "CUDA_VISIBLE_DEVICES" not in capsys.readouterr().out

    @staticmethod
    def _machine(monkeypatch: pytest.MonkeyPatch, version: str, build: str) -> None:
        """A CUDA 12.8 driver and a CUDA torch that the variable keeps off the GPU."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
        monkeypatch.setattr(
            "visionforge.utils.doctor.detect_driver_cuda", lambda: "12.8"
        )
        monkeypatch.setattr("visionforge.utils.doctor.mps_available", lambda: False)
        monkeypatch.setattr(
            "visionforge.utils.doctor.probe_torch",
            lambda: {
                "importable": True,
                "version": version,
                "cuda_available": False,
                "cuda_build": build,
            },
        )

    def test_a_right_torch_is_not_to_be_replaced(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The cause is the variable: swapping torch downloads the same build."""
        self._machine(monkeypatch, "2.11.0+cu128", "12.8")
        confirm = MagicMock(return_value=True)

        with patch("visionforge.utils.doctor._run_install") as install:
            code = run_doctor(fix=True, confirm_fn=confirm)

        out = capsys.readouterr().out
        assert "CPU-only torch" not in out
        assert "uninstall" not in out
        assert "already runs on" not in out
        assert "keep the current install" in out
        confirm.assert_not_called()
        install.assert_not_called()
        assert code == 1  # training would still run on the CPU

    def test_the_json_recommends_no_install_either(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from visionforge.utils.doctor import collect_report

        self._machine(monkeypatch, "2.11.0+cu128", "12.8")

        report = collect_report()

        assert report["recommendation"] == {
            "wheel": "keep",
            "keep_current_install": True,
            "install_commands": [],
        }
        assert report["issues"] == ["torch-cuda-mismatch"]
        assert report["ok"] is False

    def test_an_older_build_behind_the_variable_is_still_replaced(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._machine(monkeypatch, "2.6.0+cu124", "12.4")
        run_doctor(fix=False, confirm_fn=MagicMock())
        assert "Recommended wheel: cu128" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Apple GPU (MPS, ADR-192)
# ---------------------------------------------------------------------------


class TestAppleGpu:
    """A Mac's torch from PyPI already drives the GPU through MPS.

    Recommending the CPU wheel there is the mistake ADR-107 fixed for CUDA
    machines without nvidia-smi: telling someone whose GPU works to replace the
    build that makes it work.
    """

    @staticmethod
    def _mac(monkeypatch: pytest.MonkeyPatch, *, mps: bool = True) -> None:
        monkeypatch.setattr("visionforge.utils.doctor.detect_driver_cuda", lambda: None)
        monkeypatch.setattr(
            "visionforge.utils.doctor.probe_torch",
            lambda: {
                "importable": True,
                "version": "2.11.0",
                "cuda_available": False,
                "cuda_build": None,
            },
        )
        monkeypatch.setattr("visionforge.utils.doctor.mps_available", lambda: mps)

    def test_reports_the_apple_gpu_and_keeps_the_install(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._mac(monkeypatch)

        run_doctor(fix=False)

        out = capsys.readouterr().out
        assert "Apple GPU usable via torch (MPS, experimental)" in out
        assert "keep the current install" in out
        assert "already runs on the Apple GPU (MPS)" in out
        assert "mps_available=True" in out
        assert "Recommended wheel: cpu" not in out
        assert "[WARN] torch" not in out

    def test_fix_offers_nothing_when_the_gpu_already_works(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._mac(monkeypatch)
        confirm = MagicMock(return_value=True)

        with patch("visionforge.utils.doctor._run_install") as mock_install:
            run_doctor(fix=True, confirm_fn=confirm)

        confirm.assert_not_called()
        mock_install.assert_not_called()
        assert "Nothing to fix" in capsys.readouterr().out

    def test_a_cpu_only_torch_without_mps_still_gets_the_cpu_wheel(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._mac(monkeypatch, mps=False)

        run_doctor(fix=False)

        out = capsys.readouterr().out
        assert "No CUDA-capable GPU detected" in out
        assert "Recommended wheel: cpu" in out
        assert "mps_available" not in out


class TestDoctorJson:
    """`doctor --json`: one JSON object on stdout, same verdict as the report."""

    _KEYS = {
        "schema_version",
        "visionforge_version",
        "platform",
        "python",
        "torch",
        "gpu",
        "recommendation",
        "workspace",
        "checks",
        "issues",
        "ok",
    }

    @staticmethod
    def _run(
        argv: list[str], torch_importable: bool
    ) -> tuple[int | str | None, str, str]:
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from visionforge.__main__ import main

        smi = MagicMock(stdout="", returncode=1)
        spec = MagicMock() if torch_importable else None
        out, err = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["visionforge", *argv]),
            patch("subprocess.run", return_value=smi),
            patch("importlib.util.find_spec", return_value=spec),
            patch("visionforge.utils.doctor.mps_available", return_value=False),
            redirect_stdout(out),
            redirect_stderr(err),
            pytest.raises(SystemExit) as exc_info,
        ):
            main()
        return exc_info.value.code, out.getvalue(), err.getvalue()

    def test_stdout_is_only_valid_json_with_expected_keys(self) -> None:
        import json

        code, out, _ = self._run(["doctor", "--json"], torch_importable=False)

        data = json.loads(out)  # raises if anything else was printed
        assert set(data) == self._KEYS
        assert data["torch"]["importable"] is False
        assert data["torch"]["version"] is None
        assert data["issues"] == ["torch-missing"]
        assert data["ok"] is False
        assert {c["name"] for c in data["checks"]} == {"python", "torch"}
        assert data["recommendation"]["wheel"] == "cpu"
        assert data["recommendation"]["install_commands"]
        assert code == 1

    @pytest.mark.parametrize("torch_importable", [False, True])
    def test_exit_code_matches_human_mode(self, torch_importable: bool) -> None:
        human, _, _ = self._run(["doctor"], torch_importable)
        as_json, _, _ = self._run(["doctor", "--json"], torch_importable)
        assert human == as_json

    def test_json_with_fix_is_an_argparse_error(self) -> None:
        code, out, err = self._run(["doctor", "--json", "--fix"], False)
        assert code == 2
        assert out == ""
        assert "--json cannot be combined with --fix" in err

    def test_cuda_mismatch_flags_issue_and_keeps_install_commands(self) -> None:
        from visionforge.utils.doctor import collect_report

        cpu_torch = {
            "importable": True,
            "version": "2.9.0+cpu",
            "cuda_available": False,
            "cuda_build": None,
        }
        with (
            patch("visionforge.utils.doctor.probe_torch", return_value=cpu_torch),
            patch("visionforge.utils.doctor.detect_driver_cuda", return_value="12.8"),
            patch("visionforge.utils.doctor.mps_available", return_value=False),
        ):
            data = collect_report()

        assert data["issues"] == ["torch-cuda-mismatch"]
        assert data["ok"] is False
        recommendation, gpu = data["recommendation"], data["gpu"]
        assert isinstance(recommendation, dict)
        assert isinstance(gpu, dict)
        assert recommendation["wheel"] == "cu128"
        assert gpu["driver_cuda"] == "12.8"

    def test_run_doctor_refuses_json_with_fix(self) -> None:
        with pytest.raises(ValueError, match="json_output"):
            run_doctor(fix=True, json_output=True)
