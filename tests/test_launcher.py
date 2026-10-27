"""Windows double-click launcher checks using disposable project copies."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import unittest

import httpx

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "nt", "Windows batch launcher")
class LauncherTests(unittest.TestCase):
    def setUp(self):
        artifacts = ROOT / ".test_artifacts"
        artifacts.mkdir(exist_ok=True)
        # Include spaces to exercise cmd and PowerShell path quoting.
        self.fixture = Path(tempfile.mkdtemp(prefix="launcher fixture ", dir=artifacts))
        shutil.copyfile(ROOT / "start_path_planner.bat", self.fixture / "start_path_planner.bat")

    def command(self):
        return [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c",
                str(self.fixture / "start_path_planner.bat")]

    def add_python(self):
        scripts = self.fixture / ".venv" / "Scripts"
        scripts.mkdir(parents=True)
        shutil.copyfile(ROOT / ".venv/Scripts/python.exe", scripts / "python.exe")
        shutil.copyfile(ROOT / ".venv/pyvenv.cfg", self.fixture / ".venv/pyvenv.cfg")

    def run_batch(self):
        return subprocess.run(self.command(), cwd=ROOT.parent, input="\n",
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW)

    def test_missing_setup_reports_error(self):
        result = self.run_batch()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Missing environment setup script", result.stdout)

    def add_setup(self, code=0):
        (self.fixture / "setup_environment.ps1").write_text(
            f"Write-Host 'SETUP_INVOKED'; exit {code}\n", encoding="utf-8")

    def test_setup_failure_stops_launch(self):
        self.add_setup(17)
        (self.fixture / "configs").mkdir()
        (self.fixture / "configs/runtime_config.json").write_text("{}")
        (self.fixture / "start_path_planner.ps1").write_text("Write-Host 'UNEXPECTED_START'\n")
        result = self.run_batch()
        self.assertEqual(result.returncode, 17, result.stdout + result.stderr)
        self.assertIn("SETUP_INVOKED", result.stdout)
        self.assertNotIn("UNEXPECTED_START", result.stdout)

    def run_setup(self):
        shutil.copyfile(ROOT / "setup_environment.ps1", self.fixture / "setup_environment.ps1")
        powershell = shutil.which("pwsh") or shutil.which("powershell")
        return subprocess.run([powershell, "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(self.fixture / "setup_environment.ps1")], cwd=ROOT.parent,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW)

    def test_setup_rejects_missing_lock(self):
        result = self.run_setup()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Dependency lock file is missing", result.stdout)
        self.assertFalse((self.fixture / ".venv").exists())

    def test_setup_preserves_incomplete_environment(self):
        shutil.copyfile(ROOT / "requirements.lock.txt", self.fixture / "requirements.lock.txt")
        (self.fixture / ".venv").mkdir()
        marker = self.fixture / ".venv/keep.txt"
        marker.write_text("preserve me")
        result = self.run_setup()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("existing .venv is incomplete", result.stdout)
        self.assertEqual(marker.read_text(), "preserve me")

    def test_venv_selection_and_failure_exit_code(self):
        self.add_setup()
        self.add_python()
        (self.fixture / "configs").mkdir()
        (self.fixture / "configs/runtime_config.json").write_text("{}")
        (self.fixture / "start_path_planner.ps1").write_text(
            "python -c \"import sys; print('SELECTED_PYTHON=' + sys.executable); sys.exit(23)\"\n",
            encoding="utf-8")
        result = self.run_batch()
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        self.assertIn(str(self.fixture / ".venv/Scripts/python.exe"), result.stdout)
        self.assertIn("exited with code 23", result.stdout)

    def test_actual_batch_starts_service_from_another_directory(self):
        shutil.copyfile(ROOT / "setup_environment.ps1", self.fixture / "setup_environment.ps1")
        shutil.copyfile(ROOT / "requirements.lock.txt", self.fixture / "requirements.lock.txt")
        self.add_python()
        # The fixture shares the dependency-checked project packages. Its setup
        # stamp must not depend on whether this checkout was bootstrapped before.
        digest = hashlib.sha256((ROOT / "requirements.lock.txt").read_bytes()).hexdigest().upper()
        (self.fixture / ".venv/.planner-requirements.sha256").write_text(digest, encoding="ascii")
        # Share installed packages without junction privileges or network access.
        packages = self.fixture / ".venv/Lib/site-packages"
        packages.mkdir(parents=True)
        (packages / "project-packages.pth").write_text(
            str(ROOT / ".venv/Lib/site-packages") + "\n", encoding="utf-8")
        for source in ROOT.glob("*.py"):
            shutil.copyfile(source, self.fixture / source.name)
        package = self.fixture / "rds_http_interface_package"
        package.mkdir()
        for source in (ROOT / "rds_http_interface_package").glob("*.py"):
            shutil.copyfile(source, package / source.name)
        shutil.copyfile(ROOT / "start_path_planner.ps1", self.fixture / "start_path_planner.ps1")
        config = json.loads((ROOT / "configs/runtime_config.json").read_text())
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            planner_port = probe.getsockname()[1]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            unavailable_port = probe.getsockname()[1]
        config.update(listenHost="127.0.0.1", listenPort=planner_port,
                      rdsHost="127.0.0.1", rdsPort=unavailable_port,
                      pusherGoHost="127.0.0.1", pusherGoPort=unavailable_port)
        (self.fixture / "configs").mkdir()
        (self.fixture / "configs/runtime_config.json").write_text(json.dumps(config))
        with (self.fixture / "launcher.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(self.command(), cwd=ROOT.parent, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                with httpx.Client(trust_env=False, timeout=1) as client:
                    deadline = time.monotonic() + 15
                    while time.monotonic() < deadline:
                        if process.poll() is not None:
                            self.fail("Launcher exited: " + str(self.fixture / "launcher.log"))
                        try:
                            response = client.get(f"http://127.0.0.1:{planner_port}/health")
                            if response.status_code == 200:
                                self.assertEqual(response.json()["service"], "path-planner")
                                break
                        except httpx.TransportError:
                            pass
                        time.sleep(0.1)
                    else:
                        self.fail("Service did not start: " + str(self.fixture / "launcher.log"))
            finally:
                if process.poll() is None:
                    subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                        capture_output=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
                process.wait(timeout=5)
