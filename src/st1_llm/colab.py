"""Common session runner loaded from the checked-out branch by the notebooks."""
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys


class Session:
    def __init__(self, runtime, stage, run_id, slug, options, dependencies):
        self.runtime, self.stage, self.run_id = runtime, stage, run_id
        self.repo, self.dataset = runtime / "project", runtime / "official"
        self.output = runtime / "outputs"
        self.run_dir = self.output / slug / run_id
        self.logs = runtime / "logs" / runtime.name
        self.logs.mkdir(parents=True)
        self.options_file = runtime / "options.json"
        self.dependencies_file = runtime / "dependencies.json"
        self.options_file.write_text(json.dumps(options), encoding="utf-8")
        self.dependencies_file.write_text(json.dumps(dependencies), encoding="utf-8")
        self.python = runtime / "python" / "bin" / "python"
        self.env = os.environ.copy()
        self.destination = "local"

    def install(self):
        def version(python):
            return subprocess.check_output([python, "-c", "import torch; print(torch.__version__)"],
                                           text=True).strip()

        torch_version = version(sys.executable)
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(self.python.parents[1])],
                       check=True)
        constraint = self.runtime / "constraints.txt"
        constraint.write_text(f"torch=={torch_version}\n", encoding="utf-8")
        subprocess.run([str(self.python), "-m", "pip", "install", "--no-cache-dir", "-c", str(constraint),
                        "-r", str(self.repo / "configs/st1_llm/requirements.txt")], check=True)
        if version(str(self.python)) != torch_version:
            raise RuntimeError("Установка изменила версию CUDA PyTorch Colab.")

    def check_runtime(self):
        if shutil.which("nvidia-smi"):
            subprocess.run(["nvidia-smi"], check=True)
        self.phase("preflight")

    def connect(self, storage, drive, drive_root, remote, yandex_root, rclone_config):
        if storage == "yandex":
            try:
                if not rclone_config:
                    raise RuntimeError("У ноутбука нет RCLONE_CONFIG.")
                if not shutil.which("rclone"):
                    subprocess.run(["apt-get", "update", "-qq"], check=True)
                    subprocess.run(["apt-get", "install", "-qq", "-y", "rclone"], check=True)
                path = self.runtime / "rclone.conf"
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "w") as file:
                    file.write(rclone_config)
                self.env["RCLONE_CONFIG"] = str(path)
                self.destination = f"{remote}:{yandex_root.strip('/')}"
                self.phase("storage-check")
                print(f"Постоянное хранилище {self.destination}")
                return
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                self.env.pop("RCLONE_CONFIG", None)
                print(f"Яндекс Диск недоступен ({error}). Используется ваш Google Drive.")
        elif storage != "drive":
            raise ValueError("STORAGE должен быть drive или yandex.")
        drive.mount("/content/drive")
        if not Path("/content/drive/MyDrive").is_dir():
            raise RuntimeError("Google Drive не подключён. Разрешите подключение в окне Colab.")
        self.destination = drive_root
        self.phase("storage-check")
        print(f"Постоянное хранилище {self.destination}")

    def command(self, name):
        return [str(self.python), "-u", str(self.repo / "scripts/st1_llm/run.py"), name,
                "--stage", str(self.stage), "--run-id", self.run_id, "--options", str(self.options_file),
                "--dependencies", str(self.dependencies_file), "--data", str(self.dataset),
                "--output", str(self.output), "--storage", self.destination,
                "--session-logs", str(self.logs)]

    def phase(self, name):
        command = self.command(name)
        if name == "test":
            command.append("--defer-publish")
        log_path = self.logs / f"{name}.log"
        try:
            self.stream(name, command, log_path)
        except (RuntimeError, KeyboardInterrupt):
            if name in {"prepare", "test", "archive"}:
                try:
                    subprocess.run(self.command("save-logs"), cwd=self.repo, env=self.env, check=True)
                except (OSError, subprocess.CalledProcessError):
                    print(f"Логи не выгружены. Локальная копия {self.logs}")
            raise

    def stream(self, name, command, log_path):
        with log_path.open("a", encoding="utf-8") as log:
            with subprocess.Popen(command, cwd=self.repo, env=self.env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1,
                                  start_new_session=True) as process:
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    status = process.wait()
                    if status:
                        raise RuntimeError(f"Этап {self.stage:02d}, фаза {name}, код {status}. Лог {log_path}")
                except KeyboardInterrupt:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=10)
                    except ProcessLookupError:
                        pass
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    raise

    def download(self, files):
        table = self.run_dir / "results.csv"
        archive = self.run_dir / "results.zip"
        if not (table.is_file() and archive.is_file()):
            print("ZIP появится после финальной оценки. Smoke и частичный запуск пропускают TEST.")
            return
        with table.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                values = [row["split"], row["corpus"], row["model"], row["variant"], row["RMSE_VA"]]
                if row["split"] == "test":
                    values += [f"TeleAI={row.get('teleai_test_reference') or '—'}",
                               f"PAI={row.get('pai_test_reference') or '—'}"]
                print(*values)
        download = self.runtime / f"st1-{self.stage:02d}-{self.run_id}-results.zip"
        shutil.copyfile(archive, download)
        print(f"Проверенный архив и полные артефакты сохранены в {self.destination}")
        files.download(str(download))
