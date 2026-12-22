"""Run whole processes in isolation and retain failed as well as passing commands."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


class Run:
    def __init__(self, expected):
        p = argparse.ArgumentParser()
        p.add_argument("--build", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        args = p.parse_args()
        self.root = args.build.resolve()
        self.out = args.out.resolve()
        if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
            p.error("validation requires Python assertions")
        if any(
            k.startswith(
                (
                    "GTEST_",
                    "NV_COMPUTE_SANITIZER_",
                    "NV_SANITIZER_",
                    "COMPUTE_SANITIZER_",
                )
            )
            or k in ("IS_BLOSSOM_CI", "CUDA_LAUNCH_BLOCKING")
            for k in os.environ
        ):
            p.error("clear inherited test overrides")
        if not re.fullmatch(
            "GPU-[A-Fa-f0-9-]+", os.environ.get("CUDA_VISIBLE_DEVICES", "")
        ):
            p.error("set CUDA_VISIBLE_DEVICES to the single assigned H100 NVL UUID")
        self.meta = load(self.root / "paired.json")
        if self.meta["core"] != expected:
            p.error("wrong core for this experiment")
        self.verify()
        self.out.mkdir(parents=True, exist_ok=False)
        self.commands = []
        self.env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HKV_TEST_SEED": "42"}
        write(self.out / "build.json", self.meta)
        self.device_check("start")

    def verify(self):
        for name, h in self.meta["files"].items():
            if sha(self.root / name) != h:
                raise ValueError("changed input: " + name)

    def device_check(self, label):
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]

        def smi(query):
            return subprocess.check_output(
                ["nvidia-smi", "--id=" + gpu, query, "--format=csv,noheader"],
                text=True,
                timeout=30,
            ).strip()

        if smi("--query-gpu=name,uuid") != "NVIDIA H100 NVL, " + gpu:
            raise RuntimeError("unexpected accelerator")
        apps = smi("--query-compute-apps=pid,gpu_uuid")
        (self.out / (label + ".gpu")).write_text(apps + "\n")
        if apps:
            raise RuntimeError("occupied GPU at " + label)

    def call(self, name, argv, env=None, timeout=600):
        self.device_check(name + "-before")
        rec = dict(
            name=name, argv=list(map(str, argv)), started=time.time(), timeout=timeout
        )
        with (
            (self.out / (name + ".stdout")).open("w") as out,
            (self.out / (name + ".stderr")).open("w") as err,
        ):
            child = subprocess.Popen(
                argv,
                cwd=self.out,
                env={**self.env, **(env or {})},
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            try:
                rc = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                rc = 124
        rec.update(exit=rc, pid=child.pid, finished=time.time())
        self.commands.append(rec)
        write(self.out / "commands.json", self.commands)
        if rc:
            raise RuntimeError(f"{name} exited {rc}")
        self.device_check(name + "-after")
        return child.pid

    def text(self, name):
        return (self.out / (name + ".stdout")).read_text()

    def check_tool(self, tool, cmd, env):
        name = "pipeline-" + tool
        self.call(
            name,
            ["compute-sanitizer", "--tool", tool, "--error-exitcode", "86", *cmd],
            env,
            timeout=240,
        )
        text = self.text(name) + "\n" + (self.out / (name + ".stderr")).read_text()

        check_summary(text)


def check_summary(text):
    summaries = re.findall(r"^========= ERROR SUMMARY: (.+)$", text, re.MULTILINE)
    if summaries != ["0 errors"] or any(
        token in text.lower()
        for token in (
            "internal sanitizer error",
            "didn't track",
            "untracked",
            "errors might go undetected",
        )
    ):
        raise RuntimeError("missing or inconsistent sanitizer result")
