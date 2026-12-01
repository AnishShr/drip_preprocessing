#!/usr/bin/env python3
"""Sets up this repository on the Jackal laptop (Ubuntu 20.04 + ROS Noetic + NVIDIA GPU), as setup.yaml says:

  check    the Ubuntu release, ROS Noetic, the missing apt packages (with the apt command; runs no sudo), uv, the
           NVIDIA driver
  venv     the Python 3.11 venv of the Depth Pro 2 node (uv): torch from PyTorch's CUDA index, then requirements.txt;
           then reports torch's version and GPU
  weights  the node's --fetch: downloads the configured model's weights and loads it on the GPU
  build    catkin config (extend) and catkin build of the packages

  ./setup_workspace.py --config setup.yaml [--dry-run] [check|venv|weights|build ...]   (no step: all, in order)

--dry-run prints what it would do and changes nothing (check still looks). Runs with the system Python 3 (3.8) and
PyYAML (python3-yaml).
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys

import yaml

STEPS = ("check", "venv", "weights", "build")
UV_INSTALL = "curl -LsSf https://astral.sh/uv/install.sh | sh"


def log(msg):
    print("\033[1;36m[setup]\033[0m " + msg, flush=True)


def fail(msg):
    print("\033[1;31m[setup] " + msg + "\033[0m", file=sys.stderr, flush=True)
    sys.exit(1)


def os_release():
    try:
        with open("/etc/os-release") as f:
            pairs = (line.rstrip("\n").split("=", 1) for line in f if "=" in line)
            return {k: v.strip('"') for k, v in pairs}
    except OSError:
        return {}


class Setup(object):
    def __init__(self, config, dry_run):
        self.config = os.path.abspath(config)
        self.root = os.path.dirname(self.config)
        with open(self.config) as f:
            self.cfg = yaml.safe_load(f)
        self.dry = dry_run

    def need(self, path):
        node = self.cfg
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                fail(f"{self.config}: {path} missing")
            node = node[key]
        return node

    def path(self, rel):
        return os.path.join(self.root, rel)

    def python(self):
        """The venv's interpreter."""
        return os.path.join(self.path(self.need("venv.dir")), "bin", "python")

    def run(self, cmd, env=None):
        print("\033[2m+ " + " ".join(shlex.quote(c) for c in cmd) + "\033[0m", flush=True)
        if not self.dry and subprocess.run(cmd, env=env).returncode != 0:
            fail("failed: " + " ".join(cmd))

    def ros_bash(self, script):
        """bash -c with ROS sourced"""
        setup = os.path.join(self.need("catkin.extend"), "setup.bash")
        return ["bash", "-c", f"source {shlex.quote(setup)} && {script}"]

    @staticmethod
    def uv():
        """uv on PATH, or where its installer puts it (~/.local/bin, ~/.cargo/bin)."""
        found = shutil.which("uv")
        for path in [found] + [os.path.expanduser(p) for p in ("~/.local/bin/uv", "~/.cargo/bin/uv")]:
            if path and os.access(path, os.X_OK):
                return path
        return None

    # ---------------------------------------------------------------------------------------------------- check
    def check(self):
        problems = []
        release = os_release()
        want = str(self.need("ubuntu"))
        if release.get("ID") != "ubuntu" or release.get("VERSION_ID") != want:
            problems.append(f"this repository targets Ubuntu {want} + ROS Noetic (the Jackal laptop); this is "
                            f"{release.get('PRETTY_NAME', 'unknown')}")
        else:
            log(f"Ubuntu {want}")
        extend = self.need("catkin.extend")
        if not os.path.isfile(os.path.join(extend, "setup.bash")):
            problems.append(f"no ROS at {extend} (setup.yaml catkin.extend): install ROS Noetic first")
        else:
            log(f"ROS: {extend}")

        missing = []
        for pkg in self.need("apt"):
            out = subprocess.run(["dpkg-query", "-W", "-f=${Status}", pkg], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, universal_newlines=True).stdout
            if out.strip() != "install ok installed":
                missing.append(pkg)
        if missing:
            problems.append("missing apt packages: sudo apt install " + " ".join(missing))
        else:
            log(f"apt: all {len(self.need('apt'))} packages installed")

        uv = self.uv()
        if uv:
            log(f"uv: {uv}")
        else:
            problems.append(f"no uv (the venv step needs it): {UV_INSTALL}, then open a new terminal")

        if shutil.which("nvidia-smi"):
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 universal_newlines=True).stdout.strip()
            log("NVIDIA: " + (out or "nvidia-smi printed nothing"))
        else:
            log("no nvidia-smi: no NVIDIA driver, so the node can only run with device: cpu")

        for p in problems:
            log("\033[1;33m" + p + "\033[0m")
        if problems and not self.dry:
            fail("fix the above, then run check again")

    # ----------------------------------------------------------------------------------------------------- venv
    def venv(self):
        uv = self.uv() or ("uv" if self.dry else fail(f"no uv: {UV_INSTALL}, then open a new terminal"))
        d = self.path(self.need("venv.dir"))
        python = self.python()
        if os.path.isfile(python):
            log(f"venv: {d} is there")
        else:
            self.run([uv, "venv", "--python", str(self.need("venv.python")), d])
        self.run([uv, "pip", "install", "--python", python, "torch", "--index-url", self.need("venv.torch_index")])
        self.run([uv, "pip", "install", "--python", python, "-r", self.path(self.need("venv.requirements"))])
        probe = ("import sys, torch, depth_pro_2; gpu = torch.cuda.is_available(); "
                 "print('Python', sys.version.split()[0], '| torch', torch.__version__, '| CUDA GPU:', "
                 "torch.cuda.get_device_name() if gpu else 'none')")
        self.run([python, "-c", probe])

    # -------------------------------------------------------------------------------------------------- weights
    def weights(self):
        self.run([self.python(), self.path(self.need("node.script")), "--config", self.path(self.need("node.config")),
                  "--fetch"])

    # ---------------------------------------------------------------------------------------------------- build
    def build(self):
        ws = self.path(self.need("workspace"))
        cmake = " ".join(shlex.quote(c) for c in self.need("catkin.cmake_args"))
        packages = " ".join(shlex.quote(p) for p in self.need("catkin.packages"))
        env = dict(os.environ)
        # /usr/bin first: run as /bin/cmake (/bin before /usr/bin in PATH; /bin is a link to /usr/bin), CMake takes /
        # as its prefix and finds Boost's config through /lib with the include path /include, which doesn't exist
        env["PATH"] = "/usr/bin:" + env.get("PATH", "")
        script = (f"cd {shlex.quote(ws)} && {{ [ -d .catkin_tools ] || catkin init; }} && "
                  f"catkin config --extend {shlex.quote(self.need('catkin.extend'))} --cmake-args {cmake} && "
                  f"catkin build --summarize {packages}")
        self.run(self.ros_bash(script), env=env)
        if not self.dry:
            log("built; in each terminal: source " + os.path.join(ws, "devel", "setup.bash"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", required=True, help="setup.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print what it would do, change nothing")
    ap.add_argument("steps", nargs="*", metavar="STEP", help="check, venv, weights, build (none: all, in order)")
    a = ap.parse_args()
    for step in a.steps:
        if step not in STEPS:
            ap.error(f"unknown step {step}: {', '.join(STEPS)}")
    setup = Setup(a.config, a.dry_run)
    for step in [s for s in STEPS if s in (a.steps or STEPS)]:
        log("--- " + step)
        getattr(setup, step)()


if __name__ == "__main__":
    main()
