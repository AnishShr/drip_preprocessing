#!/usr/bin/env python3
"""Sets up this repository on the Jackal laptop (Ubuntu 20.04 + ROS Noetic + NVIDIA GPU), as setup.yaml says:

  check        the Ubuntu release, ROS Noetic, the missing apt packages (with the apt command; runs no sudo), the
               NVIDIA driver, and whether ONNX Runtime's CUDA provider finds its libraries (CUDA 12, cuDNN 9)
  onnxruntime  downloads ONNX Runtime's C++ library (GPU build, runs on the CPU too) into include/ and lib/
  build        catkin config (extend, cmake args, ONNXRUNTIME_ROOTDIR) and catkin build of the packages
  model        the ONNX files downloaded into models/<model>/ (README: Models; the missing ones are skipped): each
               loaded by mono_depth_node --check on the configured device, which runs two frames and prints the time

  ./setup_workspace.py --config setup.yaml [--dry-run] [check|onnxruntime|build|model ...]   (no step: all, in order)

--dry-run prints what it would do and changes nothing (check still looks). Runs with the system Python 3 (3.8) and
PyYAML (python3-yaml).
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
import zipfile

import yaml

STEPS = ("check", "onnxruntime", "build", "model")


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

    def run(self, cmd, env=None):
        print("\033[2m+ " + " ".join(shlex.quote(c) for c in cmd) + "\033[0m", flush=True)
        if not self.dry and subprocess.run(cmd, env=env).returncode != 0:
            fail("failed: " + " ".join(cmd))

    def ros_bash(self, script):
        """bash -c with ROS sourced"""
        setup = os.path.join(self.need("catkin.extend"), "setup.bash")
        return ["bash", "-c", f"source {shlex.quote(setup)} && {script}"]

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

        if shutil.which("nvidia-smi"):
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 universal_newlines=True).stdout.strip()
            log("NVIDIA: " + (out or "nvidia-smi printed nothing"))
        else:
            log("no nvidia-smi: no NVIDIA driver, so the node can only run with device: cpu")
        self.gpu_report()

        for p in problems:
            log("\033[1;33m" + p + "\033[0m")
        if problems and not self.dry:
            fail("fix the above, then run check again")

    def gpu_report(self):
        """Whether ONNX Runtime's CUDA provider finds the CUDA 12 and cuDNN 9 libraries it loads."""
        cuda = os.path.join(self.path(self.need("onnxruntime.dir")), "lib", "libonnxruntime_providers_cuda.so")
        if not os.path.isfile(cuda):
            log("ONNX Runtime not downloaded yet (onnxruntime step): the GPU libraries are checked after it")
            return
        out = subprocess.run(["ldd", cuda], stdout=subprocess.PIPE, universal_newlines=True).stdout
        lost = sorted({line.split()[0] for line in out.splitlines() if "not found" in line})
        if lost:
            log("\033[1;33mthe CUDA provider misses: " + " ".join(lost) + ". Install the CUDA 12 runtime libraries "
                "(on the library path, e.g. /usr/local/cuda/lib64 in /etc/ld.so.conf.d) and cuDNN 9 for CUDA 12, or "
                "set device: cpu in config/depth_pro2.yaml\033[0m")
        else:
            log("ONNX Runtime's CUDA provider finds its libraries (device: cuda can run)")

    # ---------------------------------------------------------------------------------------------- onnxruntime
    def onnxruntime(self):
        d = self.path(self.need("onnxruntime.dir"))
        inc, lib = os.path.join(d, "include"), os.path.join(d, "lib")
        if os.path.isfile(os.path.join(inc, "onnxruntime_cxx_api.h")) and os.path.isfile(
                os.path.join(lib, "libonnxruntime.so")):
            log(f"ONNX Runtime: {d} is already there")
            self.gpu_report()
            return
        url = self.need("onnxruntime.url")
        inc_prefix, lib_prefix = self.need("onnxruntime.include"), self.need("onnxruntime.lib")
        soname = self.need("onnxruntime.soname")
        log(f"ONNX Runtime: {url} -> {d}")
        if self.dry:
            return
        os.makedirs(inc, exist_ok=True)
        os.makedirs(lib, exist_ok=True)
        part = d + ".nupkg.part"
        with urllib.request.urlopen(url) as r, open(part, "wb") as f:
            total, done, shown = int(r.headers.get("Content-Length", 0)), 0, -1
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total and done * 10 // total != shown:
                    shown = done * 10 // total
                    log(f"  {100 * done // total:3d} % of {total >> 20} MB")
        n = 0
        with zipfile.ZipFile(part) as z:
            for info in z.infolist():
                name = info.filename
                for prefix, out, ext in ((inc_prefix, inc, ".h"), (lib_prefix, lib, ".so")):
                    if name.startswith(prefix) and name.endswith(ext) and "/" not in name[len(prefix):]:
                        with z.open(info) as src, open(os.path.join(out, os.path.basename(name)), "wb") as dst:
                            dst.write(src.read())
                        n += 1
        os.remove(part)
        if not os.path.isfile(os.path.join(lib, "libonnxruntime.so")):
            fail(f"{url} has no {lib_prefix}libonnxruntime.so")
        link = os.path.join(lib, soname)
        if not os.path.lexists(link):
            os.symlink("libonnxruntime.so", link)
        log(f"ONNX Runtime: {n} files in {d}")
        self.gpu_report()

    # ---------------------------------------------------------------------------------------------------- build
    def build(self):
        ws = self.path(self.need("workspace"))
        ort = self.path(self.need("onnxruntime.dir"))
        cmake = " ".join(shlex.quote(c) for c in list(self.need("catkin.cmake_args")) + ["-DONNXRUNTIME_ROOTDIR=" + ort])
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

    # ---------------------------------------------------------------------------------------------------- model
    def model(self):
        node = os.path.join(self.path(self.need("workspace")), "devel", "lib", "drip_preprocessing", "mono_depth_node")
        with open(self.path(self.need("model.node_config"))) as f:
            device = yaml.safe_load(f)["device"]
        d = self.path(self.need("model.dir"))
        files = self.need("model.files")
        present = [f for f in files if self.dry or os.path.isfile(os.path.join(d, f))]
        for f in files:
            if f not in present:
                log(f"not downloaded, skipped: {os.path.join(d, f)}")
        if not present:
            fail(f"no model in {d}: download the folders of the models you use into {d}/ (README: Models)")
        if not os.path.isfile(node) and not self.dry:
            fail(f"{node} not built: run the build step first")
        for f in present:
            self.run(self.ros_bash(f"{shlex.quote(node)} --check {shlex.quote(os.path.join(d, f))} {device}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", required=True, help="setup.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print what it would do, change nothing")
    ap.add_argument("steps", nargs="*", metavar="STEP", help="check, onnxruntime, build, model (none: all, in order)")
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
