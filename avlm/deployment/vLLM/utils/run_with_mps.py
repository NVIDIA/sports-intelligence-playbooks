# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a single-GPU vLLM server with a private CUDA MPS daemon."""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time


def main():
    control = shutil.which("nvidia-cuda-mps-control")
    if not control or not shutil.which("nvidia-cuda-mps-server"):
        sys.exit("enable_mps requires nvidia-cuda-mps-control and nvidia-cuda-mps-server on PATH")

    # Resolve CUDA ordinal zero under the launcher's GPU mask before MPS remaps it.
    device = subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.cuda.get_device_properties(0).uuid)"],
        text=True,
    ).strip().removeprefix("GPU-")
    with tempfile.TemporaryDirectory(prefix="vllm-mps-", dir="/tmp") as directory:
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": f"GPU-{device}",
            "CUDA_MPS_PIPE_DIRECTORY": directory,
            "CUDA_MPS_LOG_DIRECTORY": directory,
        }
        print(f"[MPS] GPU-{device}, pipe directory {directory}", flush=True)
        daemon = subprocess.Popen([control, "-f"], env=env)
        try:
            # Wait for the control socket before the first client initializes CUDA.
            for _ in range(100):
                if daemon.poll() is not None:
                    sys.exit(f"MPS daemon exited with status {daemon.returncode}")
                if os.path.exists(os.path.join(directory, "control")):
                    break
                time.sleep(0.1)
            else:
                sys.exit("MPS control socket did not become ready")
            return subprocess.call([sys.executable, *sys.argv[1:]], env=env)
        finally:
            # The server can exit before the launcher's own stop signal arrives.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if daemon.poll() is None:
                try:
                    subprocess.run([control], input=b"quit\n", env=env, timeout=10, check=True)
                finally:
                    if daemon.poll() is None:
                        daemon.terminate()
                    try:
                        daemon.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        daemon.kill()
                        daemon.wait()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    sys.exit(main())
