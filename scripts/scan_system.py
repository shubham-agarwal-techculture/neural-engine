"""Inventory this PC for Neural Engine + Ollama planning."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any


OLLAMA_TAGS = "http://127.0.0.1:11434/api/tags"
OLLAMA_PS = "http://127.0.0.1:11434/api/ps"


def _run(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"
    output = (completed.stdout or completed.stderr or "").strip()
    return output


def _http_json(url: str) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}


def openvino_devices() -> dict[str, Any]:
    try:
        import openvino as ov
    except ImportError:
        return {"installed": False}

    core = ov.Core()
    devices = []
    for name in core.available_devices:
        entry: dict[str, Any] = {"name": name}
        for prop in ("FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "OPTIMIZATION_CAPABILITIES"):
            try:
                entry[prop] = core.get_property(name, prop)
            except Exception:
                entry[prop] = None
        if name == "NPU":
            for prop in ("DEVICE_GOPS", "NPU_DRIVER_VERSION", "NPU_DEVICE_TOTAL_MEM_SIZE"):
                try:
                    entry[prop] = core.get_property(name, prop)
                except Exception:
                    entry[prop] = None
        devices.append(entry)
    return {
        "installed": True,
        "version": ov.__version__,
        "devices": devices,
    }


def collect() -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": platform.processor(),
        "ollama_cli": shutil.which("ollama"),
        "ollama_version": _run(["ollama", "--version"]),
        "ollama_tags": _http_json(OLLAMA_TAGS),
        "ollama_ps": _http_json(OLLAMA_PS),
        "openvino": openvino_devices(),
        "nvidia_smi": shutil.which("nvidia-smi"),
    }


def print_report(report: dict[str, Any]) -> None:
    print("Neural Engine system scan")
    print(f"  OS: {report['os']}")
    print(f"  Python: {report['python']}")
    print(f"  CPU: {report['cpu']}")
    print(f"  Ollama: {report['ollama_version']}")
    openvino = report["openvino"]
    if not openvino.get("installed"):
        print("  OpenVINO: not installed")
    else:
        print(f"  OpenVINO: {openvino['version']}")
        for device in openvino["devices"]:
            print(f"    {device['name']}: {device.get('FULL_DEVICE_NAME')}")
    tags = report["ollama_tags"]
    if isinstance(tags, dict) and "models" in tags:
        print("  Ollama models:")
        for model in tags["models"]:
            details = model.get("details") or {}
            print(
                "   - {name}  {params}  {quant}".format(
                    name=model.get("name"),
                    params=details.get("parameter_size", "?"),
                    quant=details.get("quantization_level", "?"),
                )
            )
    else:
        print(f"  Ollama API: {tags}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan Neural Engine hardware and Ollama.")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args()
    report = collect()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
