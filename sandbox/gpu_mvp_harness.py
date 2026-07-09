#!/usr/bin/env python3
"""Sandbox harness for the polynomial.apply_coefficientwise GPU MVP.

This driver is intentionally orchestration-only. It captures the agreed MVP
contract, produces the current CPU-reference lowering, attempts the planned GPU
lowering, records the physical component x coefficient x limb ABI, and compares
future runner outputs when they exist.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence


def discover_repo_root() -> Path:
  """Find the workspace root for direct and `bazel run` invocations."""
  workspace_env = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
  if workspace_env:
    return Path(workspace_env).resolve()

  candidates = [Path.cwd().resolve(), Path(__file__).resolve()]
  for candidate in candidates:
    for path in [candidate, *candidate.parents]:
      if (path / "MODULE.bazel").exists():
        return path

  return Path(__file__).resolve().parents[1]


REPO_ROOT = discover_repo_root()
DEFAULT_INPUT = (
    REPO_ROOT
    / "tests/Dialect/LWE/Conversions/lwe_to_polynomial/"
    / "lower_relinearize_to_polynomial.mlir"
)
DEFAULT_WORKDIR = Path(os.environ.get("TEST_TMPDIR", "/tmp")) / "heir_gpu_mvp"

COMMON_RELINEARIZE_FLAGS = [
    "--ckks-decompose-relinearize",
    "--ckks-to-lwe",
    "--lwe-decompose",
    "--lwe-to-polynomial",
    "--convert-polynomial-mul-to-ntt",
    "--attach-ntt-roots",
]

CPU_REFERENCE_FLAGS = [
    *COMMON_RELINEARIZE_FLAGS,
    "--rns-lower-convert-basis",
    "--convert-elementwise-to-affine",
    "--polynomial-to-mod-arith",
]

DEFAULT_GPU_PASS = "--polynomial-apply-coeff-to-forall"

PHYSICAL_ABI = {
    "layout": "component x coefficient x limb",
    "arg0": {
        "shape": [3, 1024, 2],
        "meaning": "ciphertext component x coefficient x L1 limb",
        "limb_moduli": [1095233372161, 1032955396097],
    },
    "arg1": {
        "shape": [2, 2, 1024, 3],
        "meaning": (
            "key-switch component x output component x coefficient x L2 limb"
        ),
        "limb_moduli": [1095233372161, 1032955396097, 998595133441],
    },
    "output": {
        "shape": [2, 1024, 2],
        "meaning": "ciphertext component x coefficient x L1 limb",
        "limb_moduli": [1095233372161, 1032955396097],
    },
}


class HarnessError(RuntimeError):
  """Raised for expected harness failures with actionable messages."""


def repo_relative(path: Path) -> str:
  try:
    return str(path.relative_to(REPO_ROOT))
  except ValueError:
    return str(path)


def flatten_json_ints(value: Any, path: str = "$") -> list[int]:
  """Flatten nested JSON arrays containing integers."""
  if isinstance(value, bool):
    raise HarnessError(f"{path}: booleans are not valid integer outputs")
  if isinstance(value, int):
    return [value]
  if isinstance(value, list):
    result: list[int] = []
    for i, element in enumerate(value):
      result.extend(flatten_json_ints(element, f"{path}[{i}]"))
    return result
  if isinstance(value, dict) and "data" in value:
    return flatten_json_ints(value["data"], f"{path}.data")
  raise HarnessError(
      f"{path}: expected an integer, nested integer list, or object with data"
  )


def ensure_workdir(path: Path) -> None:
  path.mkdir(parents=True, exist_ok=True)


def resolve_heir_opt(user_value: str | None) -> list[str]:
  if user_value:
    return [user_value]

  bazel_bin_tool = REPO_ROOT / "bazel-bin/tools/heir-opt"
  if bazel_bin_tool.exists():
    return [str(bazel_bin_tool)]

  path_tool = shutil.which("heir-opt")
  if path_tool:
    return [path_tool]

  bazel = shutil.which("bazel")
  if bazel:
    return [bazel, "run", "//tools:heir-opt", "--"]

  return ["bazel-bin/tools/heir-opt"]


def run_command(
    command: Sequence[str],
    *,
    cwd: Path,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
  start = time.monotonic()
  stdout_handle = None
  stderr_handle = None
  try:
    stdout_target: int | Any = subprocess.PIPE
    stderr_target: int | Any = subprocess.PIPE
    if stdout_path:
      stdout_handle = stdout_path.open("w", encoding="utf-8")
      stdout_target = stdout_handle
    if stderr_path:
      stderr_handle = stderr_path.open("w", encoding="utf-8")
      stderr_target = stderr_handle

    completed = subprocess.run(
        list(command),
        cwd=cwd,
        text=True,
        stdout=stdout_target,
        stderr=stderr_target,
        check=False,
    )
  finally:
    if stdout_handle:
      stdout_handle.close()
    if stderr_handle:
      stderr_handle.close()

  elapsed = time.monotonic() - start
  setattr(completed, "elapsed_seconds", elapsed)
  if check and completed.returncode != 0:
    raise HarnessError(
        f"command failed with exit code {completed.returncode}: "
        + " ".join(command)
    )
  return completed


def write_json(path: Path, value: Any) -> None:
  path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
  with path.open("r", encoding="utf-8") as handle:
    return json.load(handle)


def pipeline_command(
    heir_opt: Sequence[str],
    flags: Sequence[str],
    input_path: Path,
) -> list[str]:
  return [*heir_opt, *flags, str(input_path)]


def planned_gpu_flags(gpu_pass: str) -> list[str]:
  return [
      *COMMON_RELINEARIZE_FLAGS,
      "--polynomial-normalize-coeff-pointwise",
      gpu_pass,
      "--rns-lower-convert-basis",
      "--convert-elementwise-to-affine",
      "--polynomial-to-mod-arith",
  ]


def manifest(args: argparse.Namespace, heir_opt: Sequence[str]) -> dict[str, Any]:
  return {
      "input": repo_relative(args.input),
      "physical_abi": PHYSICAL_ABI,
      "tools": {
          "heir_opt": list(heir_opt),
          "mlir_opt": shutil.which("mlir-opt"),
          "mlir_translate": shutil.which("mlir-translate"),
          "nvidia_smi": shutil.which("nvidia-smi"),
          "ptxas": shutil.which("ptxas"),
          "iree_compile": shutil.which("iree-compile"),
      },
      "pipelines": {
          "cpu_reference": CPU_REFERENCE_FLAGS,
          "planned_gpu": planned_gpu_flags(args.gpu_pass),
      },
  }


def print_probe(args: argparse.Namespace) -> int:
  heir_opt = resolve_heir_opt(args.heir_opt)
  data = manifest(args, heir_opt)
  data["paths"] = {
      "repo_root": str(REPO_ROOT),
      "workdir": str(args.workdir),
      "input_exists": args.input.exists(),
  }
  print(json.dumps(data, indent=2, sort_keys=True))
  if not args.input.exists():
    print(f"input not found: {args.input}", file=sys.stderr)
    return 1
  return 0


def run_lower(args: argparse.Namespace) -> int:
  ensure_workdir(args.workdir)
  if not args.input.exists():
    raise HarnessError(f"input not found: {args.input}")

  heir_opt = resolve_heir_opt(args.heir_opt)
  write_json(args.workdir / "manifest.json", manifest(args, heir_opt))

  cpu_ir = args.workdir / "cpu_reference.mlir"
  cpu_stderr = args.workdir / "cpu_reference.stderr.log"
  cpu_cmd = pipeline_command(heir_opt, CPU_REFERENCE_FLAGS, args.input)
  cpu_result = run_command(
      cpu_cmd,
      cwd=REPO_ROOT,
      stdout_path=cpu_ir,
      stderr_path=cpu_stderr,
  )

  report: dict[str, Any] = {
      "cpu_reference": {
          "command": cpu_cmd,
          "exit_code": cpu_result.returncode,
          "elapsed_seconds": getattr(cpu_result, "elapsed_seconds"),
          "stdout": str(cpu_ir),
          "stderr": str(cpu_stderr),
      }
  }

  if cpu_result.returncode != 0:
    write_json(args.workdir / "lowering_report.json", report)
    raise HarnessError(
        "CPU reference lowering failed; see "
        f"{repo_relative(cpu_stderr)}"
    )

  gpu_ir = args.workdir / "planned_gpu.mlir"
  gpu_stderr = args.workdir / "planned_gpu.stderr.log"
  gpu_cmd = pipeline_command(heir_opt, planned_gpu_flags(args.gpu_pass), args.input)
  gpu_result = run_command(
      gpu_cmd,
      cwd=REPO_ROOT,
      stdout_path=gpu_ir,
      stderr_path=gpu_stderr,
  )
  report["planned_gpu"] = {
      "command": gpu_cmd,
      "exit_code": gpu_result.returncode,
      "elapsed_seconds": getattr(gpu_result, "elapsed_seconds"),
      "stdout": str(gpu_ir),
      "stderr": str(gpu_stderr),
      "may_fail_until_downstream_gpu_lowering_exists": True,
  }
  write_json(args.workdir / "lowering_report.json", report)

  if gpu_result.returncode != 0:
    message = (
        "planned GPU lowering failed. This may be expected until downstream "
        "GPU lowering and execution are implemented. "
        f"See {repo_relative(gpu_stderr)} and "
        f"{repo_relative(args.workdir / 'lowering_report.json')}."
    )
    if args.allow_planned_gpu_failure:
      print(message, file=sys.stderr)
      return 0
    raise HarnessError(message)

  return 0


def run_compare(args: argparse.Namespace) -> int:
  cpu_value = read_json(args.cpu_output)
  gpu_value = read_json(args.gpu_output)
  cpu_flat = flatten_json_ints(cpu_value)
  gpu_flat = flatten_json_ints(gpu_value)

  if len(cpu_flat) != len(gpu_flat):
    print(
        f"output length mismatch: CPU has {len(cpu_flat)} values, "
        f"GPU has {len(gpu_flat)} values",
        file=sys.stderr,
    )
    return 1

  for index, (cpu_item, gpu_item) in enumerate(zip(cpu_flat, gpu_flat)):
    if cpu_item != gpu_item:
      print(
          f"mismatch at flattened index {index}: "
          f"CPU={cpu_item}, GPU={gpu_item}",
          file=sys.stderr,
      )
      return 1

  print(f"outputs match exactly ({len(cpu_flat)} integer limbs)")
  return 0


def run_all(args: argparse.Namespace) -> int:
  probe_code = print_probe(args)
  if probe_code != 0:
    return probe_code
  return run_lower(args)


def add_common_args(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
      "--input",
      type=Path,
      default=DEFAULT_INPUT,
      help="Relinearization MLIR input.",
  )
  parser.add_argument(
      "--workdir",
      type=Path,
      default=DEFAULT_WORKDIR,
      help="Directory for generated IR, logs, and manifests.",
  )
  parser.add_argument(
      "--heir-opt",
      default=None,
      help=(
          "Path to heir-opt. Defaults to bazel-bin/tools/heir-opt, heir-opt "
          "on PATH, or `bazel run //tools:heir-opt --`."
      ),
  )
  parser.add_argument(
      "--gpu-pass",
      default=DEFAULT_GPU_PASS,
      help=(
          "Sandbox coefficient-region lowering pass used after "
          "--polynomial-normalize-coeff-pointwise."
      ),
  )


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  subparsers = parser.add_subparsers(dest="command", required=True)

  probe = subparsers.add_parser("probe", help="Print tool and ABI metadata.")
  add_common_args(probe)
  probe.set_defaults(func=print_probe)

  lower = subparsers.add_parser(
      "lower",
      help="Generate CPU-reference IR and attempt the planned GPU lowering.",
  )
  add_common_args(lower)
  lower.add_argument(
      "--allow-planned-gpu-failure",
      action="store_true",
      help=(
          "Return success when the planned GPU lowering fails. Useful before "
          "downstream GPU lowering is implemented."
      ),
  )
  lower.set_defaults(func=run_lower)

  compare = subparsers.add_parser(
      "compare",
      help="Compare future CPU/GPU runner JSON outputs exactly.",
  )
  compare.add_argument("cpu_output", type=Path)
  compare.add_argument("gpu_output", type=Path)
  compare.set_defaults(func=run_compare)

  all_cmd = subparsers.add_parser("all", help="Run probe, then lower.")
  add_common_args(all_cmd)
  all_cmd.add_argument(
      "--allow-planned-gpu-failure",
      action="store_true",
      help="Return success when the planned GPU lowering fails.",
  )
  all_cmd.set_defaults(func=run_all)

  return parser


def main(argv: Iterable[str] | None = None) -> int:
  parser = build_arg_parser()
  args = parser.parse_args(argv)
  try:
    return args.func(args)
  except HarnessError as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
