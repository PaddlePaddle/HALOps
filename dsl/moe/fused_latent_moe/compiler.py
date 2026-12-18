# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CuTe compilation identity, device target and system PTX assembly."""

from __future__ import annotations

import hashlib
import inspect
import os
import re
import shlex
import subprocess
import sysconfig
import tempfile
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass._mlir._mlir_libs import _cutlass_ir
from cutlass.base_dsl.compiler import CompileOptions, GPUArch, OptLevel, PtxasOptions
from cutlass.base_dsl.dsl import BaseDSL

_wheel_ptxas = Path(sysconfig.get_path("purelib")) / "nvidia/cu13/bin/ptxas"
SYSTEM_PTXAS = os.environ.get(
    "FUSED_LATENT_MOE_PTXAS",
    str(_wheel_ptxas) if _wheel_ptxas.is_file() else "/usr/local/cuda/bin/ptxas",
)
PTXAS_OPTIONS = ("-O3", "--register-usage-level=10", "--fmad=true")
COMPILE_LOCK = threading.RLock()

MIN_CUTLASS_DSL = (4, 6, 2)
MAX_CUTLASS_DSL = (4, 9)


def cutlass_dsl_version() -> tuple[int, ...] | None:
    """Version of the imported CuTe DSL, tolerating pre-release suffixes."""
    parts = re.findall(r"\d+", getattr(cutlass, "__version__", ""))[:3]
    return tuple(int(part) for part in parts) if len(parts) == 3 else None


def check_cutlass_dsl_version() -> None:
    """Reject a CuTe DSL outside the range the kernels and PTX rewrites cover."""
    found = cutlass_dsl_version()
    want = ">=4.6.2,<4.9"
    if found is None or not MIN_CUTLASS_DSL <= found < MAX_CUTLASS_DSL:
        raise RuntimeError(
            f"fused latent MoE needs nvidia-cutlass-dsl {want}; found "
            f"{'.'.join(map(str, found)) if found else 'an unreadable version'}"
        )


@dataclass(frozen=True)
class CompilerIdentity:
    target: str
    compile_options: str
    ptxas_options: tuple[str, ...]
    tool_realpath: str
    tool_stamp: tuple[int, ...]
    tool_version: str
    tool_sha256: str
    environment: str
    effective_options: str
    frontend_sha256: str
    source_sha256: str
    native_library: tuple
    bridge_revision: int = 3


@lru_cache(maxsize=16)
def _tool_identity(realpath: str, stamp: tuple[int, ...]) -> tuple[str, str]:
    result = subprocess.run(
        [SYSTEM_PTXAS, "--version"], check=False, capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError("cannot query the system PTX assembler")
    return (
        (result.stdout + result.stderr).strip(),
        _binary_identity(realpath, stamp),
    )


@lru_cache(maxsize=16)
def _binary_identity(realpath: str, stamp: tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    with open(realpath, "rb") as binary:
        while chunk := binary.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=16)
def _source_identity(source_root: str, stamps: tuple) -> str:
    digest = hashlib.sha256()
    for name, *_ in stamps:
        path = Path(name)
        digest.update(os.fsencode(path.relative_to(source_root)))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _envar_cache_key(settings) -> str:
    """Compilation-affecting environment settings. CuTe DSL 4.8 exposes these
    through ``cache_key_str``; 4.6 only has the public attributes the compile
    options honor, so render those in a stable order."""
    render = getattr(settings, "cache_key_str", None)
    if render is not None:
        return render()
    dump_dir = ""
    if settings.keep_ptx or settings.keep_cubin or settings.keep_sass:
        dump_dir = f"dump_dir={settings.dump_dir!r};"
    return (
        f"lineinfo={settings.lineinfo!r};"
        f"compiler_opt={settings.compiler_opt!r};"
        f"debug={settings.debug!r};"
        f"enable_assertions={settings.enable_assertions!r};"
        f"enable_tvm_ffi={settings.enable_tvm_ffi!r};"
        f"{dump_dir}"
    )


def compiler_identity(
    target: str, entrypoint, source_root: Path, kernel_name: str
) -> CompilerIdentity:
    tool = Path(SYSTEM_PTXAS)
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise RuntimeError(f"an executable system PTX assembler is required at {tool}")
    info = tool.stat()
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    realpath = str(tool.resolve())
    version, digest = _tool_identity(realpath, stamp)
    assembly_options = " ".join(PTXAS_OPTIONS)
    options = (
        f"--gpu-arch {target} --opt-level 3 "
        f"--ptxas-options {shlex.quote(assembly_options)}"
    )
    function = inspect.unwrap(entrypoint)
    with COMPILE_LOCK:
        BaseDSL._lazy_initialize_dsl(function)
        settings = function._dsl_object.envar
    effective = CompileOptions(
        (GPUArch(target), OptLevel(3), PtxasOptions(assembly_options))
    )
    effective.apply_envar_settings(settings, kernel_name)
    normalized = effective.to_str()
    assembly = tuple(shlex.split(effective.options[PtxasOptions].value.strip("'")))
    if effective.generate_line_info and "--generate-line-info" not in assembly:
        assembly += ("--generate-line-info",)
    source_root = source_root.resolve()
    stamps = []
    for path in sorted(source_root.rglob("*.py")):
        stat = path.stat()
        stamps.append(
            (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        )
    native = Path(_cutlass_ir.__file__).resolve()
    native_stat = native.stat()
    native_stamp = (
        native_stat.st_dev,
        native_stat.st_ino,
        native_stat.st_size,
        native_stat.st_mtime_ns,
    )
    native_identity = (
        str(native),
        native_stamp,
        _binary_identity(str(native), native_stamp),
    )
    return CompilerIdentity(
        target,
        options,
        assembly,
        realpath,
        stamp,
        version,
        digest,
        _envar_cache_key(settings),
        normalized,
        function._dsl_object.get_version().hexdigest(),
        _source_identity(str(source_root), tuple(stamps)),
        native_identity,
    )


_PTX_ENTRY = re.compile(
    r"(?m)^(?P<prefix>[ \t]*\.visible[ \t]+\.entry[ \t]+)"
    r"(?P<name>[A-Za-z_$][A-Za-z0-9_.$]*)[ \t]*\([ \t]*$"
)


def _rename_ptx_entry(ptx: str, kernel_name: str) -> str:
    """Replace CuTe's long generated entry name with the profile-friendly name."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", kernel_name):
        raise ValueError(f"invalid CUDA kernel name: {kernel_name!r}")
    matches = list(_PTX_ENTRY.finditer(ptx))
    if len(matches) != 1:
        raise RuntimeError(f"expected one visible PTX entry, found {len(matches)}")
    match = matches[0]
    return ptx[: match.start("name")] + kernel_name + ptx[match.end("name") :]


def assemble_ptx(
    ptx: str,
    dump_dir: str,
    basename: str,
    *,
    target: str,
    kernel_name: str,
    ptxas_options: tuple[str, ...] = PTXAS_OPTIONS,
) -> tuple[str, bytes, str]:
    """Rename and assemble PTX with the system ptxas."""
    ptx = _rename_ptx_entry(ptx, kernel_name)
    source = Path(dump_dir) / f"{basename}.ptx"
    output = Path(dump_dir) / f"{basename}.cubin"
    source.write_text(ptx)
    assembled = subprocess.run(
        [
            SYSTEM_PTXAS,
            f"-arch={target}",
            *ptxas_options,
            "-o",
            str(output),
            str(source),
        ],
        capture_output=True,
        text=True,
    )
    if assembled.returncode:
        raise RuntimeError(f"{basename} assembly failed: " + assembled.stderr)
    return ptx, output.read_bytes(), SYSTEM_PTXAS


def compile_kernel(
    kernel, arguments: tuple, identity: CompilerIdentity, assemble
) -> bytes:
    """Isolate frontend artifacts and return the assembled launch binary."""
    with tempfile.TemporaryDirectory(prefix="fused_latent_moe_cute_role_") as dump_dir:
        compiled = cute.compile(
            kernel,
            *arguments,
            options=identity.compile_options + f" --keep-ptx --dump-dir {dump_dir}",
        )
        _, cubin, _ = assemble(compiled.artifacts.PTX, dump_dir)
    return cubin
