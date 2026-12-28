"""Isolated regressions for v0.7.5 voice bootstrap, GPU verification, and logging paths."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _clean_env(**updates: str) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "PYTHONLEGACYWINDOWSSTDIO",
        "HF_ENDPOINT",
        "OPENVTS_PIP_INDEX",
        "OPENVTS_ROCM_INDEX",
        "OPENVTS_ROCM_ARCH",
        "OPENVTS_STORAGE_REQUIRED_BYTES",
        "OVTS_TEST_HW_JSON",
        "OVTS_TEST_PIP_TORCH_MODE",
        "OVTS_TEST_PIP_TORCH_EXIT",
        "OVTS_TEST_SIMULATE_PIP_OVERWRITE",
        "OVTS_TEST_PIP_FAIL_TORCH",
        "OPENVTS_TEST_PYTHON311_PROBE",
    ):
        env.pop(key, None)
    env.update(updates)
    return env


def _find_shell(name: str) -> str | None:
    return shutil.which(name)


def _make_venv(base: Path) -> tuple[Path, Path]:
    venv_dir = base / "runtime python 中文 空格"
    venv.create(venv_dir, with_pip=False, symlinks=False)
    python_exe = venv_dir / "Scripts" / "python.exe"
    site_packages = venv_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)
    # CI also runs tests on Python 3.12. These script tests exercise a
    # bundled-Python-3.11 runtime; the fixture reports 3.11.9 while every
    # Python call executes on the real interpreter.
    # The production rejection of Python 3.12 is asserted separately below.
    (site_packages / "sitecustomize.py").write_text(
        "import os\n"
        "import sys\n"
        "if os.environ.get('OPENVTS_TEST_PYTHON311_PROBE') == '1':\n"
        "    sys.version_info = (3, 11, 9, 'final', 0)\n",
        encoding="utf-8",
    )
    return python_exe, site_packages


def _write_site_package(site: Path, dotted: str, source: str) -> None:
    target = site / Path(*dotted.split("."))
    if dotted.endswith(".py"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
        return
    target.mkdir(parents=True, exist_ok=True)
    (target / "__init__.py").write_text(source, encoding="utf-8")


def _write_package_file(site: Path, relative: str, source: str) -> None:
    target = site / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


def _install_modelscope_stubs(site: Path, record_file: Path) -> None:
    _write_package_file(
        site,
        "pip/__main__.py",
        "import sys\nprint('stub pip', ' '.join(sys.argv[1:]))\nraise SystemExit(0)\n",
    )
    _write_package_file(site, "pip/__init__.py", "")
    _write_package_file(
        site,
        "modelscope/__init__.py",
        """
import json
import os
import pathlib


def snapshot_download(model_id, local_dir=None, **kwargs):
    root = pathlib.Path(local_dir or '')
    record = {
        'kind': 'snapshot_download',
        'model_id': model_id,
        'local_dir': str(root),
    }
    with open(os.environ['OPENVTS_TEST_MODELSCOPE_RECORD'], 'a', encoding='utf-8') as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + '\\n')
    if os.environ.get('OPENVTS_TEST_MODELSCOPE_FAIL') == '1':
        print('stub ModelScope download failure', flush=True)
        raise SystemExit(int(os.environ.get('OPENVTS_TEST_MODELSCOPE_EXIT', '7')))
    root.mkdir(parents=True, exist_ok=True)
    for rel in (
        'cosyvoice2.yaml',
        'llm.pt',
        'flow.pt',
        'hift.pt',
        'campplus.onnx',
        'speech_tokenizer_v2.onnx',
    ):
        path = root / rel
        path.write_bytes(b'stub-model')
    (root / 'CosyVoice-BlankEN').mkdir(parents=True, exist_ok=True)
    (root / 'CosyVoice-BlankEN' / 'config.json').write_text('{}', encoding='utf-8')
    print('OK')
""",
    )
    _write_package_file(site, "modelscope/hub/__init__.py", "")
    _write_package_file(
        site,
        "modelscope/hub/file_download.py",
        """
import json
import os
import pathlib


def model_file_download(model_id, file_path, local_dir=None, **kwargs):
    record = {
        'kind': 'model_file_download',
        'model_id': model_id,
        'file_path': file_path,
        'local_dir': str(local_dir),
    }
    with open(os.environ['OPENVTS_TEST_MODELSCOPE_RECORD'], 'a', encoding='utf-8') as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + '\\n')
    dest = pathlib.Path(local_dir) / file_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b'x' * 256)
    return str(dest)
""",
    )


def _write_checkpoint(path: Path, size: int, *, magic: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = b"PK\x03\x04" if magic else b""
    path.write_bytes(prefix + b"x" * max(0, size - len(prefix)))


def _prepare_voicelab_fixture(
    tmp_path: Path,
    *,
    state: dict[str, Any],
) -> dict[str, Any]:
    state = dict(state)
    state.setdefault("av_installed", True)
    state.setdefault("av_version", "12.3.0" if state["av_installed"] else "")
    state.setdefault("av_broken", False)
    state.setdefault("av_skip_batch", False)
    state.setdefault("av_repair_noop", False)
    root = tmp_path / "D 盘 语音 安装 测试"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_voicelab.ps1", "storage_common.ps1"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    data_dir = root / "data"
    target_dir = data_dir / "tts_runtime"
    ckpt = target_dir / "checkpoints"
    _write_checkpoint(ckpt / "converter" / "config.json", 128, magic=False)
    _write_checkpoint(ckpt / "converter" / "checkpoint.pth", 1_000_100, magic=True)
    _write_checkpoint(ckpt / "base_speakers" / "ses" / "zh.pth", 2048, magic=True)

    python_exe, site_packages = _make_venv(root)
    state_path = tmp_path / "torch_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    pip_log = tmp_path / "pip_log.jsonl"
    unidic_dir = tmp_path / "unidic data"
    unidic_dir.mkdir(parents=True, exist_ok=True)
    (unidic_dir / "sys.dic").write_bytes(b"stub-dic" * 128)

    _write_package_file(
        site_packages,
        "pip/__init__.py",
        "",
    )
    _write_package_file(
        site_packages,
        "pip/__main__.py",
        """
import json
import os
import pathlib
import sys

args = sys.argv[1:]
state_path = pathlib.Path(os.environ['OPENVTS_TEST_TORCH_STATE'])
log_path = pathlib.Path(os.environ['OVTS_TEST_PIP_LOG'])
state = json.loads(state_path.read_text(encoding='utf-8'))

def opt(flag):
    if flag in args and args.index(flag) + 1 < len(args):
        return args[args.index(flag) + 1]
    return ''

constraint_path = opt('-c')
constraint_content = ''
if constraint_path:
    cp = pathlib.Path(constraint_path)
    if cp.is_file():
        constraint_content = cp.read_text(encoding='utf-8')

with log_path.open('a', encoding='utf-8') as fp:
    fp.write(json.dumps({
        'args': args,
        'constraint_path': constraint_path,
        'constraint_content': constraint_content,
    }, ensure_ascii=False) + '\\n')

if 'install' not in args:
    raise SystemExit(0)

names = set()
for raw in args:
    low = raw.strip().lower()
    if low.startswith('torchaudio'):
        names.add('torchaudio')
    elif low.startswith('torch'):
        names.add('torch')
torch_requested = 'torch' in names or 'torchaudio' in names

if torch_requested:
    if os.environ.get('OVTS_TEST_PIP_TORCH_EXIT'):
        print('simulated torch install failure', file=sys.stderr, flush=True)
        raise SystemExit(int(os.environ['OVTS_TEST_PIP_TORCH_EXIT']))
    if os.environ.get('OVTS_TEST_PIP_FAIL_TORCH'):
        raise SystemExit(9)
    mode = os.environ.get('OVTS_TEST_PIP_TORCH_MODE', 'auto').strip().lower()
    if mode == 'noop':
        print('Requirement already satisfied: torch', flush=True)
        raise SystemExit(0)
    idx = opt('--index-url').lower()
    if mode in ('cpu', 'cuda', 'rocm'):
        target = mode
    elif 'cu1' in idx or 'cuda' in idx:
        target = 'cuda'
    elif 'rocm' in idx or 'amd.com' in idx:
        target = 'rocm'
    else:
        target = 'cpu'
    force = ('--force-reinstall' in args) or ('--reinstall' in args)
    if state.get('installed') and not force:
        print('Requirement already satisfied: torch', flush=True)
        raise SystemExit(0)
    if target == 'cuda':
        state.update({
            'installed': True,
            'backend': 'cuda',
            'torch_version': '2.6.0+cu124',
            'torchaudio_version': '2.6.0+cu124',
            'cuda_version': '12.4',
            'hip_version': '',
            'gpu_name': 'NVIDIA GeForce RTX 4090',
        })
    elif target == 'rocm':
        state.update({
            'installed': True,
            'backend': 'rocm',
            'torch_version': '2.3.1+rocm6.2',
            'torchaudio_version': '2.3.1+rocm6.2',
            'cuda_version': '',
            'hip_version': '6.2',
            'gpu_name': 'AMD Radeon AI PRO R9700',
        })
    else:
        state.update({
            'installed': True,
            'backend': 'cpu',
            'torch_version': '2.3.1+cpu',
            'torchaudio_version': '2.3.1+cpu',
            'cuda_version': '',
            'hip_version': '',
            'gpu_name': '',
        })
    state_path.write_text(json.dumps(state), encoding='utf-8')
    print('Successfully installed torch', flush=True)
else:
    av_specs = [
        arg for arg in args
        if arg.strip().lower() == 'av'
        or arg.strip().lower().startswith('av>=')
        or arg.strip().lower().startswith('av==')
    ]
    if av_specs:
        force_av = ('--force-reinstall' in args) or ('--reinstall' in args)
        batch_deps = any(
            arg.strip().lower().startswith(('numpy==', 'scipy==', 'transformers=='))
            for arg in args
        )
        installed = bool(state.get('av_installed'))
        version = str(state.get('av_version', '') or '')
        try:
            major = int(version.split('.')[0]) if version else 0
        except ValueError:
            major = 0
        satisfied = installed and major >= 12 and not force_av
        if state.get('av_repair_noop'):
            print('Requirement already satisfied: av (simulated noop)', flush=True)
            raise SystemExit(0)
        if satisfied:
            print('Requirement already satisfied: av', flush=True)
            raise SystemExit(0)
        if batch_deps and state.get('av_skip_batch') and not force_av:
            print('Requirement already satisfied: av (batch skip)', flush=True)
            raise SystemExit(0)
        state.update({
            'av_installed': True,
            'av_version': '12.3.0',
            'av_broken': False,
        })
        state_path.write_text(json.dumps(state), encoding='utf-8')
        print('Successfully installed av-12.3.0', flush=True)
        raise SystemExit(0)
    overwrite = os.environ.get('OVTS_TEST_SIMULATE_PIP_OVERWRITE') == '1'
    if overwrite and state.get('backend') in ('cuda', 'rocm'):
        if 'torch==' not in constraint_content or 'torchaudio==' not in constraint_content:
            state.update({
                'installed': True,
                'backend': 'cpu',
                'torch_version': '2.3.1+cpu',
                'torchaudio_version': '2.3.1+cpu',
                'cuda_version': '',
                'hip_version': '',
                'gpu_name': '',
            })
            state_path.write_text(json.dumps(state), encoding='utf-8')
raise SystemExit(0)
""",
    )
    _write_package_file(
        site_packages,
        "torch/__init__.py",
        """
import json
import os
import pathlib

_state_path = pathlib.Path(os.environ['OPENVTS_TEST_TORCH_STATE'])
_state = json.loads(_state_path.read_text(encoding='utf-8'))
if not _state.get('installed'):
    raise ImportError("No module named 'torch'")
__version__ = str(_state.get('torch_version', ''))
_backend = str(_state.get('backend', 'cpu'))

class _Cuda:
    @staticmethod
    def is_available():
        return _backend in ('cuda', 'rocm')
    @staticmethod
    def device_count():
        return 1 if _backend in ('cuda', 'rocm') else 0
    @staticmethod
    def get_device_name(_idx=0):
        return str(_state.get('gpu_name', ''))

cuda = _Cuda()

class _Version:
    cuda = _state.get('cuda_version') or None
    hip = _state.get('hip_version') or None

version = _Version()
""",
    )
    _write_package_file(
        site_packages,
        "torchaudio/__init__.py",
        """
import json
import os
import pathlib

_state_path = pathlib.Path(os.environ['OPENVTS_TEST_TORCH_STATE'])
_state = json.loads(_state_path.read_text(encoding='utf-8'))
if not _state.get('installed') or not _state.get('torchaudio_version'):
    raise ImportError("No module named 'torchaudio'")
__version__ = str(_state.get('torchaudio_version', ''))
""",
    )
    _write_package_file(
        site_packages,
        "unidic/__init__.py",
        "import os\nDICDIR = os.environ['OVTS_TEST_UNIDIC_DIR']\n",
    )
    _write_package_file(site_packages, "nltk/__init__.py", "")
    _write_package_file(site_packages, "nltk/downloader.py", "raise SystemExit(0)\n")
    _write_package_file(
        site_packages,
        "huggingface_hub/__init__.py",
        "def snapshot_download(*_args, **_kwargs):\n    return ''\n",
    )
    _write_package_file(
        site_packages,
        "huggingface_hub/constants.py",
        "ENDPOINT = ''\nHUGGINGFACE_CO_URL_TEMPLATE = ''\n",
    )
    _write_package_file(site_packages, "numpy.py", "__version__ = '1.26.4'\n")
    _write_package_file(site_packages, "librosa.py", "__version__ = '0.10.2.post1'\n")
    _write_package_file(site_packages, "transformers.py", "__version__ = '4.51.3'\n")
    _write_package_file(site_packages, "openvoice/__init__.py", "")
    _write_package_file(site_packages, "openvoice/api.py", "")
    _write_package_file(site_packages, "melo/__init__.py", "")
    _write_package_file(site_packages, "melo/api.py", "")
    _write_package_file(
        site_packages,
        "av/__init__.py",
        """
import json
import os
import pathlib

_state_path = pathlib.Path(os.environ['OPENVTS_TEST_TORCH_STATE'])
_state = json.loads(_state_path.read_text(encoding='utf-8'))
if not _state.get('av_installed'):
    raise ImportError("No module named 'av'")
if _state.get('av_broken'):
    raise ImportError('PyAV native decoder failed to load')
__version__ = str(_state.get('av_version', '') or '')

def open(*_args, **_kwargs):
    raise RuntimeError('stub av.open must not be called in bootstrap tests')
""",
    )
    _write_package_file(site_packages, "av/audio/__init__.py", "")
    _write_package_file(
        site_packages,
        "av/audio/resampler.py",
        """
class AudioResampler:
    pass
""",
    )
    return {
        "root": root,
        "app_dir": app_dir,
        "script": app_dir / "bootstrap_voicelab.ps1",
        "data_dir": data_dir,
        "target_dir": target_dir,
        "python_exe": python_exe,
        "site_packages": site_packages,
        "state_path": state_path,
        "pip_log": pip_log,
        "unidic_dir": unidic_dir,
    }


def _run_voicelab_script(
    shell: str,
    fixture: dict[str, Any],
    tmp_path: Path,
    *,
    device_mode: str,
    hardware: list[dict[str, str]] | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    harness = tmp_path / "run_voicelab_harness.ps1"
    harness.write_text(
        "$items = @()\n"
        "if (-not [string]::IsNullOrWhiteSpace($env:OVTS_TEST_HW_JSON)) {\n"
        "  $parsed = $env:OVTS_TEST_HW_JSON | ConvertFrom-Json\n"
        "  if ($null -ne $parsed) { $items = @($parsed) }\n"
        "}\n"
        "function Get-CimInstance {\n"
        "  [CmdletBinding()]\n"
        "  param([Parameter(Position=0)][string]$ClassName)\n"
        "  if ($ClassName -eq 'Win32_VideoController') { return $items }\n"
        "  return @()\n"
        "}\n"
        "try {\n"
        "  & $env:OVTS_TEST_SCRIPT -TargetDir $env:OVTS_TEST_TARGET "
        "-DataRoot $env:OVTS_TEST_DATA -PythonExe $env:OVTS_TEST_PY "
        "-DeviceMode $env:OVTS_TEST_MODE -MirrorMode global\n"
        "  exit $LASTEXITCODE\n"
        "} catch {\n"
        "  Write-Error $_\n"
        "  exit 1\n"
        "}\n",
        encoding="ascii",
    )
    env = _clean_env(
        OPENVTS_APP_ROOT=str(fixture["root"]),
        OPENVTS_PACKAGED="1",
        OPENVTS_APP_VERSION="0.7.5-test",
        OPENVTS_STORAGE_REQUIRED_BYTES="1",
        HF_ENDPOINT="https://hf.test",
        OPENVTS_TEST_TORCH_STATE=str(fixture["state_path"]),
        OVTS_TEST_PIP_LOG=str(fixture["pip_log"]),
        OVTS_TEST_UNIDIC_DIR=str(fixture["unidic_dir"]),
        OVTS_TEST_SCRIPT=str(fixture["script"]),
        OVTS_TEST_TARGET=str(fixture["target_dir"]),
        OVTS_TEST_DATA=str(fixture["data_dir"]),
        OVTS_TEST_PY=str(fixture["python_exe"]),
        OVTS_TEST_MODE=device_mode,
        OVTS_TEST_HW_JSON=json.dumps(hardware or [], ensure_ascii=False),
        OPENVTS_TEST_PYTHON311_PROBE="1",
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(harness),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env=env,
        check=False,
    )


def _run_voicelab_check(
    shell: str,
    fixture: dict[str, Any],
    *,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = _clean_env(
        OPENVTS_APP_ROOT=str(fixture["root"]),
        OPENVTS_PACKAGED="1",
        OPENVTS_APP_VERSION="0.7.6-test",
        OPENVTS_TEST_TORCH_STATE=str(fixture["state_path"]),
        OVTS_TEST_PIP_LOG=str(fixture["pip_log"]),
        OVTS_TEST_UNIDIC_DIR=str(fixture["unidic_dir"]),
        OPENVTS_TEST_PYTHON311_PROBE="1",
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(fixture["script"]),
            "-CheckOnly",
            "-TargetDir",
            str(fixture["target_dir"]),
            "-PythonExe",
            str(fixture["python_exe"]),
            "-DeviceMode",
            "cpu",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env=env,
        check=False,
    )


def _write_voicelab_state(fixture: dict[str, Any], **updates: Any) -> None:
    state = json.loads(fixture["state_path"].read_text(encoding="utf-8"))
    state.update(updates)
    fixture["state_path"].write_text(json.dumps(state), encoding="utf-8")


def _dedicated_av_pip_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if any(arg.strip().lower().startswith("av>=") for arg in event["args"])
        and not any(arg.strip().lower().startswith("numpy==") for arg in event["args"])
    ]


def _prepare_qwen_fixture(tmp_path: Path, *, state: dict[str, Any]) -> dict[str, Any]:
    root = tmp_path / "D 盘 超高档 安装 测试"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_qwen_tts.ps1", "storage_common.ps1"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    data_dir = root / "data"
    target_dir = data_dir / "tts_runtime"
    target_dir.mkdir(parents=True)
    stubs = tmp_path / "qwen stubs 中文 空格"
    state_path = tmp_path / "qwen_torch_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    pip_log = tmp_path / "qwen_pip_log.jsonl"

    _write_package_file(
        stubs,
        "pip/__init__.py",
        "",
    )
    _write_package_file(
        stubs,
        "pip/__main__.py",
        """
import json
import os
import pathlib
import sys

args = sys.argv[1:]
state_path = pathlib.Path(os.environ['OPENVTS_TEST_TORCH_STATE'])
log_path = pathlib.Path(os.environ['OVTS_TEST_PIP_LOG'])
state = json.loads(state_path.read_text(encoding='utf-8'))

def opt(flag):
    if flag in args and args.index(flag) + 1 < len(args):
        return args[args.index(flag) + 1]
    return ''

constraint_path = opt('-c')
constraint_content = ''
if constraint_path and pathlib.Path(constraint_path).is_file():
    constraint_content = pathlib.Path(constraint_path).read_text(encoding='utf-8')
with log_path.open('a', encoding='utf-8') as fp:
    fp.write(json.dumps({
        'args': args,
        'constraint_path': constraint_path,
        'constraint_content': constraint_content,
    }, ensure_ascii=False) + '\\n')
if 'install' not in args:
    raise SystemExit(0)
names = set()
for raw in args:
    low = raw.strip().lower()
    if low.startswith('torchaudio'):
        names.add('torchaudio')
    elif low.startswith('torch'):
        names.add('torch')
if 'torch' in names or 'torchaudio' in names:
    if os.environ.get('OVTS_TEST_PIP_FAIL_TORCH'):
        raise SystemExit(9)
    if os.environ.get('OVTS_TEST_PIP_TORCH_MODE', 'auto') == 'noop':
        raise SystemExit(0)
    idx = opt('--index-url').lower()
    target = 'cuda' if ('cu1' in idx or 'cuda' in idx) else (
        'rocm' if ('rocm' in idx or 'amd.com' in idx) else 'cpu'
    )
    force = ('--force-reinstall' in args) or ('--reinstall' in args)
    if state.get('installed') and not force:
        raise SystemExit(0)
    if target == 'cuda':
        state.update({
            'installed': True, 'backend': 'cuda',
            'torch_version': '2.6.0+cu124',
            'torchaudio_version': '2.6.0+cu124',
            'cuda_version': '12.4', 'hip_version': '',
            'gpu_name': 'NVIDIA GeForce RTX 4090',
        })
    else:
        state.update({
            'installed': True, 'backend': 'cpu',
            'torch_version': '2.3.1+cpu',
            'torchaudio_version': '2.3.1+cpu',
            'cuda_version': '', 'hip_version': '', 'gpu_name': '',
        })
    state_path.write_text(json.dumps(state), encoding='utf-8')
raise SystemExit(0)
""",
    )
    _write_package_file(
        stubs,
        "torch/__init__.py",
        """
import json
import os
import pathlib

_state_path = pathlib.Path(os.environ['OPENVTS_TEST_TORCH_STATE'])
_state = json.loads(_state_path.read_text(encoding='utf-8'))
if not _state.get('installed'):
    raise ImportError("No module named 'torch'")
__version__ = str(_state.get('torch_version', ''))
_backend = str(_state.get('backend', 'cpu'))

class _Cuda:
    @staticmethod
    def is_available():
        return _backend in ('cuda', 'rocm')
    @staticmethod
    def device_count():
        return 1 if _backend in ('cuda', 'rocm') else 0
    @staticmethod
    def get_device_name(_idx=0):
        return str(_state.get('gpu_name', ''))

cuda = _Cuda()

class _Version:
    cuda = _state.get('cuda_version') or None
    hip = _state.get('hip_version') or None

version = _Version()
""",
    )
    _write_package_file(
        stubs,
        "torchaudio/__init__.py",
        """
import json
import os
import pathlib

_state_path = pathlib.Path(os.environ['OPENVTS_TEST_TORCH_STATE'])
_state = json.loads(_state_path.read_text(encoding='utf-8'))
__version__ = str(_state.get('torchaudio_version', ''))
""",
    )
    _write_package_file(stubs, "torchaudio/compliance/__init__.py", "")
    _write_package_file(stubs, "torchaudio/compliance/kaldi.py", "")
    _write_package_file(stubs, "transformers.py", "__version__ = '4.57.3'\n")
    _write_package_file(stubs, "accelerate.py", "__version__ = '1.12.0'\n")
    _write_package_file(stubs, "qwen_tts.py", "__version__ = '0.1.1'\n")
    _write_package_file(stubs, "numpy.py", "__version__ = '1.26.4'\n")
    _write_package_file(stubs, "librosa.py", "")
    _write_package_file(stubs, "av.py", "")
    _write_package_file(stubs, "soundfile.py", "")
    _write_package_file(stubs, "einops.py", "")
    _write_package_file(stubs, "onnxruntime.py", "")
    _write_package_file(stubs, "sox.py", "")
    return {
        "root": root,
        "app_dir": app_dir,
        "script": app_dir / "bootstrap_qwen_tts.ps1",
        "data_dir": data_dir,
        "target_dir": target_dir,
        "python_exe": Path(sys.executable),
        "stubs": stubs,
        "state_path": state_path,
        "pip_log": pip_log,
        "unidic_dir": tmp_path,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _pip_requests_torch(args: list[str]) -> bool:
    skip_next = False
    options_with_value = {
        "-c",
        "--constraint",
        "--index-url",
        "--extra-index-url",
        "--find-links",
        "-f",
        "--python",
        "--dest",
        "-d",
    }
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in options_with_value:
            skip_next = True
            continue
        low = arg.strip().lower()
        if "/" in arg or "\\" in arg:
            continue
        if low.startswith("torch"):
            return True
    return False


def _nvidia_hardware() -> list[dict[str, str]]:
    return [
        {
            "Name": "NVIDIA GeForce RTX 4090",
            "PNPDeviceID": "PCI\\VEN_10DE&DEV_2684",
        }
    ]


def _amd_hardware() -> list[dict[str, str]]:
    return [
        {
            "Name": "AMD Radeon AI PRO R9700",
            "PNPDeviceID": "PCI\\VEN_1002&DEV_7551",
        }
    ]


def _cpu_state(*, installed: bool = True) -> dict[str, Any]:
    return {
        "installed": installed,
        "backend": "cpu",
        "torch_version": "2.3.1+cpu" if installed else "",
        "torchaudio_version": "2.3.1+cpu" if installed else "",
        "cuda_version": "",
        "hip_version": "",
        "gpu_name": "",
    }


def _cuda_state() -> dict[str, Any]:
    return {
        "installed": True,
        "backend": "cuda",
        "torch_version": "2.6.0+cu124",
        "torchaudio_version": "2.6.0+cu124",
        "cuda_version": "12.4",
        "hip_version": "",
        "gpu_name": "NVIDIA GeForce RTX 4090",
    }


def _rocm_state() -> dict[str, Any]:
    return {
        "installed": True,
        "backend": "rocm",
        "torch_version": "2.3.1+rocm6.2",
        "torchaudio_version": "2.3.1+rocm6.2",
        "cuda_version": "",
        "hip_version": "6.2",
        "gpu_name": "AMD Radeon AI PRO R9700",
    }


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
@pytest.mark.parametrize("shell_name", ["powershell.exe", "pwsh"])
def test_bootstrap_cosyvoice_modelscope_real_script_ps51_and_pwsh(
    shell_name: str, tmp_path: Path
) -> None:
    shell = _find_shell(shell_name)
    if not shell:
        pytest.skip(f"{shell_name} unavailable")
    root = tmp_path / "D 盘 模型 路径"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_cosyvoice.ps1", "storage_common.ps1"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    data_dir = root / "data"
    target_dir = data_dir / "tts_runtime"
    cosy = target_dir / "src" / "CosyVoice"
    (cosy / "cosyvoice" / "cli").mkdir(parents=True)
    (cosy / "cosyvoice" / "cli" / "cosyvoice.py").write_text("# stub", encoding="utf-8")
    matcha = cosy / "third_party" / "Matcha-TTS"
    (matcha / "matcha" / "utils").mkdir(parents=True)
    (matcha / "matcha" / "utils" / "utils.py").write_text("# stub", encoding="utf-8")
    python_exe, site_packages = _make_venv(root)
    record_file = tmp_path / "modelscope_records.jsonl"
    _install_modelscope_stubs(site_packages, record_file)
    env = _clean_env(
        OPENVTS_APP_ROOT=str(root),
        OPENVTS_PACKAGED="1",
        OPENVTS_APP_VERSION="0.7.5-test",
        OPENVTS_STORAGE_REQUIRED_BYTES="1",
        OPENVTS_TEST_MODELSCOPE_RECORD=str(record_file),
        OPENVTS_TEST_MODELSCOPE_FAIL="0",
        OPENVTS_TEST_PYTHON311_PROBE="1",
    )
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(app_dir / "bootstrap_cosyvoice.ps1"),
            "-TargetDir",
            str(target_dir),
            "-DataRoot",
            str(data_dir),
            "-PythonExe",
            str(python_exe),
            "-MirrorMode",
            "global",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SyntaxError" not in result.stdout + result.stderr
    records = _read_jsonl(record_file)
    snapshots = [r for r in records if r.get("kind") == "snapshot_download"]
    wetext = [r for r in records if r.get("kind") == "model_file_download"]
    assert snapshots == [
        {
            "kind": "snapshot_download",
            "model_id": "iic/CosyVoice2-0.5B",
            "local_dir": str(target_dir / "models" / "CosyVoice2-0.5B"),
        }
    ]
    assert len(wetext) == 4
    assert all(item["model_id"] == "pengzhendong/wetext" for item in wetext)
    assert list((data_dir / "temp").glob("ovts-cosyvoice-download-*.py")) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
@pytest.mark.parametrize("shell_name", ["powershell.exe", "pwsh"])
def test_bootstrap_cosyvoice_modelscope_failure_exit_and_log(
    shell_name: str, tmp_path: Path
) -> None:
    shell = _find_shell(shell_name)
    if not shell:
        pytest.skip(f"{shell_name} unavailable")
    root = tmp_path / "D 盘 失败 日志"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_cosyvoice.ps1", "storage_common.ps1"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    data_dir = root / "data"
    target_dir = data_dir / "tts_runtime"
    cosy = target_dir / "src" / "CosyVoice"
    (cosy / "cosyvoice" / "cli").mkdir(parents=True)
    (cosy / "cosyvoice" / "cli" / "cosyvoice.py").write_text("# stub", encoding="utf-8")
    matcha = cosy / "third_party" / "Matcha-TTS"
    (matcha / "matcha" / "utils").mkdir(parents=True)
    (matcha / "matcha" / "utils" / "utils.py").write_text("# stub", encoding="utf-8")
    python_exe, site_packages = _make_venv(root)
    record_file = tmp_path / "modelscope_records.jsonl"
    _install_modelscope_stubs(site_packages, record_file)
    env = _clean_env(
        OPENVTS_APP_ROOT=str(root),
        OPENVTS_PACKAGED="1",
        OPENVTS_APP_VERSION="0.7.5-test",
        OPENVTS_STORAGE_REQUIRED_BYTES="1",
        OPENVTS_TEST_MODELSCOPE_RECORD=str(record_file),
        OPENVTS_TEST_MODELSCOPE_FAIL="1",
        OPENVTS_TEST_MODELSCOPE_EXIT="7",
        OPENVTS_TEST_PYTHON311_PROBE="1",
    )
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(app_dir / "bootstrap_cosyvoice.ps1"),
            "-TargetDir",
            str(target_dir),
            "-DataRoot",
            str(data_dir),
            "-PythonExe",
            str(python_exe),
            "-MirrorMode",
            "global",
            "-SkipWetext",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        env=env,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Failed to download iic/CosyVoice2-0.5B via ModelScope (exit 7)" in result.stdout
    assert "SyntaxError" not in result.stdout + result.stderr
    log_path = data_dir / "logs" / "launch.log"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    assert "[cosyvoice]" in text
    assert "version=0.7.5-test" in text
    assert "mirror_mode=global (海外源)" in text
    assert "stage=下载 CosyVoice2 模型" in text
    assert "exit_code=1" in text
    assert "Failed to download iic/CosyVoice2-0.5B via ModelScope (exit 7)" in text
    records = _read_jsonl(record_file)
    assert records and records[0]["model_id"] == "iic/CosyVoice2-0.5B"
    assert list((data_dir / "temp").glob("ovts-cosyvoice-download-*.py")) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
@pytest.mark.parametrize("shell_name", ["powershell.exe", "pwsh"])
def test_bootstrap_voicelab_cpu_to_cuda_verifies_backend_and_constraints(
    shell_name: str, tmp_path: Path
) -> None:
    shell = _find_shell(shell_name)
    if not shell:
        pytest.skip(f"{shell_name} unavailable")
    fixture = _prepare_voicelab_fixture(tmp_path, state=_cpu_state())
    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_nvidia_hardware(),
        extra_env={
            "OVTS_TEST_SIMULATE_PIP_OVERWRITE": "1",
            "OPENVTS_PIP_INDEX": "https://custom-pypi.example/simple",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    state = json.loads(fixture["state_path"].read_text(encoding="utf-8"))
    assert state["backend"] == "cuda"
    stamp = json.loads(
        (fixture["target_dir"] / ".voicelab_ready.json").read_text(encoding="utf-8")
    )
    assert stamp["ready"] is True
    assert stamp["device_mode"] == "gpu"
    assert stamp["gpu_available"] is True
    assert stamp["gpu_backend"] == "cuda"
    assert stamp["torch_version"] == "2.6.0+cu124"
    events = _read_jsonl(fixture["pip_log"])
    torch_events = [e for e in events if "--force-reinstall" in e["args"]]
    assert torch_events
    assert "--no-deps" in torch_events[0]["args"]
    dep_events = [
        e for e in events if "--force-reinstall" not in e["args"] and "install" in e["args"]
    ]
    constrained = [e for e in dep_events if e["constraint_content"]]
    assert constrained, events
    assert "torch==2.6.0+cu124" in constrained[-1]["constraint_content"]
    assert "torchaudio==2.6.0+cu124" in constrained[-1]["constraint_content"]
    assert any(
        "custom-pypi.example" in " ".join(e["args"]) for e in dep_events
    )
    assert list((fixture["data_dir"] / "temp").glob("torch-constraints-*.txt")) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_bootstrap_voicelab_rejects_python_312_and_logs_reason(tmp_path: Path) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    root = tmp_path / "D 盘 312 拒绝"
    app_dir = root / "runtime" / "app"
    app_dir.mkdir(parents=True)
    for name in ("bootstrap_voicelab.ps1", "storage_common.ps1"):
        shutil.copy2(SCRIPTS / name, app_dir / name)
    data_dir = root / "data"
    python_312 = tmp_path / "python_312.cmd"
    python_312.write_text("@echo off\r\necho 3.12.16\r\nexit /b 0\r\n", encoding="ascii")
    env = _clean_env(
        OPENVTS_APP_ROOT=str(root),
        OPENVTS_PACKAGED="1",
        OPENVTS_APP_VERSION="0.7.5-test",
        OPENVTS_STORAGE_REQUIRED_BYTES="1",
    )
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(app_dir / "bootstrap_voicelab.ps1"),
            "-TargetDir",
            str(data_dir / "tts_runtime"),
            "-DataRoot",
            str(data_dir),
            "-PythonExe",
            str(python_312),
            "-DeviceMode",
            "cpu",
            "-MirrorMode",
            "global",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        env=env,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "requires Python 3.11.x, got 3.12.16" in result.stdout
    log_path = data_dir / "logs" / "launch.log"
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    assert "[voicelab]" in log_text
    assert "requires Python 3.11.x, got 3.12.16" in log_text
    assert "exit_code=1" in log_text


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_bootstrap_voicelab_gpu_failure_invalidates_stamp_and_retry_succeeds(
    tmp_path: Path,
) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_voicelab_fixture(tmp_path, state=_cpu_state())
    stale_stamp = fixture["target_dir"] / ".voicelab_ready.json"
    stale_stamp.write_text(
        json.dumps({"ready": True, "device_mode": "cpu", "gpu_available": False}),
        encoding="utf-8",
    )
    failed = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_nvidia_hardware(),
        extra_env={"OVTS_TEST_PIP_TORCH_MODE": "noop"},
    )
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert not stale_stamp.exists(), "stale ready stamp survived a failed GPU conversion"
    assert "GPU backend verification failed" in failed.stdout
    install_log = fixture["target_dir"] / "install.log"
    assert install_log.is_file()
    assert "GPU backend verification failed" in install_log.read_text(
        encoding="utf-8", errors="replace"
    )
    launch_log = fixture["data_dir"] / "logs" / "launch.log"
    launch_text = launch_log.read_text(encoding="utf-8", errors="replace")
    assert "[voicelab]" in launch_text
    assert "exit_code=1" in launch_text
    assert "GPU backend verification failed" in launch_text

    retried = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_nvidia_hardware(),
    )
    assert retried.returncode == 0, retried.stdout + retried.stderr
    stamp = json.loads(stale_stamp.read_text(encoding="utf-8"))
    assert stamp["ready"] is True
    assert stamp["gpu_backend"] == "cuda"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_bootstrap_voicelab_gpu_mode_without_gpu_fails_before_torch_install(
    tmp_path: Path,
) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_voicelab_fixture(tmp_path, state=_cpu_state())
    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=[
            {
                "Name": "OrayIddDriver Device",
                "PNPDeviceID": "ROOT\\DISPLAY\\0000",
            }
        ],
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "no supported NVIDIA CUDA or AMD ROCm GPU was detected" in result.stdout
    assert not (fixture["target_dir"] / ".voicelab_ready.json").exists()
    events = _read_jsonl(fixture["pip_log"])
    assert not any("torch" in " ".join(e["args"]).lower() for e in events), events


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_bootstrap_voicelab_rocm_custom_index_and_offline_reuse(tmp_path: Path) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_voicelab_fixture(tmp_path, state=_cpu_state())
    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_amd_hardware(),
        extra_env={
            "OPENVTS_ROCM_ARCH": "gfx1201",
            "OPENVTS_ROCM_INDEX": "https://custom.example/rocm/simple/",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    stamp = json.loads(
        (fixture["target_dir"] / ".voicelab_ready.json").read_text(encoding="utf-8")
    )
    assert stamp["gpu_backend"] == "rocm"
    assert stamp["gpu_available"] is True
    events = _read_jsonl(fixture["pip_log"])
    rocm_events = [e for e in events if "--index-url" in e["args"]]
    assert any("custom.example" in " ".join(e["args"]) for e in rocm_events)
    state = json.loads(fixture["state_path"].read_text(encoding="utf-8"))
    assert state["backend"] == "rocm"

    fixture["pip_log"].unlink(missing_ok=True)
    reused = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_amd_hardware(),
        extra_env={
            "OPENVTS_ROCM_ARCH": "gfx1201",
            "OVTS_TEST_PIP_FAIL_TORCH": "1",
        },
    )
    assert reused.returncode == 0, reused.stdout + reused.stderr
    assert "Keeping existing GPU PyTorch" in reused.stdout
    reuse_events = _read_jsonl(fixture["pip_log"])
    assert not any(_pip_requests_torch(e["args"]) for e in reuse_events), reuse_events


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_bootstrap_voicelab_low_tier_cpu_install_remains_ready(tmp_path: Path) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_voicelab_fixture(tmp_path, state=_cpu_state(installed=False))
    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="cpu",
        hardware=[],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    state = json.loads(fixture["state_path"].read_text(encoding="utf-8"))
    assert state["backend"] == "cpu"
    stamp = json.loads(
        (fixture["target_dir"] / ".voicelab_ready.json").read_text(encoding="utf-8")
    )
    assert stamp["ready"] is True
    assert stamp["device_mode"] == "cpu"
    assert stamp["gpu_available"] is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
@pytest.mark.parametrize("shell_name", ["powershell.exe", "pwsh"])
def test_voicelab_checkonly_requires_ready_av_decoder_contrast(
    shell_name: str,
    tmp_path: Path,
) -> None:
    shell = _find_shell(shell_name)
    if not shell:
        pytest.skip(f"{shell_name} unavailable")
    fixture = _prepare_voicelab_fixture(
        tmp_path,
        state={**_cpu_state(), "av_installed": True, "av_version": "12.3.0"},
    )
    cases = [
        (
            "missing",
            {"av_installed": False, "av_version": "", "av_broken": False},
            "",
            "No module named 'av'",
        ),
        (
            "old",
            {"av_installed": True, "av_version": "11.9.0", "av_broken": False},
            "11.9.0",
            "12.0.0",
        ),
        (
            "broken",
            {"av_installed": True, "av_version": "12.3.0", "av_broken": True},
            "",
            "PyAV native decoder failed",
        ),
        (
            "ready",
            {"av_installed": True, "av_version": "12.3.0", "av_broken": False},
            "12.3.0",
            "",
        ),
    ]
    for name, updates, expect_version, expect_error in cases:
        _write_voicelab_state(fixture, **updates)
        result = _run_voicelab_check(
            shell,
            fixture,
            extra_env={"OPENVTS_PIP_INDEX": "https://127.0.0.1:9/unreachable/simple"},
        )
        assert result.returncode == 0, f"{name}: {result.stderr or result.stdout}"
        assert result.stderr == "", f"{name}: {result.stderr}"
        payload = json.loads(result.stdout)
        expect_ready = name == "ready"
        assert payload["av_ready"] is expect_ready, name
        assert payload["deps_ready"] is expect_ready, name
        assert payload["ready"] is expect_ready, name
        assert payload["av_version"] == expect_version, name
        if expect_error:
            assert expect_error in payload["av_error"], (name, payload["av_error"])
        else:
            assert payload["av_error"] == "", name
    assert not fixture["pip_log"].exists()
    assert not (fixture["target_dir"] / "install.log").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_voicelab_repair_installs_skipped_av_from_custom_source(tmp_path: Path) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_voicelab_fixture(
        tmp_path,
        state={
            **_cpu_state(),
            "av_installed": False,
            "av_version": "",
            "av_skip_batch": True,
        },
    )

    before = _run_voicelab_check(shell, fixture)
    assert before.returncode == 0, before.stderr or before.stdout
    before_payload = json.loads(before.stdout)
    assert before_payload["av_ready"] is False
    assert before_payload["deps_ready"] is False
    assert before_payload["ready"] is False

    custom_index = "https://custom.example/simple/"
    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="cpu",
        hardware=[],
        extra_env={"OPENVTS_PIP_INDEX": custom_index},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PyAV M4A decoder is not ready" in result.stdout
    assert f"Installing PyAV M4A decoder via {custom_index}" in result.stdout

    state = json.loads(fixture["state_path"].read_text(encoding="utf-8"))
    assert state["av_installed"] is True
    assert state["av_version"] == "12.3.0"
    assert state["av_broken"] is False
    events = _read_jsonl(fixture["pip_log"])
    assert any(
        "av>=12.0.0" in event["args"] and "numpy==1.26.4" in event["args"]
        for event in events
    )
    dedicated = _dedicated_av_pip_events(events)
    assert len(dedicated) == 1, dedicated
    assert custom_index in dedicated[0]["args"], dedicated[0]["args"]
    assert "--force-reinstall" not in dedicated[0]["args"]

    stamp = json.loads(
        (fixture["target_dir"] / ".voicelab_ready.json").read_text(encoding="utf-8")
    )
    assert stamp["ready"] is True
    assert stamp["av_ready"] is True
    assert stamp["av_version"] == "12.3.0"

    after = _run_voicelab_check(shell, fixture)
    assert after.returncode == 0, after.stderr or after.stdout
    after_payload = json.loads(after.stdout)
    assert after_payload["av_ready"] is True
    assert after_payload["deps_ready"] is True
    assert after_payload["ready"] is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_voicelab_repair_force_reinstalls_satisfied_but_broken_av(tmp_path: Path) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_voicelab_fixture(
        tmp_path,
        state={
            **_cpu_state(),
            "av_installed": True,
            "av_version": "12.3.0",
            "av_broken": True,
        },
    )

    before = _run_voicelab_check(shell, fixture)
    assert before.returncode == 0, before.stderr or before.stdout
    before_payload = json.loads(before.stdout)
    assert before_payload["av_ready"] is False
    assert before_payload["deps_ready"] is False
    assert "PyAV native decoder failed" in before_payload["av_error"]

    custom_index = "https://custom.example/simple/"
    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="cpu",
        hardware=[],
        extra_env={"OPENVTS_PIP_INDEX": custom_index},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "forcing reinstall of av>=12.0.0" in result.stdout

    state = json.loads(fixture["state_path"].read_text(encoding="utf-8"))
    assert state["av_installed"] is True
    assert state["av_version"] == "12.3.0"
    assert state["av_broken"] is False
    events = _read_jsonl(fixture["pip_log"])
    dedicated = _dedicated_av_pip_events(events)
    assert len(dedicated) == 2, dedicated
    assert "--force-reinstall" not in dedicated[0]["args"]
    force_event = dedicated[1]
    assert "--force-reinstall" in force_event["args"]
    assert "--no-deps" in force_event["args"]
    assert "av>=12.0.0" in force_event["args"]
    assert custom_index in force_event["args"], force_event["args"]
    assert not any(_pip_requests_torch(event["args"]) for event in events)

    stamp = json.loads(
        (fixture["target_dir"] / ".voicelab_ready.json").read_text(encoding="utf-8")
    )
    assert stamp["ready"] is True
    assert stamp["av_ready"] is True
    assert stamp["av_version"] == "12.3.0"

    after = _run_voicelab_check(shell, fixture)
    assert after.returncode == 0, after.stderr or after.stdout
    assert json.loads(after.stdout)["ready"] is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_voicelab_install_fails_without_stamp_when_av_repair_cannot_recover(
    tmp_path: Path,
) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_voicelab_fixture(
        tmp_path,
        state={
            **_cpu_state(),
            "av_installed": False,
            "av_version": "",
            "av_skip_batch": True,
            "av_repair_noop": True,
        },
    )

    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="cpu",
        hardware=[],
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "PyAV M4A decoder" in (result.stdout + result.stderr)
    assert not (fixture["target_dir"] / ".voicelab_ready.json").exists()
    events = _read_jsonl(fixture["pip_log"])
    dedicated = _dedicated_av_pip_events(events)
    assert len(dedicated) == 2, dedicated
    assert "--force-reinstall" in dedicated[1]["args"]
    install_log = fixture["target_dir"] / "install.log"
    assert install_log.is_file()
    assert "PyAV M4A decoder" in install_log.read_text(encoding="utf-8", errors="replace")


def test_av_decoder_gate_is_scoped_to_unified_voicelab_bootstrap() -> None:
    import tomllib

    voicelab = (SCRIPTS / "bootstrap_voicelab.ps1").read_text(encoding="utf-8-sig")
    assert "function Get-AvDecoderStatus" in voicelab
    assert "function Ensure-AvDecoderReady" in voicelab
    assert "av_ready = $avReady" in voicelab
    assert "av_ready = $true" in voicelab
    for name in (
        "bootstrap_portable.ps1",
        "bootstrap_qwen_tts.ps1",
        "bootstrap_cosyvoice.ps1",
    ):
        text = (SCRIPTS / name).read_text(encoding="utf-8-sig")
        assert "Get-AvDecoderStatus" not in text, name
        assert "Ensure-AvDecoderReady" not in text, name
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    audio_deps = [str(dep).lower() for dep in data["project"]["optional-dependencies"]["audio"]]
    assert not any(dep.startswith("av") or "pyav" in dep for dep in audio_deps)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell bootstrap fixture only")
def test_bootstrap_qwen_existing_cpu_to_cuda_and_offline_reuse(tmp_path: Path) -> None:
    shell = _find_shell("powershell.exe")
    if not shell:
        pytest.skip("powershell.exe unavailable")
    fixture = _prepare_qwen_fixture(tmp_path, state=_cpu_state())
    system_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
    minimal_path = os.pathsep.join(
        [str(Path(system_root) / "System32"), system_root]
    )
    base_env = {
        "PYTHONPATH": str(fixture["stubs"]),
        "PATH": minimal_path,
    }
    failed = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_nvidia_hardware(),
        extra_env={**base_env, "OVTS_TEST_PIP_TORCH_MODE": "noop"},
    )
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "Failed installing torch + torchaudio" in failed.stdout
    stamp_path = fixture["target_dir"] / "qwen_tts_venv" / ".qwen_tts_ready.json"
    assert not stamp_path.exists()
    result = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_nvidia_hardware(),
        extra_env=base_env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    assert stamp["ready"] is True
    assert stamp["gpu_backend"] == "cuda"
    assert stamp["torch_version"] == "2.6.0+cu124"
    events = _read_jsonl(fixture["pip_log"])
    assert any(
        "--force-reinstall" in e["args"] and _pip_requests_torch(e["args"])
        for e in events
    )
    constrained = [e for e in events if e["constraint_content"]]
    assert constrained
    assert "torch==2.6.0+cu124" in constrained[-1]["constraint_content"]
    assert list((fixture["data_dir"] / "temp").glob("qwen-torch-constraints-*.txt")) == []

    fixture["pip_log"].unlink(missing_ok=True)
    reused = _run_voicelab_script(
        shell,
        fixture,
        tmp_path,
        device_mode="gpu",
        hardware=_nvidia_hardware(),
        extra_env={**base_env, "OVTS_TEST_PIP_FAIL_TORCH": "1"},
    )
    assert reused.returncode == 0, reused.stdout + reused.stderr
    reuse_events = _read_jsonl(fixture["pip_log"])
    assert not any(_pip_requests_torch(e["args"]) for e in reuse_events), reuse_events


_REAL_REQUIRES_DIST: dict[tuple[str, str], tuple[str, ...]] = {
    ("protobuf", "4.25.9"): (),
    ("googleapis-common-protos", "1.75.0"): ("protobuf<8.0.0,>=4.25.8",),
    ("google-api-core", "2.30.0"): (
        "googleapis-common-protos<2.0.0,>=1.56.3",
        "protobuf<7.0.0,>=4.25.8",
        "proto-plus<2.0.0,>=1.22.3",
    ),
    ("proto-plus", "1.28.2"): ("protobuf<8.0.0,>=4.25.8",),
    ("proto-plus", "1.29.0"): ("protobuf<8.0.0,>=6.33.5",),
}


def _extract_pins(text: str) -> dict[str, str]:
    pins: dict[str, str] = {}
    names = (
        "protobuf",
        "googleapis-common-protos",
        "google-api-core",
        "proto-plus",
    )
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("'"):
            continue
        end = stripped.find("'", 1)
        if end <= 1:
            continue
        spec = stripped[1:end].strip()
        for name in names:
            if spec.startswith(name) and spec[len(name) : len(name) + 1] in (
                "=",
                "<",
                ">",
            ):
                pins.setdefault(name, spec)
    return pins


def test_voice_bootstrap_pins_match_real_protobuf_google_metadata() -> None:
    from packaging.requirements import Requirement
    from packaging.version import Version

    voicelab = _extract_pins(
        (SCRIPTS / "bootstrap_voicelab.ps1").read_text(encoding="utf-8-sig")
    )
    cosy = _extract_pins(
        (SCRIPTS / "bootstrap_cosyvoice.ps1").read_text(encoding="utf-8-sig")
    )
    expected_names = {
        "protobuf",
        "googleapis-common-protos",
        "google-api-core",
        "proto-plus",
    }
    assert set(voicelab) == expected_names
    assert set(cosy) == expected_names
    for name in expected_names:
        assert Requirement(cosy[name]).specifier == Requirement(voicelab[name]).specifier

    selected = {
        "protobuf": Version("4.25.9"),
        "googleapis-common-protos": Version("1.75.0"),
        "google-api-core": Version("2.30.0"),
        "proto-plus": Version("1.28.2"),
    }
    for name, version in selected.items():
        assert Requirement(voicelab[name]).specifier.contains(
            version, prereleases=True
        ), name
    for (name, version_str), requires in _REAL_REQUIRES_DIST.items():
        version = Version(version_str)
        if name in selected:
            if version == selected[name]:
                assert Requirement(voicelab[name]).specifier.contains(
                    version, prereleases=True
                )
            else:
                continue
        for raw in requires:
            req = Requirement(raw)
            target = selected[req.name]
            assert req.specifier.contains(target, prereleases=True), (name, raw, target)
    # Regression proof: the previously unpinned latest proto-plus would conflict.
    old_conflict = Requirement(_REAL_REQUIRES_DIST[("proto-plus", "1.29.0")][0])
    assert not old_conflict.specifier.contains(selected["protobuf"], prereleases=True)


def test_high_tier_readiness_and_worker_require_real_gpu() -> None:
    import threading

    from openvts_live.storage import model_downloader
    from openvts_live.ui.widgets import preflight_panel, settings_dialog
    from openvts_live.ui.widgets.voice_install_dialog import VoiceEngineInstallWorker

    cfg = SimpleNamespace(
        tts_runtime_dir="unused",
        tts_qwen_venv_dir="",
    )
    fake_status = {
        "ready": True,
        "gpu_available": False,
        "cosyvoice_ready": True,
    }
    original = model_downloader.voicelab_runtime_status
    settings_original = settings_dialog.voicelab_runtime_status
    model_downloader.voicelab_runtime_status = lambda _rt: fake_status  # type: ignore[assignment]
    settings_dialog.voicelab_runtime_status = lambda _rt: fake_status  # type: ignore[assignment]
    try:
        ready, reason = preflight_panel.tts_tier_runtime_ready("high", cfg)
        assert ready is False
        assert "显卡" in reason
        fake_dialog = SimpleNamespace(
            _config=SimpleNamespace(
                audio=SimpleNamespace(tts_runtime_dir="unused", tts_qwen_venv_dir="")
            )
        )
        ready_dialog, reason_dialog = settings_dialog.SettingsDialog._is_tier_runtime_ready(
            fake_dialog, "high"
        )
        assert ready_dialog is False
        assert "显卡" in reason_dialog
    finally:
        model_downloader.voicelab_runtime_status = original  # type: ignore[assignment]
        settings_dialog.voicelab_runtime_status = settings_original  # type: ignore[assignment]

    worker = VoiceEngineInstallWorker(
        runtime_dir="unused",
        python_exe=sys.executable,
        cancel_event=threading.Event(),
        tier="high",
    )
    ok, msg = worker._evaluate_result(
        code=0,
        status=fake_status,
        recent_lines=[],
        last_error="",
    )
    assert ok is False
    assert "GPU" in msg or "显卡" in msg

    worker_medium = VoiceEngineInstallWorker(
        runtime_dir="unused",
        python_exe=sys.executable,
        cancel_event=threading.Event(),
        tier="medium",
    )
    ok_medium, _ = worker_medium._evaluate_result(
        code=0,
        status=fake_status,
        recent_lines=[],
        last_error="",
    )
    assert ok_medium is False

    worker_low = VoiceEngineInstallWorker(
        runtime_dir="unused",
        python_exe=sys.executable,
        cancel_event=threading.Event(),
        tier="low",
    )
    ok_low, _ = worker_low._evaluate_result(
        code=0,
        status=fake_status,
        recent_lines=[],
        last_error="",
    )
    assert ok_low is True


def test_voice_install_error_and_worker_log_pointer_are_redacted_and_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openvts_live.ui.widgets import voice_install_dialog as vid

    monkeypatch.setenv("OVTS_TEST_SECRET", "super-secret-token-123456")
    data_dir = tmp_path / "D 盘 日志" / "data"
    runtime_dir = data_dir / "tts_runtime"
    runtime_dir.mkdir(parents=True)
    stale_install_log = runtime_dir / "install.log"
    stale_install_log.write_text("old voicelab log", encoding="utf-8")
    launch_log = data_dir / "logs" / "launch.log"
    launch_log.parent.mkdir(parents=True)
    launch_log.write_text("[old] launch log\n", encoding="utf-8")

    msg_xhigh = vid._format_voicelab_install_error(
        [],
        last_error="自定义模型缺失",
        exit_code=1,
        runtime_dir=str(runtime_dir),
        tier="xhigh",
    )
    assert "launch.log" in msg_xhigh
    assert "install.log" not in msg_xhigh

    msg_low_missing_install = vid._format_voicelab_install_error(
        [],
        last_error="Preflight failed",
        exit_code=1,
        runtime_dir=str(runtime_dir),
        tier="low",
    )
    assert "install.log" in msg_low_missing_install

    stale_install_log.unlink()
    msg_low_launch = vid._format_voicelab_install_error(
        [],
        last_error="Preflight failed",
        exit_code=1,
        runtime_dir=str(runtime_dir),
        tier="low",
    )
    assert "launch.log" in msg_low_launch

    appended = vid._append_voice_install_failure_log(
        data_dir,
        tier="high",
        message=(
            "失败 https://user:pass@example.test/x?token=query-secret "
            "super-secret-token-123456"
        ),
    )
    assert appended == launch_log
    content = launch_log.read_text(encoding="utf-8")
    assert "[voice_install]" in content
    assert "tier=high" in content
    assert "super-secret-token-123456" not in content
    assert "query-secret" not in content
    assert "user:pass" not in content

    worker = vid.VoiceEngineInstallWorker(
        runtime_dir=str(runtime_dir),
        python_exe=sys.executable,
        cancel_event=__import__("threading").Event(),
        tier="low",
        data_root=str(data_dir),
        script_resolver=lambda _tier: None,
    )
    reports: list[dict[str, Any]] = []
    worker.completed.connect(reports.append)
    worker.run()
    assert reports
    report = reports[-1]
    assert report["success"] is False
    assert "launch.log" in report["message_zh"]
    assert report["log_path"] == str(launch_log)
    assert "未找到" in report["message_zh"]


def test_install_progress_dialog_opens_reported_log_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication

    from openvts_live.ui.widgets.voice_install_dialog import VoiceInstallProgressDialog

    _ = QApplication.instance() or QApplication([])
    data_dir = tmp_path / "data"
    runtime_dir = data_dir / "tts_runtime"
    runtime_dir.mkdir(parents=True)
    launch_log = data_dir / "logs" / "launch.log"
    launch_log.parent.mkdir(parents=True)
    launch_log.write_text("[test] log\n", encoding="utf-8")

    class _Worker(QObject):
        progress = Signal(int, str)
        completed = Signal(object)

        def __init__(self, **_kw: Any) -> None:
            super().__init__()

        def start(self) -> None:
            self.completed.emit(
                {
                    "success": False,
                    "cancelled": False,
                    "message_zh": f"安装失败：测试（详看日志：{launch_log}）",
                    "raw_error": "测试",
                    "log_path": str(launch_log),
                    "status": {},
                }
            )

        def request_cancel(self) -> None:
            pass

        def isRunning(self) -> bool:  # noqa: N802
            return False

    dialog = VoiceInstallProgressDialog(
        tier="high",
        runtime_dir=str(runtime_dir),
        worker_factory=lambda **kw: _Worker(**kw),
    )
    dialog.start_install()
    assert dialog.open_log_btn.isHidden() is False
    assert str(launch_log.parent) in dialog.open_log_btn.toolTip()

    opened: list[str] = []

    class _FakeDesktopServices:
        @staticmethod
        def openUrl(url: Any) -> bool:  # noqa: N802
            opened.append(url.toLocalFile())
            return True

    monkeypatch.setattr("PySide6.QtGui.QDesktopServices", _FakeDesktopServices)
    dialog._on_open_log_clicked()
    assert [Path(item).resolve() for item in opened] == [launch_log.parent.resolve()]


def test_settings_first_open_migration_block_shows_reason_and_log_without_starting_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from openvts_live.storage import storage_migration
    from openvts_live.storage.builtins import ensure_builtin_assets
    from openvts_live.storage.repository import AssetRepository
    from openvts_live.ui.widgets import settings_dialog as sd_mod

    _ = QApplication.instance() or QApplication([])
    data_dir = tmp_path / "D 盘 设置 迁移" / "data"
    repo = AssetRepository(base_dir=data_dir)
    ensure_builtin_assets(repo)
    cfg = repo.load_config()
    cfg.audio.tts_runtime_dir = str(data_dir / "tts_runtime")
    cfg.audio.stt_models_dir = str(data_dir / "stt_models")
    cfg.audio.tts_tier = "low"
    repo.save_config(cfg)

    block_message = "检测到旧版配置仍指向外部路径，请先完成迁移后再安装语音。"
    monkeypatch.setattr(
        storage_migration,
        "migration_block_message",
        lambda *_args, **_kwargs: block_message,
    )
    monkeypatch.setattr(sd_mod, "ask_confirm", lambda *_args, **_kwargs: True)

    class _ForbiddenWorker:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("migration block must not start the voice install worker")

    monkeypatch.setattr(sd_mod, "_VoiceLabInstallWorker", _ForbiddenWorker)
    dialog = sd_mod.SettingsDialog(repo, initial_tab="voice")
    try:
        dialog.show()
        QApplication.processEvents()
        assert dialog.isVisible()
        dialog.voicelab_install_btn.click()
        QApplication.processEvents()

        label = dialog.voicelab_progress_label
        log_path = data_dir / "logs" / "launch.log"
        assert label.isVisible()
        assert label.isVisibleTo(dialog)
        assert not label.isHidden()
        assert block_message in label.text()
        assert str(log_path) in label.text()
        assert dialog._voicelab_worker is None
        assert dialog.voicelab_install_btn.isEnabled()
        assert not dialog.voicelab_progress_bar.isVisible()
        assert not dialog.voicelab_cancel_btn.isVisible()
        assert log_path.is_file()
        log_text = log_path.read_text(encoding="utf-8")
        assert "[voice_install]" in log_text
        assert "tier=low" in log_text
        assert block_message in log_text
    finally:
        dialog.close()
        dialog.deleteLater()
        QApplication.processEvents()
