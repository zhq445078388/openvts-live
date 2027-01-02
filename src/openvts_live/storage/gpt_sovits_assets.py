"""Standalone GPT-SoVITS v2ProPlus local runtime asset & integrity manager.

Pure-Python (zero ``torch`` import at module load time, zero hardcoded ``build/``
paths, zero network calls during status/verification).

Manages the configurable ``<runtime_dir>/gpt_sovits_v2proplus/`` layout:
- ``weights/s1v3.ckpt`` (T2S GPT semantic model)
- ``weights/v2Pro/s2Gv2ProPlus.pth`` (SoVITS v2ProPlus generator, 768 channels)
- ``weights/sv/pretrained_eres2netv2w24s4ep4.ckpt`` (ERes2NetV2 speaker encoder)
- ``weights/chinese-roberta-wwm-ext-large/{pytorch_model.bin,config.json,tokenizer.json}``
- ``repo/GPT_SoVITS/{AR,module,text,eres2net}/...`` (lean inference subset; or
  configured external / ``vendor/gpt-sovits-lean`` directory)
- Optional portable ready stamp ``.gpt_sovits_ready.json`` (relative paths only)

Design rules:
- Configurable sources, mirrors, revisions, offline directories, and per-file
  checksum overrides via ``GptSovitsSourceConfig`` or ``OPENVTS_GPT_SOVITS_*``
  environment variables (never locks to a single remote host).
- Mandatory size and SHA-256 verification before loading ``.ckpt`` / ``.pth``
  weights to guard against corrupted or tampered checkpoints.
- Explicitly documents and checks lean boundaries (no HuBERT, no G2PW, no
  ``fast_langdetect``).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import json
import os
import re
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from openvts_live.storage.download_sources import (
    normalize_mirror_mode,
    redact_source_url,
)

GPT_SOVITS_ENGINE_FAMILY = "gpt_sovits_v2proplus"
GPT_SOVITS_SUBDIR_NAME = "gpt_sovits_v2proplus"
GPT_SOVITS_WEIGHTS_SUBDIR = "weights"
GPT_SOVITS_CODE_SUBDIR = "repo"
GPT_SOVITS_PYDEPS_SUBDIR = "pydeps"
GPT_SOVITS_READY_STAMP_NAME = ".gpt_sovits_ready.json"
GPT_SOVITS_READY_SCHEMA_VERSION = 1

GPT_SOVITS_UPSTREAM_REPO = "lj1995/GPT-SoVITS"
GPT_SOVITS_UPSTREAM_REVISION = "8f8857563c040d542de108a2c18b0425abd6c9c5"
GPT_SOVITS_CODE_UPSTREAM_REPO = "bilibili/GPT-SoVITS"
GPT_SOVITS_CODE_UPSTREAM_COMMIT = "6d51ffceafbf240145619af4c92408a6e54b7924"
# Byte-identical archive verified across both github.com/.../archive/ and codeload.github.com/.../zip/.
GPT_SOVITS_CODE_ARCHIVE_SIZE = 6_907_495
GPT_SOVITS_CODE_ARCHIVE_SHA256 = (
    "f080219a0f53c5c6b680fd319a5fa570ff5d4065517e41f28151fa2d47267aef"
)
GPT_SOVITS_LEAN_MANIFEST_DIGEST = (
    "3a336beb7726c5434ad7d571725a9d21c0e6d67da48d620fa0da8ddc8819e5b4"
)

DEFAULT_HF_BASE_URL = "https://huggingface.co"
DEFAULT_HF_MIRROR_URL = "https://hf-mirror.com"
DEFAULT_GITHUB_BASE_URL = "https://github.com"
DEFAULT_GITHUB_MIRROR_PREFIX = "https://gh-proxy.com/"


@dataclass(frozen=True, slots=True)
class GptSovitsFileSpec:
    """One verifiable weight or config artifact for GPT-SoVITS v2ProPlus."""

    rel_path: str
    role: str
    size_bytes: int
    sha256: str
    required: bool = True
    is_weight: bool = True
    fix_gsv_header: bool = False


# Pinned official lj1995/GPT-SoVITS v2ProPlus lean manifest (4 core weights + 2 BERT JSONs).
DEFAULT_GPT_SOVITS_FILES: tuple[GptSovitsFileSpec, ...] = (
    GptSovitsFileSpec(
        rel_path="s1v3.ckpt",
        role="t2s_gpt",
        size_bytes=155_284_856,
        sha256="87133414860ea14ff6620c483a3db5ed07b44be42e2c3fcdad65523a729a745a",
        required=True,
        is_weight=True,
    ),
    GptSovitsFileSpec(
        rel_path="v2Pro/s2Gv2ProPlus.pth",
        role="sovits_v2proplus",
        size_bytes=200_125_741,
        sha256="d42a22bbbf65fb2bbdd45ad6a66841156977db45c7aabe0a6992ff378d9c7d3b",
        required=True,
        is_weight=True,
        fix_gsv_header=True,
    ),
    GptSovitsFileSpec(
        rel_path="sv/pretrained_eres2netv2w24s4ep4.ckpt",
        role="speaker_encoder_eres2netv2",
        size_bytes=107_528_697,
        sha256="4f5a0bf73c61eb41b174e1bb54e7ee3c83233892be8e0af1f187024e8e581a35",
        required=True,
        is_weight=True,
    ),
    GptSovitsFileSpec(
        rel_path="chinese-roberta-wwm-ext-large/pytorch_model.bin",
        role="bert_zh_large",
        size_bytes=651_225_145,
        sha256="e53a693acc59ace251d143d068096ae0d7b79e4b1b503fa84c9dcf576448c1d8",
        required=True,
        is_weight=True,
    ),
    GptSovitsFileSpec(
        rel_path="chinese-roberta-wwm-ext-large/config.json",
        role="bert_config",
        size_bytes=963,
        sha256="3d57de2fd7e80d0e5c8ff194f0bbb6baa10df7e43fc262a0cc71298a78b0a3e5",
        required=True,
        is_weight=False,
    ),
    GptSovitsFileSpec(
        rel_path="chinese-roberta-wwm-ext-large/tokenizer.json",
        role="bert_tokenizer",
        size_bytes=268_962,
        sha256="173796956820ea27bd14f76bf28162607ff4254807e2948253eb5b46f5bb643b",
        required=True,
        is_weight=False,
    ),
)

PINNED_V2PROPLUS_WEIGHTS: dict[str, tuple[int, str]] = {
    spec.rel_path: (spec.size_bytes, spec.sha256)
    for spec in DEFAULT_GPT_SOVITS_FILES
    if spec.is_weight
}

# Verified 42-file lean inference subset for bilibili/GPT-SoVITS@6d51ffceafbf240145619af4c92408a6e54b7924.
# Maps rel_path -> (exact size_bytes, lowercase SHA-256).
# Excludes forbidden modules (g2pw, fast_langdetect, langsegmenter, cnhubert).
PINNED_LEAN_CODE_FILES: dict[str, tuple[int, str]] = {
    "GPT_SoVITS/AR/__init__.py": (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "GPT_SoVITS/AR/models/__init__.py": (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "GPT_SoVITS/AR/models/t2s_model.py": (35138, "e0f0e9fb97e2c0d8f4f80ec4d4c5427607242923770bfa81e776e18121f7b7a9"),
    "GPT_SoVITS/AR/models/utils.py": (10566, "65c2892719fcd91800be472483be554396ff886fce8ee4c418df346ae70a566f"),
    "GPT_SoVITS/AR/modules/__init__.py": (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "GPT_SoVITS/AR/modules/activation.py": (19742, "251a65e9bf09820b030844be281afef3c56056bea27e8b20ec1144d7e4b31dd8"),
    "GPT_SoVITS/AR/modules/embedding.py": (2640, "cf4c8b3e1d838c130549af7b8e8eddeadf0da1fe2060e87c5db29d489b9bf70a"),
    "GPT_SoVITS/AR/modules/patched_mha_with_cache.py": (19167, "537c028d9fa72506066da0f157239ae3a6d7ba942afe8634d0fc787233afac56"),
    "GPT_SoVITS/AR/modules/scaling.py": (12566, "7be6b209c636ef55f9fc1f054302c2490b32b3459d35146c13727c180a2f18a7"),
    "GPT_SoVITS/AR/modules/transformer.py": (12395, "60acf1608642ef890981da732246efa4f34226d3e75d1a9d4bd27b9ac36a6d21"),
    "GPT_SoVITS/eres2net/ERes2NetV2.py": (9345, "7f8ec3e010b5738d23c5601a6cbcb05950780de7ddc22d931371a54948293349"),
    "GPT_SoVITS/eres2net/fusion.py": (948, "e92db5cc722247f98580f2ed221bbd5b108290cda7ff694ae66d1557dbde792f"),
    "GPT_SoVITS/eres2net/kaldi.py": (24287, "204de985efd2c797fd6d29f249f93f9a2b0704366383cbc596ca1daae453522b"),
    "GPT_SoVITS/eres2net/pooling_layers.py": (3646, "f7fb8d8bb4a9080a0b7ffc060a06d622b7eb7e945c145fe801ee051df837e70c"),
    "GPT_SoVITS/module/__init__.py": (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "GPT_SoVITS/module/attentions.py": (23085, "62f29564c1e99f69d5421ecefe80c998271123a2cee85241a67174c91fc49b9d"),
    "GPT_SoVITS/module/cache_dit.py": (17585, "e0c0b0f11dab59154ba8ab13c60ca23e21862ed7c4081b9b796548b6cb5dc500"),
    "GPT_SoVITS/module/commons.py": (5824, "f1255895385b1655e4afa5d01cf51d5e09e6c31ebb9d4d6726594a9b5af4883c"),
    "GPT_SoVITS/module/core_vq.py": (15116, "aeb413a37f661a50b84c28a98f2f7dfbbdf622dd672ee403fcaadb63456cc8fb"),
    "GPT_SoVITS/module/ddp_utils.py": (9033, "a7b5e9eb8ab34dedc80199f6aeff7df70b15042206313b15561e5fcc5c6897c2"),
    "GPT_SoVITS/module/distrib.py": (4046, "f75201e277bc7e9c376cb1ed88b68e1a954300069953dca308796ab11de375f2"),
    "GPT_SoVITS/module/mel_processing.py": (4642, "4f5349e7adc21bea933ac652908f29dc2b7a87336761c5d480f32da25acfbe3b"),
    "GPT_SoVITS/module/models.py": (58260, "5af82f11ac1d96021c2b04ceaf34f7d2eeb1efaf32253caa984fc37e56b584e9"),
    "GPT_SoVITS/module/models_v5.py": (3785, "0f53b51191473cf080798fc3df405e6c5a3f146c6c0d5298c3f951b013f03087"),
    "GPT_SoVITS/module/modules.py": (28816, "1d501146e0e736d7a4aad552f5311cb37d1f1cf3ed6f95138225aa4a08e75933"),
    "GPT_SoVITS/module/mrte_model.py": (5825, "3b7b6ae4eb4139e1e0138c24516a25f9576641623345be5f0ac90c7034ed0a38"),
    "GPT_SoVITS/module/quantize.py": (4456, "ed9308ff173caf6f32d32054a387576c9e664ea2af62d1585cc200622d9e63f2"),
    "GPT_SoVITS/module/transforms.py": (7208, "cb84be9d8eefa678b85dba0a2c588da21de7516b31a3a993be96c20228491929"),
    "GPT_SoVITS/text/__init__.py": (917, "8d72e92e3f5f868e64242c686e52863f69bd1fc1d4c3fa38d994cc82f174bf6b"),
    "GPT_SoVITS/text/chinese2.py": (10492, "a33a7fced1496c034522e46be2702c49f71f93cf4bc8e2bd216fab5d3fc08ae5"),
    "GPT_SoVITS/text/opencpop-strict.txt": (4084, "d66bbb1380a8ebf17d7ace5bf4b459f3728a469eea2aaeae2aeb3969b88223ff"),
    "GPT_SoVITS/text/symbols.py": (4508, "c0e4576761cb0a254899208f4990d6e2fbbbc59ccd8bc06e7677229cb3721e44"),
    "GPT_SoVITS/text/symbols2.py": (9796, "160f85789ae647bdfd1e5b15daa83f81d6d903dea22dcb131a8cd96894e19626"),
    "GPT_SoVITS/text/tone_sandhi.py": (23791, "b651a9cf7a94b66401101876616a85479bb2fb266aa41f85423b9371bbe4137d"),
    "GPT_SoVITS/text/zh_normalization/__init__.py": (664, "61e674c9950d1d2a2241a39ecb87bc4172c9b0ed03082ec1dc06ec8dbcaf11e5"),
    "GPT_SoVITS/text/zh_normalization/char_convert.py": (66099, "df066ce8e2a3385c7f3b4749f02049f2fdbabbfcc76e6784462a99f0347795e7"),
    "GPT_SoVITS/text/zh_normalization/chronology.py": (3428, "bd873579e79976aaa465708791da13b79fd7beeafa6981743f438ec18f7d680a"),
    "GPT_SoVITS/text/zh_normalization/constants.py": (2329, "33dd3cbe8443454ab51f12f513d4ce4ba43770981cd0605e240f6d942a9b675b"),
    "GPT_SoVITS/text/zh_normalization/num.py": (9814, "403d613bacc9a8d922db65dd89a6ecb9a283ff4f07b5b38f645005c24387a7e2"),
    "GPT_SoVITS/text/zh_normalization/phonecode.py": (1953, "d8279ca6ddf1af8f26119a75b4dfbb28c7da0adba5c51f807f4503c59d9816a5"),
    "GPT_SoVITS/text/zh_normalization/quantifier.py": (1805, "de2d3367906a9df18edcf30698ae286d441c13c090f89d1f492ffdbe0edf93d0"),
    "GPT_SoVITS/text/zh_normalization/text_normlization.py": (7663, "2010a90d73d0e03cc4f99c22a774a4e127fc3a1fe5c0fdc38b03fb3b5754cbb3"),
}

REQUIRED_LEAN_CODE_FILES: tuple[str, ...] = tuple(PINNED_LEAN_CODE_FILES.keys())

DEFAULT_GPT_SOVITS_TOTAL_WEIGHT_BYTES = sum(
    spec.size_bytes for spec in DEFAULT_GPT_SOVITS_FILES if spec.is_weight
)


def normalize_gpt_sovits_mirror_mode(mode: str | None) -> str:
    """Normalize GPT-SoVITS mirror mode to ``auto`` / ``cn`` / ``global``."""
    raw = str(mode or "").strip().lower()
    if raw in ("cn", "mirror", "china", "domestic"):
        return "cn"
    if raw in ("global", "official", "international", "overseas"):
        return "global"
    return normalize_mirror_mode(raw)


@dataclass(slots=True)
class GptSovitsSourceConfig:
    """Configurable source, mirror, offline directory, code path, and checksum rules."""

    mirror_mode: str = "auto"
    base_url: str = ""
    repo_id: str = GPT_SOVITS_UPSTREAM_REPO
    revision: str = GPT_SOVITS_UPSTREAM_REVISION
    code_repo_id: str = GPT_SOVITS_CODE_UPSTREAM_REPO
    code_commit: str = GPT_SOVITS_CODE_UPSTREAM_COMMIT
    code_archive_url: str = ""
    code_archive_sha256: str = ""
    github_mirror: str = ""
    pip_index_url: str = ""
    torch_index_url: str = ""
    rocm_index_url: str = ""
    offline_dir: str = ""
    code_dir: str = ""
    python_exe: str = ""
    pydeps_dir: str = ""
    allow_insecure_http: bool = False
    verify_sha256: bool = True
    file_url_overrides: dict[str, str] = field(default_factory=dict)
    file_sha256_overrides: dict[str, str] = field(default_factory=dict)
    file_size_overrides: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        *,
        mirror_mode: str = "",
        base_url: str = "",
        offline_dir: str = "",
        code_dir: str = "",
        python_exe: str = "",
        pydeps_dir: str = "",
        code_archive_url: str = "",
        code_archive_sha256: str = "",
        github_mirror: str = "",
        pip_index_url: str = "",
        torch_index_url: str = "",
        rocm_index_url: str = "",
        allow_insecure_http: bool = False,
        verify_sha256: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> GptSovitsSourceConfig:
        src_env = os.environ if env is None else env
        eff_mirror = normalize_gpt_sovits_mirror_mode(
            mirror_mode
            or src_env.get("OPENVTS_GPT_SOVITS_MIRROR_MODE")
            or src_env.get("OPENVTS_MIRROR_MODE")
            or "auto"
        )
        eff_base = (
            base_url
            or src_env.get("OPENVTS_GPT_SOVITS_BASE_URL")
            or src_env.get("OPENVTS_GPT_SOVITS_HF_BASE_URL")
            or src_env.get("OPENVTS_GPT_SOVITS_HF_MIRROR_URL")
            or src_env.get("HF_ENDPOINT")
            or ""
        ).strip()
        eff_repo = (
            src_env.get("OPENVTS_GPT_SOVITS_REPO_ID") or GPT_SOVITS_UPSTREAM_REPO
        ).strip()
        eff_rev = (
            src_env.get("OPENVTS_GPT_SOVITS_REVISION") or GPT_SOVITS_UPSTREAM_REVISION
        ).strip()
        eff_code_repo = (
            src_env.get("OPENVTS_GPT_SOVITS_CODE_REPO") or GPT_SOVITS_CODE_UPSTREAM_REPO
        ).strip()
        eff_code_commit = (
            src_env.get("OPENVTS_GPT_SOVITS_CODE_COMMIT") or GPT_SOVITS_CODE_UPSTREAM_COMMIT
        ).strip()
        eff_code_url = (
            code_archive_url or src_env.get("OPENVTS_GPT_SOVITS_CODE_ARCHIVE_URL") or ""
        ).strip()
        eff_code_sha = (
            code_archive_sha256 or src_env.get("OPENVTS_GPT_SOVITS_CODE_ARCHIVE_SHA256") or ""
        ).strip().lower()
        eff_gh_mirror = (
            github_mirror or src_env.get("OPENVTS_GITHUB_MIRROR") or ""
        ).strip()
        eff_pip_idx = (
            pip_index_url or src_env.get("OPENVTS_PIP_INDEX") or ""
        ).strip()
        eff_torch_idx = (
            torch_index_url or src_env.get("OPENVTS_GPT_SOVITS_TORCH_INDEX") or ""
        ).strip()
        eff_rocm_idx = (
            rocm_index_url or src_env.get("OPENVTS_ROCM_INDEX") or ""
        ).strip()
        eff_offline = (
            offline_dir or src_env.get("OPENVTS_GPT_SOVITS_OFFLINE_DIR") or ""
        ).strip()
        eff_code = (code_dir or src_env.get("OPENVTS_GPT_SOVITS_CODE_DIR") or "").strip()
        eff_py = (python_exe or src_env.get("OPENVTS_GPT_SOVITS_PYTHON_EXE") or "").strip()
        eff_deps = (
            pydeps_dir or src_env.get("OPENVTS_GPT_SOVITS_PYDEPS_DIR") or ""
        ).strip()
        eff_http = bool(
            allow_insecure_http
            or str(src_env.get("OPENVTS_GPT_SOVITS_ALLOW_HTTP") or "").strip().lower()
            in ("1", "true", "yes")
        )
        return cls(
            mirror_mode=eff_mirror,
            base_url=eff_base,
            repo_id=eff_repo,
            revision=eff_rev,
            code_repo_id=eff_code_repo,
            code_commit=eff_code_commit,
            code_archive_url=eff_code_url,
            code_archive_sha256=eff_code_sha,
            github_mirror=eff_gh_mirror,
            pip_index_url=eff_pip_idx,
            torch_index_url=eff_torch_idx,
            rocm_index_url=eff_rocm_idx,
            offline_dir=eff_offline,
            code_dir=eff_code,
            python_exe=eff_py,
            pydeps_dir=eff_deps,
            allow_insecure_http=eff_http,
            verify_sha256=bool(verify_sha256),
        )

    def candidate_base_urls(self) -> tuple[str, ...]:
        """Return ordered download base URLs honoring configurable mirror/base_url."""
        candidates: list[str] = []
        if self.base_url:
            _validate_source_url(self.base_url, allow_http=self.allow_insecure_http)
            # An explicit user base URL is authoritative; never silently add
            # hardcoded public endpoints the user did not configure.
            return (self.base_url.rstrip("/"),)
        mode = normalize_gpt_sovits_mirror_mode(self.mirror_mode)
        if mode == "cn":
            defaults = (DEFAULT_HF_MIRROR_URL, DEFAULT_HF_BASE_URL)
        elif mode == "global":
            defaults = (DEFAULT_HF_BASE_URL, DEFAULT_HF_MIRROR_URL)
        else:
            defaults = (DEFAULT_HF_BASE_URL, DEFAULT_HF_MIRROR_URL)
        for url in defaults:
            if url not in candidates:
                candidates.append(url)
        return tuple(candidates)

    def resolve_file_urls(self, spec: GptSovitsFileSpec) -> tuple[str, ...]:
        override = self.file_url_overrides.get(spec.rel_path, "").strip()
        if override:
            _validate_source_url(override, allow_http=self.allow_insecure_http)
            return (override,)
        urls: list[str] = []
        for base in self.candidate_base_urls():
            urls.append(
                f"{base}/{self.repo_id}/resolve/{self.revision}/{spec.rel_path}"
            )
        return tuple(urls)

    def resolve_code_archive_urls(self) -> tuple[str, ...]:
        """Return ordered candidate ZIP URLs for pinned GPT-SoVITS source commit."""
        if self.code_archive_url:
            _validate_source_url(self.code_archive_url, allow_http=self.allow_insecure_http)
            return (self.code_archive_url.strip(),)
        repo = (self.code_repo_id or GPT_SOVITS_CODE_UPSTREAM_REPO).strip().strip("/")
        commit = (self.code_commit or GPT_SOVITS_CODE_UPSTREAM_COMMIT).strip()
        official_archive = f"{DEFAULT_GITHUB_BASE_URL}/{repo}/archive/{commit}.zip"
        official_codeload = f"https://codeload.github.com/{repo}/zip/{commit}"
        mirror_prefix = (self.github_mirror or DEFAULT_GITHUB_MIRROR_PREFIX).strip()
        if mirror_prefix:
            _validate_source_url(mirror_prefix, allow_http=self.allow_insecure_http)
            if not mirror_prefix.endswith("/"):
                mirror_prefix += "/"
        mirrored = [f"{mirror_prefix}{official_archive}"] if mirror_prefix else []
        official = [official_archive, official_codeload]
        mode = normalize_gpt_sovits_mirror_mode(self.mirror_mode)
        if self.github_mirror or mode == "cn":
            ordered = mirrored + official
        elif mode == "global":
            ordered = official + mirrored
        else:
            ordered = official + mirrored
        deduped: list[str] = []
        for url in ordered:
            if url not in deduped:
                deduped.append(url)
        return tuple(deduped)

    def expected_sha256(self, spec: GptSovitsFileSpec) -> str:
        override = self.file_sha256_overrides.get(spec.rel_path)
        if override is not None:
            return str(override).strip().lower()
        return spec.sha256.lower()

    def expected_size(self, spec: GptSovitsFileSpec) -> int:
        override = self.file_size_overrides.get(spec.rel_path)
        if override is not None:
            return max(0, int(override))
        return int(spec.size_bytes)

    def uses_pinned_code_manifest(self) -> bool:
        """Return True when using the default pinned upstream source commit without a custom archive."""
        return bool(
            not self.code_archive_url
            and (self.code_repo_id or GPT_SOVITS_CODE_UPSTREAM_REPO).strip().strip("/")
            == GPT_SOVITS_CODE_UPSTREAM_REPO
            and (self.code_commit or GPT_SOVITS_CODE_UPSTREAM_COMMIT).strip().lower()
            == GPT_SOVITS_CODE_UPSTREAM_COMMIT.lower()
        )

    def expected_code_archive_sha256(self) -> str:
        """Return pinned SHA-256 for default commit (across mirrors) or explicit user override."""
        if self.code_archive_sha256:
            return self.code_archive_sha256.strip().lower()
        if self.uses_pinned_code_manifest():
            return GPT_SOVITS_CODE_ARCHIVE_SHA256
        return ""

    def expected_code_archive_size(self) -> int:
        """Return pinned archive byte size for default upstream commit, else 0 (unpinned)."""
        if self.code_archive_url or self.code_archive_sha256:
            return 0
        if self.uses_pinned_code_manifest():
            return GPT_SOVITS_CODE_ARCHIVE_SIZE
        return 0


def _validate_source_url(url: str, *, allow_http: bool = False) -> None:
    parsed = urlsplit(str(url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme == "https":
        if not parsed.netloc:
            raise ValueError(f"无效的下载地址：{redact_source_url(url)}")
        return
    if scheme == "http" and allow_http and parsed.netloc:
        return
    raise ValueError(
        f"不支持的下载地址协议（需 https，或显式开启 allow_insecure_http）：{redact_source_url(url)}"
    )


def sha256_file(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in 1 MiB streaming blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gpt_sovits_root_dir(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
) -> Path:
    """Return the root directory for GPT-SoVITS v2ProPlus runtime assets."""
    if model_dir is not None and str(model_dir).strip():
        return Path(str(model_dir).strip())
    return Path(runtime_dir) / GPT_SOVITS_SUBDIR_NAME


def gpt_sovits_weights_dir(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    offline_dir: str | Path | None = None,
) -> Path:
    """Resolve the directory holding the 4 pinned v2ProPlus weights.

    Accepts either ``<root>/weights/<rel>`` or ``<root>/<rel>`` (for flat offline
    mounts) as well as an explicit ``offline_dir``.
    """
    if offline_dir is not None and str(offline_dir).strip():
        off = Path(str(offline_dir).strip())
        if (off / GPT_SOVITS_WEIGHTS_SUBDIR).is_dir():
            return off / GPT_SOVITS_WEIGHTS_SUBDIR
        return off
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    if (root / GPT_SOVITS_WEIGHTS_SUBDIR).is_dir():
        return root / GPT_SOVITS_WEIGHTS_SUBDIR
    if (root / "s1v3.ckpt").is_file():
        return root
    return root / GPT_SOVITS_WEIGHTS_SUBDIR


def resolve_gpt_sovits_code_dir(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    code_dir: str | Path | None = None,
    offline_dir: str | Path | None = None,
) -> Path | None:
    """Locate the lean GPT-SoVITS inference source directory containing ``GPT_SoVITS/``."""
    candidates: list[Path] = []
    for raw in (
        code_dir,
        os.environ.get("OPENVTS_GPT_SOVITS_CODE_DIR"),
        offline_dir,
    ):
        if raw is not None and str(raw).strip():
            p = Path(str(raw).strip())
            candidates.extend([p, p / GPT_SOVITS_CODE_SUBDIR])
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    candidates.extend([root / GPT_SOVITS_CODE_SUBDIR, root])
    # Also check project-local vendor/gpt-sovits-lean if present.
    pkg_repo_root = Path(__file__).resolve().parents[3]
    candidates.append(pkg_repo_root / "vendor" / "gpt-sovits-lean")

    for cand in candidates:
        if (cand / "GPT_SoVITS").is_dir():
            return cand
        if cand.name == "GPT_SoVITS" and cand.is_dir():
            return cand.parent
    return None


def _infer_app_install_root(runtime_dir: str | Path) -> Path | None:
    """Infer the application install root from ``OPENVTS_APP_ROOT`` or ``runtime_dir``."""
    env_root = str(os.environ.get("OPENVTS_APP_ROOT") or "").strip()
    if env_root:
        return Path(env_root).expanduser().absolute()
    rt = Path(runtime_dir).expanduser().absolute()
    if rt.name.lower() == "tts_runtime" and rt.parent.name.lower() == "data":
        return rt.parent.parent
    if rt.parent.name.lower() == "data":
        return rt.parent.parent
    return None


def is_strict_private_python_env(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
) -> bool:
    """Return True under packaged/strict layouts where host ``sys.executable`` fallback is forbidden."""
    _ = model_dir
    if getattr(sys, "frozen", False):
        return True
    for env_key in ("OPENVTS_STRICT_PRIVATE_PYTHON", "OPENVTS_PACKAGED_LAYOUT"):
        if str(os.environ.get(env_key) or "").strip().lower() in ("1", "true", "yes"):
            return True
    install_root = _infer_app_install_root(runtime_dir)
    return bool(
        install_root is not None
        and (install_root / "runtime" / "app" / "launch_app.py").is_file()
    )


def resolve_gpt_sovits_python_exe(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    python_exe: str | Path | None = None,
    allow_host_fallback: bool | None = None,
) -> Path | None:
    """Resolve the Python executable for the isolated GPT-SoVITS worker subprocess.

    Under packaged or strict private-Python layouts (or when
    ``allow_host_fallback=False``), never silently falls back to host
    ``sys.executable``; returns ``None`` instead.
    """
    for raw in (python_exe, os.environ.get("OPENVTS_GPT_SOVITS_PYTHON_EXE")):
        if raw is not None and str(raw).strip():
            cand = Path(str(raw).strip())
            if cand.is_file():
                return cand
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    for rel in (
        "venv/Scripts/python.exe",
        ".venv/Scripts/python.exe",
        "python/python.exe",
        "venv/bin/python",
        ".venv/bin/python",
    ):
        cand = root / rel
        if cand.is_file():
            return cand
    install_root = _infer_app_install_root(runtime_dir)
    if install_root is not None:
        for rel in ("runtime/python/python.exe", "python_embeded/python.exe"):
            cand = install_root / rel
            if cand.is_file():
                return cand
    strict = (
        (not allow_host_fallback)
        if allow_host_fallback is not None
        else is_strict_private_python_env(runtime_dir, model_dir=model_dir)
    )
    if strict:
        return None
    return Path(sys.executable)


def resolve_gpt_sovits_pydeps_dir(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    pydeps_dir: str | Path | None = None,
) -> Path | None:
    """Resolve an optional private site-packages/pydeps directory for the worker."""
    for raw in (pydeps_dir, os.environ.get("OPENVTS_GPT_SOVITS_PYDEPS_DIR")):
        if raw is not None and str(raw).strip():
            cand = Path(str(raw).strip())
            if cand.is_dir():
                return cand
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    cand = root / GPT_SOVITS_PYDEPS_SUBDIR
    return cand if cand.is_dir() else None


def verify_lean_code_manifest(
    code_dir: str | Path | None,
    *,
    expected_files: Mapping[str, tuple[int, str]] = PINNED_LEAN_CODE_FILES,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Verify presence and optional exact size + SHA-256 of the 42-file lean source manifest."""
    if code_dir is None:
        return {
            "ok": False,
            "missing": list(expected_files.keys()),
            "corrupt": [],
            "verified_count": 0,
        }
    base = Path(code_dir)
    missing: list[str] = []
    corrupt: list[dict[str, Any]] = []
    verified_count = 0
    for rel, (exp_size, exp_sha) in expected_files.items():
        target = base / rel
        if not target.is_file() or target.is_symlink():
            missing.append(rel)
            continue
        if verify_sha256:
            actual_size = int(target.stat().st_size)
            if exp_size >= 0 and actual_size != int(exp_size):
                corrupt.append(
                    {
                        "rel_path": rel,
                        "reason": "size_mismatch",
                        "actual_size": actual_size,
                        "expected_size": int(exp_size),
                    }
                )
                continue
            if exp_sha:
                actual_sha = sha256_file(target)
                if actual_sha != str(exp_sha).lower():
                    corrupt.append(
                        {
                            "rel_path": rel,
                            "reason": "sha256_mismatch",
                            "actual_sha256": actual_sha,
                            "expected_sha256": str(exp_sha).lower(),
                        }
                    )
                    continue
        verified_count += 1
    return {
        "ok": not missing and not corrupt,
        "missing": missing,
        "corrupt": corrupt,
        "verified_count": verified_count,
    }


def verify_lean_code_dir(code_dir: str | Path | None) -> tuple[bool, list[str]]:
    """Verify all required lean inference source files exist under ``code_dir``."""
    if code_dir is None:
        return False, list(REQUIRED_LEAN_CODE_FILES)
    base = Path(code_dir)
    missing: list[str] = []
    for rel in REQUIRED_LEAN_CODE_FILES:
        if not (base / rel).is_file():
            missing.append(rel)
    return len(missing) == 0, missing


def verify_gpt_sovits_weights(
    weights_dir: str | Path,
    *,
    source_config: GptSovitsSourceConfig | None = None,
    verify_sha256: bool = True,
    file_specs: Sequence[GptSovitsFileSpec] = DEFAULT_GPT_SOVITS_FILES,
) -> dict[str, Any]:
    """Verify presence, exact byte size, and SHA-256 of all required GPT-SoVITS weights.

    Never loads weights; safe to run in pure-Python host or before ``torch.load``
    in the worker subprocess.
    """
    cfg = source_config or GptSovitsSourceConfig.from_env(verify_sha256=verify_sha256)
    do_sha = bool(verify_sha256 and cfg.verify_sha256)
    base = Path(weights_dir)
    missing: list[str] = []
    corrupt: list[dict[str, Any]] = []
    verified: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}

    for spec in file_specs:
        target = base / spec.rel_path
        if not target.is_file() or target.is_symlink():
            if spec.required:
                missing.append(spec.rel_path)
            continue
        actual_size = int(target.stat().st_size)
        expected_size = cfg.expected_size(spec)
        expected_sha = cfg.expected_sha256(spec)
        if actual_size <= 0:
            corrupt.append(
                {
                    "rel_path": spec.rel_path,
                    "reason": "empty_file",
                    "actual_size": actual_size,
                    "expected_size": expected_size,
                }
            )
            continue
        if expected_size > 0 and actual_size != expected_size:
            corrupt.append(
                {
                    "rel_path": spec.rel_path,
                    "reason": "size_mismatch",
                    "actual_size": actual_size,
                    "expected_size": expected_size,
                }
            )
            continue
        actual_sha = ""
        if do_sha and expected_sha:
            actual_sha = sha256_file(target)
            if actual_sha != expected_sha:
                corrupt.append(
                    {
                        "rel_path": spec.rel_path,
                        "reason": "sha256_mismatch",
                        "actual_sha256": actual_sha,
                        "expected_sha256": expected_sha,
                    }
                )
                continue
        elif do_sha and spec.is_weight:
            actual_sha = expected_sha or sha256_file(target)
        elif spec.is_weight and expected_sha:
            actual_sha = expected_sha

        if actual_sha:
            digests[spec.rel_path] = actual_sha
        verified[spec.rel_path] = {
            "role": spec.role,
            "path": str(target),
            "size_bytes": actual_size,
            "sha256": actual_sha,
            "verified_sha256": bool(do_sha and expected_sha),
        }

    ok = not missing and not corrupt
    return {
        "ok": ok,
        "weights_dir": str(base),
        "missing": missing,
        "corrupt": corrupt,
        "verified": verified,
        "digests": digests,
    }


REQUIRED_GPT_SOVITS_PYTHON_MODULES: tuple[str, ...] = (
    "torch",
    "torchaudio",
    "transformers",
    "numpy",
    "soundfile",
    "einops",
    "pypinyin",
    "jieba",
    "x_transformers",
    "cn2an",
    "torchmetrics",
    "tqdm",
    "librosa",
    "packaging",
)


_PYTHON_DEP_PROBE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _stat_sig(path: Path | None) -> tuple[int, int]:
    if path is None:
        return (0, 0)
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def _dir_modules_sig(base_dir: Path, required_modules: Sequence[str]) -> tuple[Any, ...]:
    """Return a cheap pure-stat signature for a site-packages / pydeps directory."""
    entries: list[Any] = [os.path.normcase(os.path.abspath(str(base_dir))), _stat_sig(base_dir)]
    try:
        for pth in sorted(base_dir.glob("*.pth")):
            entries.append(("pth", pth.name, _stat_sig(pth)))
    except OSError:
        pass
    sc = base_dir / "sitecustomize.py"
    if sc.is_file():
        entries.append(("sc", _stat_sig(sc)))
    for mod in required_modules:
        top = str(mod).split(".", 1)[0]
        mod_dir = base_dir / top
        mod_init = mod_dir / "__init__.py"
        mod_py = base_dir / f"{top}.py"
        entries.append(
            (
                top,
                _stat_sig(mod_dir) if mod_dir.exists() else (0, 0),
                _stat_sig(mod_init) if mod_init.is_file() else (0, 0),
                _stat_sig(mod_py) if mod_py.is_file() else (0, 0),
            )
        )
    return tuple(entries)


def _infer_env_dep_sig(exe: Path, required_modules: Sequence[str]) -> tuple[Any, ...]:
    """Build a pure-stat signature covering ``pyvenv.cfg`` and interpreter ``site-packages``."""
    parts: list[Any] = []
    for cfg_cand in (exe.parent.parent / "pyvenv.cfg", exe.parent / "pyvenv.cfg"):
        if cfg_cand.is_file():
            parts.append(("cfg", os.path.normcase(str(cfg_cand)), _stat_sig(cfg_cand)))
    sp_candidates: list[Path] = []
    for cand in (
        exe.parent.parent / "Lib" / "site-packages",
        exe.parent / "Lib" / "site-packages",
    ):
        if cand.is_dir():
            sp_candidates.append(cand)
    posix_lib = exe.parent.parent / "lib"
    if posix_lib.is_dir():
        try:
            for sub in sorted(posix_lib.glob("python*/site-packages")):
                if sub.is_dir():
                    sp_candidates.append(sub)
        except OSError:
            pass
    seen: set[str] = set()
    for sp in sp_candidates:
        key = os.path.normcase(os.path.abspath(str(sp)))
        if key in seen:
            continue
        seen.add(key)
        parts.append(_dir_modules_sig(sp, required_modules))
    return tuple(parts)


def probe_gpt_sovits_python_runtime(
    python_exe: str | Path | None,
    *,
    pydeps_dir: str | Path | None = None,
    required_modules: Sequence[str] = REQUIRED_GPT_SOVITS_PYTHON_MODULES,
    timeout_sec: float = 15.0,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Check whether ``python_exe`` exists and can locate required GPT-SoVITS deps.

    Uses a lightweight read-only subprocess with ``importlib.util.find_spec`` so
    it never imports ``torch`` into the host process and never mutates the env.
    Cache key includes interpreter stat, ``pyvenv.cfg``, ``site-packages``,
    ``.pth`` files, ``pydeps_dir``, and per-module entry stats so in-place
    dependency installs/removals invalidate both positive and negative entries
    immediately without stalling the UI thread.
    """
    import subprocess

    exe = Path(str(python_exe or "")) if python_exe else None
    if exe is None or not str(exe) or not exe.is_file():
        return {
            "python_exists": False,
            "python_ready": False,
            "missing_python_deps": list(required_modules),
            "python_error": f"解释器不存在：{python_exe or ''}",
        }
    deps_path = Path(pydeps_dir).resolve() if pydeps_dir and Path(pydeps_dir).is_dir() else None
    extra_path = str(deps_path) if deps_path is not None else ""
    req_tuple = tuple(str(m) for m in required_modules)
    cache_key = (
        os.path.normcase(os.path.abspath(str(exe))),
        _stat_sig(exe),
        _infer_env_dep_sig(exe, req_tuple),
        _dir_modules_sig(deps_path, req_tuple) if deps_path is not None else (),
        req_tuple,
    )
    if use_cache and cache_key in _PYTHON_DEP_PROBE_CACHE:
        cached = _PYTHON_DEP_PROBE_CACHE[cache_key]
        return {
            "python_exists": bool(cached["python_exists"]),
            "python_ready": bool(cached["python_ready"]),
            "missing_python_deps": list(cached["missing_python_deps"]),
            "python_error": str(cached["python_error"]),
        }
    mods_literal = ", ".join(repr(str(m)) for m in required_modules)
    code = (
        "import importlib.util as u, json, sys; "
        f"extra = {extra_path!r}; "
        "sys.path.insert(0, extra) if extra else None; "
        f"mods = [{mods_literal}]; "
        "missing = [m for m in mods if u.find_spec(m) is None]; "
        "print(json.dumps({'missing': missing}))"
    )
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    try:
        proc = subprocess.run(
            [str(exe), "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_sec,
            check=False,
        )
    except Exception as exc:
        return {
            "python_exists": True,
            "python_ready": False,
            "missing_python_deps": list(required_modules),
            "python_error": f"解释器探针失败：{exc}",
        }
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[:240]
        return {
            "python_exists": True,
            "python_ready": False,
            "missing_python_deps": list(required_modules),
            "python_error": f"解释器执行异常：{err}",
        }
    try:
        payload = json.loads((proc.stdout or "").strip().splitlines()[-1])
        missing = [str(x) for x in (payload.get("missing") or [])]
    except Exception as exc:
        return {
            "python_exists": True,
            "python_ready": False,
            "missing_python_deps": list(required_modules),
            "python_error": f"解释器探针输出无效：{exc}",
        }
    result = {
        "python_exists": True,
        "python_ready": len(missing) == 0,
        "missing_python_deps": missing,
        "python_error": (
            f"解释器缺少必要依赖：{', '.join(missing)}" if missing else ""
        ),
    }
    _PYTHON_DEP_PROBE_CACHE[cache_key] = dict(result)
    return result


def _resolve_stamp_bases(
    root: Path,
    *,
    install_root: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Path | None]:
    """Derive canonical ``root``, ``data_dir``, and ``install_root`` bases for a GPT-SoVITS stamp."""
    root_abs = root.expanduser().resolve()
    rt_dir = root_abs.parent
    data_path: Path | None = (
        Path(data_dir).expanduser().resolve()
        if data_dir is not None and str(data_dir).strip()
        else None
    )
    if data_path is None and (
        rt_dir.name.lower() == "tts_runtime" or rt_dir.parent.name.lower() == "data"
    ):
        data_path = rt_dir.parent

    inst_path: Path | None = (
        Path(install_root).expanduser().resolve()
        if install_root is not None and str(install_root).strip()
        else None
    )
    if inst_path is None:
        if data_path is not None and data_path.name.lower() == "data":
            inst_path = data_path.parent
        else:
            inferred = _infer_app_install_root(rt_dir)
            if inferred is not None:
                inst_path = inferred.resolve()
    return {
        "root": root_abs,
        "data_dir": data_path,
        "install_root": inst_path,
    }


def _is_safe_rel_posix(raw: str) -> bool:
    s = str(raw or "").strip().replace("\\", "/")
    if not s or s.startswith("/") or (len(s) >= 2 and s[1] == ":"):
        return False
    parts = [p for p in s.split("/") if p]
    return bool(parts) and all(p not in (".", "..") for p in parts)


def _path_is_within(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _encode_stamp_path(
    raw: str | Path | None,
    bases: Mapping[str, Path | None],
) -> tuple[str, str, str]:
    """Encode a runtime path as ``(external_abs, rel_posix, rel_base)``.

    Paths inside ``root``, ``data_dir``, or ``install_root`` are stored purely
    as relative POSIX paths (no drive letters or host paths). External overrides
    outside the install tree are kept in ``external_abs`` with ``rel_base='external'``.
    """
    raw_str = str(raw or "").strip()
    if not raw_str:
        return "", "", ""
    if _is_safe_rel_posix(raw_str):
        return "", raw_str.replace("\\", "/"), "root"
    cand = Path(raw_str).expanduser().resolve()
    for base_name in ("root", "data_dir", "install_root"):
        base_dir = bases.get(base_name)
        if base_dir is None:
            continue
        try:
            rel = cand.relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            continue
        if rel and rel != ".":
            return "", rel, base_name
    return raw_str, "", "external"


def _remap_legacy_portable_path(
    raw_abs: str,
    bases: Mapping[str, Path | None],
    *,
    expect_dir: bool,
) -> Path | None:
    """Remap a legacy stamp's absolute path onto the relocated install tree when layout matches."""
    norm = str(raw_abs or "").strip().replace("\\", "/")
    if not norm:
        return None
    raw_path = Path(raw_abs).expanduser()
    # If the recorded path already points inside the current install/root tree, keep exact comparison.
    for base_key in ("root", "data_dir", "install_root"):
        b = bases.get(base_key)
        if b is not None and _path_is_within(raw_path, b):
            return None

    low = norm.lower()
    anchor_rules: tuple[tuple[str, str, str], ...] = (
        ("/data/tts_runtime/gpt_sovits_v2proplus/", "root", ""),
        ("/gpt_sovits_v2proplus/", "root", ""),
        ("/runtime/python/", "install_root", "runtime/python/"),
        ("/python_embeded/", "install_root", "python_embeded/"),
        ("/data/tts_runtime/", "data_dir", "tts_runtime/"),
    )
    for marker, base_key, prefix in anchor_rules:
        idx = low.rfind(marker)
        if idx < 0:
            continue
        suffix = norm[idx + len(marker) :].strip("/")
        if not suffix:
            continue
        rel_cand = f"{prefix}{suffix}" if prefix else suffix
        if not _is_safe_rel_posix(rel_cand):
            continue
        base_dir = bases.get(base_key)
        if base_dir is None:
            continue
        mapped = (base_dir / rel_cand).resolve()
        if not _path_is_within(mapped, base_dir):
            continue
        if (mapped.is_dir() if expect_dir else mapped.is_file()):
            return mapped
    return None


def _decode_stamp_path(
    raw_abs: str,
    raw_rel: str,
    raw_base: str,
    bases: Mapping[str, Path | None],
    *,
    expect_dir: bool,
) -> Path | None:
    """Resolve a portable relative or legacy absolute stamp path against current bases."""
    rel = str(raw_rel or "").strip().replace("\\", "/")
    base_key = str(raw_base or "").strip().lower()
    if base_key != "external" and rel and _is_safe_rel_posix(rel):
        ordered_bases: list[Path] = []
        if base_key in bases and bases[base_key] is not None:
            ordered_bases.append(bases[base_key])  # type: ignore[arg-type]
        for fallback_key in ("root", "data_dir", "install_root"):
            b = bases.get(fallback_key)
            if b is not None and b not in ordered_bases:
                ordered_bases.append(b)
        for base_dir in ordered_bases:
            cand = (base_dir / rel).resolve()
            if _path_is_within(cand, base_dir):
                return cand

    raw_str = str(raw_abs or "").strip()
    if not raw_str:
        return None
    if _is_safe_rel_posix(raw_str):
        low = raw_str.replace("\\", "/").lower()
        preferred = (
            ("install_root", "root", "data_dir")
            if low.startswith(("runtime/", "python_embeded/"))
            else ("root", "data_dir", "install_root")
        )
        for key in preferred:
            b = bases.get(key)
            if b is not None:
                cand = (b / raw_str).resolve()
                if _path_is_within(cand, b):
                    return cand
    remapped = _remap_legacy_portable_path(raw_str, bases, expect_dir=expect_dir)
    if remapped is not None:
        return remapped
    return Path(raw_str)


def write_gpt_sovits_ready_stamp(
    root_dir: str | Path,
    *,
    weights_rel_dir: str = GPT_SOVITS_WEIGHTS_SUBDIR,
    code_rel_dir: str = GPT_SOVITS_CODE_SUBDIR,
    digests: Mapping[str, str] | None = None,
    source_repo: str = GPT_SOVITS_UPSTREAM_REPO,
    source_revision: str = GPT_SOVITS_UPSTREAM_REVISION,
    code_commit: str = "",
    python_exe: str = "",
    pydeps_dir: str = "",
    code_dir: str = "",
    install_root: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> Path:
    """Atomically write a portable ``.gpt_sovits_ready.json`` (relative paths for in-tree assets).

    In-tree paths (under ``root_dir``, ``data_dir``, or ``install_root``) are
    encoded strictly as relative POSIX paths so copying/moving the installation
    directory to another drive works out-of-the-box without absolute-path lock-in.
    Does not fabricate upstream ``code_commit`` when callers have not verified
    it against the selected source directory.
    """
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp_path = root / GPT_SOVITS_READY_STAMP_NAME
    clean_digests = {str(k): str(v).lower() for k, v in (digests or {}).items() if v}
    bases = _resolve_stamp_bases(root, install_root=install_root, data_dir=data_dir)
    py_ext, py_rel, py_base = _encode_stamp_path(python_exe, bases)
    deps_ext, deps_rel, deps_base = _encode_stamp_path(pydeps_dir, bases)
    code_ext, code_rel_enc, code_base = _encode_stamp_path(code_dir, bases)
    eff_code_rel = code_rel_enc if code_rel_enc else str(code_rel_dir).replace("\\", "/")
    payload = {
        "schema_version": GPT_SOVITS_READY_SCHEMA_VERSION,
        "engine_family": GPT_SOVITS_ENGINE_FAMILY,
        "weights_rel_dir": str(weights_rel_dir).replace("\\", "/"),
        "code_rel_dir": eff_code_rel,
        "code_rel_base": code_base,
        "source_repo": str(source_repo),
        "source_revision": str(source_revision),
        "code_commit": str(code_commit or "").strip(),
        "digests": clean_digests,
        "python_exe": py_ext,
        "python_exe_rel": py_rel,
        "python_exe_base": py_base,
        "pydeps_dir": deps_ext,
        "pydeps_rel_dir": deps_rel,
        "pydeps_rel_base": deps_base,
        "code_dir": code_ext,
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".gpt_ready_", suffix=".tmp", dir=root)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, stamp_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return stamp_path


def read_gpt_sovits_ready_stamp(root_dir: str | Path) -> dict[str, Any] | None:
    """Read and validate ``.gpt_sovits_ready.json`` if present."""
    stamp_path = Path(root_dir) / GPT_SOVITS_READY_STAMP_NAME
    if not stamp_path.is_file() or stamp_path.is_symlink():
        return None
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != GPT_SOVITS_READY_SCHEMA_VERSION:
        return None
    if data.get("engine_family") != GPT_SOVITS_ENGINE_FAMILY:
        return None
    return data


def remove_stale_gpt_sovits_ready_stamp(root_dir: str | Path) -> bool:
    """Remove ``.gpt_sovits_ready.json`` only if it is unreadable or its recorded runtime is invalid.

    Preserves an already-valid local environment's stamp when an unrelated
    download/override fails, while reliably cleaning up stale or broken stamps
    (such as a missing/bare ``python_exe``, missing code, or invalid weights).
    """
    root = Path(root_dir)
    stamp_path = root / GPT_SOVITS_READY_STAMP_NAME
    if not stamp_path.is_file() or stamp_path.is_symlink():
        return False
    data = read_gpt_sovits_ready_stamp(root)
    if data is None:
        stamp_path.unlink(missing_ok=True)
        return True
    bases = _resolve_stamp_bases(root)
    py_path = _decode_stamp_path(
        str(data.get("python_exe") or ""),
        str(data.get("python_exe_rel") or ""),
        str(data.get("python_exe_base") or ""),
        bases,
        expect_dir=False,
    )
    deps_path = _decode_stamp_path(
        str(data.get("pydeps_dir") or ""),
        str(data.get("pydeps_rel_dir") or ""),
        str(data.get("pydeps_rel_base") or ""),
        bases,
        expect_dir=True,
    )
    code_path = _decode_stamp_path(
        str(data.get("code_dir") or ""),
        str(data.get("code_rel_dir") or ""),
        str(data.get("code_rel_base") or ""),
        bases,
        expect_dir=True,
    )
    if py_path is not None:
        if not py_path.is_file():
            stamp_path.unlink(missing_ok=True)
            return True
        py_probe = probe_gpt_sovits_python_runtime(
            py_path, pydeps_dir=deps_path, use_cache=False
        )
        if not py_probe.get("python_ready"):
            stamp_path.unlink(missing_ok=True)
            return True
    cdir = code_path if code_path is not None else (root / GPT_SOVITS_CODE_SUBDIR)
    code_ok, _ = verify_lean_code_dir(cdir)
    if not code_ok:
        stamp_path.unlink(missing_ok=True)
        return True
    wdir = root / str(data.get("weights_rel_dir") or GPT_SOVITS_WEIGHTS_SUBDIR)
    w_rep = verify_gpt_sovits_weights(wdir, verify_sha256=False)
    if not w_rep.get("ok"):
        stamp_path.unlink(missing_ok=True)
        return True
    return False


def _is_reparse_or_symlink(path: str | Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attrs & reparse_flag)


def _find_reparse_ancestor(path: str | Path) -> Path | None:
    candidate = Path(os.path.abspath(str(path)))
    for node in reversed([candidate, *candidate.parents]):
        if _is_reparse_or_symlink(node):
            return node
    return None


def _has_importable_torch_module(search_dir: Path) -> bool:
    """Return True if ``search_dir`` has a real importable ``torch`` entry.

    Uses ``PathFinder`` metadata lookup only (zero ``import torch``), matching
    ``voice_env_guard._has_importable_torch_module`` so extension ABI suffixes
    and Windows embeddable ``python*._pth`` visibility stay consistent.
    """
    try:
        importlib.machinery.PathFinder.invalidate_caches()
        spec = importlib.machinery.PathFinder.find_spec("torch", [str(search_dir)])
        if spec is None or not spec.has_location or not spec.origin:
            return False
        origin_path = Path(spec.origin)
        return origin_path.is_file() and _find_reparse_ancestor(origin_path) is None
    except (AttributeError, ImportError, OSError, ValueError):
        return False


_PYTHON_VERSION_DLL_RE = re.compile(r"^python\d{2,}\.dll$", re.IGNORECASE)


def _embed_default_site_packages_dirs(py_dir: Path) -> list[Path]:
    """Return default ``site-packages`` dirs enabled by an ``import site`` line."""
    version_tag = f"{sys.version_info.major}.{sys.version_info.minor}"
    return [
        py_dir / "Lib" / "site-packages",
        py_dir.parent / "lib" / f"python{version_tag}" / "site-packages",
    ]


def _resolve_embed_python_pth_search_path(
    py_dir: str | Path,
    *,
    python_exe: str | Path | None = None,
) -> tuple[list[Path], bool] | None:
    """Resolve CPython's single effective ``._pth`` into entries and a site flag.

    CPython reads at most one ``._pth`` next to the runtime DLL/executable: a
    versioned DLL name (``python311.dll`` -> ``python311._pth``) wins over the
    executable name (``python.exe`` -> ``python._pth``). Other ``._pth`` files
    are ignored, never merged. An exact ``import site`` line enables the
    interpreter's default ``site-packages`` dirs; returns ``None`` when no
    applicable ``._pth`` file exists (ordinary Python environment rules apply).
    """
    root = Path(py_dir)
    try:
        items = list(root.iterdir())
    except OSError:
        return None
    pth_by_name: dict[str, Path] = {}
    dll_stems: list[str] = []
    for item in items:
        try:
            if not item.is_file():
                continue
        except OSError:
            continue
        lower_name = item.name.lower()
        if lower_name.endswith("._pth"):
            if not _is_reparse_or_symlink(item):
                pth_by_name[lower_name] = item
        elif _PYTHON_VERSION_DLL_RE.match(item.name):
            dll_stems.append(item.stem)
    if not pth_by_name:
        return None

    version_tag = f"{sys.version_info.major}{sys.version_info.minor}"
    current_stem = f"python{version_tag}"
    dll_stems.sort(key=lambda stem: (stem.lower() != current_stem, stem.lower()))
    candidates = [f"{stem}._pth" for stem in dll_stems]
    candidates.append(f"{current_stem}._pth")
    if not dll_stems:
        candidates.append("python3._pth")
    exe_stem = Path(str(python_exe)).stem if python_exe else "python"
    candidates.append(f"{exe_stem}._pth")
    pth_path: Path | None = None
    for candidate in candidates:
        pth_path = pth_by_name.get(candidate.lower())
        if pth_path is not None:
            break
    if pth_path is None:
        return None

    try:
        raw_lines = pth_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    search_entries: list[Path] = []
    enable_site = False
    for raw_line in raw_lines:
        line = raw_line.partition("#")[0].strip()
        if not line:
            continue
        if line == "import site":
            enable_site = True
            continue
        if line.startswith("import "):
            continue
        entry = Path(line)
        if not entry.is_absolute():
            entry = root / entry
        search_entries.append(entry)
    return search_entries, enable_site


def _collect_private_python_torch_dirs(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    python_exe: str | Path | None = None,
    pydeps_dir: str | Path | None = None,
) -> list[Path]:
    """Collect package directories visible to the GPT-SoVITS worker in import order.

    Only the pydeps directory selected by ``resolve_gpt_sovits_pydeps_dir`` is
    searched, matching the worker's bootstrap path. For the interpreter itself,
    CPython's single effective embeddable ``._pth`` file replaces default
    ``site-packages`` lookup unless it contains ``import site``.
    """
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(path: str | Path | None) -> None:
        if path is None or not str(path).strip():
            return
        try:
            cand = Path(str(path).strip()).expanduser().resolve()
        except (OSError, RuntimeError):
            return
        if not cand.is_dir() or _find_reparse_ancestor(cand) is not None:
            return
        key = os.path.normcase(os.path.abspath(str(cand)))
        if key not in seen:
            seen.add(key)
            candidates.append(cand)

    selected_deps_dir = resolve_gpt_sovits_pydeps_dir(
        runtime_dir,
        model_dir=model_dir,
        pydeps_dir=pydeps_dir,
    )
    _add(selected_deps_dir)

    if python_exe is None or not str(python_exe).strip():
        return candidates
    try:
        py_path = Path(str(python_exe).strip()).expanduser().resolve()
    except (OSError, RuntimeError):
        return candidates
    if not py_path.is_file() or _find_reparse_ancestor(py_path) is not None:
        return candidates

    py_root = py_path.parent
    pth_parsed = _resolve_embed_python_pth_search_path(py_root, python_exe=py_path)
    if pth_parsed is not None:
        pth_entries, enable_site = pth_parsed
        inferred_install_root = _infer_app_install_root(runtime_dir)
        allowed_bases = [py_root]
        if inferred_install_root is not None:
            allowed_bases.append(inferred_install_root)

        def _add_confined(path: Path) -> None:
            try:
                resolved_entry = path.resolve()
            except (OSError, RuntimeError):
                return
            if any(_path_is_within(resolved_entry, base) for base in allowed_bases):
                _add(resolved_entry)

        for entry in pth_entries:
            _add_confined(entry)
        if enable_site:
            for site_dir in _embed_default_site_packages_dirs(py_root):
                _add_confined(site_dir)
        return candidates

    py_roots: list[Path] = [py_root]
    for cand_root in (py_root.parent, py_root.parent.parent):
        if (cand_root / "pyvenv.cfg").is_file():
            py_roots.append(cand_root)
    for root_dir in py_roots:
        if not root_dir.is_dir() or _find_reparse_ancestor(root_dir) is not None:
            continue
        _add(root_dir / "Lib" / "site-packages")
        posix_lib = root_dir / "lib"
        if posix_lib.is_dir() and _find_reparse_ancestor(posix_lib) is None:
            with contextlib.suppress(OSError):
                for sub in sorted(posix_lib.glob("python*/site-packages")):
                    _add(sub)
    return candidates


def _static_torch_available(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    python_exe: str | Path | None = None,
    pydeps_dir: str | Path | None = None,
) -> tuple[bool, list[str]]:
    search_dirs = _collect_private_python_torch_dirs(
        runtime_dir,
        model_dir=model_dir,
        python_exe=python_exe,
        pydeps_dir=pydeps_dir,
    )
    found = any(_has_importable_torch_module(sdir) for sdir in search_dirs)
    return found, [str(p) for p in search_dirs]


def compute_gpt_sovits_ge_model_version(s2g_sha256: str, sv_sha256: str) -> str:
    """Build the deterministic vector ``model_version`` bound to s2G & ERes2NetV2."""
    s2 = str(s2g_sha256 or "").strip().lower()
    sv = str(sv_sha256 or "").strip().lower()
    if len(s2) < 16 or len(sv) < 16:
        raise ValueError(
            f"无效的 GPT-SoVITS 权重摘要：s2g={s2g_sha256!r}, sv={sv_sha256!r}"
        )
    return f"gsv-v2pp-ge:{s2[:16]}:{sv[:16]}"


def gpt_sovits_runtime_status(
    runtime_dir: str | Path,
    *,
    model_dir: str | Path | None = None,
    offline_dir: str | Path | None = None,
    code_dir: str | Path | None = None,
    python_exe: str | Path | None = None,
    pydeps_dir: str | Path | None = None,
    source_config: GptSovitsSourceConfig | None = None,
    verify_sha256: bool = False,
    check_python_deps: bool = False,
    allow_host_fallback: bool | None = None,
) -> dict[str, Any]:
    """Inspect local GPT-SoVITS v2ProPlus weights, lean code, Python env, and ready stamp.

    Note: ``verify_sha256`` and ``check_python_deps`` default to ``False`` for
    fast non-blocking UI/routing probes; installer/verification workers pass
    ``verify_sha256=True, check_python_deps=True`` to verify full integrity and
    required dependencies (e.g. ``torch``) before writing or accepting a stamp.
    """
    cfg = source_config or GptSovitsSourceConfig.from_env(
        offline_dir=str(offline_dir or ""),
        code_dir=str(code_dir or ""),
        python_exe=str(python_exe or ""),
        pydeps_dir=str(pydeps_dir or ""),
        verify_sha256=verify_sha256,
    )
    root = gpt_sovits_root_dir(runtime_dir, model_dir=model_dir)
    wdir = gpt_sovits_weights_dir(
        runtime_dir,
        model_dir=model_dir,
        offline_dir=cfg.offline_dir or None,
    )
    cdir = resolve_gpt_sovits_code_dir(
        runtime_dir,
        model_dir=model_dir,
        code_dir=cfg.code_dir or None,
        offline_dir=cfg.offline_dir or None,
    )
    py_exe = resolve_gpt_sovits_python_exe(
        runtime_dir,
        model_dir=model_dir,
        python_exe=cfg.python_exe or None,
        allow_host_fallback=allow_host_fallback,
    )
    deps_dir = resolve_gpt_sovits_pydeps_dir(
        runtime_dir,
        model_dir=model_dir,
        pydeps_dir=cfg.pydeps_dir or None,
    )

    python_is_host_fallback = bool(
        py_exe is not None
        and not (cfg.python_exe or str(os.environ.get("OPENVTS_GPT_SOVITS_PYTHON_EXE") or "").strip())
        and os.path.normcase(os.path.abspath(str(py_exe)))
        == os.path.normcase(os.path.abspath(str(sys.executable)))
    )

    weights_report = verify_gpt_sovits_weights(
        wdir,
        source_config=cfg,
        verify_sha256=verify_sha256,
    )
    code_ok, missing_code = verify_lean_code_dir(cdir)
    stamp = read_gpt_sovits_ready_stamp(root)
    static_torch_checked = False
    static_torch_found: bool | None = None
    torch_search_dirs: list[str] = []
    if py_exe is None:
        py_report = {
            "python_exists": False,
            "python_ready": False,
            "missing_python_deps": list(REQUIRED_GPT_SOVITS_PYTHON_MODULES),
            "python_error": "未找到独立的 GPT-SoVITS 私有 Python 解释器（打包/严格模式禁止回退宿主 Python）。",
        }
    elif check_python_deps:
        py_report = probe_gpt_sovits_python_runtime(
            py_exe, pydeps_dir=deps_dir, use_cache=not verify_sha256
        )
    else:
        py_exists = py_exe.is_file()
        if not py_exists:
            py_report = {
                "python_exists": False,
                "python_ready": False,
                "missing_python_deps": list(REQUIRED_GPT_SOVITS_PYTHON_MODULES),
                "python_error": f"解释器不存在：{py_exe}",
            }
        else:
            static_torch_checked = True
            static_torch_found, torch_search_dirs = _static_torch_available(
                runtime_dir,
                model_dir=model_dir,
                python_exe=py_exe,
                pydeps_dir=deps_dir,
            )
            if static_torch_found:
                py_report = {
                    "python_exists": True,
                    "python_ready": True,
                    "missing_python_deps": [],
                    "python_error": "",
                }
            else:
                py_report = {
                    "python_exists": True,
                    "python_ready": False,
                    "missing_python_deps": ["torch"],
                    "python_error": (
                        "标准档 GPT-SoVITS 私有运行环境缺少可导入的 torch（PyTorch），"
                        "语音依赖尚未安装完整，请重新安装或修复标准档语音。"
                    ),
                }
    python_ok = bool(py_report["python_ready"])
    weights_ok = bool(weights_report["ok"])
    digests = dict(weights_report["digests"])

    stamp_valid = stamp is not None and weights_ok and code_ok and python_ok

    def _norm_p(raw: str | Path | None) -> str:
        s = str(raw or "").strip()
        return os.path.normcase(os.path.abspath(s)) if s else ""

    # Validate stamp digests AND bound runtime paths match current selection.
    if stamp_valid and isinstance(stamp, dict):
        stamp_digests = stamp.get("digests") or {}
        if not isinstance(stamp_digests, Mapping) or not stamp_digests:
            stamp_valid = False
        else:
            for rel, (_sz, _pinned_sha) in PINNED_V2PROPLUS_WEIGHTS.items():
                recorded = str(stamp_digests.get(rel) or "").strip().lower()
                spec = next(s for s in DEFAULT_GPT_SOVITS_FILES if s.rel_path == rel)
                expected = cfg.expected_sha256(spec)
                if recorded and expected and recorded != expected:
                    stamp_valid = False
                    break
                if verify_sha256 and digests.get(rel) and recorded != digests.get(rel):
                    stamp_valid = False
                    break
        bases = _resolve_stamp_bases(root)
        recorded_py = _decode_stamp_path(
            str(stamp.get("python_exe") or ""),
            str(stamp.get("python_exe_rel") or ""),
            str(stamp.get("python_exe_base") or ""),
            bases,
            expect_dir=False,
        )
        if stamp_valid and recorded_py is not None and _norm_p(recorded_py) != _norm_p(py_exe):
            stamp_valid = False
        has_pydeps_field = "pydeps_dir" in stamp or "pydeps_rel_dir" in stamp
        if stamp_valid and has_pydeps_field:
            recorded_deps = _decode_stamp_path(
                str(stamp.get("pydeps_dir") or ""),
                str(stamp.get("pydeps_rel_dir") or ""),
                str(stamp.get("pydeps_rel_base") or ""),
                bases,
                expect_dir=True,
            )
            if _norm_p(recorded_deps) != _norm_p(deps_dir):
                stamp_valid = False
        has_explicit_code_binding = bool(
            str(stamp.get("code_dir") or "").strip()
            or str(stamp.get("code_rel_base") or "").strip()
        )
        if stamp_valid and has_explicit_code_binding:
            recorded_code = _decode_stamp_path(
                str(stamp.get("code_dir") or ""),
                str(stamp.get("code_rel_dir") or ""),
                str(stamp.get("code_rel_base") or ""),
                bases,
                expect_dir=True,
            )
            if recorded_code is not None and _norm_p(recorded_code) != _norm_p(cdir):
                stamp_valid = False

    # In fast probe mode, a stale/mismatched ready stamp MUST block ready=True.
    # In strict full re-verification mode (verify_sha256=True AND check_python_deps=True),
    # freshly verified weights+code+deps succeed on the first pass so the caller
    # can atomically replace the stale stamp with the new binding (valid A -> valid B).
    stamp_mismatch = stamp is not None and not stamp_valid
    full_reverify = bool(verify_sha256 and check_python_deps)
    ready = bool(weights_ok and code_ok and python_ok and (full_reverify or not stamp_mismatch))

    reasons: list[str] = []
    if weights_report["missing"]:
        reasons.append(f"缺少权重文件：{', '.join(weights_report['missing'])}")
    if weights_report["corrupt"]:
        bad = [
            f"{item['rel_path']}({item['reason']})"
            for item in weights_report["corrupt"]
        ]
        reasons.append(f"权重校验失败：{', '.join(bad)}")
    if not code_ok:
        if cdir is None:
            reasons.append("缺少 GPT-SoVITS 精简推理源码目录（repo/GPT_SoVITS 或 vendor/gpt-sovits-lean）")
        else:
            reasons.append(f"精简推理源码缺少文件：{', '.join(missing_code[:4])}")
    if not python_ok and py_report.get("python_error"):
        reasons.append(str(py_report["python_error"]))
    if stamp_mismatch and not full_reverify and weights_ok and code_ok and python_ok:
        reasons.append("就绪标记（.gpt_sovits_ready.json）已失效或与当前配置不符，请重新校验")
    reason_zh = "；".join(reasons) if reasons else "GPT-SoVITS v2ProPlus 本地运行时已就绪。"

    s2g_spec = next(
        s for s in DEFAULT_GPT_SOVITS_FILES if s.rel_path == "v2Pro/s2Gv2ProPlus.pth"
    )
    sv_spec = next(
        s
        for s in DEFAULT_GPT_SOVITS_FILES
        if s.rel_path == "sv/pretrained_eres2netv2w24s4ep4.ckpt"
    )
    s2g_sha = digests.get("v2Pro/s2Gv2ProPlus.pth") or cfg.expected_sha256(s2g_spec)
    sv_sha = digests.get("sv/pretrained_eres2netv2w24s4ep4.ckpt") or cfg.expected_sha256(sv_spec)

    return {
        "engine_family": GPT_SOVITS_ENGINE_FAMILY,
        "ready": ready,
        "weights_ready": weights_ok,
        "code_ready": code_ok,
        "python_ready": python_ok,
        "python_is_host_fallback": python_is_host_fallback,
        "python_deps_checked": bool(check_python_deps),
        "python_deps_static_checked": static_torch_checked,
        "torch_static_found": static_torch_found,
        "torch_search_dirs": torch_search_dirs,
        "missing_python_deps": list(py_report["missing_python_deps"]),
        "python_error": str(py_report.get("python_error") or ""),
        "digests_verified": bool(verify_sha256 and weights_ok),
        "ready_stamp_valid": stamp_valid,
        "runtime_dir": str(root),
        "weights_dir": str(wdir),
        "code_dir": str(cdir) if cdir is not None else "",
        "python_exe": str(py_exe) if py_exe is not None else "",
        "pydeps_dir": str(deps_dir) if deps_dir is not None else "",
        "missing_files": list(weights_report["missing"]),
        "corrupt_files": list(weights_report["corrupt"]),
        "missing_code_files": missing_code,
        "weight_digests": digests,
        "s2g_sha256": s2g_sha,
        "sv_sha256": sv_sha,
        "reason_zh": reason_zh,
    }


__all__ = [
    "DEFAULT_GITHUB_BASE_URL",
    "DEFAULT_GITHUB_MIRROR_PREFIX",
    "DEFAULT_GPT_SOVITS_FILES",
    "DEFAULT_GPT_SOVITS_TOTAL_WEIGHT_BYTES",
    "DEFAULT_HF_BASE_URL",
    "DEFAULT_HF_MIRROR_URL",
    "GPT_SOVITS_CODE_ARCHIVE_SHA256",
    "GPT_SOVITS_CODE_ARCHIVE_SIZE",
    "GPT_SOVITS_CODE_SUBDIR",
    "GPT_SOVITS_CODE_UPSTREAM_COMMIT",
    "GPT_SOVITS_CODE_UPSTREAM_REPO",
    "GPT_SOVITS_ENGINE_FAMILY",
    "GPT_SOVITS_LEAN_MANIFEST_DIGEST",
    "GPT_SOVITS_PYDEPS_SUBDIR",
    "GPT_SOVITS_READY_SCHEMA_VERSION",
    "GPT_SOVITS_READY_STAMP_NAME",
    "GPT_SOVITS_SUBDIR_NAME",
    "GPT_SOVITS_UPSTREAM_REPO",
    "GPT_SOVITS_UPSTREAM_REVISION",
    "GPT_SOVITS_WEIGHTS_SUBDIR",
    "GptSovitsFileSpec",
    "GptSovitsSourceConfig",
    "PINNED_LEAN_CODE_FILES",
    "PINNED_V2PROPLUS_WEIGHTS",
    "REQUIRED_GPT_SOVITS_PYTHON_MODULES",
    "REQUIRED_LEAN_CODE_FILES",
    "compute_gpt_sovits_ge_model_version",
    "gpt_sovits_root_dir",
    "gpt_sovits_runtime_status",
    "gpt_sovits_weights_dir",
    "is_strict_private_python_env",
    "normalize_gpt_sovits_mirror_mode",
    "probe_gpt_sovits_python_runtime",
    "read_gpt_sovits_ready_stamp",
    "remove_stale_gpt_sovits_ready_stamp",
    "resolve_gpt_sovits_code_dir",
    "resolve_gpt_sovits_pydeps_dir",
    "resolve_gpt_sovits_python_exe",
    "sha256_file",
    "verify_gpt_sovits_weights",
    "verify_lean_code_dir",
    "verify_lean_code_manifest",
    "write_gpt_sovits_ready_stamp",
]
