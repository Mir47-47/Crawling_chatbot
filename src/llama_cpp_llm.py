from __future__ import annotations

import importlib
import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.qwen_llm import _finalize_answer, _looks_truncated_answer, _strip_thinking, _trim_dangling_tail, build_messages

DEFAULT_GGUF_REPO_ID = "unsloth/Qwen3.5-9B-GGUF"
DEFAULT_GGUF_MODEL_ID = DEFAULT_GGUF_REPO_ID
DEFAULT_GGUF_FILENAME = "Qwen3.5-9B-Q6_K.gguf"
DEFAULT_GGUF_LOCAL_DIR = "models"
DEFAULT_GGUF_MODEL_PATH = f"{DEFAULT_GGUF_LOCAL_DIR}/{DEFAULT_GGUF_FILENAME}"
# Common user typo/variant. Official HF Q6 filename is Qwen3.5-9B-Q6_K.gguf.
GGUF_FILENAME_ALIASES = (
    DEFAULT_GGUF_FILENAME,
    "Qwen3.5-9B_Q6_K.gguf",
    "Qwen3.5-9B-Q6_K_M.gguf",
    "Qwen3.5-9B_Q6_K_M.gguf",
)
LLAMA_BACKENDS = {"llama", "llama_cpp", "llama-cpp", "gguf", "qwen3-gguf"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_optional_chat_format(name: str, default: str | None = None) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    if not value or value.lower() in {"auto", "none", "model", "metadata"}:
        return None
    return value


@dataclass(frozen=True)
class LlamaCppConfig:
    model_path: str = DEFAULT_GGUF_MODEL_PATH
    model_id: str = DEFAULT_GGUF_MODEL_ID
    repo_id: str = DEFAULT_GGUF_REPO_ID
    filename: str = DEFAULT_GGUF_FILENAME
    local_dir: str = DEFAULT_GGUF_LOCAL_DIR
    auto_download: bool = True
    auto_install_llama_cpp: bool = True
    llama_cpp_install_cuda: bool = True
    llama_cpp_prebuilt: bool = True
    llama_cpp_cuda_wheel: str = "auto"
    llama_cpp_no_deps: bool = True
    llama_cpp_package: str = "llama-cpp-python"
    n_gpu_layers: int = -1
    n_ctx: int = 8192
    n_batch: int = 512
    n_threads: int = max(1, (os.cpu_count() or 4) - 1)
    max_tokens: int = 768
    continue_on_truncation: bool = True
    continue_tokens: int = 192
    temperature: float = 0.0
    top_p: float = 0.9
    repeat_penalty: float = 1.08
    chat_format: str | None = None
    verbose: bool = False


def load_config() -> LlamaCppConfig:
    return LlamaCppConfig(
        model_path=os.getenv("CNU_GGUF_MODEL_PATH", DEFAULT_GGUF_MODEL_PATH),
        model_id=os.getenv("CNU_LLM_MODEL", DEFAULT_GGUF_MODEL_ID),
        repo_id=os.getenv("CNU_GGUF_REPO_ID", DEFAULT_GGUF_REPO_ID),
        filename=os.getenv("CNU_GGUF_FILENAME", DEFAULT_GGUF_FILENAME),
        local_dir=os.getenv("CNU_GGUF_LOCAL_DIR", DEFAULT_GGUF_LOCAL_DIR),
        auto_download=_env_bool("CNU_GGUF_AUTO_DOWNLOAD", True),
        auto_install_llama_cpp=_env_bool("CNU_LLAMA_CPP_AUTO_INSTALL", True),
        llama_cpp_install_cuda=_env_bool("CNU_LLAMA_CPP_INSTALL_CUDA", True),
        llama_cpp_prebuilt=_env_bool("CNU_LLAMA_CPP_PREBUILT", True),
        llama_cpp_cuda_wheel=os.getenv("CNU_LLAMA_CPP_CUDA_WHEEL", "auto"),
        llama_cpp_no_deps=_env_bool("CNU_LLAMA_CPP_NO_DEPS", True),
        llama_cpp_package=os.getenv("CNU_LLAMA_CPP_PACKAGE", "llama-cpp-python"),
        n_gpu_layers=_env_int("CNU_LLAMA_N_GPU_LAYERS", -1),
        n_ctx=_env_int("CNU_LLAMA_N_CTX", 8192),
        n_batch=_env_int("CNU_LLAMA_N_BATCH", 512),
        n_threads=_env_int("CNU_LLAMA_N_THREADS", max(1, (os.cpu_count() or 4) - 1)),
        max_tokens=_env_int("CNU_MAX_NEW_TOKENS", 768),
        continue_on_truncation=_env_bool("CNU_LLM_CONTINUE_ON_TRUNCATION", True),
        continue_tokens=_env_int("CNU_LLM_CONTINUE_TOKENS", 192),
        temperature=_env_float("CNU_TEMPERATURE", 0.0),
        top_p=_env_float("CNU_TOP_P", 0.9),
        repeat_penalty=_env_float("CNU_REPETITION_PENALTY", 1.08),
        chat_format=_env_optional_chat_format("CNU_LLAMA_CHAT_FORMAT", None),
        verbose=_env_bool("CNU_LLAMA_VERBOSE", False),
    )


def is_llama_cpp_backend(backend: str | None) -> bool:
    return (backend or "").strip().lower() in LLAMA_BACKENDS


class LlamaCppGenerator:
    def __init__(self, config: LlamaCppConfig | None = None) -> None:
        self.config = config or load_config()
        self._model: Any | None = None
        self._install_error: str | None = None

    @property
    def model_name(self) -> str:
        return f"{self.config.model_id} ({self.config.repo_id}:{self.config.filename})"

    def _resolve_model_path(self) -> Path:
        model_path = Path(self.config.model_path).expanduser()
        if model_path.exists():
            print(f"[llama.cpp] local GGUF model found: {model_path}", file=sys.stderr, flush=True)
            return model_path

        # Accept both the official HF filename and the user's underscore variant
        # when a file has already been placed in models/.
        candidates: list[Path] = []
        local_dir = Path(self.config.local_dir).expanduser()
        for filename in dict.fromkeys((self.config.filename, *GGUF_FILENAME_ALIASES)):
            candidates.append(local_dir / filename)
            candidates.append(model_path.with_name(filename))
        for candidate in candidates:
            if candidate.exists():
                print(f"[llama.cpp] local GGUF model found: {candidate}", file=sys.stderr, flush=True)
                return candidate

        if not self.config.auto_download:
            raise FileNotFoundError(
                f"GGUF 모델 파일이 없습니다: {model_path}. "
                "CNU_GGUF_AUTO_DOWNLOAD=1로 켜거나 CNU_GGUF_MODEL_PATH를 지정하세요."
            )

        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:
            raise RuntimeError(
                "GGUF 자동 다운로드에는 huggingface-hub가 필요합니다. "
                "pip install huggingface-hub 후 다시 실행하세요."
            ) from exc

        local_dir.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []
        # If the user typed the underscore variant, still fall back to the
        # official HF filename with the hyphen after 8B.
        for filename in dict.fromkeys((self.config.filename, *GGUF_FILENAME_ALIASES)):
            try:
                print(
                    "[llama.cpp] GGUF model download/check start: "
                    f"repo={self.config.repo_id} filename={filename} local_dir={local_dir}",
                    file=sys.stderr,
                    flush=True,
                )
                downloaded = hf_hub_download(
                    repo_id=self.config.repo_id,
                    filename=filename,
                    local_dir=str(local_dir),
                )
                print(f"[llama.cpp] GGUF model ready: {downloaded}", file=sys.stderr, flush=True)
                return Path(downloaded).expanduser()
            except Exception as exc:
                errors.append(f"{filename}: {exc}")
        raise RuntimeError(
            f"Hugging Face GGUF 다운로드 실패: repo={self.config.repo_id}, "
            f"filename 후보={list(dict.fromkeys((self.config.filename, *GGUF_FILENAME_ALIASES)))}. "
            "HF_TOKEN이 필요하면 환경변수로 설정하세요. "
            f"errors={errors[-2:]}"
        )




    def _python_supports_cuda_wheel(self) -> bool:
        # Current llama-cpp-python CUDA wheel indexes commonly cover CPython
        # 3.10-3.13. If a wheel is unavailable, pip fails quickly and the
        # installer falls back to source-build diagnostics.
        return (3, 10) <= sys.version_info[:2] <= (3, 13)

    def _normalize_cuda_wheel_tag(self, raw: str | None) -> str | None:
        if not raw:
            return None
        raw = raw.strip().lower().replace(".", "")
        if raw.startswith("cu") and raw[2:].isdigit():
            tag = raw
        elif raw.isdigit():
            tag = f"cu{raw}"
        else:
            return None
        supported = {"cu121", "cu122", "cu123", "cu124", "cu125", "cu130", "cu132"}
        if tag in supported:
            return tag
        try:
            n = int(tag[2:])
        except ValueError:
            return None
        if 121 <= n <= 125:
            return tag
        if 126 <= n <= 129:
            return "cu125"
        if n == 131:
            return "cu130"
        if n > 132:
            return "cu132"
        return None

    def _is_colab_runtime(self) -> bool:
        return bool(
            os.getenv("COLAB_RELEASE_TAG")
            or os.getenv("COLAB_BACKEND_VERSION")
            or (Path("/content").exists() and Path("/usr/local/cuda").exists())
        )

    def _detect_torch_cuda_wheel_tag(self) -> str | None:
        try:
            import torch  # type: ignore

            return self._normalize_cuda_wheel_tag(getattr(torch.version, "cuda", None))
        except Exception:
            return None

    def _detect_cuda_home_wheel_tag(self) -> str | None:
        version_files: list[Path] = []
        for env_name in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
            root = os.getenv(env_name)
            if root:
                version_files.extend([Path(root) / "version.json", Path(root) / "version.txt"])
        version_files.extend(
            [
                Path("/usr/local/cuda/version.json"),
                Path("/usr/local/cuda/version.txt"),
                Path("/usr/local/cuda-12/version.txt"),
                Path("/usr/local/cuda-13/version.txt"),
            ]
        )
        for path in version_files:
            try:
                text = path.read_text(errors="ignore")
            except Exception:
                continue
            match = re.search(r"(?:CUDA\s+Version|\"version\")\D+(\d+)\.(\d+)", text, re.I)
            if match:
                tag = self._normalize_cuda_wheel_tag(f"cu{match.group(1)}{match.group(2)}")
                if tag:
                    return tag

        nvcc_candidates: list[str] = []
        found = shutil.which("nvcc")
        if found:
            nvcc_candidates.append(found)
        for env_name in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
            root = os.getenv(env_name)
            if root:
                nvcc_candidates.append(str(Path(root) / "bin" / "nvcc"))
        nvcc_candidates.extend(
            [
                "/usr/local/cuda/bin/nvcc",
                "/usr/local/cuda-12/bin/nvcc",
                "/usr/local/cuda-13/bin/nvcc",
            ]
        )
        for nvcc in dict.fromkeys(nvcc_candidates):
            if not Path(nvcc).exists():
                continue
            try:
                out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
            except Exception:
                continue
            match = re.search(r"release\s+(\d+)\.(\d+)", out)
            if match:
                tag = self._normalize_cuda_wheel_tag(f"cu{match.group(1)}{match.group(2)}")
                if tag:
                    return tag
        return None

    def _detect_nvidia_smi_cuda_wheel_tag(self) -> str | None:
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            return None
        try:
            out = subprocess.check_output([nvidia_smi], text=True, stderr=subprocess.STDOUT, timeout=5)
            match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
            if match:
                return self._normalize_cuda_wheel_tag(f"cu{match.group(1)}{match.group(2)}")
        except Exception:
            return None
        return None

    def _cuda_runtime_lib_name_for_tag(self, tag: str | None) -> str | None:
        if not tag:
            return None
        try:
            major = int(tag[2:4])
        except Exception:
            return None
        if major >= 13:
            return "libcudart.so.13"
        if major == 12:
            return "libcudart.so.12"
        return None

    def _cuda_runtime_available_for_tag(self, tag: str | None) -> bool:
        lib_name = self._cuda_runtime_lib_name_for_tag(tag)
        if not lib_name:
            return False
        return any((directory / lib_name).exists() for directory in self._candidate_cuda_runtime_dirs())

    def _detect_cuda_wheel_tag(self) -> str | None:
        requested = self.config.llama_cpp_cuda_wheel.strip().lower()
        if requested and requested != "auto":
            return self._normalize_cuda_wheel_tag(requested)

        # nvidia-smi reports the driver capability, not the CUDA runtime present
        # in the active Python environment. Prefer tags that have matching
        # libcudart available, otherwise llama-cpp-python can install a wheel
        # that immediately fails to import.
        detected = [
            self._detect_torch_cuda_wheel_tag(),
            self._detect_cuda_home_wheel_tag(),
            self._detect_nvidia_smi_cuda_wheel_tag(),
        ]
        for tag in detected:
            if tag and self._cuda_runtime_available_for_tag(tag):
                return tag
        for tag in detected:
            if tag:
                return tag
        return None

    def _install_prebuilt_llama_cpp_python(self) -> bool:
        if not (self.config.llama_cpp_install_cuda and self.config.llama_cpp_prebuilt):
            return False
        package = self.config.llama_cpp_package.strip() or "llama-cpp-python"
        if package != "llama-cpp-python":
            return False
        if not self._python_supports_cuda_wheel():
            print(
                "[llama.cpp] prebuilt CUDA wheel skip: Python "
                f"{platform.python_version()}은 CUDA wheel 지원 범위(대개 3.10~3.12)를 벗어납니다.",
                file=sys.stderr,
                flush=True,
            )
            return False
        tag = self._detect_cuda_wheel_tag()
        if not tag:
            print(
                "[llama.cpp] prebuilt CUDA wheel skip: CUDA 버전 태그를 감지하지 못했습니다. "
                "예: CNU_LLAMA_CPP_CUDA_WHEEL=cu124",
                file=sys.stderr,
                flush=True,
            )
            return False
        index_url = f"https://abetlen.github.io/llama-cpp-python/whl/{tag}"
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            package,
            "--force-reinstall",
            "--no-cache-dir",
            *( ["--no-deps"] if self.config.llama_cpp_no_deps else [] ),
            "--prefer-binary",
            "--only-binary=llama-cpp-python",
            "--index-url",
            index_url,
        ]
        extra_args = os.getenv("CNU_LLAMA_CPP_PIP_ARGS", "").strip()
        if extra_args:
            cmd.extend(extra_args.split())
        print(
            "[llama.cpp] nvcc 없이 CUDA prebuilt wheel 설치를 시도합니다. "
            f"python={sys.executable} cuda_wheel={tag} index={index_url}",
            file=sys.stderr,
            flush=True,
        )
        try:
            subprocess.check_call(cmd)
            importlib.invalidate_caches()
            return True
        except Exception as exc:
            print(
                "[llama.cpp] prebuilt CUDA wheel 설치 실패. nvcc source build 가능 여부를 확인합니다.",
                file=sys.stderr,
                flush=True,
            )
            self._install_error = None  # allow source-build diagnostics below
            return False

    def _find_nvcc(self) -> str | None:
        for env_name in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
            root = os.getenv(env_name)
            if root:
                candidate = Path(root) / "bin" / "nvcc"
                if candidate.exists():
                    return str(candidate)
        found = shutil.which("nvcc")
        if found:
            return found
        for candidate in (Path("/usr/local/cuda/bin/nvcc"), Path("/usr/local/cuda-12/bin/nvcc"), Path("/usr/local/cuda-13/bin/nvcc")):
            if candidate.exists():
                return str(candidate)
        return None

    def _candidate_cuda_runtime_dirs(self) -> list[Path]:
        candidates: list[Path] = []
        raw = os.getenv("CNU_CUDA_RUNTIME_LIB_DIR", "").strip()
        if raw:
            candidates.append(Path(raw).expanduser())
        candidates.extend(
            [
                Path(sys.prefix) / "lib",
                Path("/usr/local/lib/ollama/cuda_v12"),
                Path("/usr/local/cuda/lib64"),
                Path("/usr/local/cuda-12/lib64"),
                Path("/usr/local/cuda-13/lib64"),
            ]
        )
        try:
            import torch  # type: ignore

            candidates.append(Path(torch.__file__).resolve().parent / "lib")
        except Exception:
            pass
        for site_root in sys.path:
            root = Path(site_root)
            candidates.extend(
                [
                    root / "nvidia" / "cu13" / "lib",
                    root / "nvidia" / "cu12" / "lib",
                    root / "nvidia" / "cuda_runtime" / "lib",
                    root / "nvidia" / "cublas" / "lib",
                ]
            )
        out: list[Path] = []
        seen: set[str] = set()
        for path in candidates:
            try:
                key = str(path.resolve())
            except Exception:
                key = str(path)
            if key in seen or not path.exists():
                continue
            seen.add(key)
            out.append(path)
        return out

    def _preload_cuda_runtime_libraries(self) -> None:
        dirs = self._candidate_cuda_runtime_dirs()
        if not dirs:
            return
        existing = os.getenv("LD_LIBRARY_PATH", "")
        additions = [str(path) for path in dirs if str(path) not in existing.split(":")]
        if additions:
            os.environ["LD_LIBRARY_PATH"] = ":".join([*additions, existing]) if existing else ":".join(additions)
        for lib_name in (
            "libcudart.so.13",
            "libcublas.so.13",
            "libcublasLt.so.13",
            "libcudart.so.12",
            "libcublas.so.12",
            "libcublasLt.so.12",
        ):
            for directory in dirs:
                candidate = directory / lib_name
                if not candidate.exists():
                    continue
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    break
                except Exception:
                    continue

    def _cuda_build_preflight(self) -> None:
        if not self.config.llama_cpp_install_cuda:
            return
        if not _env_bool("CNU_LLAMA_CPP_NO_BINARY", True):
            # User explicitly allowed wheels / extra-index installs. They may not need nvcc.
            return
        nvcc = self._find_nvcc()
        if nvcc:
            return
        raise RuntimeError(
            "llama-cpp-python CUDA source build preflight failed: CUDA Toolkit의 nvcc를 찾지 못했습니다. "
            "현재 설정은 CNU_LLAMA_CPP_INSTALL_CUDA=1 및 CNU_LLAMA_CPP_NO_BINARY=1이라 source build에 nvcc가 필수입니다. "
            f"python={sys.executable}, python_version={platform.python_version()}, "
            f"CUDA_HOME={os.getenv('CUDA_HOME') or ''}, CUDA_PATH={os.getenv('CUDA_PATH') or ''}, "
            f"CUDAToolkit_ROOT={os.getenv('CUDAToolkit_ROOT') or ''}. "
            "해결: (1) CUDA Toolkit/nvcc가 있는 환경에서 실행하고 PATH 또는 CUDAToolkit_ROOT를 설정, "
            "(2) Colab이면 /usr/local/cuda/bin/nvcc 존재 여부를 확인, "
            "(3) prebuilt wheel을 쓰려면 CNU_LLAMA_CPP_NO_BINARY=0 및 CNU_LLAMA_CPP_PIP_ARGS에 적절한 wheel index를 지정."
        )

    def _install_llama_cpp_python(self) -> None:
        """Install llama-cpp-python into the current interpreter if missing.

        This is intentionally tied to the active Python executable so Colab or
        conda users do not accidentally install into a different environment.
        CUDA build is the default because the project target is Qwen3 GGUF with
        GPU offload. Users can disable it with CNU_LLAMA_CPP_INSTALL_CUDA=0.
        """
        if self._install_error:
            raise RuntimeError(self._install_error)
        if not self.config.auto_install_llama_cpp:
            raise RuntimeError(
                "llama-cpp-python이 설치되어 있지 않습니다. "
                "자동 설치가 꺼져 있습니다(CNU_LLAMA_CPP_AUTO_INSTALL=0)."
            )
        if self._install_prebuilt_llama_cpp_python():
            return

        try:
            self._cuda_build_preflight()
        except RuntimeError as exc:
            self._install_error = str(exc)
            print(f"[llama.cpp] {self._install_error}", file=sys.stderr, flush=True)
            raise

        package = self.config.llama_cpp_package.strip() or "llama-cpp-python"
        cmd = [sys.executable, "-m", "pip", "install", package, "--force-reinstall", "--no-cache-dir"]
        if self.config.llama_cpp_no_deps:
            cmd.append("--no-deps")
        if self.config.llama_cpp_install_cuda and _env_bool("CNU_LLAMA_CPP_NO_BINARY", True):
            # Avoid silently installing a CPU-only wheel when CUDA offload is required.
            cmd.append("--no-binary=llama-cpp-python")
        extra_args = os.getenv("CNU_LLAMA_CPP_PIP_ARGS", "").strip()
        if extra_args:
            cmd.extend(extra_args.split())

        env = os.environ.copy()
        if self.config.llama_cpp_install_cuda:
            env.setdefault("CMAKE_ARGS", "-DGGML_CUDA=on")
            env.setdefault("FORCE_CMAKE", "1")

        print(
            "[llama.cpp] llama-cpp-python이 없어 현재 Python 환경에 자동 설치합니다. "
            f"python={sys.executable} package={package} cuda_build={self.config.llama_cpp_install_cuda}",
            file=sys.stderr,
            flush=True,
        )
        try:
            subprocess.check_call(cmd, env=env)
        except Exception as exc:
            self._install_error = (
                "llama-cpp-python 자동 설치 실패. 수동 설치 명령: "
                "CMAKE_ARGS='-DGGML_CUDA=on' FORCE_CMAKE=1 "
                f"{sys.executable} -m pip install llama-cpp-python --force-reinstall --no-cache-dir --no-binary=llama-cpp-python"
            )
            print(f"[llama.cpp] {self._install_error}", file=sys.stderr, flush=True)
            raise RuntimeError(self._install_error) from exc
        importlib.invalidate_caches()

    def _import_llama_class(self) -> Any:
        self._preload_cuda_runtime_libraries()
        try:
            from llama_cpp import Llama
            return Llama
        except Exception as first_exc:
            self._install_llama_cpp_python()
            self._preload_cuda_runtime_libraries()
            try:
                from llama_cpp import Llama
                return Llama
            except Exception as second_exc:
                raise RuntimeError(
                    "llama-cpp-python 설치 후에도 import에 실패했습니다. "
                    f"원인: {second_exc}. "
                    f"감지된 CUDA wheel={self._detect_cuda_wheel_tag() or 'unknown'}, "
                    f"python={sys.executable}, python_version={platform.python_version()}. "
                    "Colab이면 런타임을 GPU로 설정했는지 확인하고, 계속 실패하면 "
                    "CNU_LLAMA_CPP_CUDA_WHEEL=cu124 또는 cu125처럼 torch.version.cuda에 맞춰 지정하세요."
                ) from second_exc

    def load(self) -> None:
        if self._model is not None:
            return
        if _env_bool("CNU_LLM_DRY_RUN", False):
            return
        model_path = self._resolve_model_path()
        Llama = self._import_llama_class()
        print(
            "[llama.cpp] loading GGUF model with llama.cpp: "
            f"path={model_path} n_gpu_layers={self.config.n_gpu_layers} n_ctx={self.config.n_ctx} n_batch={self.config.n_batch}",
            file=sys.stderr,
            flush=True,
        )
        self._model = Llama(
            model_path=str(model_path),
            n_gpu_layers=self.config.n_gpu_layers,
            n_ctx=self.config.n_ctx,
            n_batch=self.config.n_batch,
            n_threads=self.config.n_threads,
            chat_format=self.config.chat_format,
            verbose=self.config.verbose,
        )
        print("[llama.cpp] GGUF model loaded", file=sys.stderr, flush=True)

    def _chat_once(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        assert self._model is not None
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "stop": ["<|im_end|>", "</s>"],
        }
        try:
            output = self._model.create_chat_completion(**kwargs, repeat_penalty=self.config.repeat_penalty)
        except TypeError:
            output = self._model.create_chat_completion(**kwargs)
        try:
            return str(output["choices"][0]["message"]["content"])
        except Exception:
            return str(output)

    def _compact_messages_for_context_retry(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        compacted: list[dict[str, str]] = []
        evidence_limit = _env_int("CNU_LLM_RETRY_TOOL_CONTEXT_CHARS", 1800)
        total_limit = _env_int("CNU_LLM_RETRY_USER_CHARS", 3600)
        marker = "[공식 근거 자료]\n"
        trailer = "\n\n위 정보만 사용해서"
        for message in messages:
            if message.get("role") != "user":
                compacted.append(message)
                continue
            content = message.get("content", "")
            if marker in content:
                head, rest = content.split(marker, 1)
                if trailer in rest:
                    evidence, tail = rest.split(trailer, 1)
                    evidence = evidence[:evidence_limit].rstrip()
                    content = (
                        head
                        + marker
                        + evidence
                        + "\n[참고] 컨텍스트 길이 제한으로 공식 근거 일부만 포함했습니다.\n"
                        + trailer
                        + tail
                    )
                else:
                    content = head + marker + rest[:evidence_limit].rstrip()
            if len(content) > total_limit:
                content = content[:total_limit].rstrip() + "\n[참고] 컨텍스트 길이 제한으로 질문 context를 압축했습니다."
            compacted.append({"role": message.get("role", "user"), "content": content})
        return compacted

    def generate(self, messages: list[dict[str, str]]) -> str:
        if _env_bool("CNU_LLM_DRY_RUN", False):
            label_line = next((line for line in messages[-1]["content"].splitlines() if line.startswith("- label_name:")), "")
            return (
                f"[DRY-RUN llama.cpp GGUF] {label_line.replace('- label_name:', '').strip()} 유형 질문으로 분류되었습니다. "
                f"실제 답변은 CNU_LLM_DRY_RUN=0에서 {self.config.repo_id}:{self.config.filename}를 내려받아 llama.cpp CUDA offload로 생성합니다."
            )
        self.load()
        assert self._model is not None
        active_messages = messages
        try:
            raw_text = self._chat_once(active_messages, self.config.max_tokens)
        except ValueError as exc:
            if "exceed context window" not in str(exc):
                raise
            active_messages = self._compact_messages_for_context_retry(messages)
            retry_tokens = min(self.config.max_tokens, _env_int("CNU_LLM_CONTEXT_RETRY_MAX_TOKENS", 384))
            raw_text = self._chat_once(active_messages, retry_tokens)
        text = _strip_thinking(raw_text)
        if not text.strip() and _env_bool("CNU_LLM_EMPTY_RETRY", True):
            # Qwen3 can occasionally emit only a <think> block in GGUF chat
            # format.  Retry once with an explicit no-think final-answer
            # instruction instead of falling back to template output.
            retry_messages = active_messages + [
                {
                    "role": "user",
                    "content": (
                        "/no_think\n"
                        "이전 응답은 최종 답변이 비어 있었습니다. 사고 과정 없이 "
                        "제공된 tool_result만 근거로 한국어 최종 답변을 2~4문장으로 작성하세요. "
                        "URL은 쓰지 말고 문장을 완결하세요."
                    ),
                }
            ]
            text = _strip_thinking(self._chat_once(retry_messages, max(256, self.config.continue_tokens)))
        if self.config.continue_on_truncation and _looks_truncated_answer(text):
            partial = _trim_dangling_tail(text)
            continuation_messages = active_messages + [
                {"role": "assistant", "content": partial},
                {
                    "role": "user",
                    "content": (
                        "이전 답변이 중간에 끊겼습니다. 앞 내용을 반복하지 말고 "
                        "URL 없이 1~2문장으로 자연스럽게 마무리하세요."
                    ),
                },
            ]
            continuation = _strip_thinking(self._chat_once(continuation_messages, self.config.continue_tokens))
            if continuation:
                text = (partial.rstrip() + " " + continuation.lstrip()).strip()
        return _finalize_answer(text)


_GENERATOR: LlamaCppGenerator | None = None


def get_generator() -> LlamaCppGenerator:
    global _GENERATOR
    if _GENERATOR is None:
        _GENERATOR = LlamaCppGenerator()
    return _GENERATOR


def generate_llama_cpp_answer(**kwargs: Any) -> str:
    messages = build_messages(**kwargs)
    return get_generator().generate(messages)
