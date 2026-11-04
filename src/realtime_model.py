from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.campus_chatbot import run_chat_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional realtime Campus ChatBot output generator")
    parser.add_argument("--input", default="data/test_realtime.json")
    parser.add_argument("--output", default="outputs/realtime_output.json")
    parser.add_argument("--meta", action="store_true")
    parser.add_argument("--backend", choices=["auto", "qwen", "qwen3", "llm", "llama_cpp", "llama-cpp", "llama", "gguf"], default=None)
    args = parser.parse_args()
    if args.backend:
        os.environ["CNU_CHAT_BACKEND"] = args.backend
    in_path = ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input)
    out_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    if not in_path.exists():
        print(f"[realtime] skip: {in_path} 없음")
        return
    run_chat_file(in_path, out_path, include_meta=args.meta)


if __name__ == "__main__":
    main()
