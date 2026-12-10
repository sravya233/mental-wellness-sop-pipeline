from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional
from .orchestrator import PipelineOrchestrator
from .planner import PolicyConflictError, load_institution_config
from .providers import get_provider
from .retriever import HybridRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sop_pipeline",
        description="Mental Wellness Crisis Response SOP Pipeline",
    )
    parser.add_argument(
        "--mode",
        choices=["generate", "audit", "both"],
        default="both",
        help="Execution mode: generate, audit, or both (default: both).",
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "openai", "gemini"],
        default=os.getenv("SOP_PROVIDER", "mock"),
        help="LLM provider backend (default: mock).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/engineering_college.yaml"),
        help="Path to institution YAML configuration.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("rag_store/corpus.json"),
        help="Path to versioned RAG corpus JSON.",
    )
    parser.add_argument(
        "--chapters",
        type=str,
        default="all",
        help="Comma-separated chapter IDs (e.g., CH01,CH05) or 'all'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/default_run"),
        help="Output directory for SOP and artifacts.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum generation retries per chapter.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore valid checkpoints and regenerate chapters.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Halt pipeline immediately on first chapter failure.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_institution_config(args.config)
        provider = get_provider(args.provider)
        retriever = HybridRetriever(args.corpus)
    except (PolicyConflictError, ValueError, FileNotFoundError) as exc:
        print(f"[CONFIG_ERROR] {exc}", file=sys.stderr)
        return 3
    except RuntimeError as exc:
        print(f"[PROVIDER_ERROR] {exc}", file=sys.stderr)
        return 4

    target_chapters = (
        None
        if args.chapters.strip().lower() == "all"
        else [c.strip().upper() for c in args.chapters.split(",") if c.strip()]
    )

    orchestrator = PipelineOrchestrator(
        retriever=retriever,
        provider=provider,
        config=config,
        output_dir=args.output_dir,
        max_retries=args.max_retries,
        fail_fast=args.fail_fast,
    )
    summary = orchestrator.run(
        mode=args.mode,
        target_chapters=target_chapters,
        force=args.force,
    )
    print(
        f"SOP Pipeline finished | status={summary['status']} | "
        f"output={args.output_dir} | exit_code={summary['exit_code']}"
    )
    return int(summary["exit_code"])
