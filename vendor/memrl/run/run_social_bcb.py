import argparse
import json as _json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from memrl.configs.config import MempConfig
from memrl.providers.llm import OpenAILLM
from memrl.providers.embedding import OpenAIEmbedder
from memrl.service.memory_service import MemoryService
from memrl.service.strategies import (
    BuildStrategy,
    RetrieveStrategy,
    UpdateStrategy,
    StrategyConfiguration,
)
from memrl.run.bcb_runner import BCBSelection
from memrl.run.social_bcb_runner import SocialBCBRunner


DEFAULT_SPLIT_FILES = {
    "hard": project_root / "configs" / "bigcodebench" / "splits" / "hard_seed42.json",
    "full": project_root / "configs" / "bigcodebench" / "splits" / "full_seed123.json",
}


def _running_in_wsl() -> bool:
    return bool(os.environ.get("WSL_DISTRO_NAME"))


def _is_windows_mount(path: Path) -> bool:
    return str(path.resolve()).startswith("/mnt/")


def _is_default_relative_results(path_value: str | None) -> bool:
    normalized = (path_value or "").strip().replace("\\", "/").rstrip("/")
    return normalized in {"", ".", "./results", "results"}


def resolve_output_root(
    *,
    cli_output_dir: str | None,
    config_output_dir: str | None,
    repo_root: Path,
) -> Path:
    """Choose a MemRL output root that avoids WSL drvfs Qdrant lock issues."""
    if cli_output_dir:
        return Path(cli_output_dir).expanduser().resolve()

    env_output_dir = os.environ.get("S_MEMRL_OUTPUT_DIR")
    if env_output_dir:
        return Path(env_output_dir).expanduser().resolve()

    if (
        _running_in_wsl()
        and _is_windows_mount(repo_root)
        and _is_default_relative_results(config_output_dir)
    ):
        return (Path.home() / "smemrl-results").resolve()

    return Path(config_output_dir or "./results").expanduser().resolve()


def resolve_runtime_root(run_dir: Path) -> Path:
    return (run_dir / "runtime").resolve()


def setup_logging(project_root: Path, name: str) -> None:
    log_dir = project_root / "logs" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    log_filename = f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.log"
    log_filepath = log_dir / log_filename

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler = logging.FileHandler(log_filepath)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    logging.info("Logging configured. Log file: %s", log_filepath)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run S-MemRL multi-agent BigCodeBench benchmark"
    )
    p.add_argument(
        "--config",
        type=str,
        default=str(
            (project_root / "configs" / "social_bcb_config.local.yaml")
            if (project_root / "configs" / "social_bcb_config.local.yaml").exists()
            else (
                (project_root / "configs" / "rl_bcb_config.local.yaml")
                if (project_root / "configs" / "rl_bcb_config.local.yaml").exists()
                else (project_root / "configs" / "rl_bcb_config.yaml")
            )
        ),
    )
    p.add_argument("--subset", type=str, default="full", choices=["hard", "full"])
    p.add_argument(
        "--split", type=str, default="instruct", choices=["instruct", "complete"]
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retrieve_threshold", type=float, default=None)
    p.add_argument("--memory_budget_tokens", type=int, default=None)
    p.add_argument("--q_utility_path", type=str, default=None, help="Path to counterfactual q_update.json for evidence-guided retrieval filtering.")
    p.add_argument("--q_private_threshold", type=float, default=None, help="Reject role-memory slots with q_private below this value.")
    p.add_argument("--q_social_threshold", type=float, default=None, help="Reject memories with q_social below this value.")
    p.add_argument("--split_file", type=str, default=None)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument(
        "--bcb_repo",
        type=str,
        default=str(project_root / "3rdparty" / "bigcodebench-main"),
    )
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--snapshot_path", type=str, default=None)
    # 在第132行后面加
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--retrieve_k", type=int, default=None)
    p.add_argument("--eval_timeout", type=float, default=60.0)
    p.add_argument("--untrusted_hard_timeout", type=float, default=120.0)
    p.add_argument(
        "--disable_social_critic",
        action="store_true",
        help="Disable LLM-MCA social credit logging for the social runner.",
    )
    p.add_argument("--critic_model", type=str, default=None)
    p.add_argument("--critic_max_tokens", type=int, default=4096)
    p.add_argument("--critic_temperature", type=float, default=0.0)
    p.add_argument("--critic_max_retries", type=int, default=1)
    p.add_argument(
        "--disable_role_retrieval",
        action="store_true",
        help="Use the original shared BCB retrieval context instead of per-role retrieval.",
    )
    p.add_argument(
        "--disable_repair_loop",
        action="store_true",
        help="Disable the Reviewer -> Coder Repair step and use the previous reviewer-final-code path.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(project_root, "social_bcb")
    logger = logging.getLogger(__name__)

    cfg = MempConfig.from_yaml(args.config)

    if args.split_file is None:
        default_split = DEFAULT_SPLIT_FILES.get(args.subset)
        if default_split is not None and default_split.exists():
            args.split_file = str(default_split)

    out_root = resolve_output_root(
        cli_output_dir=args.output_dir,
        config_output_dir=cfg.experiment.output_dir,
        repo_root=project_root,
    )
    if args.output_dir is None and out_root.is_absolute():
        logger.info("Resolved S-MemRL output root: %s", out_root)
    out_dir = out_root / "bigcodebench_eval" / f"{args.split}_{args.subset}" / "social_memory"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = (
        f"{time.strftime('%Y%m%d_%H%M%S')}_{cfg.llm.model.replace('/', '_')}"
        f"_social-rl-{'on' if cfg.experiment.enable_value_driven else 'off'}"
    )
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    runtime_root = resolve_runtime_root(run_dir)

    runtime_root.mkdir(parents=True, exist_ok=True)
    snapshot_path = None
    if args.snapshot_path:
        snapshot_path = Path(args.snapshot_path).expanduser().resolve()
        if not snapshot_path.exists():
            raise FileNotFoundError(f"snapshot_path not found: {snapshot_path}")

    token_log_dir = str((project_root / "logs" / "social_bcb").resolve())
    llm = OpenAILLM(
        api_key=cfg.llm.api_key,
        base_url=cfg.llm.base_url,
        model=cfg.llm.model,
        default_temperature=(
            args.temperature if args.temperature is not None else cfg.llm.temperature
        ),
        default_max_tokens=(
            args.max_tokens if args.max_tokens is not None else cfg.llm.max_tokens
        ),
        token_log_dir=token_log_dir,
    )
    embedder = OpenAIEmbedder(
        api_key=cfg.embedding.api_key,
        base_url=os.environ.get("S_MEMRL_EMBEDDING_BASE_URL", cfg.embedding.base_url),
        model=cfg.embedding.model,
        max_text_len=getattr(cfg.embedding, "max_text_len", 8196),
    )

    temp_dir = tempfile.mkdtemp(prefix="smemrl_bcb_run_")
    user_id = f"social_bcb_{os.getpid()}"
    mos_config = {
        "chat_model": {
            "backend": "openai",
            "config": {
                "model_name_or_path": cfg.llm.model,
                "api_key": cfg.llm.api_key,
                "api_base": cfg.llm.base_url,
            },
        },
        "mem_reader": {
            "backend": "simple_struct",
            "config": {
                "llm": {
                    "backend": "openai",
                    "config": {
                        "model_name_or_path": cfg.llm.model,
                        "api_key": cfg.llm.api_key,
                        "api_base": cfg.llm.base_url,
                    },
                },
                "embedder": {
                    "backend": "universal_api",
                    "config": {
                        "provider": cfg.embedding.provider,
                        "model_name_or_path": cfg.embedding.model,
                        "api_key": cfg.embedding.api_key,
                        "base_url": cfg.embedding.base_url,
                    },
                },
                "chunker": {"backend": "sentence", "config": {"chunk_size": 500}},
            },
        },
        "user_manager": {
            "backend": "sqlite",
            "config": {"db_path": os.path.join(temp_dir, "users.db")},
        },
        "top_k": int(
            args.retrieve_k if args.retrieve_k is not None else cfg.memory.k_retrieve
        ),
    }

    mos_config_path = os.path.join(temp_dir, "mos_config.json")
    with open(mos_config_path, "w", encoding="utf-8") as f:
        _json.dump(mos_config, f)

    memsvc = MemoryService(
        mos_config_path=mos_config_path,
        llm_provider=llm,
        embedding_provider=embedder,
        strategy_config=StrategyConfiguration(
            BuildStrategy(cfg.memory.build_strategy),
            RetrieveStrategy(cfg.memory.retrieve_strategy),
            UpdateStrategy(cfg.memory.update_strategy),
        ),
        user_id=user_id,
        num_workers=cfg.experiment.batch_size,
        max_keywords=cfg.memory.max_keywords,
        add_similarity_threshold=getattr(cfg.memory, "add_similarity_threshold", 0.9),
        enable_value_driven=cfg.experiment.enable_value_driven,
        rl_config=cfg.rl_config,
        db_max_concurrency=4,
        sim_norm_mean=getattr(cfg.memory, "sim_norm_mean", 0.1856827586889267),
        sim_norm_std=getattr(cfg.memory, "sim_norm_std", 0.09407906234264374),
        mem_cube_root=str(runtime_root / "mem_cubes"),
        memos_base_path=str(runtime_root / "memos_home"),
        dedup_by_task_id=True,
    )
    if snapshot_path is not None:
        memsvc.load_checkpoint_snapshot(str(snapshot_path))
        print(f"Loaded snapshot from {snapshot_path}")

    sel = BCBSelection(
        subset=args.subset,
        split=args.split,
        train_ratio=float(args.train_ratio),
        seed=int(args.seed),
        split_file=args.split_file,
        data_path=args.data_path,
    )

    runner = SocialBCBRunner(
        root=project_root,
        selection=sel,
        llm=llm,
        memory_service=memsvc,
        output_dir=str(run_dir),
        model_name=cfg.llm.model,
        num_epochs=int(args.epochs),
        run_validation=bool(getattr(cfg.experiment, "bcb_run_validation", False)),
        temperature=(
            args.temperature if args.temperature is not None else cfg.llm.temperature
        ),
        max_tokens=(
            args.max_tokens if args.max_tokens is not None else (cfg.llm.max_tokens or 1280)
        ),
        retrieve_k=(args.retrieve_k if args.retrieve_k is not None else cfg.memory.k_retrieve),
        retrieve_threshold=args.retrieve_threshold,
        memory_budget_tokens=(
            int(args.memory_budget_tokens)
            if args.memory_budget_tokens is not None
            else cfg.memory.memory_budget_tokens
        ),
        bcb_repo=args.bcb_repo,
        untrusted_hard_timeout_s=float(args.untrusted_hard_timeout),
        eval_timeout_s=float(args.eval_timeout),
        enable_social_critic=not bool(args.disable_social_critic),
        critic_model=args.critic_model or cfg.llm.model,
        critic_temperature=args.critic_temperature,
        critic_max_tokens=int(args.critic_max_tokens),
        critic_max_retries=int(args.critic_max_retries),
        enable_role_retrieval=not bool(args.disable_role_retrieval),
        enable_repair_loop=not bool(args.disable_repair_loop),
        q_utility_path=args.q_utility_path,
        q_private_threshold=args.q_private_threshold,
        q_social_threshold=args.q_social_threshold,
    )

    logger.info("S-MemRL BCB run_dir: %s", run_dir)
    runner.run()


if __name__ == "__main__":
    main()

