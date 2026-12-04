"""Single entry point for the benchmark and subsequent research studies."""
import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aptamer-Molecule Augmentation Benchmark Runner")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "5", "6", "all"],
        help="Benchmark experiment number. 'all' runs experiments 1-6.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Single seed; v2 defaults to seeds 42,43,44.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Repeated augmentation/training seeds for Exp1-6.")
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parent / "data" / "AptaBench_dataset.csv"))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results_v2"))
    parser.add_argument("--protocols", nargs="+", choices=["Stratified", "Aptamer-Disjoint", "Molecule-Disjoint"],
                        default=["Stratified", "Aptamer-Disjoint", "Molecule-Disjoint"])
    parser.add_argument("--models", nargs="+", choices=["LightGBM", "TwoTowerMLP", "CNNDualEncoder", "CrossAttention"],
                        default=["LightGBM", "TwoTowerMLP", "CNNDualEncoder", "CrossAttention"])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--seq-threshold", type=float, default=0.8)
    parser.add_argument("--mol-threshold", type=float, default=0.8)
    parser.add_argument("--max-length", type=int, default=216)
    parser.add_argument("--lgbm-estimators", type=int, default=200)
    parser.add_argument("--nn-updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--audit-only", action="store_true", help="Audit data and export v2 splits without training.")
    parser.add_argument("--smoke", action="store_true", help="Small engineering check; NOT scientific benchmark results.")
    return parser


def main(argv=None):
    study_parser = argparse.ArgumentParser(add_help=False)
    study_parser.add_argument("--study", choices=["benchmark","shift","split-audit","novelty","directed","aptabench-reproduction"], default="benchmark")
    study, remaining = study_parser.parse_known_args(argv)
    if study.study != "benchmark":
        import importlib
        modules = {"shift":"experiments.shift.runner", "split-audit":"experiments.splits",
                   "novelty":"experiments.novelty.run", "directed":"experiments.directed.runner",
                   "aptabench-reproduction":"experiments.aptabench_reproduction"}
        module = importlib.import_module(modules[study.study])
        module.main(remaining)
        return
    parser = build_parser()
    parser.epilog = "Additional studies: --study shift | split-audit | novelty | directed | aptabench-reproduction (each accepts --help)."
    args = parser.parse_args(remaining)

    if args.seed is not None and args.seeds is not None:
        parser.error("Use --seed or --seeds, not both.")

    if args.exp in {"1", "2", "3", "4", "5", "6", "all"}:
        from src.benchmark import run_benchmark
        run_benchmark(args)
        return



if __name__ == "__main__":
    main()
