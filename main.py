"""CLI entry point for training, evaluating, and running the Fusion Transformer demo."""

import argparse
import csv
import logging
import math
import sys
from collections.abc import Sequence

from config import Config
from src.pipeline import Pipeline, TrainingSummary
from src.utils import setup_logger


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting --train, --evaluate, and --demo modes."""
    parser = argparse.ArgumentParser(
        description="Multimodal Fusion Transformer (FT-Transformer + Text Cross-Attention)"
    )
    parser.add_argument("--train", action="store_true", help="Train and save model checkpoint")
    parser.add_argument(
        "--evaluate", action="store_true", help="Load saved checkpoint and evaluate on test split"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run end-to-end training, evaluation, and sample predictions (default if no flag)",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Stop early when val macro-F1 has not improved for this many epochs (0 disables)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="AdamW learning rate")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/fusion_transformer.pt",
        help="Path to save/load model checkpoint",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--curves-csv",
        "--curves_csv",
        dest="curves_csv",
        default=None,
        help="With --train, write per-epoch training losses and validation metrics to a CSV for plotting.",
    )
    parser.add_argument(
        "--min-macro-f1",
        type=float,
        default=None,
        help=(
            "Exit non-zero when the run's macro F1 is below this threshold in "
            "[0, 1], so training/evaluation can gate a CI job."
        ),
    )
    return parser


def exit_code_for(metrics: dict, min_macro_f1: float | None) -> int:
    """Map reported metrics to a process exit code under a macro F1 gate.

    Returns 0 when no threshold is given or the run's macro F1 meets it, and 1
    when it falls below. The threshold must be a finite value in [0, 1];
    anything else raises ``ValueError`` so a typo cannot silently disable gating.
    """
    if min_macro_f1 is None:
        return 0
    if not math.isfinite(min_macro_f1) or not 0.0 <= min_macro_f1 <= 1.0:
        raise ValueError(f"min_macro_f1 must be a finite value in [0, 1]; got {min_macro_f1!r}")
    return 1 if metrics["macro_f1"] < min_macro_f1 else 0


CURVES_CSV_FIELDS = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
    "val_roc_auc",
)


def write_curves_csv(summary: TrainingSummary, path: str) -> None:
    """Write one row per epoch of training losses and validation metrics for plotting."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CURVES_CSV_FIELDS)
        for i, (train_loss, val_loss) in enumerate(
            zip(summary.train_losses, summary.val_losses, strict=False), start=1
        ):
            v = summary.val_history[i - 1] if i - 1 < len(summary.val_history) else {}
            writer.writerow(
                [
                    i,
                    train_loss,
                    val_loss,
                    v.get("accuracy"),
                    v.get("macro_f1"),
                    v.get("roc_auc"),
                ]
            )


def _export_curves(summary: TrainingSummary, path: str) -> str | None:
    try:
        write_curves_csv(summary, path)
    except OSError as exc:
        return f"error: cannot write training-curves CSV '{path}': {exc}"
    return None


logger = logging.getLogger("fusion_transformer")


def main(argv: Sequence[str] | None = None) -> int:
    """Execute requested train, evaluate, or demo workflow."""
    setup_logger()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.min_macro_f1 is not None and (
        not math.isfinite(args.min_macro_f1) or not 0.0 <= args.min_macro_f1 <= 1.0
    ):
        parser.error(f"--min-macro-f1 must be a finite value in [0, 1]; got {args.min_macro_f1!r}")
    if args.curves_csv and not args.train:
        parser.error("--curves-csv requires --train")
    try:
        config = Config(
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            checkpoint_path=args.checkpoint,
            seed=args.seed,
            patience=args.patience,
        )
    except ValueError as exc:
        parser.error(str(exc))
    pipeline = Pipeline(config)

    run_demo = args.demo or (not args.train and not args.evaluate)
    if run_demo:
        try:
            metrics = pipeline.demo()
        except OSError as exc:
            parser.error(str(exc))
        print(
            f"\nDemo Complete: accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, roc_auc={metrics['roc_auc']:.4f}"
        )
        return exit_code_for(metrics, args.min_macro_f1)

    if args.train:
        try:
            summary = pipeline.train()
        except OSError as exc:
            parser.error(str(exc))
        m = summary.test_metrics
        print(
            f"\nTraining Complete (checkpoint={summary.checkpoint_path}): "
            f"test_acc={m['accuracy']:.4f}, precision={m['precision']:.4f}, "
            f"recall={m['recall']:.4f}, macro_f1={m['macro_f1']:.4f}, roc_auc={m['roc_auc']:.4f}"
        )
        if args.curves_csv:
            error = _export_curves(summary, args.curves_csv)
            if error:
                print(error, file=sys.stderr)
                return 2

    if args.evaluate:
        try:
            m = pipeline.evaluate()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(
            f"\nEvaluation Complete: loss={m['loss']:.4f}, accuracy={m['accuracy']:.4f}, "
            f"precision={m['precision']:.4f}, recall={m['recall']:.4f}, "
            f"macro_f1={m['macro_f1']:.4f}, roc_auc={m['roc_auc']:.4f}"
        )

    return exit_code_for(m if args.evaluate else summary.test_metrics, args.min_macro_f1)


if __name__ == "__main__":
    raise SystemExit(main())
