"""Command line interface, installed as ``fusion-vfi``."""

import argparse
from collections.abc import Callable
from pathlib import Path

from fusion_vfi import frames
from fusion_vfi.device import resolve_device
from fusion_vfi.pipeline import FUSION_VARIANTS, FusionInterpolator


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error


def _image(args: argparse.Namespace) -> None:
    first, second = frames.read_image(args.first), frames.read_image(args.second)
    if first.shape != second.shape:
        raise ValueError("Both frames need to have the same size.")
    if args.crop:
        first, second = (frames.center_crop(x, args.crop) for x in (first, second))
    result = _model(args).interpolate(first, second, with_baseline=args.all)
    output = Path(args.output)
    frames.write_image(output, result.fusion)
    if result.baseline is not None:
        images = {"adacof": result.adacof, "phase": result.phase, "baseline": result.baseline}
        maps = ("artifacts", "blur", "flow")
        images |= {f"uncertainty_{n}": result.uncertainty[:, i, None] for i, n in enumerate(maps)}
        for name, image in images.items():
            frames.write_image(output.with_stem(f"{output.stem}_{name}"), image)
    print(f"Wrote {output}")


def _video(args: argparse.Namespace) -> None:
    from fusion_vfi.video import interpolate_video

    count = interpolate_video(
        _model(args), args.source, args.output, args.factor, args.slow_motion, args.max_frames
    )
    print(f"Wrote {count} frames to {args.output}")


def _evaluate(args: argparse.Namespace) -> None:
    from fusion_vfi.evaluate import evaluate, sequence_triplets, summarize, vimeo_triplets

    datasets = {Path(s).stem: sequence_triplets(s, args.max_num) for s in args.sources}
    if args.vimeo:
        datasets["vimeo90k"] = vimeo_triplets(args.vimeo, args.max_num)
    if not datasets:
        raise ValueError("Nothing to evaluate, pass videos, image folders or --vimeo.")
    rows = evaluate(
        _model(args), datasets, args.output, args.crop, args.lpips, not args.no_comparisons
    )
    for (dataset, method), metrics in summarize(rows).items():
        values = "  ".join(f"{name} {value:8.4f}" for name, value in metrics.items())
        print(f"{dataset:20s} {method:10s} {values}")
    print(f"Wrote results to {args.output}")


def _train(args: argparse.Namespace) -> None:
    from fusion_vfi.training import (
        FusionNetTask,
        PhaseNetTask,
        TrainingOptions,
        seed_everything,
        train,
    )

    seed_everything(args.seed)
    device = resolve_device(args.device)
    task: PhaseNetTask | FusionNetTask
    if args.network == "phase":
        task = PhaseNetTask(device, args.load, args.levels, args.levels_every)
    else:
        task = FusionNetTask(device, args.load, args.variant)
    options = TrainingOptions(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr or {"phase": 1e-3, "fusion": 1e-4}[args.network],
        weight_decay=args.weight_decay,
        crop=args.crop,
        workers=args.workers,
        log_every=args.log_every,
        max_steps=args.max_steps,
    )
    train(task, args.data, args.output or f"output_{args.network}", device, options)


def _model(args: argparse.Namespace) -> FusionInterpolator:
    return FusionInterpolator(args.device, args.variant, args.weights)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fusion-vfi", description="Video frame interpolation by fusing AdaCoF and PhaseNet."
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    device.add_argument(
        "--variant", choices=FUSION_VARIANTS, default="default", help="version of FusionNet"
    )
    model = argparse.ArgumentParser(add_help=False, parents=[device])
    model.add_argument("--weights", help="own FusionNet weights, matching --variant")

    def command(
        name: str,
        run: Callable[[argparse.Namespace], None],
        parent: argparse.ArgumentParser,
        text: str,
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(
            name, parents=[parent], help=text, description=text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )  # fmt: skip
        sub.set_defaults(run=run)
        return sub

    sub = command("image", _image, model, "interpolate the frame between two images")
    sub.add_argument("first")
    sub.add_argument("second")
    sub.add_argument("-o", "--output", default="output.png")
    sub.add_argument("--crop", type=int, help="only use the center of this size")
    sub.add_argument("--all", action="store_true", help="also save intermediate results")

    sub = command("video", _video, model, "raise the frame rate of a video (drops the audio)")
    sub.add_argument("source", help="video file or folder of images")
    sub.add_argument("output", help=".mp4 file, or a folder for PNG images")
    sub.add_argument("--factor", type=int, default=2, help="power of two")
    sub.add_argument("--slow-motion", action="store_true", help="keep the frame rate")
    sub.add_argument("--max-frames", type=int, help="only use the first frames")

    sub = command("evaluate", _evaluate, model, "measure quality against real frames")
    sub.add_argument("sources", nargs="*", help="video files or folders of images")
    sub.add_argument("--vimeo", help="folder of the Vimeo90k test set (vimeo_interp_test)")
    sub.add_argument("-o", "--output", default="output_evaluation")
    sub.add_argument("--max-num", type=int, default=10, help="triplets per source, 0 for all")
    sub.add_argument("--crop", type=int, default=512, help="center crop, 0 for full frames")
    sub.add_argument("--lpips", action="store_true", help="add LPIPS, downloads VGG weights")
    sub.add_argument("--no-comparisons", action="store_true", help="skip comparison images")

    sub = command("train", _train, device, "train PhaseNet or FusionNet")
    sub.add_argument("network", choices=("phase", "fusion"))
    sub.add_argument("--data", default="datasets/vimeo/vimeo_triplet")
    sub.add_argument("-o", "--output", help="default: output_<network>")
    sub.add_argument("--load", help="continue from these weights")
    sub.add_argument("--epochs", type=int, default=1)
    sub.add_argument("--batch-size", type=int, default=8)
    sub.add_argument("--lr", type=float, help="default: 1e-3 for phase, 1e-4 for fusion")
    sub.add_argument("--weight-decay", type=float, default=0.0)
    sub.add_argument("--crop", type=int, default=256)
    sub.add_argument("--levels", type=int, default=10, help="phase: pyramid levels to start with")
    sub.add_argument("--levels-every", type=int, default=500, help="phase: steps per extra level")
    sub.add_argument("--workers", type=int, default=4)
    sub.add_argument("--log-every", type=int, default=100)
    sub.add_argument("--max-steps", type=int)
    sub.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    main()
