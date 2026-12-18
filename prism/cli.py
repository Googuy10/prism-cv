"""Command-line entry point for Prism (``prism <command>``)."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np


def command_verify(args: argparse.Namespace) -> int:
    """Prove that exported weights reproduce PyTorch logits in the C++ engine."""
    import torch

    from . import _C
    from .engine import NativeTinyEngine, export_tinynet
    from .models import TinyNet

    torch.manual_seed(args.seed)
    model = TinyNet().eval()
    with tempfile.TemporaryDirectory() as directory:
        weight_path = Path(directory) / "tinynet.prism"
        count = export_tinynet(model, weight_path)
        engine = NativeTinyEngine(weight_path)
        sample = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            expected = model(sample).numpy()[0]
    actual = engine.predict_chw(sample[0].numpy())
    difference = float(np.max(np.abs(expected - actual)))

    print(f"exported tensors : {count}")
    print(f"native backend   : {_C.simd_backend()}")
    print(f"max |logit diff| : {difference:.3e}")
    print(f"status           : {'PASS' if difference < 1e-4 else 'FAIL'}")
    return 0 if difference < 1e-4 else 1


def command_describe(args: argparse.Namespace) -> int:
    from . import _C

    print(_C.describe_weights(args.weights))
    return 0


def command_export(args: argparse.Namespace) -> int:
    import torch

    from .engine import export_tinynet
    from .models import TinyNet

    model = TinyNet()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state))
    count = export_tinynet(model, args.output)
    print(f"exported {count} tensors to {args.output}")
    return 0


def command_predict(args: argparse.Namespace) -> int:
    from .engine import NativeTinyEngine

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("OpenCV is required for image inference") from exc

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"cannot read image: {args.image}")
    logits = NativeTinyEngine(args.weights).predict_image(image)
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    for index in np.argsort(probabilities)[::-1][: args.top]:
        print(f"class {int(index):2d}  {probabilities[index]:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prism",
        description="Prism: anchor-free detection with a from-scratch C++ core",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser(
        "verify", help="check PyTorch logits against the native C++ engine"
    )
    verify.add_argument("--seed", type=int, default=0)
    verify.set_defaults(handler=command_verify)

    describe = subparsers.add_parser("describe", help="inspect a .prism weight file")
    describe.add_argument("weights")
    describe.set_defaults(handler=command_describe)

    export = subparsers.add_parser("export", help="export a TinyNet checkpoint")
    export.add_argument("output")
    export.add_argument("--checkpoint", default=None)
    export.set_defaults(handler=command_export)

    predict = subparsers.add_parser("predict", help="classify an image natively")
    predict.add_argument("weights")
    predict.add_argument("image")
    predict.add_argument("--top", type=int, default=3)
    predict.set_defaults(handler=command_predict)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.handler(args))


if __name__ == "__main__":
    main()
