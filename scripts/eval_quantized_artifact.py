#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a quantized artifact with a candidate train_gpt.py")
    parser.add_argument("--code", type=Path, required=True, help="Path to candidate train_gpt.py")
    parser.add_argument("--artifact", type=Path, required=True, help="Path to final_model.int6.ptz")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory")
    parser.add_argument("--run-id", default="artifact_eval", help="Run id injected into the candidate env")
    parser.add_argument("--label-prefix", default="artifact", help="Prefix for eval labels")
    parser.add_argument(
        "--val-prefix-tokens",
        type=int,
        default=0,
        help="If > 0, truncate validation tokens to this many scored tokens for a faster smoke",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra environment override passed into Hyperparameters before import",
    )
    return parser.parse_args()


def apply_env(args: argparse.Namespace) -> None:
    os.environ["DATA_DIR"] = str(args.data_dir.resolve())
    os.environ["RUN_ID"] = args.run_id
    for item in args.env:
        if "=" not in item:
            raise ValueError(f"expected KEY=VALUE override, got {item!r}")
        key, value = item.split("=", 1)
        os.environ[key] = value


def load_candidate_module(code_path: Path):
    module_name = f"artifact_eval_{code_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, code_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to import candidate module from {code_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = parse_args()
    apply_env(args)
    module = load_candidate_module(args.code.resolve())
    if not module.torch.cuda.is_available():
        raise RuntimeError("CUDA is required for artifact evaluation")
    device = module.torch.device("cuda", 0)
    h = module.Hyperparameters()
    h.quantized_model_path = str(args.artifact.resolve())
    h.logfile = None
    module.set_logging_hparams(h)

    val_data = module.ValidationData(h, device)
    if args.val_prefix_tokens > 0:
        val_data.val_tokens = val_data.val_tokens[: args.val_prefix_tokens + 1].contiguous()
        module.log(f"artifact_eval:truncated_val_tokens={val_data.val_tokens.numel()-1}")

    eval_model = module.deserialize(h, device)
    if h.num_loops > 0:
        eval_model.looping_active = True
    compiled_model = module.torch.compile(eval_model, dynamic=False, fullgraph=True)
    module.timed_eval(f"{args.label_prefix}_quantized", module.eval_val, h, device, val_data, compiled_model)
    if h.sliding_window_enabled:
        module.timed_eval(f"{args.label_prefix}_quantized_sliding_window", module.eval_val_sliding, h, device, val_data, eval_model)

    del compiled_model, eval_model
    module.torch._dynamo.reset()
    module.torch.cuda.empty_cache()

    if h.ttt_enabled:
        ttt_model = module.deserialize(h, device)
        if h.num_loops > 0:
            ttt_model.looping_active = True
        label = f"{args.label_prefix}_{'legal_ttt_ngram_exact' if h.ngram_ttt_enabled else 'legal_ttt_exact'}"
        module.timed_eval(label, module.eval_val_sliding_ttt, h, ttt_model, h.rank, h.world_size, device, val_data, stride=h.eval_stride)


if __name__ == "__main__":
    main()
