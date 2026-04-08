#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import importlib.util
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import torch


def load_module(train_gpt_path: Path):
    spec = importlib.util.spec_from_file_location("packed_record_train_gpt", train_gpt_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module from {train_gpt_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["packed_record_train_gpt"] = module
    spec.loader.exec_module(module)
    return module


def configure_torch(device: torch.device) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    from torch.backends.cuda import enable_cudnn_sdp, enable_flash_sdp, enable_math_sdp, enable_mem_efficient_sdp

    enable_cudnn_sdp(False)
    enable_flash_sdp(True)
    enable_mem_efficient_sdp(False)
    enable_math_sdp(False)
    torch._dynamo.config.optimize_ddp = False


def make_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str, console: bool = True) -> None:
        if console:
            print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            print(msg, file=f)

    return log


def build_hparams(mod, data_dir: Path, run_id: str, model_path: Path, artifact_path: Path, log_path: Path, device: torch.device):
    h = mod.Hyperparameters()
    h.data_dir = str(data_dir)
    h.datasets_dir = os.path.join(h.data_dir, "datasets", f"fineweb10B_sp{h.vocab_size}")
    h.train_files = os.path.join(h.datasets_dir, "fineweb_train_*.bin")
    h.val_files = os.path.join(h.datasets_dir, "fineweb_val_*.bin")
    h.tokenizer_path = os.path.join(h.data_dir, "tokenizers", f"fineweb_{h.vocab_size}_bpe.model")
    h.run_id = run_id
    h.logfile = str(log_path)
    h.model_path = str(model_path)
    h.quantized_model_path = str(artifact_path)
    h.rank = 0
    h.world_size = 1
    h.local_rank = device.index or 0
    h.distributed = False
    h.is_main_process = True
    h.grad_accum_steps = 8
    return h


def build_model(mod, h, device: torch.device, template_path: Path):
    state_dict = torch.load(template_path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise TypeError(f"expected a state dict at {template_path}, got {type(state_dict)}")
    model = mod.GPT(h).to(device).bfloat16()
    mod.restore_fp32_params(model)
    model.load_state_dict(state_dict, strict=True)
    if getattr(h, "num_loops", 0) > 0:
        model.looping_active = True
    return model


def log_quantized_categories(meta: dict[str, object], log) -> None:
    categories: dict[str, set[str]] = collections.defaultdict(set)
    for name, cat in meta.items():
        short = re.sub(r"\.\d+$", "", re.sub(r"blocks\.\d+", "blocks", name))
        categories[str(cat)].add(short)
    log("Quantized weights:")
    for cat in sorted(categories):
        log(f"  {cat}: {', '.join(sorted(categories[cat]))}")


def gptq_quantize_weight_device_aware(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    clip_sigmas: float,
    clip_range: int,
    block_size: int = 128,
):
    w_orig = weight.float().clone()
    rows, cols = w_orig.shape
    device = w_orig.device
    h_mat = hessian.float().clone().to(device=device)
    dead = torch.diag(h_mat) == 0
    h_mat[dead, dead] = 1
    damp = 0.01 * h_mat.diag().mean()
    h_mat.diagonal().add_(damp)
    perm = torch.argsort(h_mat.diag(), descending=True)
    invperm = torch.argsort(perm)
    w_perm = w_orig[:, perm].clone()
    w_perm[:, dead[perm]] = 0
    h_mat = h_mat[perm][:, perm]
    h_inv = torch.cholesky_inverse(torch.linalg.cholesky(h_mat))
    h_inv = torch.linalg.cholesky(h_inv, upper=True)
    row_std = w_orig.std(dim=1)
    scale = (clip_sigmas * row_std / clip_range).clamp_min(1e-10).to(torch.float16)
    scale_f = scale.float()
    q_out = torch.zeros(rows, cols, dtype=torch.int8, device=device)
    w_work = w_perm.clone()
    for i1 in range(0, cols, block_size):
        i2 = min(i1 + block_size, cols)
        w_block = w_work[:, i1:i2].clone()
        h_inv_block = h_inv[i1:i2, i1:i2]
        err_block = torch.zeros(rows, i2 - i1, dtype=torch.float32, device=device)
        for j in range(i2 - i1):
            w_col = w_block[:, j]
            d = h_inv_block[j, j]
            q_col = torch.clamp(torch.round(w_col / scale_f), -clip_range, clip_range)
            q_out[:, i1 + j] = q_col.to(torch.int8)
            err = (w_col - q_col.float() * scale_f) / d
            err_block[:, j] = err
            w_block[:, j:] -= err.unsqueeze(1) * h_inv_block[j, j:].unsqueeze(0)
        if i2 < cols:
            w_work[:, i2:] -= err_block @ h_inv[i1:i2, i2:]
    return q_out[:, invperm], scale


def serialize_with_gpu_gptq(mod, h, base_model, code: str, device: torch.device, log):
    code_bytes = len(code.encode("utf-8"))
    if h.is_main_process:
        torch.save(base_model.state_dict(), h.model_path)
        model_bytes = os.path.getsize(h.model_path)
        log(f"Serialized model: {model_bytes} bytes")
        log(f"Code size: {code_bytes} bytes")

    sd_state = {name: tensor.detach().contiguous() for name, tensor in base_model.state_dict().items()}
    log("GPTQ:collecting Hessians from calibration data...")
    t0 = time.perf_counter()
    calib_loader = mod.ShuffledSequenceLoader(h, device)
    hessians = mod.collect_hessians(
        base_model,
        calib_loader,
        h,
        device,
        n_calibration_batches=h.gptq_calibration_batches,
    )
    log(f"GPTQ:collected {len(hessians)} Hessians in {time.perf_counter() - t0:.1f}s")

    result: dict[str, torch.Tensor] = {}
    meta: dict[str, object] = {}
    quant_targets = 0
    quant_done = 0
    for name, tensor in sd_state.items():
        t = tensor.detach()
        if t.is_floating_point() and t.numel() > 65536:
            quant_targets += 1
    log(f"GPTQ:quantizing targets={quant_targets}")

    for name, tensor in sd_state.items():
        t = tensor.detach()
        if not t.is_floating_point() or t.numel() <= 65536:
            t_cpu = t.cpu().contiguous()
            result[name] = t_cpu.to(torch.float16) if t_cpu.is_floating_point() else t_cpu
            meta[name] = "passthrough (float16)"
            continue

        clip_sigmas = h.embed_clip_sigmas if "tok_emb" in name else h.matrix_clip_sigmas
        bits = h.embed_bits if "tok_emb" in name else h.matrix_bits
        clip_range = 2 ** (bits - 1) - 1
        t_name_start = time.perf_counter()
        log(
            f"GPTQ:quantize:start {quant_done + 1}/{quant_targets} name={name} "
            f"shape={tuple(t.shape)} bits={bits} clip_sigmas={clip_sigmas}"
        )
        weight = t.to(device=device, dtype=torch.float32, non_blocking=True)
        hessian = hessians[name].to(device=device, dtype=torch.float32, non_blocking=True)
        q, s = gptq_quantize_weight_device_aware(
            weight,
            hessian,
            clip_sigmas=clip_sigmas,
            clip_range=clip_range,
        )
        torch.cuda.synchronize(device)
        result[name + ".q"] = q.cpu()
        result[name + ".scale"] = s.cpu()
        meta[name] = f"gptq (int{bits})"
        quant_done += 1
        log(
            f"GPTQ:quantize:done {quant_done}/{quant_targets} name={name} "
            f"elapsed={time.perf_counter() - t_name_start:.1f}s"
        )
        del weight, hessian, q, s
        torch.cuda.empty_cache()

    log_quantized_categories(meta, log)
    log(f"compress:start codec={h.compressor}")
    t_compress = time.perf_counter()
    quant_buf = io.BytesIO()
    torch.save({"w": result, "m": meta}, quant_buf)
    quant_raw = quant_buf.getvalue()
    log(f"compress:raw_bytes={len(quant_raw)}")
    quant_blob = mod._compress(quant_raw, h.compressor)
    quant_file_bytes = len(quant_blob)
    bytes_total = quant_file_bytes + code_bytes
    log(f"compress:done elapsed={time.perf_counter() - t_compress:.1f}s blob_bytes={quant_file_bytes}")
    if h.is_main_process:
        with open(h.quantized_model_path, "wb") as f:
            f.write(quant_blob)
        log(f"Serialized model quantized+{h.compressor}: {quant_file_bytes} bytes")
        log(f"Total submission size quantized+{h.compressor}: {bytes_total} bytes")
    return bytes_total, quant_file_bytes


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Finish quantization and exact eval for a packed upstream record from a saved final_model.pt checkpoint."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--train-gpt-path", type=Path)
    parser.add_argument("--template-path", type=Path)
    parser.add_argument("--artifact-path", type=Path)
    parser.add_argument("--log-path", type=Path)
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data")
    parser.add_argument("--run-id", type=str, default="resume_postprocess")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-serialize", action="store_true")
    parser.add_argument("--only-legal-ttt", action="store_true")
    parser.add_argument("--ttt-enabled", type=int, choices=(0, 1))
    parser.add_argument("--ttt-lr", type=float)
    parser.add_argument("--ttt-epochs", type=int)
    parser.add_argument("--ttt-chunk-tokens", type=int)
    parser.add_argument("--ttt-freeze-blocks", type=int)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    train_gpt_path = (args.train_gpt_path or run_dir / "train_gpt.py").resolve()
    template_path = (args.template_path or run_dir / "final_model.pt").resolve()
    artifact_path = (args.artifact_path or run_dir / "final_model.int6.ptz").resolve()
    log_path = (args.log_path or run_dir / "logs" / f"{args.run_id}.txt").resolve()
    data_dir = args.data_dir.resolve()
    device = torch.device(args.device)

    if not run_dir.is_dir():
        raise FileNotFoundError(f"run dir not found: {run_dir}")
    if not train_gpt_path.is_file():
        raise FileNotFoundError(f"train_gpt.py not found: {train_gpt_path}")
    if not template_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {template_path}")

    log = make_logger(log_path)
    os.chdir(run_dir)
    configure_torch(device)

    mod = load_module(train_gpt_path)
    mod.log = log
    h = build_hparams(mod, data_dir, args.run_id, template_path, artifact_path, log_path, device)
    if args.ttt_enabled is not None:
        h.ttt_enabled = bool(args.ttt_enabled)
    if args.only_legal_ttt:
        h.ttt_enabled = True
    if args.ttt_lr is not None:
        h.ttt_lr = args.ttt_lr
    if args.ttt_epochs is not None:
        h.ttt_epochs = args.ttt_epochs
    if args.ttt_chunk_tokens is not None:
        h.ttt_chunk_tokens = args.ttt_chunk_tokens
    if args.ttt_freeze_blocks is not None:
        h.ttt_freeze_blocks = args.ttt_freeze_blocks

    if not Path(h.datasets_dir).is_dir():
        raise FileNotFoundError(f"dataset dir not found: {h.datasets_dir}")
    if not Path(h.tokenizer_path).is_file():
        raise FileNotFoundError(f"tokenizer not found: {h.tokenizer_path}")
    if args.skip_serialize and not artifact_path.is_file():
        raise FileNotFoundError(f"artifact not found for --skip-serialize: {artifact_path}")

    log("resume_postprocess:start")
    log(f"resume_postprocess:run_dir={run_dir}")
    log(f"resume_postprocess:train_gpt_path={train_gpt_path}")
    log(f"resume_postprocess:template_path={template_path}")
    log(f"resume_postprocess:artifact_path={artifact_path}")
    log(f"resume_postprocess:data_dir={data_dir}")
    log(f"resume_postprocess:device={device}")
    log(f"resume_postprocess:torch={torch.__version__}")
    log(
        json.dumps(
            {
                "compressor": getattr(h, "compressor", None),
                "eval_stride": getattr(h, "eval_stride", None),
                "matrix_bits": getattr(h, "matrix_bits", None),
                "embed_bits": getattr(h, "embed_bits", None),
                "only_legal_ttt": args.only_legal_ttt,
                "ttt_enabled": getattr(h, "ttt_enabled", None),
                "ttt_lr": getattr(h, "ttt_lr", None),
                "ttt_epochs": getattr(h, "ttt_epochs", None),
                "ttt_chunk_tokens": getattr(h, "ttt_chunk_tokens", None),
            },
            sort_keys=True,
        )
    )

    val_data = mod.ValidationData(h, device)
    torch.cuda.reset_peak_memory_stats(device)

    pre_loss = None
    pre_bpb = None
    bytes_total = None
    artifact_bytes = artifact_path.stat().st_size if artifact_path.is_file() else None
    if not args.skip_serialize:
        base_model = build_model(mod, h, device, template_path)
        torch._dynamo.reset()
        compiled_model = torch.compile(base_model, dynamic=False, fullgraph=True)
        pre_loss, pre_bpb = mod.timed_eval("pre-quantization post-ema", mod.eval_val, h, device, val_data, compiled_model)

        code = train_gpt_path.read_text(encoding="utf-8")
        bytes_total, artifact_bytes = serialize_with_gpu_gptq(mod, h, base_model, code, device, log)
        log(f"resume_postprocess:artifact_bytes={artifact_bytes}")
        log(f"resume_postprocess:bytes_total={bytes_total}")

        del compiled_model, base_model
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    sliding_loss = None
    sliding_bpb = None
    quant_loss = None
    quant_bpb = None
    compiled_eval_model = None
    eval_model = None
    if not args.only_legal_ttt:
        eval_model = mod.deserialize(h, device)
        if getattr(h, "num_loops", 0) > 0:
            eval_model.looping_active = True
        compiled_eval_model = torch.compile(eval_model, dynamic=False, fullgraph=True)
        quant_loss, quant_bpb = mod.timed_eval("quantized", mod.eval_val, h, device, val_data, compiled_eval_model)

        if getattr(h, "sliding_window_enabled", False):
            sliding_loss, sliding_bpb = mod.timed_eval("quantized_sliding_window", mod.eval_val_sliding, h, device, val_data, eval_model)

    legal_ttt_loss = None
    legal_ttt_bpb = None
    if getattr(h, "ttt_enabled", False):
        if compiled_eval_model is not None:
            del compiled_eval_model, eval_model
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        ttt_model = mod.deserialize(h, device)
        if getattr(h, "num_loops", 0) > 0:
            ttt_model.looping_active = True
        legal_ttt_loss, legal_ttt_bpb = mod.timed_eval(
            "legal_ttt_exact",
            mod.eval_val_sliding_ttt,
            h,
            ttt_model,
            h.rank,
            h.world_size,
            device,
            val_data,
            stride=h.eval_stride,
        )
        del ttt_model

    summary = {
        "artifact_bytes": artifact_bytes,
        "bytes_total": bytes_total,
        "under_16mb": artifact_bytes is not None and bytes_total is not None and bytes_total <= 16_000_000,
        "pre_quant_bpb": pre_bpb,
        "pre_quant_loss": pre_loss,
        "quantized_bpb": quant_bpb,
        "quantized_loss": quant_loss,
        "quantized_sliding_bpb": sliding_bpb,
        "quantized_sliding_loss": sliding_loss,
        "legal_ttt_bpb": legal_ttt_bpb,
        "legal_ttt_loss": legal_ttt_loss,
        "peak_memory_allocated_mib": torch.cuda.max_memory_allocated(device) // 1024 // 1024,
        "peak_memory_reserved_mib": torch.cuda.max_memory_reserved(device) // 1024 // 1024,
    }
    log("resume_postprocess:summary " + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
