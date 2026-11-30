"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Cached-state fitting of autonomous dynamics and separate forward readouts.
"""
import copy
import logging
import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .forward_prediction import make_stage1_loss3_targets

logger = logging.getLogger(__name__)


def forward_modules(model):
    stage = model.stage_1
    modules = (stage.A_fw, stage.decoder_fw, stage.C_fw)
    if any(module is None for module in modules):
        raise ValueError("Downstream fitting requires separate Cy_fw/Cz_fw")
    return modules


def reset_forward_modules(modules):
    """TF _Dense rule: U(-1/sqrt(fan_in), +1/sqrt(fan_in)), including bias.

    There is no Keras-style unit forget bias in the *downstream* TF reference.
    The last readout biases are subsequently replaced by training-target means.
    """
    with torch.no_grad():
        for module in modules:
            for child in module.modules():
                if isinstance(child, nn.Linear):
                    bound = 1 / math.sqrt(child.in_features)
                    nn.init.uniform_(child.weight, -bound, bound)
                    if child.bias is not None:
                        nn.init.uniform_(child.bias, -bound, bound)
                elif isinstance(child, nn.LayerNorm):
                    child.reset_parameters()


def prepare_cached_targets(states, y, z, yf, zf, steps, within=False, kinds=None):
    """Return TF-layout (h, c, target, mask), keeping all trials and horizons."""
    h = torch.as_tensor(states["h"], dtype=torch.float32).detach().cpu()
    c = (
        torch.as_tensor(states.get("c", torch.zeros_like(h)), dtype=torch.float32)
        .detach()
        .cpu()
    )
    y, z, yf, zf = [
        torch.as_tensor(v, dtype=torch.float32).detach().cpu() for v in (y, z, yf, zf)
    ]
    if h.ndim != 3 or c.shape != h.shape or any(v.ndim != 3 for v in (y, z, yf, zf)):
        raise ValueError("Expected trial-by-time-by-feature states and targets")
    if h.shape[:2] != y.shape[:2] or y.shape[:2] != z.shape[:2]:
        raise ValueError("Observed targets and forward states must align")
    if (
        yf.shape[0] != len(h)
        or zf.shape[0] != len(h)
        or yf.shape[2] != y.shape[2]
        or zf.shape[2] != z.shape[2]
    ):
        raise ValueError("Future trial/feature dimensions do not match")
    if yf.shape[1] != zf.shape[1] or yf.shape[1] < max(steps):
        raise ValueError("Future window is shorter than the largest requested horizon")
    if not all(torch.isfinite(v).all() for v in (h, c, y, z, yf, zf)):
        raise ValueError("Non-finite downstream state or target")
    for kind, observed, future in zip(kinds or (None, None), (y, z), (yf, zf)):
        if kind == "poisson" and (torch.any(observed < 0) or torch.any(future < 0)):
            raise ValueError("Poisson targets must be nonnegative spike counts")
    target, mask = make_stage1_loss3_targets(
        torch.cat((y, z), -1), torch.cat((yf, zf), -1), steps, include_within=within
    )
    source = slice(None) if within else slice(-1, None)
    return (
        h[:, source],
        c[:, source],
        torch.stack([target[s][:, source] for s in steps], dim=2),
        torch.stack([mask[s][:, source] for s in steps], dim=2).float(),
    )


def cache_forward_states(stage, loader, steps, within, kinds, device):
    """Cache only the forward encoder, after assimilating every observed bin."""
    if loader is None:
        return None
    ordered = DataLoader(
        loader.dataset,
        batch_size=loader.batch_size or 64,
        shuffle=False,
        generator=torch.Generator().manual_seed(0),
    )
    values = {key: [] for key in ("h", "c", "y", "z", "yf", "zf")}
    stage.eval()
    with torch.no_grad():
        for batch in ordered:
            for name in ("y_forward", "z_forward"):
                if name not in batch:
                    raise ValueError(f"stage1_loss3 requires {name} targets")
            observed = batch["y"].to(device)
            if not torch.isfinite(observed).all():
                raise ValueError("Non-finite encoder input")
            stage.rnn_fwd.set_state(True, len(observed))
            mapped = stage.K(observed)
            hidden, cells = [], []
            for time in range(observed.shape[1]):
                h = stage.rnn_fwd(mapped[:, time])
                hidden.append(h.cpu())
                if "lstm" in stage.cell_type:
                    c = stage.rnn_fwd.cell_state
                    cells.append((c[-1] if c.ndim == 3 else c).cpu())
                else:
                    cells.append(torch.zeros_like(h).cpu())
            values["h"].append(torch.stack(hidden, 1))
            values["c"].append(torch.stack(cells, 1))
            for key, data in (
                ("y", batch.get("y_target", batch["y"])),
                ("z", batch["z"]),
                ("yf", batch["y_forward"]),
                ("zf", batch["z_forward"]),
            ):
                values[key].append(data.cpu())
    values = {key: torch.cat(value) for key, value in values.items()}
    return prepare_cached_targets(
        values, *[values[k] for k in ("y", "z", "yf", "zf")], steps, within, kinds
    )


def cached_forward_loss(model, arrays):
    """Same channel-weighted, equally averaged nonzero-horizon loss as TF."""
    h, c, target, mask = arrays
    stage = model.stage_1
    states = stage.A_fw.rollout(h, max(model.forward_steps), cell_state=c)
    predictions = [
        torch.stack([head(states[step]) for step in model.forward_steps], dim=2)
        for head in (stage.decoder_fw, stage.C_fw)
    ]
    pieces, offset = [], 0
    for prediction, kind in zip(
        predictions, (model.Cy_observation_model, model.Cz_observation_model)
    ):
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("Non-finite forward prediction")
        width = prediction.shape[-1]
        true = target[..., offset : offset + width]
        pieces.append(
            prediction - true * torch.log(prediction + 1e-8)
            if kind == "poisson"
            else (prediction - true).square()
        )
        offset += width
    weights = target.new_tensor(model.forward_loss_weights)
    denominator = mask.sum(dim=(0, 1, 3)) * offset
    per_horizon = (torch.cat(pieces, -1) * mask).sum(dim=(0, 1, 3)) / denominator
    return (per_horizon * weights).sum() / (weights > 0).sum()


def initialize_readout_biases(model, arrays):
    """Use only training labels, with the same horizon weighting as TF."""
    _, _, target, mask = arrays
    per_horizon = (target * mask).sum(dim=(0, 1)) / mask.sum(dim=(0, 1))
    weights = target.new_tensor(model.forward_loss_weights)
    mean = (per_horizon * weights[:, None]).sum(0) / weights.sum()
    offset = 0
    with torch.no_grad():
        for head, kind in zip(
            forward_modules(model)[1:],
            (model.Cy_observation_model, model.Cz_observation_model),
        ):
            output = [
                layer for layer in head.modules() if isinstance(layer, nn.Linear)
            ][-1]
            if output.bias is None:
                raise ValueError(
                    "Forward readouts need bias parameters for train-mean initialization"
                )
            value = mean[offset : offset + output.out_features].to(output.bias)
            output.bias.copy_(
                value.clamp_min(1e-5).log() if kind == "poisson" else value
            )
            offset += output.out_features


def _snapshot(modules):
    return [copy.deepcopy(module.state_dict()) for module in modules]


def _restore(modules, state):
    for module, weights in zip(modules, state):
        module.load_state_dict(weights)


def fit_cached_downstream(
    trainer,
    train_loader,
    val_loader,
    *,
    epochs=350,
    early_stopping_patience=128,
    learning_rate=1e-3,
    weight_decay=1e-4,
    seed=42,
    n_restarts=1,
):
    """Train fresh modules on cached states; retain minimum internal-val NLL."""
    model = trainer.model
    if not 0 < model.n1 <= model.nx or model.stage_1.K_fw is not None:
        raise ValueError("Downstream fitting requires 0 < n1 <= nx and no K_fw")
    if (
        min(epochs, early_stopping_patience, n_restarts) < 1
        or learning_rate <= 0
        or weight_decay < 0
    ):
        raise ValueError("Invalid downstream training settings")
    modules = forward_modules(model)
    device = next(modules[0].parameters()).device
    kinds = (model.Cy_observation_model, model.Cz_observation_model)
    if any(kind not in ("gaussian", "poisson") for kind in kinds):
        raise ValueError("Downstream fitting supports Gaussian or Poisson observations")
    prefixes = ("stage_1.A_fw.", "stage_1.decoder_fw.", "stage_1.C_fw.")
    base = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if not key.startswith(prefixes)
    }
    model.eval()
    train = cache_forward_states(
        model.stage_1,
        train_loader,
        model.forward_steps,
        model.forward_within,
        kinds,
        device,
    )
    validation = cache_forward_states(
        model.stage_1,
        val_loader,
        model.forward_steps,
        model.forward_within,
        kinds,
        device,
    )
    if validation is None:
        order = np.random.RandomState(42).permutation(len(train[0]))
        n_val = int(np.ceil(len(order) * 0.2))
        if not 0 < n_val < len(order):
            raise ValueError("Validation split requires at least two trials")
        validation, train = (
            tuple(v[order[:n_val]] for v in train),
            tuple(v[order[n_val:]] for v in train),
        )
    train = tuple(value.to(device) for value in train)
    validation = tuple(value.to(device) for value in validation)
    batch_size = train_loader.batch_size or 64
    parameters = [p for module in modules for p in module.parameters()]
    best_score, best, best_history, selected_optimizer = np.inf, None, None, None
    records = []
    seeds = [int(seed) + 10 * index for index in range(int(n_restarts))]
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        for restart_seed in seeds:
            torch.random.default_generator.manual_seed(restart_seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(restart_seed)
            reset_forward_modules(modules)
            initialize_readout_biases(model, train)
            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": [p for p in parameters if p.ndim >= 2],
                        "weight_decay": weight_decay,
                    },
                    {
                        "params": [p for p in parameters if p.ndim < 2],
                        "weight_decay": 0.0,
                    },
                ],
                lr=learning_rate,
                eps=1e-8,
            )
            trainer.optimizer_stg1_loss3 = optimizer
            trainer._stage1_loss3_gradients_verified = False
            trainer._assert_optimizer_exactly_covers(
                optimizer, trainer._stage1_loss3_named_parameters, "stage1_loss3"
            )
            history = {"loss": [], "val_loss": [], "gradient_norm": []}
            score, stale, checkpoint, best_epoch = np.inf, 0, None, None
            rng = np.random.RandomState(restart_seed)
            for epoch in range(int(epochs)):
                for module in modules:
                    module.train()
                norms = []
                order = rng.permutation(len(train[0]))
                for start in range(0, len(order), batch_size):
                    batch = tuple(
                        value[order[start : start + batch_size]] for value in train
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss = cached_forward_loss(model, batch)
                    loss.backward()
                    trainer._verify_stage1_loss3_gradients()
                    norm = torch.nn.utils.clip_grad_norm_(
                        parameters, 1.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                    norms.append(float(norm))
                for module in modules:
                    module.eval()
                with torch.no_grad():
                    loss, val_loss = float(cached_forward_loss(model, train)), float(
                        cached_forward_loss(model, validation)
                    )
                if not np.isfinite([loss, val_loss, *norms]).all():
                    raise FloatingPointError("Non-finite downstream loss/gradient")
                history["loss"].append(loss)
                history["val_loss"].append(val_loss)
                history["gradient_norm"].append(float(np.mean(norms)))
                if val_loss < score:
                    score, stale, checkpoint, best_epoch = (
                        val_loss,
                        0,
                        _snapshot(modules),
                        epoch,
                    )
                else:
                    stale += 1
                if stale >= early_stopping_patience:
                    break
            records.append(
                {
                    "seed": restart_seed,
                    "validation_nll": score,
                    "best_epoch": best_epoch,
                    "history": copy.deepcopy(history),
                }
            )
            if score < best_score:
                best_score, best, best_history = score, checkpoint, history
                selected_seed, selected_epoch, selected_optimizer = (
                    restart_seed,
                    best_epoch,
                    optimizer,
                )
            logger.info(
                "stage1_loss3 seed=%d best_internal_val_nll=%.8g best_epoch=%d",
                restart_seed,
                score,
                best_epoch,
            )
    _restore(modules, best)
    trainer.optimizer_stg1_loss3 = selected_optimizer
    # The restored modules are for evaluation. A subsequent explicit fitting
    # request constructs a fresh optimizer; do not expose stale Adam moments.
    trainer.optimizer_stg1_loss3.state.clear()
    trainer.optimizer_stg1_loss3.zero_grad(set_to_none=True)
    if any(
        not torch.equal(value, model.state_dict()[key]) for key, value in base.items()
    ):
        raise RuntimeError("Frozen base weights changed during downstream fitting")
    model.downstream_training_config_ = dict(
        epochs=int(epochs),
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        epsilon=1e-8,
        include_within_trial=model.forward_within,
        early_stopping_patience=early_stopping_patience,
        shuffle=True,
        n_restarts=len(seeds),
        restart_seeds=seeds,
        initialization="fan-in uniform; train-only target-mean output biases",
        loss_history="full cached training/validation loss after each epoch",
    )
    model.downstream_restart_records_ = records
    model.downstream_selected_seed_ = selected_seed
    model.downstream_best_epoch_ = selected_epoch
    model.eval()
    return {
        "loss_stage_1_loss3": np.asarray(best_history["loss"]),
        "val_loss_stage_1_loss3": np.asarray(best_history["val_loss"]),
        "gradient_norm_stage_1_loss3": np.asarray(best_history["gradient_norm"]),
        "loss_stage_1_loss3_forward": np.asarray(best_history["loss"]),
        "val_loss_stage_1_loss3_forward": np.asarray(best_history["val_loss"]),
    }
