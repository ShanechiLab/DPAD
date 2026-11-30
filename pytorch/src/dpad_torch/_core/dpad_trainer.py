"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

from . import dpad as DPAD
import itertools
import copy
import logging
import os
from pathlib import Path
from .misc_torch_utils import misc_torch_utils
from .forward_prediction import make_forward_targets, make_stage1_loss3_targets
import torch
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
import time
import numpy as np

_TIME_TESTS = False
logger = logging.getLogger(__name__)
_DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def expand_zeros(mask, m):
    shape = mask.shape
    for i in range(shape[0]):
        zeros_indices = torch.where(mask[i, :, 0, 0] == 0)[0]
        for idx in zeros_indices:
            end_idx = min(idx + m + 1, shape[1])
            mask[i, idx:end_idx, 0, 0] = 0
    return mask


def gradient_loss(pred, true, mask=None, temporal_mask=None):

    def compute_gradient(x):
        gradient_x = torch.diff(x, dim=-1)
        gradient_y = torch.diff(x, dim=-2)
        return (gradient_x, gradient_y)

    pred_gradient_x, pred_gradient_y = compute_gradient(pred)
    true_gradient_x, true_gradient_y = compute_gradient(true)
    if mask is not None and temporal_mask is not None:
        loss_x = torch.mean(
            mask[..., :, :-1]
            * temporal_mask
            * torch.abs(pred_gradient_x - true_gradient_x)
        )
        loss_y = torch.mean(
            mask[..., :-1, :]
            * temporal_mask
            * torch.abs(pred_gradient_y - true_gradient_y)
        )
    elif mask is not None:
        loss_x = torch.mean(
            mask[..., :, :-1] * torch.abs(pred_gradient_x - true_gradient_x)
        )
        loss_y = torch.mean(
            mask[..., :-1, :] * torch.abs(pred_gradient_y - true_gradient_y)
        )
    elif temporal_mask is not None:
        loss_x = torch.mean(
            temporal_mask * torch.abs(pred_gradient_x - true_gradient_x)
        )
        loss_y = torch.mean(
            temporal_mask * torch.abs(pred_gradient_y - true_gradient_y)
        )
    else:
        loss_x = torch.mean(torch.abs(pred_gradient_x - true_gradient_x))
        loss_y = torch.mean(torch.abs(pred_gradient_y - true_gradient_y))
    return loss_x + loss_y


def l1_loss(pred, true, mask=None, temporal_mask=None):
    if mask is not None and temporal_mask is not None:
        return torch.mean(mask * temporal_mask * torch.abs(pred - true))
    elif mask is not None and temporal_mask is None:
        return torch.mean(mask * torch.abs(pred - true))
    elif mask is None and temporal_mask is not None:
        return torch.mean(temporal_mask * torch.abs(pred - true))
    else:
        return F.l1_loss(pred, true)


def combined_loss(
    pred, true, mask=None, temporal_mask=None, lambda_l1=0.01, lambda_grad=0.1
):
    mse = mse_loss(pred, true, mask, temporal_mask)
    l1 = l1_loss(pred, true, mask, temporal_mask)
    return mse + lambda_l1 * l1


def mse_loss(pred, true, mask=None, temporal_mask=None):
    if mask is not None and temporal_mask is not None:
        return torch.mean(mask * temporal_mask * (pred - true) ** 2)
    elif mask is not None and temporal_mask is None:
        return torch.mean(mask * (pred - true) ** 2)
    elif mask is None and temporal_mask is not None:
        return torch.mean(temporal_mask * (pred - true) ** 2)
    else:
        return F.mse_loss(pred, true)


class early_stopping_with_min_epochs:

    def __init__(
        self,
        dpad_trainer,
        loss_name,
        monitor,
        patience,
        restore_best_weights=False,
        start_from_epoch=0,
    ):
        self.dpad_trainer = dpad_trainer
        self.loss_name = loss_name
        self.monitor = monitor
        self.patience = patience
        self.restore_best_weights = restore_best_weights
        self.start_from_epoch = start_from_epoch
        self.best_measure = float("inf")
        self.best_model_state_dict = None
        self.early_stopping_counter = 0

    def restore_best(self):
        if not self.restore_best_weights or self.best_model_state_dict is None:
            return
        if self.loss_name == "stage_1_loss1a":
            self.dpad_trainer.model.stage_1.load_state_dict(self.best_model_state_dict)
        if self.loss_name == "stage_1_loss1b":
            self.dpad_trainer.model.stage_1.Cp.load_state_dict(
                self.best_model_state_dict
            )
        if self.loss_name == "stage_1_loss1c":
            self.dpad_trainer.model.stage_1.load_state_dict(self.best_model_state_dict)
        if self.loss_name == "stage_1_loss1":
            self.dpad_trainer.model.stage_1.load_state_dict(self.best_model_state_dict)
        elif self.loss_name == "stage_1_loss2":
            self.dpad_trainer.model.stage_1.load_state_dict(self.best_model_state_dict)
        elif self.loss_name == "stage_1_loss3":
            self.dpad_trainer.model.stage_1.load_state_dict(self.best_model_state_dict)
        elif self.loss_name == "stage_2_loss1":
            self.dpad_trainer.model.stage_2.load_state_dict(self.best_model_state_dict)
        elif self.loss_name == "stage_2_loss2":
            self.dpad_trainer.model.stage_2.load_state_dict(self.best_model_state_dict)

    def should_stop(self, measure, epoch):
        if epoch < self.start_from_epoch:
            return False
        if measure < self.best_measure:
            self.early_stopping_counter = 0
            self.best_measure = measure
            if self.restore_best_weights:
                if self.loss_name == "stage_1_loss1a":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_1.state_dict()
                    )
                if self.loss_name == "stage_1_loss1b":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_1.Cp.state_dict()
                    )
                if self.loss_name == "stage_1_loss1c":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_1.state_dict()
                    )
                if self.loss_name == "stage_1_loss1":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_1.state_dict()
                    )
                if self.loss_name == "stage_1_loss2":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_1.state_dict()
                    )
                if self.loss_name == "stage_1_loss3":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_1.state_dict()
                    )
                if self.loss_name == "stage_2_loss1":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_2.state_dict()
                    )
                if self.loss_name == "stage_2_loss2":
                    self.best_model_state_dict = copy.deepcopy(
                        self.dpad_trainer.model.stage_2.state_dict()
                    )
        else:
            self.early_stopping_counter += 1
        if self.early_stopping_counter >= self.patience:
            self.restore_best()
            return True
        return False


class DPADTrainer:
    """DPAD trainer.

    Args:
      optimizer: PyTorch optimizer. Default: Adam.
    """

    def __init__(
        self,
        model: DPAD.DPAD,
        stage_1: bool,
        stage_2: bool,
        end_to_end: bool = False,
        training_mode: str = "stage1_1s",
        optimizer=optim.AdamW,
        optim_kwargs={"lr": 0.01},
        stage1_loss3_optim_kwargs=None,
        stage1_loss3_grad_clip=1.0,
        verbose=1,
        cross_entropy_weight=None,
        sap_loss_ratio=1.0,
        lambda_l1=2.0,
        lambda_grad=0.3,
    ):
        self.model = model
        self.training_mode = training_mode
        self.end_to_end = end_to_end
        self.stage_1, self.stage_2 = (stage_1, stage_2)
        self.verbose = verbose
        self.cross_entropy_weight = cross_entropy_weight
        self.sap_loss_ratio = sap_loss_ratio
        self.lambda_l1 = lambda_l1
        self.lambda_grad = lambda_grad
        self.history = {}
        self._stage1_loss3_initialized = False
        self._stage1_loss3_named_parameters = ()
        self._stage1_loss3_gradients_verified = False
        self.stage1_loss3_grad_clip = float(stage1_loss3_grad_clip)
        if self.stage1_loss3_grad_clip <= 0:
            raise ValueError("stage1_loss3_grad_clip must be positive")
        if self.stage_1:
            stg1_loss1_params = [
                self.model.stage_1.rnn_fwd.parameters(),
                self.model.stage_1.C.parameters(),
                self.model.stage_1.K.parameters(),
            ]
            if self.model.bidirectional:
                stg1_loss1_params.append(self.model.stage_1.rnn_bwd.parameters())
            if self.model.stage_1.Cp is not None:
                stg1_loss1_params.append(self.model.stage_1.Cp.parameters())
            if self.model.stage_1.A_fw is not None and (
                not self.model.stage1_loss3_forward
            ):
                stg1_loss1_params.append(self.model.stage_1.A_fw.parameters())
            if self.model.stage_1.C_fw is not None and (
                not self.model.stage1_loss3_forward
            ):
                stg1_loss1_params.append(self.model.stage_1.C_fw.parameters())
            stg1_loss1_params = itertools.chain(*stg1_loss1_params)
            self.optimizer_stg1_loss1 = optimizer(stg1_loss1_params, **optim_kwargs)
            self.optimizer_stg1_loss1.zero_grad(set_to_none=True)
            if self.model.stage_1.Cp is not None:
                params_s1_core = [
                    self.model.stage_1.rnn_fwd.parameters(),
                    self.model.stage_1.C.parameters(),
                    self.model.stage_1.K.parameters(),
                ]
                if self.model.bidirectional:
                    params_s1_core.append(self.model.stage_1.rnn_bwd.parameters())
                self.optimizer_stg1_loss1a = optimizer(
                    itertools.chain(*params_s1_core), **optim_kwargs
                )
                self.optimizer_stg1_loss1b = optimizer(
                    self.model.stage_1.Cp.parameters(), **optim_kwargs
                )
                finetune_optim_kwargs = optim_kwargs.copy()
                finetune_optim_kwargs["lr"] = optim_kwargs.get("lr", 0.001) * 0.1
                loss1c_parameters = self.model.stage_1.parameters()
                if self.model.stage1_loss3_forward:
                    forward_prefixes = ("A_fw.", "C_fw.", "decoder_fw.")
                    loss1c_parameters = (
                        parameter
                        for name, parameter in self.model.stage_1.named_parameters()
                        if not name.startswith(forward_prefixes)
                    )
                self.optimizer_stg1_loss1c = optimizer(
                    loss1c_parameters, **finetune_optim_kwargs
                )
            stg1_loss2_params = [self.model.stage_1.decoder.parameters()]
            if self.model.stage_1.decoder_fw is not None and (
                not self.model.stage1_loss3_forward
            ):
                stg1_loss2_params.append(self.model.stage_1.decoder_fw.parameters())
            if self.model.joint_stage1_loss2_forward:
                stg1_loss2_params.extend(
                    [
                        self.model.stage_1.A_fw.parameters(),
                        self.model.stage_1.C_fw.parameters(),
                    ]
                )
            self.optimizer_stg1_loss2 = optimizer(
                itertools.chain(*stg1_loss2_params), **optim_kwargs
            )
            self.optimizer_stg1_loss2.zero_grad(set_to_none=True)
            if self.model.stage1_loss3_forward:
                loss3_optim_kwargs = dict(optim_kwargs)
                if stage1_loss3_optim_kwargs is not None:
                    loss3_optim_kwargs.update(stage1_loss3_optim_kwargs)
                loss3_modules = [("A_fw", self.model.stage_1.A_fw)]
                if self.model.stage_1.C_fw is not None:
                    loss3_modules.append(("C_fw", self.model.stage_1.C_fw))
                if self.model.stage_1.decoder_fw is not None:
                    loss3_modules.append(("decoder_fw", self.model.stage_1.decoder_fw))
                named_loss3_parameters = [
                    (f"{module_name}.{name}", parameter)
                    for module_name, module in loss3_modules
                    for name, parameter in module.named_parameters()
                ]
                if not named_loss3_parameters:
                    raise ValueError("stage1_loss3 has no forward parameters to train")
                if len(
                    {id(parameter) for _, parameter in named_loss3_parameters}
                ) != len(named_loss3_parameters):
                    raise ValueError(
                        "stage1_loss3 forward modules unexpectedly share parameters"
                    )
                self._stage1_loss3_named_parameters = tuple(named_loss3_parameters)
                loss3_weight_decay = float(loss3_optim_kwargs.pop("weight_decay", 0.0))
                decay_parameters = [
                    parameter
                    for _, parameter in named_loss3_parameters
                    if parameter.ndim >= 2
                ]
                no_decay_parameters = [
                    parameter
                    for _, parameter in named_loss3_parameters
                    if parameter.ndim < 2
                ]
                stg1_loss3_params = [
                    {"params": decay_parameters, "weight_decay": loss3_weight_decay},
                    {"params": no_decay_parameters, "weight_decay": 0.0},
                ]
                self.optimizer_stg1_loss3 = optimizer(
                    stg1_loss3_params, **loss3_optim_kwargs
                )
                self._assert_optimizer_exactly_covers(
                    self.optimizer_stg1_loss3,
                    self._stage1_loss3_named_parameters,
                    "stage1_loss3",
                )
                self.optimizer_stg1_loss3.zero_grad(set_to_none=True)
                logger.info(
                    "stage1_loss3 optimizer covers every forward parameter: %d tensors, %d scalar parameters",
                    len(self._stage1_loss3_named_parameters),
                    sum(
                        (
                            parameter.numel()
                            for _, parameter in self._stage1_loss3_named_parameters
                        )
                    ),
                )
        if self.stage_2:
            stg2_loss1_params = [
                self.model.stage_2.rnn_fwd.parameters(),
                self.model.stage_2.C.parameters(),
                self.model.stage_2.K.parameters(),
            ]
            if self.model.bidirectional:
                stg2_loss1_params.append(self.model.stage_2.rnn_bwd.parameters())
            if self.model.stage_2.A_fw is not None:
                stg2_loss1_params.append(self.model.stage_2.A_fw.parameters())
            if self.model.stage_2.C_fw is not None:
                stg2_loss1_params.append(self.model.stage_2.C_fw.parameters())
            if self.model.stage_2.K_fw is not None:
                stg2_loss1_params.append(self.model.stage_2.K_fw.parameters())
            stg2_loss1_params = itertools.chain(*stg2_loss1_params)
            self.optimizer_stg2_loss1 = optimizer(stg2_loss1_params, **optim_kwargs)
            self.optimizer_stg2_loss1.zero_grad(set_to_none=True)
            if self.model.fit_Cz2:
                stg2_loss2_params = [self.model.stage_2.decoder.parameters()]
                if self.model.stage_2.decoder_fw is not None:
                    stg2_loss2_params.append(self.model.stage_2.decoder_fw.parameters())
            self.optimizer_stg2_loss2 = optimizer(
                itertools.chain(*stg2_loss2_params), **optim_kwargs
            )
            self.optimizer_stg2_loss2.zero_grad(set_to_none=True)

    @staticmethod
    def _optimizer_parameters(optimizer):
        return [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]

    def _assert_optimizer_exactly_covers(
        self, optimizer, named_parameters, optimizer_name
    ):
        """Fail if an optimizer omits, duplicates, or adds model parameters."""
        expected = {id(parameter): name for name, parameter in named_parameters}
        optimized = self._optimizer_parameters(optimizer)
        optimized_ids = [id(parameter) for parameter in optimized]
        if len(optimized_ids) != len(set(optimized_ids)):
            raise ValueError(f"{optimizer_name} contains duplicate parameters")
        missing = [
            name
            for parameter_id, name in expected.items()
            if parameter_id not in optimized_ids
        ]
        unexpected = [
            parameter_id
            for parameter_id in optimized_ids
            if parameter_id not in expected
        ]
        if missing or unexpected:
            raise ValueError(
                f"{optimizer_name} parameter coverage mismatch: missing={missing}, unexpected_count={len(unexpected)}"
            )

    def _configure_phase_trainability(self, loss_name):
        """Make the current optimizer the exact source of trainable parameters."""
        optimizer = self._get_optimizer(loss_name)
        optimized_ids = {
            id(parameter) for parameter in self._optimizer_parameters(optimizer)
        }
        model_parameters = tuple(self.model.named_parameters())
        model_ids = {id(parameter) for _, parameter in model_parameters}
        foreign = optimized_ids - model_ids
        if foreign:
            raise ValueError(
                f"{loss_name} optimizer contains {len(foreign)} non-model parameters"
            )
        for _, parameter in model_parameters:
            parameter.requires_grad_(id(parameter) in optimized_ids)
        trainable = [
            name for name, parameter in model_parameters if parameter.requires_grad
        ]
        if not trainable:
            raise ValueError(f"{loss_name} has no trainable model parameters")
        logger.info(
            "%s trainability matches its optimizer exactly: %d tensors, %d scalar parameters",
            loss_name,
            len(trainable),
            sum(
                (
                    parameter.numel()
                    for _, parameter in model_parameters
                    if parameter.requires_grad
                )
            ),
        )

    def _verify_stage1_loss3_gradients(self):
        """Verify every isolated forward parameter is connected to the loss."""
        missing = [
            name
            for name, parameter in self._stage1_loss3_named_parameters
            if parameter.grad is None
        ]
        nonfinite = [
            name
            for name, parameter in self._stage1_loss3_named_parameters
            if parameter.grad is not None
            and (not torch.all(torch.isfinite(parameter.grad)))
        ]
        if missing or nonfinite:
            raise RuntimeError(
                f"stage1_loss3 gradient audit failed: missing={missing}, nonfinite={nonfinite}"
            )
        if not self._stage1_loss3_gradients_verified:
            logger.info(
                "Verified gradient connectivity for all %d stage1_loss3 forward parameter tensors",
                len(self._stage1_loss3_named_parameters),
            )
            self._stage1_loss3_gradients_verified = True

    def _compute_loss(
        self, true, pred, observation_model, mask=None, temporal_mask=None
    ):
        if observation_model == "image_gaussian":
            return combined_loss(
                pred,
                true,
                mask,
                temporal_mask,
                lambda_l1=self.lambda_l1,
                lambda_grad=self.lambda_grad,
            )
        if observation_model == "gaussian":
            return mse_loss(pred, true, mask, temporal_mask)
        elif observation_model == "poisson":
            if not torch.all(torch.isfinite(pred)):
                raise FloatingPointError(
                    "Poisson prediction contains non-finite values"
                )
            return F.poisson_nll_loss(
                torch.clamp(pred, min=torch.finfo(pred.dtype).tiny),
                true,
                log_input=False,
            )
        elif observation_model == "categorical":
            self.num_classes = int(pred.shape[-1] / true.shape[-1])
            nz = true.shape[-1]
            if temporal_mask is not None:
                temporal_mask = temporal_mask.squeeze(-1).bool()
                true = true[temporal_mask]
                pred = pred[temporal_mask]
                pred = pred.view(-1, nz, self.num_classes).view(-1, self.num_classes)
                true = true.reshape(-1).long()
                return (
                    F.cross_entropy(pred, true, weight=self.cross_entropy_weight)
                    if true.shape[0] > 0
                    else torch.tensor(0.0, requires_grad=True)
                )
            else:
                pred = pred.view(
                    pred.shape[0], pred.shape[1], self.num_classes, -1
                ).permute(0, 2, 1, 3)
                return F.cross_entropy(
                    pred, true.long().squeeze(), weight=self.cross_entropy_weight
                )
        elif observation_model == "categorical_seq":
            num_classes = int(pred.shape[-1] / true.shape[-1])
            reshaped_pred = pred.view(pred.shape[0], num_classes, -1)
            return F.cross_entropy(reshaped_pred, true[:, 0].long())
        raise ValueError(f"Unsupported observation model {observation_model}")

    def _forward_loss(
        self, data, predictions, signal, observation_model, return_components=False
    ):
        """Weighted auxiliary loss with targets confined to each trial."""
        if not predictions:
            return (None, {}) if return_components else None
        observed = data.get("y_target", data["y"]) if signal == "y" else data[signal]
        targets, masks = make_forward_targets(
            observed,
            data.get(f"{signal}_forward"),
            self.model.forward_steps,
            include_within=getattr(self.model, "forward_within", False),
        )
        loss = observed.new_tensor(0.0)
        components = {}
        for step, weight in zip(
            self.model.forward_steps, self.model.forward_loss_weights
        ):
            if step not in predictions or float(weight) == 0:
                continue
            valid = masks[step].expand_as(targets[step])
            if not torch.any(valid):
                continue
            true = targets[step][valid].reshape(1, -1, targets[step].shape[-1])
            pred = predictions[step][valid].reshape(1, -1, predictions[step].shape[-1])
            step_loss = self._compute_loss(true, pred, observation_model)
            components[f"forward_step_{step}"] = step_loss.detach()
            loss = loss + float(weight) * step_loss
        if return_components:
            return (loss, components)
        return loss

    def _boundary_forward_loss(
        self, data, predictions, signal, observation_model, return_components=False
    ):
        """Forward-only loss from the final observed causal state.

        At horizon ``k``, ``predictions[k][:, -1]`` is compared with the same
        trial's external forward target ``signal_forward[:, k - 1]``.  If
        ``fw_within`` is enabled, every earlier observed source is also used when
        its target remains in the same trial.  Targets before the observed
        boundary come from the observed array; targets after it come from the
        matching offset in that trial's external forward array.
        """
        if not predictions:
            return (None, {}) if return_components else None
        observed = data.get("y_target", data["y"]) if signal == "y" else data[signal]
        forward_targets = data.get(f"{signal}_forward")
        if forward_targets is None:
            raise ValueError(f"stage1_loss3 requires {signal}_forward targets")
        targets, masks = make_stage1_loss3_targets(
            observed,
            forward_targets,
            self.model.forward_steps,
            include_within=getattr(self.model, "forward_within", False),
        )
        loss = observed.new_tensor(0.0)
        components = {}
        used_steps = 0
        for step, weight in zip(
            self.model.forward_steps, self.model.forward_loss_weights
        ):
            if step not in predictions or float(weight) == 0:
                continue
            valid = masks[step].expand_as(targets[step])
            if not torch.any(valid):
                continue
            true = targets[step][valid].reshape(1, -1, targets[step].shape[-1])
            pred = predictions[step][valid].reshape(1, -1, predictions[step].shape[-1])
            step_loss = self._compute_loss(true, pred, observation_model)
            components[f"forward_step_{step}"] = step_loss
            loss = loss + float(weight) * step_loss
            used_steps += 1
        if used_steps == 0:
            raise ValueError(
                f"stage1_loss3 found no requested horizon with an available {signal}_forward target"
            )
        if return_components:
            return (loss, components)
        return loss

    @staticmethod
    def _last_linear(module):
        linears = [
            child for child in module.modules() if isinstance(child, torch.nn.Linear)
        ]
        if not linears:
            raise ValueError("Forward readout has no linear output layer")
        return linears[-1]

    def _prepare_stage1_loss3(self, train_dataloader):
        """Initialize the post-fit modules without changing shared base readouts."""
        if self._stage1_loss3_initialized:
            return
        forward_modules = [self.model.stage_1.A_fw]
        readouts = {}
        if self.model.stage_1.decoder_fw is not None:
            forward_modules.append(self.model.stage_1.decoder_fw)
            readouts["y"] = (
                self.model.stage_1.decoder_fw,
                self.model.Cy_observation_model,
            )
        if self.model.stage_1.C_fw is not None:
            forward_modules.append(self.model.stage_1.C_fw)
            readouts["z"] = (self.model.stage_1.C_fw, self.model.Cz_observation_model)
        for module in forward_modules:
            for child in module.modules():
                if hasattr(child, "reset_parameters"):
                    child.reset_parameters()
        statistics = {
            signal: {
                step: {"sum": None, "count": 0} for step in self.model.forward_steps
            }
            for signal in readouts
        }
        for batch in train_dataloader if readouts else ():
            for signal in readouts:
                observed = (
                    batch.get("y_target", batch["y"])
                    if signal == "y"
                    else batch[signal]
                )
                forward_target = batch.get(f"{signal}_forward")
                if forward_target is None:
                    raise ValueError(
                        f"stage1_loss3 requires {signal}_forward training targets"
                    )
                targets, masks = make_stage1_loss3_targets(
                    observed,
                    forward_target,
                    self.model.forward_steps,
                    include_within=getattr(self.model, "forward_within", False),
                )
                for step, weight in zip(
                    self.model.forward_steps, self.model.forward_loss_weights
                ):
                    if float(weight) == 0:
                        continue
                    valid_rows = masks[step].squeeze(-1)
                    if not torch.any(valid_rows):
                        continue
                    selected = (
                        targets[step][valid_rows]
                        .detach()
                        .to(dtype=torch.float64, device="cpu")
                    )
                    batch_sum = selected.sum(dim=0)
                    step_stats = statistics[signal][step]
                    step_stats["sum"] = (
                        batch_sum
                        if step_stats["sum"] is None
                        else step_stats["sum"] + batch_sum
                    )
                    step_stats["count"] += int(selected.shape[0])
        with torch.no_grad():
            for signal, (module, observation_model) in readouts.items():
                output_layer = self._last_linear(module)
                if output_layer.bias is None:
                    raise ValueError(
                        "stage1_loss3 forward readouts require bias parameters"
                    )
                weighted_mean = None
                total_weight = 0.0
                for step, weight in zip(
                    self.model.forward_steps, self.model.forward_loss_weights
                ):
                    weight = float(weight)
                    step_stats = statistics[signal][step]
                    if weight == 0 or step_stats["count"] == 0:
                        continue
                    step_mean = step_stats["sum"] / step_stats["count"]
                    weighted_mean = (
                        weight * step_mean
                        if weighted_mean is None
                        else weighted_mean + weight * step_mean
                    )
                    total_weight += weight
                if weighted_mean is None or total_weight <= 0:
                    raise ValueError(
                        f"stage1_loss3 found no weighted {signal} training targets"
                    )
                target_mean = weighted_mean / total_weight
                if observation_model == "poisson":
                    initial_bias = torch.log(torch.clamp(target_mean, min=1e-05))
                else:
                    initial_bias = target_mean
                output_layer.bias.copy_(
                    initial_bias.to(
                        device=output_layer.bias.device, dtype=output_layer.bias.dtype
                    )
                )
        self._stage1_loss3_initialized = True
        trained_modules = ["A_fw"]
        if self.model.stage_1.decoder_fw is not None:
            trained_modules.append("Cy_fw")
        if self.model.stage_1.C_fw is not None:
            trained_modules.append("Cz_fw")
        shared_readouts = []
        if self.model.stage_1.decoder_fw is None:
            shared_readouts.append("Cy")
        if self.model.stage_1.C_fw is None:
            shared_readouts.append("Cz")
        logger.info(
            "Initialized fresh stage1_loss3 modules %s after base within-trial fitting; shared frozen forward readouts=%s; forward objective=%s",
            ", ".join(trained_modules),
            ", ".join(shared_readouts) if shared_readouts else "none",
            (
                "all same-trial observed-to-observed and observed-to-forward pairs"
                if getattr(self.model, "forward_within", False)
                else "final boundary only"
            ),
        )

    @staticmethod
    def _loss_float(value):
        if value is None:
            return 0.0
        if torch.is_tensor(value):
            return float(value.detach().cpu())
        return float(value)

    def _record_loss_components(
        self,
        base_loss,
        forward_loss,
        forward_steps,
        total_loss,
        regularization_loss=0.0,
    ):
        """Expose the most recent batch objective without changing its gradients."""
        raw_forward = sum(
            (self._loss_float(value) for value in forward_steps.values()), 0.0
        )
        self._last_loss_components = {
            "base": self._loss_float(base_loss),
            "forward": self._loss_float(forward_loss),
            "forward_raw": raw_forward,
            "regularization": self._loss_float(regularization_loss),
            "total": self._loss_float(total_loss),
        }
        self._last_loss_components.update(
            {name: self._loss_float(value) for name, value in forward_steps.items()}
        )

    def _get_optimizer(self, loss_name):
        if loss_name == "stage_1_loss1a":
            return self.optimizer_stg1_loss1a
        if loss_name == "stage_1_loss1b":
            return self.optimizer_stg1_loss1b
        if loss_name == "stage_1_loss1c":
            return self.optimizer_stg1_loss1c
        if loss_name == "stage_1_loss1":
            return self.optimizer_stg1_loss1
        elif loss_name == "stage_1_loss2":
            return self.optimizer_stg1_loss2
        elif loss_name == "stage_1_loss3":
            return self.optimizer_stg1_loss3
        elif loss_name == "stage_2_loss1":
            return self.optimizer_stg2_loss1
        elif loss_name == "stage_2_loss2":
            return self.optimizer_stg2_loss2

    def _stage_1_loss1(self, data, model_out, temporal_mask=None, eval=False):
        if _TIME_TESTS:
            start = time.time()
        this_temporal_mask = (
            temporal_mask[:, : model_out["z"].shape[1], :]
            if temporal_mask is not None
            else None
        )
        loss_pred = self._compute_loss(
            data["z"][:, : model_out["z"].shape[1], :],
            model_out["z"],
            self.model.Cz_observation_model,
            temporal_mask=this_temporal_mask,
        )
        loss = loss_pred
        forward_loss, forward_steps = (None, {})
        if not self.model.stage1_loss3_forward:
            forward_loss, forward_steps = self._forward_loss(
                data,
                model_out.get("zf", {}),
                "z",
                self.model.Cz_observation_model,
                return_components=True,
            )
        if forward_loss is not None:
            loss = loss + forward_loss
        reg_loss = 0.0
        if not eval:
            if hasattr(self.model.stage_1.rnn_fwd.A, "get_regularization_loss"):
                reg_loss += self.model.stage_1.rnn_fwd.A.get_regularization_loss()
                if self.model.cell_type == "gru":
                    reg_loss += self.model.stage_1.rnn_fwd.A_n.get_regularization_loss()
            if hasattr(self.model.stage_1.K, "get_regularization_loss"):
                reg_loss += self.model.stage_1.K.get_regularization_loss()
            if hasattr(self.model.stage_1.C, "get_regularization_loss"):
                reg_loss += self.model.stage_1.C.get_regularization_loss()
            if hasattr(self.model.stage_1.Cp, "get_regularization_loss"):
                reg_loss += self.model.stage_1.Cp.get_regularization_loss()
            loss += reg_loss
        self._record_loss_components(
            loss_pred, forward_loss, forward_steps, loss, reg_loss
        )
        if eval:
            return loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.stage_1.parameters(), 0.5)
        self.optimizer_stg1_loss1.step()
        self.optimizer_stg1_loss1.zero_grad(set_to_none=True)
        if _TIME_TESTS:
            end = time.time()
            print(f"loss1: {end - start}")
        return loss.item()

    def _stage_1_loss2(self, data, model_out, temporal_mask=None, eval=False):
        y_target = data.get("y_target", data["y"])
        loss_pred = self._compute_loss(
            y_target[:, : model_out["y"].shape[1], :],
            model_out["y"],
            self.model.Cy_observation_model,
        )
        loss = loss_pred
        y_forward_loss, y_forward_steps = (None, {})
        if not self.model.stage1_loss3_forward:
            y_forward_loss, y_forward_steps = self._forward_loss(
                data,
                model_out.get("yf", {}),
                "y",
                self.model.Cy_observation_model,
                return_components=True,
            )
        z_forward_loss, z_forward_steps = (None, {})
        if self.model.joint_stage1_loss2_forward:
            z_forward_loss, z_forward_steps = self._forward_loss(
                data,
                model_out.get("zf", {}),
                "z",
                self.model.Cz_observation_model,
                return_components=True,
            )
        forward_loss = y_forward_loss
        if z_forward_loss is not None:
            forward_loss = (
                z_forward_loss
                if forward_loss is None
                else forward_loss + z_forward_loss
            )
        if forward_loss is not None:
            loss = loss + forward_loss
        forward_steps = dict(y_forward_steps)
        for name, value in z_forward_steps.items():
            forward_steps[name] = forward_steps.get(name, 0.0) + value
        reg_loss = 0.0
        if not eval:
            if self.model.stage_1.decoder is not None and hasattr(
                self.model.stage_1.decoder, "get_regularization_loss"
            ):
                reg_loss += self.model.stage_1.decoder.get_regularization_loss()
            loss += reg_loss
        self._record_loss_components(
            loss_pred, forward_loss, forward_steps, loss, reg_loss
        )
        self._last_loss_components["forward_y"] = self._loss_float(y_forward_loss)
        if self.model.joint_stage1_loss2_forward:
            self._last_loss_components["forward_z_joint"] = self._loss_float(
                z_forward_loss
            )
        if eval:
            return loss
        loss.backward()
        self.optimizer_stg1_loss2.step()
        self.optimizer_stg1_loss2.zero_grad(set_to_none=True)
        return loss.item()

    def _stage_1_loss3(self, data, model_out, temporal_mask=None, eval=False):
        """Fit A_fw and enabled separate heads after within-trial training."""
        y_forward_loss, y_forward_steps = self._boundary_forward_loss(
            data,
            model_out.get("yf", {}),
            "y",
            self.model.Cy_observation_model,
            return_components=True,
        )
        z_forward_loss, z_forward_steps = self._boundary_forward_loss(
            data,
            model_out.get("zf", {}),
            "z",
            self.model.Cz_observation_model,
            return_components=True,
        )
        signal_widths = {
            "y": data["y_forward"].shape[-1],
            "z": data["z_forward"].shape[-1],
        }
        forward_steps = {}
        y_contribution = y_forward_loss.new_tensor(0.0)
        z_contribution = z_forward_loss.new_tensor(0.0)
        used_steps = 0
        for step, weight in zip(
            self.model.forward_steps, self.model.forward_loss_weights
        ):
            name = f"forward_step_{step}"
            available = []
            if name in y_forward_steps:
                available.append(("y", y_forward_steps[name]))
            if name in z_forward_steps:
                available.append(("z", z_forward_steps[name]))
            if not available or float(weight) == 0:
                continue
            total_width = sum((signal_widths[signal] for signal, _ in available))
            step_contribution = y_forward_loss.new_tensor(0.0)
            for signal, step_loss in available:
                contribution = (
                    float(weight) * signal_widths[signal] * step_loss / total_width
                )
                step_contribution = step_contribution + contribution
                if signal == "y":
                    y_contribution = y_contribution + contribution
                else:
                    z_contribution = z_contribution + contribution
            forward_steps[name] = step_contribution
            used_steps += 1
        if used_steps == 0:
            raise ValueError("stage1_loss3 found no usable forward-prediction step")
        loss = sum(forward_steps.values()) / used_steps
        forward_steps = {
            name: value / used_steps for name, value in forward_steps.items()
        }
        y_contribution = y_contribution / used_steps
        z_contribution = z_contribution / used_steps
        self._record_loss_components(loss.new_tensor(0.0), loss, forward_steps, loss)
        self._last_loss_components["forward_y"] = self._loss_float(y_contribution)
        self._last_loss_components["forward_z"] = self._loss_float(z_contribution)
        if eval:
            return loss
        loss.backward()
        self._verify_stage1_loss3_gradients()
        loss3_parameters = [
            parameter for _, parameter in self._stage1_loss3_named_parameters
        ]
        torch.nn.utils.clip_grad_norm_(loss3_parameters, self.stage1_loss3_grad_clip)
        self.optimizer_stg1_loss3.step()
        self.optimizer_stg1_loss3.zero_grad(set_to_none=True)
        return loss.item()

    def _stage_2_loss1(self, data, model_out, temporal_mask=None, eval=False):
        this_temporal_mask = (
            temporal_mask[:, : model_out["y"].shape[1], :1]
            if temporal_mask is not None
            else None
        )
        y_target = data.get("y_target", data["y"])
        loss_pred = self._compute_loss(
            y_target[:, : model_out["y"].shape[1], :],
            model_out["y"],
            self.model.Cy_observation_model,
            temporal_mask=this_temporal_mask,
        )
        loss = loss_pred
        forward_loss, forward_steps = self._forward_loss(
            data,
            model_out.get("yf", {}),
            "y",
            self.model.Cy_observation_model,
            return_components=True,
        )
        if forward_loss is not None:
            loss = loss + forward_loss
        reg_loss = 0.0
        if not eval:
            if hasattr(self.model.stage_2.rnn_fwd.A, "get_regularization_loss"):
                reg_loss += self.model.stage_2.rnn_fwd.A.get_regularization_loss()
            if hasattr(self.model.stage_2.K, "get_regularization_loss"):
                reg_loss += self.model.stage_2.K.get_regularization_loss()
            if hasattr(self.model.stage_2.C, "get_regularization_loss"):
                reg_loss += self.model.stage_2.C.get_regularization_loss()
            loss += reg_loss
        self._record_loss_components(
            loss_pred, forward_loss, forward_steps, loss, reg_loss
        )
        if eval:
            return loss
        loss.backward()
        if not self.model.bidirectional:
            stg2_loss1_params = itertools.chain(
                self.model.stage_2.rnn_fwd.parameters(),
                self.model.stage_2.C.parameters(),
            )
        else:
            stg2_loss1_params = itertools.chain(
                self.model.stage_2.rnn_fwd.parameters(),
                self.model.stage_2.rnn_bwd.parameters(),
                self.model.stage_2.C.parameters(),
            )
        torch.nn.utils.clip_grad_norm_(stg2_loss1_params, 0.5)
        self.optimizer_stg2_loss1.step()
        self.optimizer_stg2_loss1.zero_grad(set_to_none=True)
        return loss.item()

    def _stage_2_loss2(self, data, model_out, temporal_mask=None, eval=False):
        this_temporal_mask = (
            temporal_mask[:, : model_out["z"].shape[1], :]
            if temporal_mask is not None
            else None
        )
        loss_pred = self._compute_loss(
            data["z"][:, : model_out["z"].shape[1], :],
            model_out["z"],
            self.model.Cz_observation_model,
            temporal_mask=this_temporal_mask,
        )
        loss = loss_pred
        forward_loss, forward_steps = self._forward_loss(
            data,
            model_out.get("zf", {}),
            "z",
            self.model.Cz_observation_model,
            return_components=True,
        )
        if forward_loss is not None:
            loss = loss + forward_loss
        reg_loss = 0.0
        if not eval:
            if self.model.stage_2.decoder is not None and hasattr(
                self.model.stage_2.decoder, "get_regularization_loss"
            ):
                reg_loss += self.model.stage_2.decoder.get_regularization_loss()
            loss += reg_loss
        self._record_loss_components(
            loss_pred, forward_loss, forward_steps, loss, reg_loss
        )
        if eval:
            return loss
        loss.backward()
        self.optimizer_stg2_loss2.step()
        self.optimizer_stg2_loss2.zero_grad(set_to_none=True)
        return loss.item()

    def _all_losses(self):
        all_losses = []
        if self.stage_1:
            if self.training_mode == "stage1_3s":
                all_losses.append((self._stage_1_loss1a_core_only, "stage_1_loss1a"))
                all_losses.append((self._stage_1_loss1b_posthoc_only, "stage_1_loss1b"))
                all_losses.append(
                    (self._stage_1_loss1c_global_finetune, "stage_1_loss1c")
                )
            else:
                all_losses.append((self._stage_1_loss1, "stage_1_loss1"))
            all_losses.append((self._stage_1_loss2, "stage_1_loss2"))
            if self.model.stage1_loss3_forward:
                all_losses.append((self._stage_1_loss3, "stage_1_loss3"))
        if self.stage_2:
            all_losses.append((self._stage_2_loss1, "stage_2_loss1"))
            if self.model.fit_Cz2:
                all_losses.append((self._stage_2_loss2, "stage_2_loss2"))
        return all_losses

    def _fit_sequential(
        self,
        num_epochs,
        train_dataloader,
        validation_dataloader=None,
        device=_DEVICE,
        early_stopping_measure="loss",
        early_stopping_patience=3,
        start_from_epoch=10,
        restore_best_weights=False,
        scheduler_type=None,
        **scheduler_args,
    ):
        history = {}
        for loss_func, loss_name in self._all_losses():
            self._configure_phase_trainability(loss_name)
            if loss_name == "stage_1_loss3":
                self._prepare_stage1_loss3(train_dataloader)
            loss = np.full((num_epochs[loss_name],), np.nan)
            val_loss = np.full((num_epochs[loss_name],), np.nan)
            component_history = {}
            val_component_history = {}
            if early_stopping_measure is not None:
                early_stopping = early_stopping_with_min_epochs(
                    self,
                    monitor=early_stopping_measure,
                    loss_name=loss_name,
                    patience=early_stopping_patience,
                    restore_best_weights=restore_best_weights,
                    start_from_epoch=start_from_epoch,
                )
            if scheduler_type is not None:
                scheduler = scheduler_type(
                    self._get_optimizer(loss_name), **scheduler_args
                )
            for epoch in range(1, num_epochs[loss_name] + 1):
                self.model.train()
                epoch_loss = 0
                epoch_cnt = 0
                component_sums = {}
                with tqdm(
                    train_dataloader, unit="batch", disable=epoch % self.verbose
                ) as tepoch:
                    tepoch.set_description(f"Epoch {epoch}")
                    for data in tepoch:
                        postfix = {}
                        data = misc_torch_utils.carry_to_device(data, device)
                        x_init = True if epoch_cnt == 0 else None
                        self._last_loss_components = {}
                        if "stage_1" in loss_name:
                            loss2_joint = (
                                loss_name == "stage_1_loss2"
                                and self.model.joint_stage1_loss2_forward
                            )
                            loss3_forward = loss_name == "stage_1_loss3"
                            base, z_forward, y_forward, _ = (
                                self.model.stage_1.forward_aux(
                                    data["y"],
                                    x_init,
                                    detach_forward_start=loss_name == "stage_1_loss2"
                                    or loss3_forward
                                    or self.model.detach_forward_start,
                                    detach_forward_dynamics=loss_name == "stage_1_loss2"
                                    and (not loss2_joint),
                                    compute_forward=not self.model.stage1_loss3_forward
                                    or loss3_forward,
                                )
                            )
                            z_pred, _, y_pred, zf_pred = base
                            if zf_pred is not None:
                                z_pred = self.model._combine_stages(
                                    z_pred, zf_pred, self.model.Cz_observation_model
                                )
                            if loss_name == "stage_1_loss1":
                                epoch_loss += loss_func(
                                    data, {"z": z_pred, "zf": z_forward}, data["z_mask"]
                                )
                            elif loss_name == "stage_1_loss2":
                                epoch_loss += loss_func(
                                    data,
                                    {
                                        "y": y_pred,
                                        "yf": y_forward,
                                        "z": z_pred,
                                        "zf": z_forward,
                                    },
                                    data["mask"],
                                )
                            elif loss_name == "stage_1_loss3":
                                epoch_loss += loss_func(
                                    data, {"yf": y_forward, "zf": z_forward}
                                )
                        elif "stage_2" in loss_name:
                            rnn_in = data["y"]
                            y1_forward = {}
                            x1_forward = None
                            if self.stage_1:
                                with torch.no_grad():
                                    stg1_base, _, y1_forward, x1_forward = (
                                        self.model.stage_1.forward_aux(
                                            data["y"], x_init
                                        )
                                    )
                                    z1_pred, stg1_states, y1_pred, zf_pred = stg1_base
                                    rnn_in = torch.cat((rnn_in, stg1_states), axis=-1)
                            out, y_forward, z_forward, _ = (
                                self.model.stage_2.forward_aux(
                                    rnn_in,
                                    x_init,
                                    forward_inputs=x1_forward,
                                    detach_forward_start=self.model.detach_forward_start,
                                )
                            )
                            if self.model.fit_Cz2:
                                y_pred, _, z_pred, yf_pred = out
                            else:
                                y_pred, _, yf_pred = out
                            if loss_name == "stage_2_loss1":
                                if self.stage_1:
                                    y_pred = self.model._combine_stages(
                                        y1_pred, y_pred, self.model.Cy_observation_model
                                    )
                                    y_forward = {
                                        step: self.model._combine_stages(
                                            y1_forward[step],
                                            pred,
                                            self.model.Cy_observation_model,
                                        )
                                        for step, pred in y_forward.items()
                                    }
                                epoch_loss += loss_func(
                                    data, {"y": y_pred, "yf": y_forward}, data["mask"]
                                )
                            elif loss_name == "stage_2_loss2":
                                if self.stage_1:
                                    z_pred = self.model._combine_stages(
                                        z1_pred, z_pred, self.model.Cz_observation_model
                                    )
                                epoch_loss += loss_func(
                                    data, {"z": z_pred, "zf": z_forward}, data["z_mask"]
                                )
                        for component, value in getattr(
                            self, "_last_loss_components", {}
                        ).items():
                            component_sums[component] = (
                                component_sums.get(component, 0.0) + value
                            )
                        epoch_cnt += 1
                        postfix[loss_name] = epoch_loss / epoch_cnt
                        tepoch.set_postfix(**postfix)
                loss[epoch - 1] = epoch_loss / len(train_dataloader)
                for component, value in component_sums.items():
                    component_history.setdefault(
                        component, np.full((num_epochs[loss_name],), np.nan)
                    )[epoch - 1] = value / len(train_dataloader)
                should_stop = False
                if early_stopping_measure == "loss":
                    should_stop = early_stopping.should_stop(loss[epoch - 1], epoch)
                elif early_stopping_measure == "val_loss":
                    val_loss[epoch - 1], val_components = self.validation(
                        validation_dataloader,
                        loss_name,
                        device,
                        verbose=epoch % self.verbose,
                        return_components=True,
                    )
                    for component, value in val_components.items():
                        val_component_history.setdefault(
                            component, np.full((num_epochs[loss_name],), np.nan)
                        )[epoch - 1] = value
                    should_stop = early_stopping.should_stop(val_loss[epoch - 1], epoch)
                if scheduler_type is not None:
                    scheduler.step()
                lr = self._get_optimizer(loss_name).param_groups[0]["lr"]
                val_text = (
                    f"{val_loss[epoch - 1]:.8g}"
                    if np.isfinite(val_loss[epoch - 1])
                    else "n/a"
                )
                logger.info(
                    f"[epoch] stage={loss_name} epoch={epoch}/{num_epochs[loss_name]} loss={loss[epoch - 1]:.8g} val_loss={val_text} lr={lr:.8g} "
                    + " ".join(
                        (
                            f"{name}={values[epoch - 1]:.8g}"
                            for name, values in component_history.items()
                            if name
                            in {
                                "base",
                                "forward",
                                "forward_raw",
                                "forward_y",
                                "forward_z",
                                "forward_z_joint",
                                "regularization",
                            }
                        )
                    )
                    + " "
                    + " ".join(
                        (
                            f"val_{name}={values[epoch - 1]:.8g}"
                            for name, values in val_component_history.items()
                            if name
                            in {
                                "base",
                                "forward",
                                "forward_raw",
                                "forward_y",
                                "forward_z",
                                "forward_z_joint",
                                "regularization",
                            }
                        )
                    )
                )
                if should_stop:
                    logger.info(f"Early stopping {loss_name} after epoch {epoch}")
                    break
            if early_stopping_measure is not None:
                early_stopping.restore_best()
            history["loss_" + loss_name] = loss[:epoch]
            history["val_loss_" + loss_name] = val_loss[:epoch]
            for component, values in component_history.items():
                if component != "total":
                    history[f"loss_{loss_name}_{component}"] = values[:epoch]
            for component, values in val_component_history.items():
                if component != "total":
                    history[f"val_loss_{loss_name}_{component}"] = values[:epoch]
        return history

    def validation(
        self, dataloader, loss_name, device, verbose=True, return_components=False
    ):
        self.model.to(device)
        self.model.eval()
        postfix = {}
        loss, num_sequences = (0, 0)
        component_sums = {}
        with torch.no_grad():
            with tqdm(dataloader, unit="batch", disable=verbose) as tepoch:
                tepoch.set_description(f"validation loss")
                for data in tepoch:
                    tepoch.set_postfix(**postfix)
                    x_init = True if num_sequences == 0 else False
                    data = misc_torch_utils.carry_to_device(data, device)
                    self._last_loss_components = {}
                    if "stage_1" in loss_name:
                        base, z_forward, y_forward, _ = self.model.stage_1.forward_aux(
                            data["y"],
                            x_init,
                            compute_forward=not self.model.stage1_loss3_forward
                            or loss_name == "stage_1_loss3",
                        )
                        z_pred, _, y_pred, zf_pred = base
                        if loss_name == "stage_1_loss1a":
                            loss += self._stage_1_loss1a_core_only(
                                data, {"z": z_pred}, data["z_mask"], eval=True
                            )
                        elif zf_pred is not None:
                            z_pred = self.model._combine_stages(
                                z_pred, zf_pred, self.model.Cz_observation_model
                            )
                        if loss_name in [
                            "stage_1_loss1",
                            "stage_1_loss1b",
                            "stage_1_loss1c",
                        ]:
                            loss += self._stage_1_loss1(
                                data,
                                {"z": z_pred, "zf": z_forward},
                                data["z_mask"],
                                eval=True,
                            )
                        elif loss_name == "stage_1_loss2":
                            loss += self._stage_1_loss2(
                                data,
                                {
                                    "y": y_pred,
                                    "yf": y_forward,
                                    "z": z_pred,
                                    "zf": z_forward,
                                },
                                data["mask"],
                                eval=True,
                            )
                        elif loss_name == "stage_1_loss3":
                            loss += self._stage_1_loss3(
                                data, {"yf": y_forward, "zf": z_forward}, eval=True
                            )
                    elif "stage_2" in loss_name:
                        rnn_in = data["y"]
                        y1_forward = {}
                        x1_forward = None
                        if self.stage_1:
                            with torch.no_grad():
                                stg1_base, _, y1_forward, x1_forward = (
                                    self.model.stage_1.forward_aux(data["y"], x_init)
                                )
                                z1_pred, stg1_states, y1_pred, zf_pred = stg1_base
                                rnn_in = torch.cat((rnn_in, stg1_states), axis=-1)
                        out, y_forward, z_forward, _ = self.model.stage_2.forward_aux(
                            rnn_in, x_init, forward_inputs=x1_forward
                        )
                        if self.model.fit_Cz2:
                            y_pred, _, z_pred, yf_pred = out
                        else:
                            y_pred, _, yf_pred = out
                        if loss_name == "stage_2_loss1":
                            if self.stage_1:
                                y_pred = self.model._combine_stages(
                                    y1_pred, y_pred, self.model.Cy_observation_model
                                )
                                y_forward = {
                                    step: self.model._combine_stages(
                                        y1_forward[step],
                                        pred,
                                        self.model.Cy_observation_model,
                                    )
                                    for step, pred in y_forward.items()
                                }
                            loss += self._stage_2_loss1(
                                data,
                                {"y": y_pred, "yf": y_forward},
                                data["mask"],
                                eval=True,
                            )
                        elif loss_name == "stage_2_loss2":
                            if self.stage_1:
                                z_pred = self.model._combine_stages(
                                    z1_pred, z_pred, self.model.Cz_observation_model
                                )
                            loss += self._stage_2_loss2(
                                data,
                                {"z": z_pred, "zf": z_forward},
                                data["z_mask"],
                                eval=True,
                            )
                    num_sequences += 1
                    for component, value in getattr(
                        self, "_last_loss_components", {}
                    ).items():
                        component_sums[component] = (
                            component_sums.get(component, 0.0) + value
                        )
                    postfix[loss_name] = loss.item() / num_sequences
        self.model.train()
        avg_loss = loss / len(dataloader)
        if return_components:
            return (
                avg_loss,
                {
                    component: value / len(dataloader)
                    for component, value in component_sums.items()
                },
            )
        return avg_loss
