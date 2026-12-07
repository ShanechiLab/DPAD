"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

from __future__ import annotations
import copy
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple
import numpy as np
import torch
from torch import nn
from .torch_models import models


def make_forward_targets(
    observed: torch.Tensor,
    forward: Optional[torch.Tensor],
    steps: Iterable[int],
    include_within: bool = False,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Build per-horizon targets without crossing a trial boundary.

    Args:
      observed: ``(batch, time, features)`` observed targets.
      forward: optional ``(batch, forward_time, features)`` loss-only targets.
      steps: positive prediction horizons.
      include_within: when true, include targets that remain in the observed
        interval. Targets that cross the observed boundary always use the same
        trial's ``forward`` array. When false, only those tail-crossing targets
        are valid.

    Returns:
      Two dictionaries containing aligned targets and boolean validity masks,
      each shaped like ``observed`` (mask has a singleton feature dimension).
    """
    if observed.ndim != 3:
        raise ValueError(
            f"observed must be batch x time x feature, got {observed.shape}"
        )
    if forward is not None:
        if forward.ndim != 3:
            raise ValueError(
                f"forward targets must be batch x forward_time x feature, got {forward.shape}"
            )
        if (
            forward.shape[0] != observed.shape[0]
            or forward.shape[2] != observed.shape[2]
        ):
            raise ValueError(
                "forward targets must match the observed batch and feature dimensions"
            )
    batch, time, features = observed.shape
    forward_time = 0 if forward is None else forward.shape[1]
    available = observed if forward is None else torch.cat((observed, forward), dim=1)
    source_indices = torch.arange(time, device=observed.device)
    targets, masks = ({}, {})
    for step in steps:
        step = int(step)
        if step < 1:
            raise ValueError(f"forward horizon must be positive, got {step}")
        target = observed.new_zeros((batch, time, features))
        mask = torch.zeros((batch, time, 1), dtype=torch.bool, device=observed.device)
        target_indices = source_indices + step
        in_available_range = target_indices < time + forward_time
        allowed_region = (
            in_available_range
            if include_within
            else in_available_range & (target_indices >= time)
        )
        valid_sources = source_indices[allowed_region]
        if valid_sources.numel():
            target[:, valid_sources] = available[:, target_indices[allowed_region]]
            mask[:, valid_sources] = True
        targets[step] = target
        masks[step] = mask
    return (targets, masks)


def make_stage1_loss3_targets(
    observed: torch.Tensor,
    forward: torch.Tensor,
    steps: Iterable[int],
    include_within: bool = False,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Build the post-fit forward targets used by ``stage1_loss3``.

    The evaluation-aligned sample is always retained: the final observed state
    predicts ``forward[:, step - 1]`` at horizon ``step``.  With
    ``include_within=True``, every observed source state is retained whenever
    its horizon lands in the same trial's available observed-plus-forward
    interval.  Thus ``t + step < T`` selects ``observed[:, t + step]`` and
    ``t + step >= T`` selects ``forward[:, t + step - T]``.

    Future values are returned as targets and are never model inputs.
    """
    if observed.ndim != 3:
        raise ValueError(
            f"observed must be batch x time x feature, got {observed.shape}"
        )
    if observed.shape[1] < 1:
        raise ValueError("stage1_loss3 requires at least one observed bin")
    if forward is None or forward.ndim != 3:
        shape = None if forward is None else forward.shape
        raise ValueError(
            f"stage1_loss3 forward targets must be batch x forward_time x feature, got {shape}"
        )
    if forward.shape[0] != observed.shape[0] or forward.shape[2] != observed.shape[2]:
        raise ValueError(
            "stage1_loss3 forward targets must match the observed batch and feature dimensions"
        )
    batch, time, features = observed.shape
    available = torch.cat((observed, forward), dim=1)
    source_indices = torch.arange(time, device=observed.device)
    targets, masks = ({}, {})
    for step_value in steps:
        step = int(step_value)
        if step < 1:
            raise ValueError(f"forward horizon must be positive, got {step}")
        target = observed.new_zeros((batch, time, features))
        mask = torch.zeros((batch, time, 1), dtype=torch.bool, device=observed.device)
        if include_within:
            target_indices = source_indices + step
            valid_sources = source_indices[target_indices < available.shape[1]]
            if valid_sources.numel():
                target[:, valid_sources] = available[:, target_indices[valid_sources]]
                mask[:, valid_sources] = True
        else:
            target_index = step - 1
            if target_index < forward.shape[1]:
                target[:, -1] = forward[:, target_index]
                mask[:, -1] = True
        targets[step] = target
        masks[step] = mask
    return (targets, masks)


class AutonomousForwardTransition(nn.Module):
    """A trainable autonomous ``A_fw`` transition used only after encoding."""

    def __init__(
        self,
        state_size: int,
        dense_config,
        cell_type: str,
        has_forward_input: bool = False,
    ):
        super().__init__()
        self.state_size = int(state_size)
        self.cell_type = re.sub("\\d+$", "", cell_type.lower())
        if self.cell_type == "rnn":
            self.cell_type = "mlp"
        if self.cell_type not in {"mlp", "lstm", "gru"}:
            raise ValueError(
                f"Unsupported forward transition type {cell_type!r}; expected mlp, lstm, or gru"
            )
        config = copy.deepcopy(dense_config)
        self.has_forward_input = bool(has_forward_input)
        input_size = self.state_size * (2 if self.has_forward_input else 1)
        output_size = (
            4 * self.state_size if self.cell_type == "lstm" else self.state_size
        )
        config.update_input_output_dims(input_size, output_size)
        self.A_fw = models.MLP(config)

    def rollout(
        self,
        state: torch.Tensor,
        max_steps: int,
        cell_state: Optional[torch.Tensor] = None,
        forward_inputs: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict[int, torch.Tensor]:
        """Return states for horizons 1..``max_steps``.

        ``state`` is the filtered state at the source time. One application of
        ``A_fw`` produces horizon one, two applications produce horizon two, and
        so on. The leading batch/time dimensions are preserved, allowing all
        within-trial source states to be rolled out in parallel.
        """
        states = {}
        current = state
        cell = cell_state if cell_state is not None else torch.zeros_like(state)
        for step in range(1, int(max_steps) + 1):
            mapped_input = (
                forward_inputs.get(step) if forward_inputs is not None else None
            )
            if self.has_forward_input and mapped_input is None:
                raise ValueError(
                    f"A_fw requires a K_fw input for transition to horizon {step}"
                )
            transition_input = (
                torch.cat((current, mapped_input), dim=-1)
                if mapped_input is not None
                else current
            )
            if self.cell_type == "lstm":
                i, f, g, o = self.A_fw(transition_input).chunk(4, dim=-1)
                cell = torch.sigmoid(f) * cell + torch.sigmoid(i) * torch.tanh(g)
                current = torch.sigmoid(o) * torch.tanh(cell)
            elif self.cell_type == "gru":
                proposal = torch.tanh(self.A_fw(transition_input))
                current = 0.5 * current + 0.5 * proposal
            else:
                current = self.A_fw(transition_input)
            states[step] = current
        return states


def require_finite_forward(values: np.ndarray, field_name: str) -> np.ndarray:
    """Fail loudly on unstable rollouts instead of hiding NaNs with nan_to_num."""
    values = np.asarray(values)
    if not np.all(np.isfinite(values)):
        bad = int(np.size(values) - np.count_nonzero(np.isfinite(values)))
        raise FloatingPointError(
            f"{field_name} contains {bad} non-finite forward predictions"
        )
    return values
