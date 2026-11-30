"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

from ..misc_torch_utils import misc_torch_utils as misc_torch_utils
import numpy as np
import random
from torch.utils.data import Dataset
import torch

_SEED = 24


class TrialDataset(Dataset):
    """One item per trial, keeping forward supervision separate from inputs."""

    def __init__(self, y, z=None, y_target=None, y_forward=None, z_forward=None):
        self.arrays = {"y": misc_torch_utils.convert_to_tensor(np.asarray(y))}
        self.arrays["y_target"] = (
            misc_torch_utils.convert_to_tensor(np.asarray(y_target))
            if y_target is not None
            else self.arrays["y"]
        )
        self.arrays["z"] = (
            misc_torch_utils.convert_to_tensor(np.asarray(z))
            if z is not None
            else self.arrays["y"]
        )
        for name, value in (("y_forward", y_forward), ("z_forward", z_forward)):
            if value is not None:
                value = misc_torch_utils.convert_to_tensor(np.asarray(value))
                if value.shape[0] != self.arrays["y"].shape[0]:
                    raise ValueError(
                        f"{name} must contain one array per observed trial"
                    )
                self.arrays[name] = value
        self.arrays["mask"] = torch.ones(
            self.arrays["y"].shape[:2] + (1,), dtype=torch.bool
        )
        self.arrays["z_mask"] = torch.ones(
            self.arrays["z"].shape[:2] + (1,), dtype=torch.bool
        )

    def __len__(self):
        return self.arrays["y"].shape[0]

    def __getitem__(self, index):
        return {name: value[index] for name, value in self.arrays.items()}


from torch.utils.data import Sampler


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_reproducible_dataloader(dataset, **dataloader_kwargs):
    g = torch.Generator()
    g.manual_seed(_SEED)
    return torch.utils.data.DataLoader(
        dataset, worker_init_fn=seed_worker, generator=g, **dataloader_kwargs
    )


def create_dataloader_from_trials(
    y,
    z=None,
    y_target=None,
    y_forward=None,
    z_forward=None,
    batch_size=64,
    shuffle=False,
    num_workers=0,
):
    """Create a loader that cannot join the tail of one trial to another."""
    dataset = TrialDataset(
        y, z=z, y_target=y_target, y_forward=y_forward, z_forward=z_forward
    )
    return create_reproducible_dataloader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )
