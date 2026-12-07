"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

import pytest

from dpad_shared.methods import prepare_args
from dpad_shared.observations import (
    canonical_observation_type,
    canonical_tf_signal_type,
)
from dpad_shared.parse_tools import parseMethodCodeArgOptimizer


def test_forecast_optimizer_tokens_do_not_change_base_options():
    options, _ = parseMethodCodeArgOptimizer("DPAD_FwLR0p001_FwWD0p0001")
    assert options[0]["optimizer_args"] is None
    options, _ = parseMethodCodeArgOptimizer(
        "DPAD_LR0.0001_WD0.001_optAdamW_FwLR0p001_FwWD0p0001"
    )
    assert options[0]["optimizer_args"] == {
        "learning_rate": 0.0001, "weight_decay": 0.001,
    }


def test_component_architectures_are_independent():
    args = prepare_args("DPAD_A1HL8U_Cy2HL12U_Cz1HL16U")
    assert args["A_args"]["units"] == [8]
    assert args["Cy_args"]["units"] == [12, 12]
    assert args["Cz_args"]["units"] == [16]
    assert args["K_args"] == {}


def test_stage_specific_and_unified_architecture_tokens():
    staged = prepare_args("DPAD_Cz11HL8U_Cz21HL16U")
    assert staged["Cz1_args"]["units"] == [8]
    assert staged["Cz2_args"]["units"] == [16]
    unified = prepare_args("DPAD_uAKCzCy3HL8U")
    for component in ("A", "K", "Cy", "Cz"):
        assert unified[component + "_args"]["units"] == [8] * 3


def test_shared_observation_type_aliases():
    for alias in (None, "cont", "continuous", "gaussian"):
        assert canonical_observation_type(alias) == "gaussian"
    for alias in ("count_process", "poisson"):
        assert canonical_observation_type(alias) == "poisson"
    for bad in ("cat", "categorical", "bernoulli"):
        with pytest.raises(ValueError, match="Observation type"):
            canonical_observation_type(bad)

    assert canonical_tf_signal_type(None) is None
    for alias in ("cont", "continuous", "gaussian"):
        assert canonical_tf_signal_type(alias) == "cont"
    for alias in ("count_process", "poisson"):
        assert canonical_tf_signal_type(alias) == "count_process"
    for alias in ("cat", "categorical"):
        assert canonical_tf_signal_type(alias) == "cat"
    with pytest.raises(ValueError, match="Unsupported observation/signal type"):
        canonical_tf_signal_type("bernoulli")
