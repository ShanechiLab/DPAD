"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from typing import Any

MIN_RATE = 1e-9


def softmax_with_reference(parameters: np.ndarray) -> np.ndarray:
    """Softmax M weights using M-1 free logits and a zero reference logit."""
    logits = np.concatenate([np.asarray(parameters, dtype=np.float64), np.zeros(1)])
    logits -= np.max(logits)
    weights = np.exp(logits)
    weights /= np.sum(weights)
    return weights


def poisson_loss_and_weight_gradient(
    weights: np.ndarray,
    predictions: np.ndarray,
    target: np.ndarray,
    l2_to_uniform: float,
) -> tuple[float, np.ndarray]:
    """Return mean Poisson NLL and its derivative with respect to weights."""
    rate = np.asarray(weights @ predictions, dtype=np.float64)
    rate = np.maximum(rate, MIN_RATE)
    target64 = np.asarray(target, dtype=np.float64)
    loss = float(np.mean(rate - target64 * np.log(rate), dtype=np.float64))
    residual = 1.0 - target64 / rate
    gradient = np.asarray(
        predictions @ residual / float(target64.size), dtype=np.float64
    )
    if l2_to_uniform:
        uniform = 1.0 / float(weights.size)
        delta = weights - uniform
        loss += float(l2_to_uniform * np.sum(delta * delta))
        gradient += 2.0 * l2_to_uniform * delta
    return (loss, gradient)


def fit_simplex_weights(
    predictions: np.ndarray,
    target: np.ndarray,
    max_iterations: int,
    tolerance: float,
    l2_to_uniform: float,
    validation_predictions: np.ndarray | None = None,
    validation_target: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    """Fit convex-combination weights with softmax-parameterized L-BFGS-B."""
    predictions = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if predictions.ndim != 2 or predictions.shape[1] != target.size:
        raise ValueError(
            f"expected predictions (models, {target.size}), got {predictions.shape}"
        )
    finite = np.isfinite(target) & np.all(np.isfinite(predictions), axis=0)
    if not np.all(finite):
        predictions = predictions[:, finite]
        target = target[finite]
    if target.size == 0:
        raise ValueError("no finite validation targets remain")
    if np.any(predictions < 0):
        raise ValueError("Poisson ensemble predictions cannot be negative")
    predictions = np.maximum(predictions, MIN_RATE)
    has_validation = validation_predictions is not None or validation_target is not None
    if has_validation:
        if validation_predictions is None or validation_target is None:
            raise ValueError(
                "validation_predictions and validation_target must be provided together"
            )
        validation_predictions = np.asarray(validation_predictions, dtype=np.float64)
        validation_target = np.asarray(validation_target, dtype=np.float64).reshape(-1)
        if (
            validation_predictions.ndim != 2
            or validation_predictions.shape[0] != predictions.shape[0]
            or validation_predictions.shape[1] != validation_target.size
        ):
            raise ValueError(
                f"internal-validation predictions and target have incompatible shapes: {validation_predictions.shape}, {validation_target.shape}"
            )
        validation_finite = np.isfinite(validation_target) & np.all(
            np.isfinite(validation_predictions), axis=0
        )
        validation_predictions = validation_predictions[:, validation_finite]
        validation_target = validation_target[validation_finite]
        if validation_target.size == 0:
            raise ValueError("no finite internal-validation targets remain")
        if np.any(validation_predictions < 0):
            raise ValueError(
                "internal-validation Poisson predictions cannot be negative"
            )
        validation_predictions = np.maximum(validation_predictions, MIN_RATE)
    model_count = predictions.shape[0]
    uniform = np.full(model_count, 1.0 / model_count, dtype=np.float64)
    uniform_loss, _ = poisson_loss_and_weight_gradient(
        uniform, predictions, target, l2_to_uniform
    )
    uniform_poisson_nll, _ = poisson_loss_and_weight_gradient(
        uniform, predictions, target, 0.0
    )

    def snapshot(iteration: int, weights: np.ndarray) -> dict[str, Any]:
        train_objective, _ = poisson_loss_and_weight_gradient(
            weights, predictions, target, l2_to_uniform
        )
        train_poisson_nll, _ = poisson_loss_and_weight_gradient(
            weights, predictions, target, 0.0
        )
        internal_val_poisson_nll = None
        if has_validation:
            assert validation_predictions is not None
            assert validation_target is not None
            internal_val_poisson_nll, _ = poisson_loss_and_weight_gradient(
                weights, validation_predictions, validation_target, 0.0
            )
        return {
            "iteration": int(iteration),
            "weights": np.asarray(weights, dtype=np.float64).copy(),
            "train_objective": float(train_objective),
            "train_poisson_nll": float(train_poisson_nll),
            "l2_penalty": float(train_objective - train_poisson_nll),
            "internal_val_poisson_nll": (
                None
                if internal_val_poisson_nll is None
                else float(internal_val_poisson_nll)
            ),
            "selected": False,
            "optimizer_final": False,
        }

    trajectory = [snapshot(0, uniform)]
    if model_count == 1:
        trajectory[0]["selected"] = True
        trajectory[0]["optimizer_final"] = True
        return (
            uniform,
            {
                "success": True,
                "message": "one candidate; fixed weight 1",
                "iterations": 0,
                "function_evaluations": 1,
                "uniform_objective": uniform_loss,
                "fitted_objective": uniform_loss,
                "uniform_poisson_nll": uniform_poisson_nll,
                "fitted_poisson_nll": uniform_poisson_nll,
                "uniform_internal_val_poisson_nll": trajectory[0][
                    "internal_val_poisson_nll"
                ],
                "fitted_internal_val_poisson_nll": trajectory[0][
                    "internal_val_poisson_nll"
                ],
                "selected_iteration": 0,
                "optimizer_final_iteration": 0,
                "selection_basis": (
                    "internal_validation_poisson_nll"
                    if has_validation
                    else "final_training_objective"
                ),
                "fell_back_to_uniform": False,
            },
            trajectory,
        )

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        weights = softmax_with_reference(parameters)
        loss, weight_gradient = poisson_loss_and_weight_gradient(
            weights, predictions, target, l2_to_uniform
        )
        centered = weight_gradient - float(np.dot(weights, weight_gradient))
        logit_gradient = weights * centered
        return (loss, logit_gradient[:-1])

    def callback(parameters: np.ndarray) -> None:
        trajectory.append(snapshot(len(trajectory), softmax_with_reference(parameters)))

    result = minimize(
        objective,
        np.zeros(model_count - 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        callback=callback,
        options={
            "maxiter": int(max_iterations),
            "ftol": float(tolerance),
            "gtol": float(tolerance),
            "maxls": 50,
        },
    )
    optimizer_final = softmax_with_reference(result.x)
    if not np.array_equal(trajectory[-1]["weights"], optimizer_final):
        trajectory.append(snapshot(len(trajectory), optimizer_final))
    optimizer_final_iteration = int(trajectory[-1]["iteration"])
    trajectory[-1]["optimizer_final"] = True
    if has_validation:
        selected_snapshot = min(
            trajectory, key=lambda item: float(item["internal_val_poisson_nll"])
        )
        selection_basis = "internal_validation_poisson_nll"
    else:
        selected_snapshot = trajectory[-1]
        selection_basis = "final_training_objective"
    fitted = np.asarray(selected_snapshot["weights"], dtype=np.float64).copy()
    fitted_loss = float(selected_snapshot["train_objective"])
    fell_back = not np.isfinite(fitted_loss)
    if not has_validation and fitted_loss > uniform_loss + 1e-12:
        fell_back = True
    if fell_back:
        fitted = uniform
        fitted_loss = uniform_loss
        selected_snapshot = trajectory[0]
    selected_snapshot["selected"] = True
    fitted_poisson_nll, _ = poisson_loss_and_weight_gradient(
        fitted, predictions, target, 0.0
    )
    fitted_internal_val_poisson_nll = None
    if has_validation:
        assert validation_predictions is not None
        assert validation_target is not None
        fitted_internal_val_poisson_nll, _ = poisson_loss_and_weight_gradient(
            fitted, validation_predictions, validation_target, 0.0
        )
    return (
        fitted,
        {
            "success": bool(result.success) and (not fell_back),
            "message": str(result.message),
            "iterations": int(result.nit),
            "function_evaluations": int(result.nfev),
            "uniform_objective": uniform_loss,
            "fitted_objective": fitted_loss,
            "uniform_poisson_nll": uniform_poisson_nll,
            "fitted_poisson_nll": fitted_poisson_nll,
            "uniform_internal_val_poisson_nll": trajectory[0][
                "internal_val_poisson_nll"
            ],
            "fitted_internal_val_poisson_nll": fitted_internal_val_poisson_nll,
            "selected_iteration": int(selected_snapshot["iteration"]),
            "optimizer_final_iteration": optimizer_final_iteration,
            "selection_basis": selection_basis,
            "selected_uniform": bool(int(selected_snapshot["iteration"]) == 0),
            "fell_back_to_uniform": fell_back,
        },
        trajectory,
    )
