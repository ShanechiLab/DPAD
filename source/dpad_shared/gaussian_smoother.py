"""
Copyright (c) 2024 University of Southern California
See full notice in LICENSE.md
Omid G. Sani and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Gaussian smoothing filter shared by both DPAD backends.
"""

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import filtfilt, lfilter
from scipy.stats import norm


class GaussianSmoother:
    def __init__(
        self,
        std,
        Fs=1,
        axis=0,
        kernel_multiplier=None,
        causal=False,
        max_filterLen=None,
    ):
        """Gaussian smoothing filter.

        Args:
            std (float): standard deviation of the gaussian kernel to be used. In seconds. If Fs not provided, std
                can also be thought of as being in the unit of signal samples.
            Fs (int, optional): sampling rate of signal. Defaults to 1.
            axis (int, optional): axis to apply the filter to. Defaults to 0.
            kernel_multiplier (float, optional): the multiple of std to construct the filter from on each side. Defaults to None. If None
                will determine based on 99% confidence interval of Gaussian.
            causal (bool, optional): whether filtering is causal (using lfilter) or not (using filtfilt). Defaults to False.
            max_filterLen (int, optional): max filterLen (total filter length is 2*filterLen+1). Defaults to None.
                If not None and if filterLen determined based on kernel_multiplier is larger than this, will clip the filter length to this.
                Useful for limiting filter size if data is short, because filtfilt needs 3*(2*filterLen+1) <= data_length.
        """
        self.std = std
        self.Fs = Fs
        self.kernel_sigma = std * Fs
        self.axis = axis
        if kernel_multiplier is None:
            conf = 0.99
            kernel_multiplier = norm.ppf(1 - 0.5 * (1 - conf))
        self.kernel_multiplier = kernel_multiplier
        self.causal = causal
        self.max_filterLen = max_filterLen
        if self.causal:
            sigma = self.kernel_sigma
        else:
            sigma = self.kernel_sigma / np.sqrt(2)
        m = self.kernel_multiplier
        filterLen = int(sigma * m + 0.5)
        if self.max_filterLen is not None and self.max_filterLen < filterLen:
            filterLen = self.max_filterLen
        x0 = 0
        xVals = np.arange(-filterLen, filterLen + 1, 1)
        weights = np.exp(-0.5 * (xVals - x0) ** 2 / sigma**2)
        if self.causal:
            w_norm = np.sum(weights)
        else:
            w_padded = np.concatenate(
                (np.zeros_like(weights), weights, np.zeros_like(weights))
            )
            w_norm = np.sqrt(
                np.sum(
                    convolve1d(w_padded, w_padded, mode="constant", cval=0, origin=0)
                )
            )
        weights = weights / w_norm
        self.weights = weights

    def apply(self, data, axis=None):
        if axis is None:
            axis = self.axis
        if self.causal:
            filtered_data = lfilter(self.weights, 1, data, axis=axis)
        else:
            filtered_data = filtfilt(
                self.weights, 1, data, axis=axis, method="pad", padtype="constant"
            )
        return filtered_data
