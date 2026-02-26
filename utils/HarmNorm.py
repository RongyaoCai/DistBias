import torch
import torch.nn as nn
from typing import Literal, Optional
import warnings


# You must first run: pip install pytorch_wavelets
try:
    from pytorch_wavelets import DWT1D
except ImportError:
    DWT1D = None
    print("Warning: pytorch_wavelets not found. Wavelet decomposition will not be available.")

class HarmNorm(nn.Module):
    """
    Harmonized Normalization Loss Function.
    Combines time-domain loss with a frequency/wavelet domain loss.
    The decomposition (FFT or Wavelet) components are weighted based on
    moving average statistics.
    Includes coefficient truncation via 'thresh' parameter.
    """
    def __init__(
            self,
            alpha: float = 0.9,
            beta: float = 0.6,
            gamma: float = 0.9,
            norm: Literal["l1", "l2"] = "l1",
            decomp: Literal["real_imag", "amp_phase", "err_amp_phase", "err_amp", "wavelet"] = 'real_imag',
            eps: float = 1e-8,
            thresh: Optional[int] = None,
            wavelet: Literal["db4", "haar"] = 'db4',
            wavelet_j: int = 1,            # --- New parameter for wavelet (J=1 means 1 level) ---
            use_harm: bool = True
    ):
        """
        Initializes the HarmNorm module.

        Args:
            alpha (float): Frequency weight (wt_ortho), balances time-domain and domain loss.
            beta (float): Momentum (mom), used for updating the cache moving average.
            gamma (float): Harmonized weight (wt_harm), used for domain loss weighting.
            norm (str): "l1" or "l2", specifies the orthogonal loss function.
            decomp (str): "real_imag", "amp_phase", "err_amp_phase", "err_amp" (DFT-based) or "wavelet" (DWT-based).
            eps (float): A small value to prevent division by zero in L2 normalization.
            thresh (Optional[int]): If set, truncates the decomposition coefficients to this length.
            wavelet (str): The name of the wavelet to use (e.g., 'db4', 'haar').
            wavelet_j (int): The number of decomposition levels for DWT.
            use_harm (bool): Whether to use harmonized weighting.
        """
        super(HarmNorm, self).__init__()

        self.wt_ortho = alpha
        self.wt_harm = gamma
        self.mom = beta
        self.eps = eps
        self.thresh = thresh
        self.wavelet_name = wavelet
        self.wavelet_j = wavelet_j
        self.use_harm = use_harm

        if norm not in ["l1", "l2"]:
            raise ValueError(f"Unsupported Norm type: {norm}")
        if decomp not in ["real_imag", "amp_phase", "err_amp_phase", "err_amp", "wavelet"]:
            raise ValueError(f"Unsupported Type: {decomp}")

        self.norm_type = norm
        self.decomp_type = decomp

        # --- DWT Initialization ---
        if self.decomp_type == 'wavelet':
            if DWT1D is None:
                raise ImportError(
                    "pytorch_wavelets is required for wavelet decomposition. "
                    "Please run 'pip install pytorch_wavelets'"
                )
            # DWT1D defaults: J=1, mode='symmetric'
            self.dwt = DWT1D(wave=self.wavelet_name, J=self.wavelet_j, mode='symmetric')

        # --- Cache Initialization Logic Update ---
        b_init = torch.tensor(2 * torch.pi) if self.decomp_type == "amp_phase" else None
        self.register_buffer('cache_a', None, persistent=True)
        self.register_buffer('cache_b', b_init, persistent=True)

        lf_ortho = nn.MSELoss if norm == 'l2' else nn.L1Loss
        self.lf_temp = nn.MSELoss(reduction='mean') # for temporal domain loss
        self.lf_ortho = lf_ortho(reduction='none')  # for frequency domain loss

    def _update_cache(
            self,
            cache: torch.Tensor,
            current: torch.Tensor,
            momentum: float
    ) -> torch.Tensor:
        """
        (Private) Updates the moving average cache with the current value during training mode.
        """
        current_detached = current.detach()

        if cache is None:
            # Initialize cache on the first iteration
            return current_detached
        else:
            # EMA update
            return momentum * cache + (1 - momentum) * current_detached

    def _transform_data(
            self,
            pred: torch.Tensor,
            true: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        (Private) Transforms data into the frequency or wavelet domain.
        """
        if self.decomp_type == 'real_imag':
            # DFT-based real and imaginary parts
            pred_freq = torch.fft.rfft(pred, dim=1, norm='ortho')
            true_freq = torch.fft.rfft(true, dim=1, norm='ortho')
            pred_a, pred_b = pred_freq.real, pred_freq.imag
            true_a, true_b = true_freq.real, true_freq.imag

        elif self.decomp_type == 'amp_phase':
            # DFT-based amplitude and phase parts
            pred_freq = torch.fft.rfft(pred, dim=1, norm='ortho')
            true_freq = torch.fft.rfft(true, dim=1, norm='ortho')
            pred_a, pred_b = torch.abs(pred_freq), torch.angle(pred_freq)
            true_a, true_b = torch.abs(true_freq), torch.angle(true_freq)

        elif self.decomp_type == 'err_amp_phase':
            # DFT-based error signal's amplitude and phase
            err_freq = torch.fft.rfft((pred - true), dim=1, norm='ortho')
            pred_a, pred_b = torch.abs(err_freq), torch.angle(err_freq)
            true_a, true_b = torch.zeros_like(pred_a), torch.zeros_like(pred_b)
        elif self.decomp_type == 'err_amp':
            # DFT-based error signal's amplitude only
            err_freq = torch.fft.rfft((pred - true), dim=1, norm='ortho')
            pred_a = torch.abs(err_freq)
            true_a = torch.zeros_like(pred_a)
            # Set b components to zero tensors
            pred_b = torch.zeros_like(pred_a)
            true_b = torch.zeros_like(true_a)

        elif self.decomp_type == 'wavelet':
            # DWT1D expects (B, C, L)
            # Our input is (B, L, C), so we must permute
            pred_p = pred.permute(0, 2, 1)
            true_p = true.permute(0, 2, 1)

            # (yl, yh_list) = dwt(input)
            # yl is (B, C, L_out), yh_list[0] is (B, C, L_out)
            pred_a, pred_b_list = self.dwt(pred_p)
            true_a, true_b_list = self.dwt(true_p)

            # We use yl (approximation/low-pass) as 'a'
            # We use yh_list[0] (1st level detail/high-pass) as 'b'
            pred_b = pred_b_list[0]
            true_b = true_b_list[0]

            # Permute back to (B, L_out, C) to match FFT consistency
            pred_a = pred_a.permute(0, 2, 1)
            pred_b = pred_b.permute(0, 2, 1)
            true_a = true_a.permute(0, 2, 1)
            true_b = true_b.permute(0, 2, 1)

        else:
            # a fallback to prevent UnboundLocalError
            raise ValueError(f"Invalid decomp_type: {self.decomp_type}")

        return pred_a, pred_b, true_a, true_b

    def _freq_loss(
            self,
            pred: torch.Tensor,
            true: torch.Tensor,
            update_cache: bool = True
    ) -> torch.Tensor:
        """
        (Private) Calculates the weighted frequency/decomposition domain loss.
        """
        pred_a, pred_b, true_a, true_b = self._transform_data(pred, true)

        # Truncation happens before all subsequent calculations (incl. cache update)
        if (self.thresh is not None) and (0 < self.thresh <= pred_a.shape[1]):
            # Truncate along the decomposed "length" dimension (dim=1)
            # Slicing is safe even if self.thresh > x_a.shape[1]
            thresh = min(self.thresh, pred_a.shape[1])
            warnings.warn(f'Threshold above the length of sample {pred_a.shape[1]}.') if self.thresh > pred_a.shape[1] else None
            pred_a, pred_b = pred_a[:, :thresh, :], pred_b[:, :thresh, :]
            true_a, true_b = true_a[:, :thresh, :], true_b[:, :thresh, :]

        # Calculate base losses
        loss_a = self.lf_ortho(pred_a, true_a)
        loss_b = self.lf_ortho(pred_b, true_b)

        # Apply harmonized weighting if enabled
        if self.use_harm and self.wt_harm > 0.0:
            # Update caches with current batch statistics
            if update_cache:
                # true_a and true_b are already truncated here
                # so cache_a and cache_b will be initialized with and maintain shape (thresh, C)
                self.cache_a = self._update_cache(self.cache_a, torch.mean(true_a, dim=0), self.mom)

                # --- Updated logic for cache_b ---
                if self.decomp_type in ['real_imag', 'wavelet', 'err_amp']:
                    # Only update cache_b in 'real_imag', 'wavelet' and 'err_amp' modes
                    self.cache_b = self._update_cache(self.cache_b, torch.mean(true_b, dim=0), self.mom)

            cache_a_expanded = self.cache_a.unsqueeze(0)
            cache_b_expanded = self.cache_b.unsqueeze(0)

            if self.norm_type == 'l1':
                loss_a = loss_a * (1 + self.wt_harm * cache_a_expanded)
                loss_b = loss_b * (1 + self.wt_harm * cache_b_expanded)
            else:  # self.norm_type == 'l2'
                loss_a = loss_a * (1 + self.wt_harm / (cache_a_expanded + self.eps))
                loss_b = loss_a * (1 + self.wt_harm / (cache_b_expanded + self.eps))

        return torch.mean(loss_a + loss_b)

    def forward(
            self,
            pred: torch.Tensor,
            true: torch.Tensor,
            update_cache: bool = True
    ) -> torch.Tensor:
        """
        Calculate the total loss.
        Args:
            pred (torch.Tensor): Predictions, shape (B, L, C)
            true (torch.Tensor): Ground truth, shape (B, L, C)
            update_cache (bool): Whether to update the moving average cache.
        Returns:
            torch.Tensor: The scalar total loss
        """
        l_temp = self.lf_temp(pred, true)
        l_ortho = self._freq_loss(pred, true, update_cache)

        l_total = (1.0 - self.wt_ortho) * l_temp + self.wt_ortho * l_ortho

        return l_total



if __name__ == "__main__":
    # Example usage
    batch_size = 4
    signal_length = 1024 # Original length
    channels = 2

    # rFFT length is 1024 // 2 + 1 = 513
    # We only care about the first 100 frequency components
    freq_truncate_length = 100

    predictions = torch.randn(batch_size, signal_length, channels)
    targets = torch.randn(batch_size, signal_length, channels)

    # --- 1. FFT (amp_phase) Test ---
    print("--- Testing FFT (amp_phase) ---")
    harmnorm_fft = HarmNorm(
        alpha=0.9,
        beta=0.6,
        gamma=0.9,
        norm="l1",
        decomp="err_amp",
        thresh=freq_truncate_length,
        use_harm=True
    )
    loss_value_fft = harmnorm_fft(predictions, targets)
    print(f"FFT Loss: {loss_value_fft.item()}")
    print(f"FFT cache_a shape: {harmnorm_fft.cache_a.shape}") # (100, 1)
    # print(f"FFT cache_b value: {harmnorm_fft.cache_b}") # 1.0

    print("\n" + "="*30 + "\n")

    # --- 2. Wavelet (DWT) Test ---
    if DWT1D is not None:
        print("--- Testing DWT (wavelet) ---")

        # DWT (J=1, db4) L_out is approx L_in / 2
        # (1024 + 2*pad - filter_len + 1) // 2
        # db4 filter_len is 8. pad = 8-1 = 7. (1024 + 14 - 8 + 1) // 2 = 515
        # We will truncate to 100 coefficients
        wavelet_truncate_length = 100

        harmnorm_dwt = HarmNorm(
            alpha=0.9,
            beta=0.6,
            gamma=0.9,
            norm="l1",
            decomp="wavelet",
            wavelet='db4',
            wavelet_j=1,
            thresh=wavelet_truncate_length
        )
        loss_value_dwt = harmnorm_dwt(predictions, targets)

        print(f"DWT 'db4' J=1 Loss: {loss_value_dwt.item()}")

        # Cache shapes should now be (thresh, C)
        print(f"DWT cache_a shape: {harmnorm_dwt.cache_a.shape}") # (100, 1)
        print(f"DWT cache_b shape: {harmnorm_dwt.cache_b.shape}") # (100, 1)
    else:
        print("--- Skipping DWT (wavelet) test ---")
        print("pytorch_wavelets is not installed. Run 'pip install pytorch_wavelets'")