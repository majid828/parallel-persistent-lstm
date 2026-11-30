from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.inputlayer import InputLayer
from neuralhydrology.modelzoo.head import get_head
from neuralhydrology.modelzoo.basemodel import BaseModel
from neuralhydrology.utils.config import Config
from neuralhydrology.utils.persistentutils import input_steps_valid, skips_missing_inputs


def lstm_skipping_missing_steps(lstm: nn.LSTM, x: torch.Tensor, valid: torch.Tensor,
                                hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
    """Run `lstm` over x [L, B, F] so that every row skips the time steps where valid [L, B] is False.

    At a skipped step a row's (h, c) is left unchanged; at the other steps the row is computed exactly as by an LSTM
    that only sees that row's valid steps, in their order. No input is filled in for a skipped step: the time axis is
    cut where any row changes between valid and missing, every piece is run as one batch (cuDNN), and for each row the
    piece's result is kept only if the row is valid there. (The inputs at missing steps are replaced by 0 only so that
    they cannot produce NaN values or NaN gradients; every result computed from them is discarded.)

    Returns (output [L, B, H], (h_n, c_n)). The output is 0 at skipped steps, a finite placeholder that the caller
    must mask (PersistentLSTMModel sets every prediction there to NaN); it is not a prediction.
    """
    L, B = int(x.shape[0]), int(x.shape[1])
    if hidden_state is None:
        shape = (lstm.num_layers, B, lstm.hidden_size)
        h, c = x.new_zeros(shape), x.new_zeros(shape)
    else:
        h, c = hidden_state
    valid = valid.to(torch.bool)
    x = torch.where(valid.unsqueeze(-1), x, torch.zeros_like(x))
    change = torch.nonzero((valid[1:] != valid[:-1]).any(dim=1)).flatten() + 1
    bounds = [0] + change.tolist() + [L]
    outputs = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        out, (h_new, c_new) = lstm(x[start:end], (h, c))
        row_valid = valid[start].view(1, B, 1)  # constant over [start, end) for every row
        h = torch.where(row_valid, h_new, h)
        c = torch.where(row_valid, c_new, c)
        outputs.append(torch.where(row_valid, out, torch.zeros_like(out)))
    return torch.cat(outputs, dim=0), (h, c)


class PersistentLSTMModel(BaseModel):
    """
    Persistent-state single-frequency LSTM, NH-style.

    - Uses the same InputLayer + head design as CudaLSTM.
    - Supports carrying hidden state across segments/batches via
      the `hidden_state` argument and the `"hidden_state"` output key.
    - Without a `hidden_state` argument a forward pass starts from the zero state, like CudaLSTM. Training and
      evaluation with `model: persistentlstm` always use the persistent-state method: the config must set
      `persistent_state: true` (checked by utils.persistentutils.validate_persistent_config).

    Assumptions:
    - Single frequency (persistent-state runs are validated by utils.persistentutils.validate_persistent_config).
    - Static attributes, if configured, are concatenated to the dynamic inputs at every time step by the
      InputLayer, exactly as in CudaLSTM. In persistent training the basin's static vector is reattached after
      flattening (manuscript Eq. 9).
    - `hidden_state=None` starts from PyTorch's default zero state (init() in manuscript Eq. 11).
    """

    # Parts that can be finetuned (same pattern as CudaLSTM)
    module_parts = ["embedding_net", "lstm", "head"]

    def __init__(self, cfg: Config):
        super().__init__(cfg=cfg)

        # Embedding layer for dynamic (and optionally static) inputs
        self.embedding_net = InputLayer(cfg)

        # Core LSTM (seq_first, batch_second as in CudaLSTM)
        self.lstm = nn.LSTM(
            input_size=self.embedding_net.output_size,
            hidden_size=cfg.hidden_size,
        )

        # Dropout + head, same as in CudaLSTM
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size, n_out=self.output_size)

        # Optional forget-gate bias initialisation (NH style)
        self._reset_parameters()

        # Whether the trainer/tester keep the state between segments/batches
        # (the logic lives in BaseTrainer._train_epoch and BaseTester._evaluate_persistent_match_training_with_flatten)
        self.persistent_state = getattr(cfg, "persistent_state", False)

        # persistent_gap_handling 'carry': skip time steps with missing dynamic inputs (state unchanged, no prediction)
        self.skip_missing_inputs = skips_missing_inputs(cfg)

    def _reset_parameters(self):
        """Special initialization of certain model weights (same as CudaLSTM)."""
        if self.cfg.initial_forget_bias is not None:
            # Set forget gate bias of first layer to a positive value
            self.lstm.bias_hh_l0.data[
                self.cfg.hidden_size : 2 * self.cfg.hidden_size
            ] = self.cfg.initial_forget_bias

    def forward(
        self,
        data: Dict[str, torch.Tensor | Dict[str, torch.Tensor]],
        hidden_state=None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional persistent hidden state.

        Parameters
        ----------
        data : dict
            NH batch dictionary (after BaseModel.pre_model_hook).
        hidden_state : tuple(h, c) or None
            If provided, it is passed as `hx` to the LSTM so that the sequence
            continues from a previous state (persistent mode).
            Shape must be:
                h: [num_layers, batch, hidden_size]
                c: [num_layers, batch, hidden_size]

        Returns
        -------
        dict
            NH-style output dict including:
              - 'y_hat': [batch, seq, n_targets]
              - 'lstm_output': [batch, seq, hidden_size]
              - 'h_n': [batch, 1, hidden_size] (last hidden per layer)
              - 'c_n': [batch, 1, hidden_size] (last cell per layer)
              - 'hidden_state': (h, c) in LSTM-native shape [layers, batch, hidden]
              - 'input_valid': [batch, seq] bool, only if some time steps were skipped because a dynamic input is
                missing (persistent_gap_handling 'carry'); every output is NaN at those steps.
        """
        # Build embedded dynamic inputs (and static if present) in NH format:
        # x_d: [seq_len, batch_size, input_dim]
        x_d = self.embedding_net(data)

        # persistent_gap_handling 'carry': steps with a missing dynamic input are skipped. A batch without missing
        # inputs takes exactly the original path below, so complete data give identical results.
        valid = input_steps_valid(data) if self.skip_missing_inputs else None
        if valid is not None and bool(valid.all()):
            valid = None

        # LSTM forward
        if valid is not None:
            lstm_output, (h_n, c_n) = lstm_skipping_missing_steps(self.lstm, x_d, valid.transpose(0, 1),
                                                                  hidden_state)
        elif hidden_state is None:
            lstm_output, (h_n, c_n) = self.lstm(x_d)
        else:
            lstm_output, (h_n, c_n) = self.lstm(x_d, hx=hidden_state)

        # Convert to [batch, seq, hidden] for the head, like CudaLSTM does
        lstm_output_b = lstm_output.transpose(0, 1)  # [B, L, H]
        h_n_b = h_n.transpose(0, 1)                  # [B, num_layers, H]
        c_n_b = c_n.transpose(0, 1)                  # [B, num_layers, H]

        # Core prediction dict
        pred = {
            "lstm_output": lstm_output_b,
            "h_n": h_n_b,
            "c_n": c_n_b,
            # This is what BaseTrainer/tester use to carry state:
            # keep LSTM-native layout (layers, batch, hidden) so they can reuse it.
            "hidden_state": (h_n, c_n),
        }

        # Add head outputs (y_hat etc.)
        pred.update(self.head(self.dropout(lstm_output_b)))

        if valid is not None:
            # No prediction where the inputs are missing: every [B, L, ...] output is NaN there. (The head ran on a
            # finite placeholder at those steps; masking afterwards keeps the gradients of the valid steps finite.)
            for key, value in list(pred.items()):
                if key in ("h_n", "c_n"):  # final states [B, layers, H], not time series
                    continue
                if torch.is_tensor(value) and value.dim() >= 2 and tuple(value.shape[:2]) == tuple(valid.shape):
                    keep = valid.reshape(*valid.shape, *([1] * (value.dim() - 2)))
                    pred[key] = torch.where(keep, value, torch.full_like(value, float("nan")))
            pred["input_valid"] = valid

        return pred
