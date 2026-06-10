"""
model.py  —  custom CNN + LSTM (trained entirely from scratch)
==============================================================

Architecture
------------
For each video we have a clip of shape ``(B, T, C, H, W)`` = ``(B, 25, 3, 250, 250)``.

1.  **CNNFeatureExtractor** – a small, from-scratch convolutional network (NO
    ResNet / EfficientNet / ImageNet weights of any kind).  It maps a single
    ``(3, 250, 250)`` frame to a compact feature vector of size
    ``cnn_feature_dim`` (default 256).

2.  We fold the time dimension into the batch (``B*T`` frames) and run them
    through the CNN in one shot – far more GPU-efficient than a python loop over
    25 timesteps – then unfold back to ``(B, T, feat)``.

3.  **nn.LSTM** consumes the per-frame feature sequence and models temporal
    dynamics.  We take the final layer's last hidden state as the clip summary.

4.  A small classifier head produces ``num_classes`` logits.  We return
    *logits* (not softmax) – ``CrossEntropyLoss`` applies log-softmax internally,
    which is numerically safer.  ``predict_proba`` is provided for inference.

Memory-conscious design choices (for the 5 GB Quadro P2000)
-----------------------------------------------------------
*   A **strided stem** (stride-2 conv) immediately halves the spatial size from
    250→125 before any expensive 32-channel activation is materialised.  That
    single decision is the biggest VRAM saver at this input resolution.
*   Aggressive 2x2 max-pooling after every block keeps activation maps small.
*   ``AdaptiveAvgPool2d(1)`` collapses spatial dims so the feature size is
    independent of the (already small) final resolution.
*   BatchNorm + modest channel counts keep the parameter count tiny (a few M),
    so the model trains comfortably under 5 GB with AMP + small batches.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG


# --------------------------------------------------------------------------- #
# CNN building block                                                          #
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    """Conv → BatchNorm → ReLU → (optional) MaxPool.

    A deliberately plain block built from standard PyTorch layers – this is our
    own design, not a borrowed backbone.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        pool: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.bn(self.conv(x))))


# --------------------------------------------------------------------------- #
# CNN feature extractor                                                       #
# --------------------------------------------------------------------------- #
class CNNFeatureExtractor(nn.Module):
    """From-scratch CNN: (3, 250, 250) → (cnn_feature_dim,).

    Spatial trace with default channels (32, 64, 128, 256) and 250px input::

        input            3 x 250 x 250
        stem  (s=2,pool) 32 x  62 x  62
        block 64         64 x  31 x  31
        block 128       128 x  15 x  15
        block 256       256 x   7 x   7
        adaptive avg     256 x   1 x   1  -> 256-d vector -> fc -> feature_dim
    """

    def __init__(
        self,
        in_channels: int,
        channels: Tuple[int, ...],
        feature_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        assert len(channels) >= 2, "need at least a stem + one block"

        layers: List[nn.Module] = []
        # Stem: stride-2 conv AND a pool → 4x spatial downsample up front, which
        # is what makes 250px input affordable on 5 GB of VRAM.
        layers.append(ConvBlock(in_channels, channels[0], stride=2, pool=True))
        # Remaining blocks: stride-1 conv + 2x2 pool each.
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            layers.append(ConvBlock(in_ch, out_ch, stride=1, pool=True))
        self.features = nn.Sequential(*layers)

        self.gap = nn.AdaptiveAvgPool2d(1)  # -> (N, channels[-1], 1, 1)
        self.head = nn.Sequential(
            nn.Flatten(),                    # (N, channels[-1])
            nn.Dropout(dropout),
            nn.Linear(channels[-1], feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return self.head(x)


# --------------------------------------------------------------------------- #
# Full CNN-LSTM classifier                                                    #
# --------------------------------------------------------------------------- #
class CNNLSTM(nn.Module):
    """Per-frame CNN features → LSTM over time → linear classifier."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = CFG.channels,
        cnn_channels: Tuple[int, ...] = CFG.cnn_channels,
        cnn_feature_dim: int = CFG.cnn_feature_dim,
        lstm_hidden_size: int = CFG.lstm_hidden_size,
        lstm_num_layers: int = CFG.lstm_num_layers,
        bidirectional: bool = CFG.bidirectional,
        dropout: float = CFG.dropout,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cnn = CNNFeatureExtractor(
            in_channels, tuple(cnn_channels), cnn_feature_dim, dropout
        )
        self.lstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            # Inter-layer dropout only applies when num_layers > 1.
            dropout=dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out = lstm_hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out, lstm_out // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_out // 2, num_classes),
        )
        self._init_weights()

    # ------------------------------------------------------------------ #
    def _init_weights(self) -> None:
        """Sensible from-scratch initialisation (no pretrained weights)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Orthogonal init for LSTM recurrent weights helps gradient flow.
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, T, C, H, W) → logits (B, num_classes)."""
        b, t, c, h, w = x.shape
        # Fold time into batch so the CNN processes all B*T frames at once.
        x = x.reshape(b * t, c, h, w)
        feats = self.cnn(x)                     # (B*T, feature_dim)
        feats = feats.view(b, t, -1)            # (B, T, feature_dim)

        out, (h_n, _c_n) = self.lstm(feats)     # out: (B, T, hidden*dir)
        if self.lstm.bidirectional:
            # Concatenate the last forward and backward hidden states.
            last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            last = h_n[-1]                       # final layer's last hidden state
        return self.classifier(last)             # (B, num_classes) logits

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities (B, num_classes)."""
        return F.softmax(self.forward(x), dim=1)


# --------------------------------------------------------------------------- #
# Factory + parameter counting                                                #
# --------------------------------------------------------------------------- #
def build_model(num_classes: int) -> CNNLSTM:
    """Construct the model straight from the global config."""
    return CNNLSTM(num_classes=num_classes)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    # Quick shape / memory smoke test on CPU.
    m = build_model(num_classes=7)
    counts = count_parameters(m)
    print(f"Parameters: {counts['trainable']:,} trainable / {counts['total']:,} total")
    dummy = torch.randn(2, CFG.seq_len, CFG.channels, CFG.image_size, CFG.image_size)
    out = m(dummy)
    print(f"input  {tuple(dummy.shape)} -> logits {tuple(out.shape)}")
    print(f"proba sums (should be ~1): {m.predict_proba(dummy).sum(1).tolist()}")
