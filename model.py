"""
model.py
--------
Complete from-scratch implementation of the ECAPA-TDNN speaker embedding
extractor, following exactly the architecture described in:

    Desplanques, Thienpondt, Demuynck — "ECAPA-TDNN: Emphasized Channel
    Attention, Propagation and Aggregation in TDNN Based Speaker
    Verification," Interspeech 2020. arXiv:2005.07143v3.

Architecture overview (C = number of channels, typically 512):

    Input MFCCs  [B, 80, T]
         |
    Conv1d (k=5, d=1) + BN + ReLU  -->  [B, C, T]   (x0)
         |
    SE-Res2Block (k=3, d=2)  -->  [B, C, T]   (x1)
         |
    SE-Res2Block (k=3, d=3)  -->  [B, C, T]   (x2)   input = x0+x1
         |
    SE-Res2Block (k=3, d=4)  -->  [B, C, T]   (x3)   input = x0+x1+x2
         |
    MFA: concat(x1,x2,x3) → Conv1d(k=1) + BN + ReLU  -->  [B, 1536, T]
         |
    Attentive Statistics Pooling (channel+context-dependent)  -->  [B, 3072]
         |
    BN + Linear + BN  -->  [B, 192]   <-- speaker embedding
         |
    AAM-Softmax (training only, lives in loss.py)  -->  [B, num_speakers]

For verification inference: extract the 192-dim embedding from two utterances
and compute their cosine similarity.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Sub-modules
# ===========================================================================


class SEModule(nn.Module):
    """
    1-D Squeeze-and-Excitation module.

    Computes a global channel descriptor via temporal average pooling
    (the "squeeze" step), then produces per-channel scaling weights
    through a small two-layer bottleneck MLP (the "excitation" step).
    These weights are multiplied back onto the input feature map to
    suppress irrelevant channels (e.g., noise dimensions) and amplify
    speaker-discriminative channels (e.g., formant-related dimensions).

    For short-duration speech this is especially important: with only
    1-2 seconds of audio the model must rapidly decide which channels
    carry the most reliable speaker information.

    Reference: Hu et al., "Squeeze-and-Excitation Networks," CVPR 2018.

    Args:
        channels  (int): Number of input / output channels C.
        bottleneck (int): Internal bottleneck dimension R (R < C).
    """

    def __init__(self, channels: int, bottleneck: int = 128):
        super(SEModule, self).__init__()

        self.se = nn.Sequential(
            # Squeeze: collapse the time axis to a single descriptor per channel.
            nn.AdaptiveAvgPool1d(1),        # [B, C, T] -> [B, C, 1]
            nn.Flatten(),                    # [B, C, 1] -> [B, C]
            # Excitation: two-layer bottleneck MLP.
            nn.Linear(channels, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, channels),
            nn.Sigmoid(),                   # output in [0, 1] per channel
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature map [B, C, T].
        Returns:
            Channel-rescaled feature map [B, C, T].
        """
        # se(x) has shape [B, C]; unsqueeze to broadcast over time axis.
        return x * self.se(x).unsqueeze(2)


class Res2Conv1dReluBN(nn.Module):
    """
    1-D Res2Net convolutional block with ReLU + BatchNorm.

    The input channel dimension is divided into `scale` groups of width
    `width = channels // scale`. The groups are processed sequentially:

        y[0]  = x_group[0]                          (pass-through)
        y[1]  = Conv(x_group[1])
        y[2]  = Conv(x_group[2] + y[1])
        y[k]  = Conv(x_group[k] + y[k-1])

    This hierarchy creates an effective receptive field that grows with
    each group, capturing speaker features at multiple temporal scales
    simultaneously within a single block — important when the total
    available signal is only 1-2 seconds long.

    Reference: Gao et al., "Res2Net: A New Multi-scale Backbone
               Architecture," IEEE TPAMI 2019.

    Args:
        in_channels  (int): Total input channels (must be divisible by scale).
        out_channels (int): Total output channels (must be divisible by scale).
        kernel_size  (int): Conv kernel size for each branch.
        dilation     (int): Dilation of each branch convolution.
        scale        (int): Number of feature groups s. Paper uses s=8.
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int = 3,
        dilation:     int = 1,
        scale:        int = 8,
    ):
        super(Res2Conv1dReluBN, self).__init__()

        assert in_channels  % scale == 0, "in_channels must be divisible by scale"
        assert out_channels % scale == 0, "out_channels must be divisible by scale"

        self.scale = scale
        self.width = out_channels // scale

        # One independent conv per branch (scale-1 because branch 0 is a
        # pass-through with no learned parameters).
        padding = (kernel_size - 1) * dilation // 2
        self.convs = nn.ModuleList([
            nn.Conv1d(
                self.width,
                self.width,
                kernel_size,
                dilation=dilation,
                padding=padding,
            )
            for _ in range(scale - 1)
        ])
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(self.width) for _ in range(scale - 1)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input [B, in_channels, T].
        Returns:
            Multi-scale output [B, out_channels, T].
        """
        # Split channel dim into 'scale' equally-sized slices.
        branches = torch.split(x, self.width, dim=1)  # list of [B, width, T]

        outputs = []
        for i in range(self.scale):
            if i == 0:
                # Pass-through branch: no convolution applied.
                y = branches[i]
            elif i == 1:
                # First learnable branch: standalone convolution.
                y = F.relu(self.bns[i - 1](self.convs[i - 1](branches[i])))
            else:
                # Subsequent branches: add the previous output before conv.
                # This creates the hierarchical residual structure.
                y = F.relu(
                    self.bns[i - 1](self.convs[i - 1](branches[i] + outputs[-1]))
                )
            outputs.append(y)

        return torch.cat(outputs, dim=1)  # [B, out_channels, T]


class SE_Res2Block(nn.Module):
    """
    The fundamental building block of ECAPA-TDNN.

    Combines four ideas:
      1. Two 1x1 convolutions acting as channel projectors (reduce then restore).
      2. A Res2Net multi-scale dilated convolution for hierarchical temporal
         feature extraction at the given dilation factor.
      3. Batch Normalization + ReLU after each convolution step.
      4. An SE module to dynamically re-weight channels using global context.
      5. A residual (skip) connection from block input to block output.

    Three of these blocks with dilation d = 2, 3, 4 are stacked so that
    each block sees a progressively wider temporal context without increasing
    the parameter count.

    Args:
        in_channels   (int): Number of input channels.
        out_channels  (int): Number of output channels.
        kernel_size   (int): Kernel size of the Res2Net conv (k=3 in paper).
        dilation      (int): Dilation of the Res2Net conv (2, 3, or 4).
        scale         (int): Res2Net scale dimension s (s=8 in paper).
        se_bottleneck (int): Bottleneck dim of the SE module (128 in paper).
    """

    def __init__(
        self,
        in_channels:   int,
        out_channels:  int,
        kernel_size:   int,
        dilation:      int,
        scale:         int = 8,
        se_bottleneck: int = 128,
    ):
        super(SE_Res2Block, self).__init__()

        # 1x1 projection: mix and potentially reduce channels before Res2Net.
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn1   = nn.BatchNorm1d(out_channels)

        # Multi-scale dilated conv: the core temporal feature extractor.
        self.res2conv = Res2Conv1dReluBN(
            out_channels, out_channels, kernel_size, dilation, scale
        )

        # 1x1 projection: restore the original channel count.
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.bn3   = nn.BatchNorm1d(out_channels)

        # SE module: dynamically re-weight channels based on global utterance
        # statistics. This is the single most impactful component (ablation B.1
        # shows 25.7% relative EER degradation without it).
        self.se = SEModule(out_channels, bottleneck=se_bottleneck)

        # Residual (skip) connection: if dimensions differ, apply a learnable
        # 1x1 conv; otherwise use an identity mapping.
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map [B, in_channels, T].
        Returns:
            Output feature map [B, out_channels, T].
        """
        residual = self.residual(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.res2conv(out)
        out = F.relu(self.bn3(self.conv3(out)))
        out = self.se(out)

        return out + residual


class AttentiveStatsPooling(nn.Module):
    """
    Channel- and context-dependent attentive statistics pooling.

    This module collapses the variable-length frame sequence [B, C, T] into
    a fixed-length utterance descriptor [B, 2C] by computing attention-weighted
    mean and standard deviation, independently for each channel.

    Two key enhancements over basic attentive statistics pooling:

    1. Channel-dependence: Each channel c has its own softmax weight
       alpha(t, c) over time, computed from a channel-specific linear layer.
       Channel c may decide vowel frames are most informative; channel c'
       may focus on fricative frames. This is crucial for very short clips
       where temporal diversity is low.

    2. Context-awareness: The attention score for frame t is computed from
       [h_t, global_mean(h), global_std(h)]. The global statistics act as a
       "zoom-out" signal: the attention adapts to overall recording conditions
       (noise level, room acoustics) even when considering each frame locally.

    Mathematical formulation (per the paper):
        e(t,c)     = v_c^T * tanh(W * [h_t; mean(h); std(h)] + b) + k_c
        alpha(t,c) = softmax_t( e(t,c) )
        mu_c       = sum_t( alpha(t,c) * h(t,c) )
        sigma_c    = sqrt( sum_t(alpha(t,c) * h(t,c)^2) - mu_c^2 )
        output     = [mu_1,...,mu_C, sigma_1,...,sigma_C]   shape [2C]

    Args:
        channels      (int): Number of input channels C.
        attention_dim (int): Bottleneck dim R of the shared attention projection.
    """

    def __init__(self, channels: int, attention_dim: int = 128):
        super(AttentiveStatsPooling, self).__init__()

        # The attention network receives [h_t || global_mean || global_std]
        # so the input size is 3*C.
        # Output size is C (one scalar attention score per channel per frame).
        self.attention = nn.Sequential(
            nn.Conv1d(channels * 3, attention_dim, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(attention_dim, channels, kernel_size=1),
            # Softmax over the time dimension (dim=2) so that for each channel
            # the weights alpha(t,c) sum to 1 across all frames T.
            nn.Softmax(dim=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Frame-level features [B, C, T].
        Returns:
            Utterance descriptor [B, 2C].
        """
        # Compute global (unweighted) statistics and broadcast across time.
        global_mean = x.mean(dim=2, keepdim=True).expand_as(x)  # [B, C, T]
        global_std  = x.std( dim=2, keepdim=True).expand_as(x)  # [B, C, T]

        # Concatenate local frame features with global context.
        context = torch.cat([x, global_mean, global_std], dim=1)  # [B, 3C, T]

        # Per-channel, per-frame attention weights (already softmax-normalized).
        alpha = self.attention(context)  # [B, C, T]

        # Weighted mean for each channel.
        mu    = (alpha * x).sum(dim=2)                              # [B, C]

        # Weighted variance → std. The small epsilon avoids sqrt of zero.
        sigma = torch.sqrt(
            (alpha * x.pow(2)).sum(dim=2) - mu.pow(2) + 1e-9
        )                                                            # [B, C]

        # Concatenate mean and std as the final pooled utterance representation.
        return torch.cat([mu, sigma], dim=1)  # [B, 2C]


# ===========================================================================
# Full ECAPA-TDNN model
# ===========================================================================


class ECAPA_TDNN(nn.Module):
    """
    Full ECAPA-TDNN speaker embedding extractor.

    This implements the complete architecture from the paper with the
    summed residual connections (experiment C.3 variant, which the authors
    chose for the final system based on SdSV 2020 results).

    The model is designed to:
      - Accept variable-length input (any number of frames T).
      - Produce a fixed 192-dimensional speaker embedding.
      - Be fine-tuned from a pretrained checkpoint for short-duration audio.

    For verification, embeddings from two utterances are L2-normalized and
    their cosine similarity is used as the verification score.

    Args:
        input_size    (int): Acoustic feature dimension (80 for MFCC).
        channels      (int): Number of channels C. Use 512 (6.2M params) or
                             1024 (14.7M params).
        embedding_dim (int): Final embedding dimension (192 in the paper).
        num_speakers  (int): Number of training speakers. Used to initialize
                             the shape but AAM-Softmax lives in loss.py.
        se_bottleneck (int): SE module bottleneck R (128 in paper).
        attention_dim (int): Attentive pooling bottleneck (128 in paper).
        scale         (int): Res2Net branches s (8 in paper).
    """

    def __init__(
        self,
        input_size:    int = 80,
        channels:      int = 512,
        embedding_dim: int = 192,
        num_speakers:  int = 1211,
        se_bottleneck: int = 128,
        attention_dim: int = 128,
        scale:         int = 8,
    ):
        super(ECAPA_TDNN, self).__init__()

        self.channels      = channels
        self.embedding_dim = embedding_dim

        # ----------------------------------------------------------------
        # Initial convolutional layer
        # Kernel size 5, dilation 1: captures local phoneme-level patterns.
        # ----------------------------------------------------------------
        self.conv1 = nn.Conv1d(
            input_size, channels,
            kernel_size=5, dilation=1, padding=2
        )
        self.bn1 = nn.BatchNorm1d(channels)

        # ----------------------------------------------------------------
        # Three SE-Res2Blocks with summed residual connections.
        #
        # The summed residual scheme (used in the final ECAPA-TDNN):
        #   x1 = Block1(x0)
        #   x2 = Block2(x0 + x1)           -- x2's input sees both x0 and x1
        #   x3 = Block3(x0 + x1 + x2)      -- x3's input sees all previous
        #
        # This propagates low-level features (x0, x1) into deeper blocks,
        # which the authors found beneficial for cross-domain generalization
        # (demonstrated in the SdSV 2020 Short-Duration Verification challenge
        # — precisely the task we are fine-tuning for).
        # ----------------------------------------------------------------
        self.block1 = SE_Res2Block(
            channels, channels, kernel_size=3, dilation=2,
            scale=scale, se_bottleneck=se_bottleneck
        )
        self.block2 = SE_Res2Block(
            channels, channels, kernel_size=3, dilation=3,
            scale=scale, se_bottleneck=se_bottleneck
        )
        self.block3 = SE_Res2Block(
            channels, channels, kernel_size=3, dilation=4,
            scale=scale, se_bottleneck=se_bottleneck
        )

        # ----------------------------------------------------------------
        # Multi-layer Feature Aggregation (MFA).
        #
        # Concatenate outputs from all three SE-Res2Blocks along the channel
        # axis → 3*C channels. A 1x1 convolution maps this to 1536 channels
        # before the pooling layer. This fixed output of 1536 is chosen so
        # that the pooling layer output (3072 = 2 * 1536) remains the same
        # regardless of whether C=512 or C=1024.
        # ----------------------------------------------------------------
        self.mfa_conv = nn.Conv1d(channels * 3, 1536, kernel_size=1)
        self.mfa_bn   = nn.BatchNorm1d(1536)

        # ----------------------------------------------------------------
        # Attentive Statistics Pooling.
        # Input: [B, 1536, T]  Output: [B, 3072]
        # ----------------------------------------------------------------
        self.pooling = AttentiveStatsPooling(channels=1536, attention_dim=attention_dim)

        # ----------------------------------------------------------------
        # Embedding projection layers.
        # BN → Linear(3072, 192) → BN
        # The output of the second BN is the speaker embedding used for
        # verification (cosine similarity in embedding space).
        # ----------------------------------------------------------------
        self.embedding_bn1 = nn.BatchNorm1d(3072)
        self.embedding_fc  = nn.Linear(3072, embedding_dim)
        self.embedding_bn2 = nn.BatchNorm1d(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the full ECAPA-TDNN.

        Args:
            x: Input acoustic features [B, input_size, T].
               For 1-second audio at 16 kHz / 10ms hop → T ≈ 100 frames.
               For 2-second audio → T ≈ 200 frames.

        Returns:
            Speaker embedding [B, embedding_dim].
            During training this is passed to AAMSoftmax in loss.py.
            During inference this is L2-normalized for cosine similarity.
        """
        # Initial conv: extract local temporal patterns.
        x0 = F.relu(self.bn1(self.conv1(x)))  # [B, C, T]

        # SE-Res2Blocks with summed residual connections.
        x1 = self.block1(x0)           # [B, C, T]
        x2 = self.block2(x0 + x1)      # [B, C, T]
        x3 = self.block3(x0 + x1 + x2) # [B, C, T]

        # Multi-layer Feature Aggregation.
        x_agg = torch.cat([x1, x2, x3], dim=1)          # [B, 3C, T]
        x_agg = F.relu(self.mfa_bn(self.mfa_conv(x_agg))) # [B, 1536, T]

        # Attentive statistics pooling → fixed-length utterance vector.
        x_pool = self.pooling(x_agg)  # [B, 3072]

        # Embedding projection.
        x_emb = self.embedding_bn1(x_pool)
        x_emb = self.embedding_fc(x_emb)    # [B, 192]
        x_emb = self.embedding_bn2(x_emb)

        return x_emb

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract L2-normalized speaker embeddings for verification.

        L2 normalization ensures that cosine similarity = dot product,
        which is both faster and numerically cleaner.

        Args:
            x: MFCCs [B, input_size, T]. Can be computed by compute_features().
        Returns:
            Unit-norm embedding [B, embedding_dim].
        """
        with torch.no_grad():
            emb = self.forward(x)
            return F.normalize(emb, p=2, dim=1)

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ===========================================================================
# Feature extraction utility
# ===========================================================================


class MFCCExtractor(nn.Module):
    """
    Differentiable 80-dimensional MFCC feature extractor matching the
    setup described in the ECAPA-TDNN paper:
      - 25 ms Hamming window
      - 10 ms frame shift
      - 80 Mel filterbanks
      - Cepstral mean subtraction (per-utterance normalization)

    This is implemented as an nn.Module so it can optionally run on GPU
    and be included in the computational graph during training if needed.

    Args:
        sample_rate (int): Audio sample rate. Must be 16000.
        n_mfcc      (int): Number of MFCC coefficients. Paper uses 80.
    """

    def __init__(self, sample_rate: int = 16000, n_mfcc: int = 80):
        super(MFCCExtractor, self).__init__()

        import torchaudio.transforms as T

        win_length = int(sample_rate * 0.025)  # 25 ms
        hop_length = int(sample_rate * 0.010)  # 10 ms

        self.mfcc_transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft":      512,
                "win_length": win_length,
                "hop_length": hop_length,
                "n_mels":     n_mfcc,
                "f_min":      20,
                "f_max":      sample_rate // 2,
            },
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract MFCCs from a waveform and apply cepstral mean subtraction.

        Args:
            waveform: Raw audio [B, 1, T_samples] or [B, T_samples].
        Returns:
            MFCC features [B, n_mfcc, T_frames].
        """
        if waveform.dim() == 3:
            waveform = waveform.squeeze(1)  # [B, T_samples]

        # Compute MFCC: output shape [B, n_mfcc, T_frames].
        features = self.mfcc_transform(waveform)

        # Cepstral Mean Subtraction (CMS): subtract the per-utterance mean
        # along the time axis to reduce channel/recording condition mismatch.
        # This is the standard normalization used in the paper.
        features = features - features.mean(dim=2, keepdim=True)

        return features


# ===========================================================================
# Weight loading utility (SpeechBrain checkpoint → this model)
# ===========================================================================


def load_pretrained_weights(
    model:           ECAPA_TDNN,
    pretrained_dir:  str,
    device:          str = "cpu",
    strict:          bool = False,
) -> ECAPA_TDNN:
    """
    Load pretrained weights from a SpeechBrain ECAPA-TDNN checkpoint into
    this model. SpeechBrain uses a compatible ECAPA-TDNN implementation, so
    most layer names match directly.

    If a weight cannot be matched (e.g., the final embedding layer may differ
    in size), it is skipped when strict=False. This is expected for the
    AAM-Softmax head, which always needs to be re-trained on the target speakers.

    How to get the SpeechBrain pretrained model:
        pip install speechbrain
        python -c "
        from speechbrain.pretrained import EncoderClassifier
        EncoderClassifier.from_hparams(
            source='speechbrain/spkrec-ecapa-voxceleb',
            savedir='pretrained_ecapa'
        )"

    The function then reads the saved .ckpt file from pretrained_dir.

    Args:
        model:          The ECAPA_TDNN instance to load weights into.
        pretrained_dir: Directory containing 'embedding_model.ckpt'.
        device:         Torch device string ('cpu' or 'cuda').
        strict:         Whether to require all keys to match.

    Returns:
        The model with pretrained weights loaded (in-place and returned).
    """
    import os
    import glob

    # Locate the checkpoint file.
    ckpt_patterns = [
        os.path.join(pretrained_dir, "embedding_model.ckpt"),
        os.path.join(pretrained_dir, "**", "embedding_model.ckpt"),
    ]
    ckpt_path = None
    for pattern in ckpt_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            ckpt_path = matches[0]
            break

    if ckpt_path is None:
        print(
            f"[load_pretrained_weights] No checkpoint found in '{pretrained_dir}'.\n"
            "Continuing with randomly initialized weights.\n"
            "Run download_dataset.py to download the pretrained model."
        )
        return model

    # Load state dict.
    state = torch.load(ckpt_path, map_location=device)

    # SpeechBrain checkpoints store the state dict directly or under a key.
    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    # Attempt to load; skip mismatched keys.
    result = model.load_state_dict(state, strict=strict)

    print(f"[load_pretrained_weights] Loaded checkpoint: {ckpt_path}")
    if result.missing_keys:
        print(f"  Missing keys  ({len(result.missing_keys)}): "
              f"{result.missing_keys[:5]} ...")
    if result.unexpected_keys:
        print(f"  Unexpected keys ({len(result.unexpected_keys)}): "
              f"{result.unexpected_keys[:5]} ...")

    return model
