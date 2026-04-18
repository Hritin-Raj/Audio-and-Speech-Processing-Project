"""
loss.py
-------
Additive Angular Margin Softmax (AAM-Softmax / ArcFace) loss for speaker
verification training.

ArcFace is the standard loss function used in ECAPA-TDNN and virtually all
modern speaker verification systems. It improves upon plain cross-entropy by
adding a fixed angular margin 'm' to the angle between the embedding and the
correct class center BEFORE applying softmax. This directly optimizes the
angular (cosine) space in which verification is performed at test time.

Why a larger margin (0.3 vs 0.2) for short-duration fine-tuning:
    With only 1-2 seconds of audio, the speaker embedding is noisier and has
    higher variance. A larger margin forces the training loss to push each
    speaker's embeddings into a tighter angular cluster, compensating for the
    reduced information content. The verification decision at inference uses
    the same cosine space, so a tighter training distribution translates
    directly to a larger separation between genuine pairs and impostor pairs.

Reference:
    Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face
    Recognition," CVPR 2019.

    Xiang et al., "Margin Matters: Towards More Discriminative Deep Neural
    Network Embeddings for Speaker Recognition," 2019.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMSoftmax(nn.Module):
    """
    Additive Angular Margin Softmax loss.

    The weight matrix W has shape [num_speakers, embedding_dim]. Each row
    W_i is a class centre (a prototype speaker representation on the unit
    hypersphere). During training, both the embeddings and the weight rows
    are L2-normalized so that F.linear(emb, W) gives cosine similarities.

    The ArcFace modification:
        For the ground-truth class y_i, replace cos(theta_{y_i}) with
        cos(theta_{y_i} + m) where m is the angular margin. For all other
        classes, keep cos(theta_j) unchanged.

        This is computed as:
            cos(theta + m) = cos(theta)*cos(m) - sin(theta)*sin(m)

        Then scale by s and apply standard softmax cross-entropy.

    Args:
        embedding_dim (int):   Dimension of speaker embeddings (192).
        num_speakers  (int):   Number of training speakers (1211 for VoxCeleb1).
        margin        (float): Angular margin m in radians. Use 0.3 for
                               short-duration fine-tuning (paper used 0.2).
        scale         (float): Feature re-scaling factor s. Paper uses 30.
        easy_margin   (bool):  If True, only apply margin when cos(theta) > 0.
                               This avoids the NaN/instability region near
                               theta = pi. Recommended for stability.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_speakers:  int,
        margin:        float = 0.3,
        scale:         float = 30.0,
        easy_margin:   bool  = True,
    ):
        super(AAMSoftmax, self).__init__()

        self.margin      = margin
        self.scale       = scale
        self.easy_margin = easy_margin

        # The class centre matrix. Each row is a speaker prototype.
        # Xavier init gives a reasonable angular spread on the unit sphere.
        self.weight = nn.Parameter(torch.FloatTensor(num_speakers, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        # Precompute cosine and sine of the margin for efficiency.
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)

        # Threshold used in the non-easy-margin case:
        # cos(pi - m) is the boundary below which cos(theta + m) wraps around.
        self.th = math.cos(math.pi - margin)
        # sin(pi - m) * m is the linear approximation used at the boundary.
        self.mm = math.sin(math.pi - margin) * margin

        # Standard cross-entropy loss applied to the angular-modified logits.
        self.criterion = nn.CrossEntropyLoss()

    def forward(
        self,
        embeddings: torch.Tensor,
        labels:     torch.Tensor,
    ) -> tuple:
        """
        Compute ArcFace loss and batch accuracy.

        Args:
            embeddings: Speaker embeddings [B, embedding_dim].
                        Need not be pre-normalized; normalization is done here.
            labels:     Integer speaker labels [B]. Values in [0, num_speakers).

        Returns:
            loss     (torch.Tensor): Scalar loss value (backprop-able).
            accuracy (float):        Batch top-1 accuracy for logging.
        """
        # ----------------------------------------------------------------
        # Step 1: Normalize embeddings and weight rows to the unit sphere.
        #         After this, F.linear computes cosine similarities.
        # ----------------------------------------------------------------
        x = F.normalize(embeddings, p=2, dim=1)  # [B, D]
        W = F.normalize(self.weight,  p=2, dim=1) # [N, D]

        # cosine[b, n] = cos(theta) between embedding b and class centre n.
        cosine = F.linear(x, W)  # [B, N]
        cosine = cosine.clamp(-1 + 1e-7, 1 - 1e-7)  # numerical safety

        # ----------------------------------------------------------------
        # Step 2: Compute cos(theta + m) using the angle addition formula.
        #         cos(a+b) = cos(a)cos(b) - sin(a)sin(b)
        # ----------------------------------------------------------------
        sine = torch.sqrt(1.0 - cosine.pow(2))          # sin(theta) >= 0
        phi  = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)

        if self.easy_margin:
            # Only apply the margin when cos(theta) > 0 (i.e., theta < pi/2).
            # If theta > pi/2 the speaker embedding is already on the wrong
            # side; keep the original cosine to preserve gradient direction.
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            # Full ArcFace: approximate the wrap-around region with a
            # first-order linear approximation cos(pi-m) - sin(pi-m)*m.
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # ----------------------------------------------------------------
        # Step 3: Apply the margin only to the ground-truth class.
        #         For all other classes, keep the original cosine value.
        # ----------------------------------------------------------------
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        # Blend: target class gets cos(theta+m), others get cos(theta).
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)

        # ----------------------------------------------------------------
        # Step 4: Scale and apply standard cross-entropy.
        # ----------------------------------------------------------------
        output = output * self.scale
        loss   = self.criterion(output, labels.long())

        # ----------------------------------------------------------------
        # Compute batch accuracy (detached — only for logging, no grad).
        # ----------------------------------------------------------------
        with torch.no_grad():
            preds    = output.argmax(dim=1)
            accuracy = (preds == labels.long()).float().mean().item()

        return loss, accuracy
