# Computer Vision: From Convolutional Networks to Vision Transformers and Real-Time Detection

When you glance at a photograph of a dog sprinting across a park, your brain recognizes the dog, the ball, and the grass in less than a blink—yet to a computer, that exact same photo is nothing more than a massive spreadsheet filled with millions of numbers recording the brightness of tiny colored dots. **Computer Vision** is the field that teaches machines to turn raw grids of color numbers into real visual understanding: recognizing what is in a scene, locating every object, and tracing exact boundaries in real time. Starting from everyday intuition and climbing smoothly to graduate-level rigor, this module formalizes visual perception as a high-dimensional inverse inference problem: recovering structured semantic, geometric, and physical representations from raw photon-intensity arrays captured by optical sensors. Because natural images live on low-dimensional manifolds embedded within million-dimensional pixel spaces while exhibiting severe nuisance variability across illumination, pose, scale, and occlusion, architectural inductive biases govern both sample efficiency and asymptotic performance. Over the past decade, the field has progressed from hand-engineered local descriptors to hierarchically equivariant Convolutional Neural Networks (CNNs), globally attentive Vision Transformers (ViTs), anchor-free single-stage detectors (YOLO), set-prediction transformers (DETR), and promptable foundation segmentation models (SAM).

> **Key Insight:** The central architectural axis in modern computer vision is the trade-off between **built-in geometric inductive bias** (spatial locality and translation equivariance in convolutions, optimal in low-to-medium data regimes) and **content-adaptive global routing** (self-attention over image patches, which scales superiorly with massive pretraining datasets and multimodal alignment).

---

## 0. From Zero: Explained Simply (No Math Required)

Imagine a friend hands you a giant paint-by-numbers sheet containing millions of tiny numbered squares and asks you to name what the picture shows without stepping back from the page. Staring at individual squares one by one looks like meaningless noise. The moment you step back, however, your eyes group neighboring dots into light and dark edges, those edges combine into pointed ears and a snout, and suddenly you effortlessly see a dog playing on a lawn.

That is the core magic of **Computer Vision**. Inside a digital camera, a photograph does not contain "people," "traffic lights," or "bicycles"—it contains only an ordered grid of tiny colored dots called **pixels**, each storing how much red, green, and blue light hit the sensor. Computer vision builds systems capable of taking that "step back" automatically, moving from raw pixels to shapes, objects, and entire scenes—even when lighting changes, the camera tilts, or part of an object is hidden behind something else.

### How It Works in 3 Simple Steps

1. **Read the pixel grid:** The camera converts light from the world into a vast table of color and brightness values. Small clusters of neighboring pixels carry local clues about contrast, lines, and surface textures.
2. **Build meaning from simple clues to full scenes:** Classic vision models slide small magnifying glasses called filters across the image—early stages detect edges and corners, middle stages recognize parts like wheels or windows, and deeper stages recognize a complete car. Newer architectures can also slice the photo into square tiles and compare every tile with every other tile at once to grasp the global context of the entire scene.
3. **Answer what is there and where it is:** Depending on the job, the system produces different outputs: a single label for the whole photo (classification), boxes drawn around every object with its name (object detection), or a precise pixel-by-pixel outline separating every object from the background (segmentation).

### Real-Life Everyday Example

Think about your smartphone camera when you snap a portrait photo. In a fraction of a second, a computer vision model scans the raw pixel grid, locates the person's face and silhouette—even around stray strands of hair or warm sunset shadows—carefully marks every pixel belonging to the person versus the background, and applies a smooth blur only behind them. The exact same family of techniques helps driver-assistance cameras spot pedestrians and lane markings in real time, assists radiologists in flagging subtle lesions on medical scans, and lets mobile apps read documents and street signs from almost any angle.

### What You Just Learned

- **Computers see numbers, not objects:** Every digital image is a grid of color pixels; computer vision translates those raw numbers into visual meaning.
- **Vision builds from local clues to global context:** Models combine fine details like edges and textures with broad scene relationships so they still recognize objects across changes in lighting or angle.
- **Three core visual tasks:** Classification names *what* is in an image, detection locates *where* each object sits inside a box, and segmentation traces exact pixel-level boundaries.

:::quickcheck Classification vs. Detection vs. Segmentation
A driver-assistance system monitors the front camera of a car. It needs to know how many cyclists are ahead, exactly where each cyclist is positioned, and precisely which stretch of pavement is clear and drivable. Would a simple image classification model be enough? Why or why not?
:::answer
No, classification alone would not be enough. An **image classification** model only outputs a single overall label for the whole frame (such as "cyclist present") without telling the car how many cyclists exist or where they are. Safe driving requires **object detection** to place a real-time bounding box around every cyclist and **segmentation** to trace the exact pixel-by-pixel boundaries of the open road surface.
:::

---

## 1. Historical Context & Formal Problem Statement

Early computational vision relied on hand-crafted multi-scale edge and gradient histograms such as SIFT (Lowe, 2004) and HOG (Dalal & Triggs, 2005) paired with linear support vector machines. Inspired by Hubel and Wiesel's (1959) discovery of simple and complex orientation-selective cells in the mammalian visual cortex, Fukushima's Neocognitron (1980) and LeCun et al.'s LeNet-5 (1998) introduced weight-shared convolutional filters trained end-to-end via backpropagation.

The deep learning inflection arrived when Krizhevsky et al. (2012) trained AlexNet on GPUs over the ImageNet benchmark (1.2 million labeled images across 1,000 classes), cutting top-5 error by over 10 percentage points. Residual connections in ResNet (He et al., 2016) resolved optimization degradation in ultra-deep networks by enabling unobstructed gradient highways across hundreds of layers. In parallel, object detection shifted from multi-stage region proposals (R-CNN family) to single-pass dense regression in YOLO (Redmon et al., 2016) and end-to-end bipartite set matching in DETR (Carion et al., 2020). Dosovitskiy et al. (2021) then demonstrated that pure Vision Transformers (ViTs) operating on $16 \times 16$ image patches outperform CNNs when pretrained at scale, unifying vision backbones with large language models and enabling self-supervised foundation models such as DINOv2 and promptable segmentation models such as SAM (Kirillov et al., 2023).

Formally, given an input image tensor $I \in \mathbb{R}^{C \times H \times W}$, core visual inference tasks are specified as:

1. **Image Classification:** Learn $f_\theta: \mathbb{R}^{C \times H \times W} \to \Delta(\{1, \dots, K\})$ minimizing cross-entropy over class posteriors.
2. **Object Detection:** Predict a variable-cardinality set $\hat{\mathcal{Y}} = \{(\hat{\mathbf{b}}_m, \hat{c}_m, \hat{s}_m)\}_{m=1}^M$, where $\hat{\mathbf{b}}_m = (x_c, y_c, w, h) \in [0, 1]^4$ parameterizes an axis-aligned bounding box, $\hat{c}_m$ is the semantic category, and $\hat{s}_m \in [0, 1]$ is the confidence score.
3. **Dense Segmentation:** Produce a per-pixel label map $M \in \{1, \dots, K\}^{H \times W}$ (semantic segmentation) or a set of binary instance masks $\{M_m \in \{0, 1\}^{H \times W}\}_{m=1}^M$ (instance and panoptic segmentation).

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $I$ | $\mathbb{R}^{C_{\text{in}} \times H \times W}$ | Input image or intermediate spatial feature map |
| $K$ | $\mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$ | 2D convolutional filter bank |
| $s, p, d$ | $\mathbb{Z}_{\ge 0}$ | Stride, zero-padding, and dilation rate |
| $H_{\text{out}}, W_{\text{out}}$ | $\mathbb{Z}_{>0}$ | Output spatial height and width after convolution |
| $P$ | $\mathbb{Z}_{>0}$ | Square patch side length in ViT (e.g., $P \in \{14, 16\}$) |
| $N$ | $\mathbb{Z}_{>0}$ | Number of visual patch tokens, $N = HW / P^2$ |
| $D$ | $\mathbb{Z}_{>0}$ | Embedding width of Transformer residual stream |
| $\mathbf{E}, \mathbf{E}_{\text{pos}}$ | $\mathbb{R}^{(P^2 C) \times D},\, \mathbb{R}^{(N+1) \times D}$ | Patch linear projection and positional encoding matrices |
| $B, B^*$ | $[0, W] \times [0, H]$ | Predicted and ground-truth bounding box regions |
| $\text{IoU}(B, B^*)$ | $[0, 1]$ | Intersection-over-Union geometric overlap ratio |

### 2D Discrete Convolution, Equivariance, and Receptive Fields

> **Definition:** Given an input feature tensor $I \in \mathbb{R}^{C_{\text{in}} \times H \times W}$ and kernel tensor $K \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$ with stride $s$, padding $p$, and dilation $d$, the **2D discrete cross-correlation** (termed convolution in deep learning libraries) produces $Y = I * K \in \mathbb{R}^{C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}}$:
> $$
> Y[c_{\text{out}}, i, j] = b_{c_{\text{out}}} + \sum_{c=0}^{C_{\text{in}}-1} \sum_{u=0}^{k_h-1} \sum_{v=0}^{k_w-1} K[c_{\text{out}}, c, u, v] \, I\big[c,\; s\cdot i + d\cdot u - p,\; s\cdot j + d\cdot v - p\big]
> $$
> with output spatial dimensions:
> $$
> H_{\text{out}} = \left\lfloor \frac{H + 2p - d(k_h - 1) - 1}{s} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W + 2p - d(k_w - 1) - 1}{s} \right\rfloor + 1
> $$

> **Theorem (Translation Equivariance and Receptive Field Growth):** Let $(T_{\Delta} I)[c, y, x] = I[c, y - \Delta_y, x - \Delta_x]$ denote spatial translation by $\Delta = (\Delta_y, \Delta_x) \in \mathbb{Z}^2$ on an unbounded discrete grid. For unit stride ($s = 1$), 2D convolution is strictly translation-equivariant:
> $$
> (T_{\Delta} I) * K = T_{\Delta}(I * K)
> $$
> Furthermore, stacking $L$ convolutional layers with kernel sizes $k_l$ and strides $s_l$ yields a theoretical receptive field $r_L$ obeying the exact recurrence:
> $$
> r_l = r_{l-1} + (k_l - 1) \prod_{m=1}^{l-1} s_m, \qquad r_0 = 1
> $$

*Derivation.* Substituting $(T_{\Delta} I)$ into the unit-stride convolution sum gives:

$$
((T_{\Delta} I) * K)[c_{\text{out}}, i, j] = b_{c_{\text{out}}} + \sum_{c, u, v} K[c_{\text{out}}, c, u, v] \, I[c, (i - \Delta_y) + d u, (j - \Delta_x) + d v] = (I * K)[c_{\text{out}}, i - \Delta_y, j - \Delta_x]
$$

which equals $T_{\Delta}(I * K)$. Note that stride $s > 1$ breaks full integer equivariance down to a sub-lattice subgroup $s\mathbb{Z}^2$, while finite zero-padding introduces boundary artifacts that let deep CNNs encode implicit absolute position.

### Vision Transformer (ViT) Patch Projection and Self-Attention

A Vision Transformer dispenses with local convolutional kernels in favor of global pairwise interactions. First, an image $I \in \mathbb{R}^{C \times H \times W}$ is partitioned into $N = HW / P^2$ non-overlapping patches $\mathbf{x}_p^n \in \mathbb{R}^{P^2 C}$ for $n = 1, \dots, N$. A single linear projection $\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$ (equivalently implemented as a 2D convolution with kernel size $P$ and stride $P$) maps each patch into the Transformer width $D$, prepends a learnable class token $\mathbf{x}_{\text{cls}} \in \mathbb{R}^{1 \times D}$, and injects positional structure $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$:

$$
\mathbf{Z}_0 = \big[\, \mathbf{x}_{\text{cls}};\; \mathbf{x}_p^1 \mathbf{E};\; \mathbf{x}_p^2 \mathbf{E};\; \dots;\; \mathbf{x}_p^N \mathbf{E} \,\big] + \mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}
$$

Each of the $L$ Pre-Norm Transformer blocks updates $\mathbf{Z}_{\ell-1}$ via Multi-Head Self-Attention (MHSA) with $h$ heads ($d_h = D/h$) and a pointwise GELU MLP:

$$
\mathbf{Z}'_\ell = \mathbf{Z}_{\ell-1} + \operatorname{MHSA}\big(\operatorname{LN}(\mathbf{Z}_{\ell-1})\big), \qquad \mathbf{Z}_\ell = \mathbf{Z}'_\ell + \operatorname{MLP}\big(\operatorname{LN}(\mathbf{Z}'_\ell)\big)
$$

$$
\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_h}}\right)\mathbf{V}
$$

Because every token attends directly to all $N$ other tokens from layer $\ell = 1$, ViTs achieve a global receptive field immediately. Modern ViTs replace fixed learned 1D positional embeddings with **2D Rotary Position Embeddings (2D-RoPE)**, enabling graceful extrapolation to arbitrary aspect ratios and resolutions at inference time.

### Object Detection Losses, Bipartite Matching, and Evaluation Metrics

Dense object detectors optimize a composite loss combining bounding-box geometry and extreme class-imbalance classification:

1. **Complete IoU (CIoU) Regression Loss:** Standard $\ell_1/\ell_2$ coordinate losses are scale-sensitive and decoupled from spatial overlap. Given predicted box $B = (x_c, y_c, w, h)$ and target $B^* = (x_c^*, y_c^*, w^*, h^*)$, define Intersection-over-Union $\text{IoU}(B, B^*) = \frac{|B \cap B^*|}{|B \cup B^*|}$. CIoU augments $1 - \text{IoU}$ with normalized center-distance and aspect-ratio consistency penalties:

$$
\mathcal{L}_{\text{CIoU}}(B, B^*) = 1 - \text{IoU}(B, B^*) + \frac{\rho^2(\mathbf{c}, \mathbf{c}^*)}{c_{\text{diag}}^2} + \alpha v
$$

where $\rho(\mathbf{c}, \mathbf{c}^*)$ is the Euclidean distance between box centers, $c_{\text{diag}}$ is the diagonal length of the smallest enclosing box covering $B \cup B^*$, $v = \frac{4}{\pi^2}\big(\arctan\frac{w^*}{h^*} - \arctan\frac{w}{h}\big)^2$, and $\alpha = \frac{v}{(1 - \text{IoU}) + v}$ (treated as a non-differentiated weighting coefficient).

2. **Focal Loss:** Single-stage detectors evaluate $10^4$–$10^5$ spatial locations per image, nearly all background. Focal Loss down-weights easy negatives with a modulating factor $(1 - p_t)^\gamma$ ($\gamma \ge 0$):

$$
\mathcal{L}_{\text{FL}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t), \qquad p_t = \begin{cases} p & \text{if } y = 1 \\ 1 - p & \text{if } y = 0 \end{cases}
$$

3. **Hungarian Bipartite Matching (DETR):** To eliminate hand-crafted anchors and greedy Non-Maximum Suppression (NMS), DETR predicts a fixed set of $M$ slots and finds the optimal permutation $\hat{\sigma} \in \mathfrak{S}_M$ aligning ground truth $y$ (padded with $\varnothing$ "no object") to predictions $\hat{y}$ via the Hungarian algorithm in $O(M^3)$ time:

$$
\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_M} \sum_{i=1}^{M} \mathcal{L}_{\text{match}}\big(y_i, \hat{y}_{\sigma(i)}\big)
$$

4. **Mean Average Precision (mAP):** For class $c$ and IoU threshold $\tau$, predictions are sorted by confidence to trace Precision $P(r)$ against Recall $r \in [0, 1]$. Average Precision integrates the monotonically interpolated precision envelope $\text{AP}_c(\tau) = \int_0^1 \max_{r' \ge r} P(r') \, dr$. Standard COCO evaluation averages across all classes and 10 IoU thresholds $\tau \in \{0.50, 0.55, \dots, 0.95\}$:

$$
\text{mAP}_{@[.50:.95]} = \frac{1}{10 \, |\mathcal{C}|} \sum_{c \in \mathcal{C}} \sum_{\tau \in \{0.50, \dots, 0.95\}} \text{AP}_c(\tau)
$$

### Asymptotic Complexity

* **Standard 2D Convolution:** $O(H_{\text{out}} W_{\text{out}} C_{\text{in}} C_{\text{out}} k_h k_w)$ MACs (multiply-accumulate operations) and $O(C_{\text{in}} C_{\text{out}} k_h k_w)$ parameters. **Depthwise-separable convolution** (MobileNet/ConvNeXt) factorizes spatial and channel mixing into $O(H_{\text{out}} W_{\text{out}} C_{\text{in}} (k_h k_w + C_{\text{out}}))$, slashing FLOPs by a factor of $\frac{1}{C_{\text{out}}} + \frac{1}{k_h k_w}$.
* **Vision Transformer Block:** Projections and MLP cost $O(N D^2)$, while self-attention costs $O(N^2 D)$ with $N = HW / P^2$. Consequently, global attention scales quadratically in image pixel area, i.e., $O((HW)^2 D / P^4)$. Hierarchical windowed architectures (Swin Transformer) restrict attention to local $W_s \times W_s$ windows, restoring linear scaling $O(N W_s^2 D)$ in pixel count.

---

## 3. Systems Architecture & Production Implementation

High-throughput vision deployment exploits hardware-level data layout and kernel fusion. Modern GPU libraries (cuDNN, TensorRT) transform convolutions via either **implicit GEMM (`im2col`)** to saturate Tensor Cores or **Winograd minimal filtering** $F(2\times 2, 3\times 3)$, which reduces multiplications for $3 \times 3$ kernels by $2.25\times$ at the cost of slight numerical precision loss in FP16. Switching tensor memory layout from NCHW to **NHWC (`torch.channels_last`)** ensures contiguous channel vectors for vectorized loads. For ViTs, FlashAttention fuses $\mathbf{Q}\mathbf{K}^\top$ and softmax in SRAM to avoid materializing the $O(B h N^2)$ attention matrix in HBM.

Below is a production-grade PyTorch implementation of a Vision Transformer patch encoder block alongside vectorized CIoU and Focal Loss modules used in anchor-free detectors.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTEncoderBlock(nn.Module):
    """Pre-Norm Vision Transformer block leveraging FlashAttention via SDPA."""

    def __init__(self, embed_dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x))                                # [B, N, 3*D]
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)    # [B, N, 3, H, d_h]
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)           # each [B, H, N, d_h]

        attn_out = F.scaled_dot_product_attention(q, k, v)           # [B, H, N, d_h]
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)         # [B, N, D]
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """Convert [B, C, H, W] image tensors into [B, N + 1, D] patch tokens."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        assert img_size % patch_size == 0
        num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: [B, C, H, W]
        tokens = self.proj(img).flatten(2).transpose(1, 2)           # [B, N, D]
        cls = self.cls_token.expand(img.shape[0], -1, -1)            # [B, 1, D]
        return torch.cat([cls, tokens], dim=1) + self.pos_embed      # [B, N + 1, D]


def ciou_loss(
    pred_xyxy: torch.Tensor,    # [M, 4] (x1, y1, x2, y2)
    target_xyxy: torch.Tensor,  # [M, 4] (x1, y1, x2, y2)
    eps: float = 1e-7,
) -> torch.Tensor:
    """Vectorized Complete IoU (CIoU) bounding-box regression loss."""
    px1, py1, px2, py2 = pred_xyxy.unbind(dim=-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(dim=-1)

    inter_w = (torch.minimum(px2, tx2) - torch.maximum(px1, tx1)).clamp_min(0.0)
    inter_h = (torch.minimum(py2, ty2) - torch.maximum(py1, ty1)).clamp_min(0.0)
    inter = inter_w * inter_h                                        # [M]

    pw, ph = (px2 - px1).clamp_min(eps), (py2 - py1).clamp_min(eps)
    tw, th = (tx2 - tx1).clamp_min(eps), (ty2 - ty1).clamp_min(eps)
    union = pw * ph + tw * th - inter + eps
    iou = inter / union                                              # [M]

    # Smallest enclosing box diagonal squared
    cw = (torch.maximum(px2, tx2) - torch.minimum(px1, tx1)).clamp_min(eps)
    ch = (torch.maximum(py2, ty2) - torch.minimum(py1, ty1)).clamp_min(eps)
    c2 = cw.pow(2) + ch.pow(2) + eps

    # Center distance squared
    rho2 = ((px1 + px2 - tx1 - tx2).pow(2) + (py1 + py2 - ty1 - ty2).pow(2)) * 0.25

    # Aspect-ratio consistency term
    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / ((1.0 - iou) + v + eps)

    return (1.0 - iou + rho2 / c2 + alpha * v).mean()
```

**Systems & Numerical Stability Notes:**
* **Gradient Detachment of $\alpha$ in CIoU:** Notice `with torch.no_grad(): alpha = ...`. Treating $\alpha$ as a constant priority weight prevents explosive second-order aspect-ratio gradients when predicted boxes are nearly degenerate ($w \to 0$ or $h \to 0$).
* **Edge Quantization (INT8):** ConvNets quantize cleanly to INT8 via post-training calibration because BatchNorm folds algebraically into convolution weights ($W' = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} W$). ViTs often exhibit high-magnitude outlier channels in LayerNorm/MLP activations, requiring per-channel activation scaling or quantization-aware training (QAT).

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

| Architecture Family | Spatial Mixing | Receptive Field | Complexity (Resolution $H\times W$) | Typical Latency (T4/A100) | Primary Strength | Core Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ResNet-50 / ConvNeXt** | $3\times 3$ / $7\times 7$ Conv | Local, grows with depth | $O(HW)$ | Very fast (1–3 ms) | Strong small-data sample efficiency; easy INT8 deployment | Limited long-range context without deep downsampling |
| **ViT (B/16, L/14)** | Global MHSA | Global from Layer 1 | $O((HW)^2 / P^4)$ | Medium (scales quadratically) | Unmatched scaling laws; native multimodal fusion (CLIP, VLM) | Data-hungry; misses tiny objects under coarse patch sizes |
| **Swin Transformer** | Shifted-window MHSA | Hierarchical pyramid | $O(HW \cdot W_s^2)$ | Fast-Medium | Drop-in multi-scale backbone for dense detection/segmentation | Complex shifted-window indexing kernels on edge NPUs |
| **YOLO (v8 / v11)** | CSPDarknet + FPN + Anchor-free | Multi-scale FPN | $O(HW)$ | Ultra-fast (>100 FPS) | Real-time edge object detection with high mAP/latency ratio | Relies on NMS (except NMS-free dual-head variants); struggles on extreme occlusion |
| **DETR / RT-DETR** | CNN/Hybrid + Transformer Decoder | Global + cross-attention | $O(N^2 + M N)$ | Fast (RT-DETR >70 FPS) | End-to-end Hungarian matching; eliminates NMS heuristics | Slower convergence without deformable attention & denoising queries |
| **SAM (ViT-H + Mask Dec.)** | High-res ViT + prompt cross-attn | Global + fine mask head | Heavy encoder, lightweight decoder | Encoder ~50 ms; decoder <5 ms | Zero-shot promptable segmentation across arbitrary domains | Heavy image encoder; ambiguous boundaries require multi-mask disambiguation |

> **Failure Mode:** **Texture Bias and Adversarial Fragility.** Geirhos et al. (2019) showed that ImageNet-trained CNNs heavily prioritize local high-frequency texture over global object silhouette (classifying a cat silhouette filled with elephant skin texture as an elephant). Closely related, neural classifiers remain vulnerable to imperceptible norm-bounded adversarial perturbations $\delta$ ($\|\delta\|_\infty \le 8/255$) constructed via Projected Gradient Descent (PGD), exploiting non-robust high-frequency directions aligned with class boundaries. ViTs exhibit measurably stronger shape bias than CNNs, yet still require adversarial training or randomized smoothing for formal certified robustness.

> **Failure Mode:** **Aliasing and Broken Shift Invariance.** Although continuous convolution is translation-equivariant, strided convolutions and max-pooling ($s = 2$) violate the Nyquist-Shannon sampling theorem whenever feature maps contain spatial frequencies above half the sampling rate. Zhang (2019) demonstrated that shifting an input image by a single pixel can flip the top-1 class prediction in standard ResNets up to 10% of the time. Inserting anti-aliasing low-pass BlurPool kernels prior to downsampling restores shift consistency.

> **Failure Mode:** **Patchification Resolution Bottleneck for Small Objects.** In a standard ViT with $P = 16$, an object occupying $12 \times 12$ pixels in a $1024 \times 1024$ aerial or medical image collapses into a fraction of a single patch token, destroying fine-grained localization. Production vision-language and medical pipelines mitigate this via dynamic high-resolution tiling (splitting images into overlapping crops plus a global thumbnail) or hybrid convolutional stems feeding multi-scale Feature Pyramid Networks (FPNs).

**Open Research Frontiers:** The frontier of computer vision is converging around **self-supervised world representations** (DINOv2, I-JEPA) that learn dense geometric and semantic features without text supervision, **native-resolution architectures** (NaViT with 2D-RoPE) that eliminate destructive resizing and aspect-ratio distortion, and **feed-forward 3D spatial reconstruction** (unifying 3D Gaussian Splatting and transformer depth/pose estimation) to bridge 2D perception with embodied physical interaction.

---

## 5. Graduate Seminar Self-Check

:::exercise Receptive Field and Compute Efficiency of Stacked Small Kernels
Compare a single $5 \times 5$ standard 2D convolution against two stacked $3 \times 3$ standard 2D convolutions (both with stride $s = 1$, dilation $d = 1$, same-padding, and $C_{\text{in}} = C_{\text{out}} = C$ channels):
1. Verify using the receptive field recurrence that both achieve the exact same spatial receptive field.
2. Compute the exact ratio of parameters and FLOPs between the two designs.
3. If the two $3 \times 3$ layers are replaced by depthwise-separable $3 \times 3$ blocks for $C = 256$, what fraction of the single $5 \times 5$ convolution's parameters remain?
:::solution
1. **Receptive field verification:**
   * Single $5 \times 5$ layer ($k_1 = 5, s_1 = 1$): $r_1 = 1 + (5 - 1) \cdot 1 = 5$.
   * Two stacked $3 \times 3$ layers ($k_1 = k_2 = 3, s_1 = s_2 = 1$):
     $$
     r_1 = 1 + (3 - 1) \cdot 1 = 3, \qquad r_2 = 3 + (3 - 1) \cdot (1) = 5
     $$
   Both attain an identical $5 \times 5$ spatial receptive field, while the stacked version injects an extra nonlinearity between layers.

2. **Parameter and FLOPs ratio:**
   Ignoring biases, a single $5 \times 5$ layer has $25 C^2$ parameters and $25 H W C^2$ MACs. Two $3 \times 3$ layers have $2 \times 9 C^2 = 18 C^2$ parameters and $18 H W C^2$ MACs. The ratio is:
   $$
   \frac{18 C^2}{25 C^2} = 0.72
   $$
   Stacking two $3 \times 3$ kernels reduces both parameter count and compute by **28%** while increasing representational expressivity.

3. **Depthwise-separable reduction at $C = 256$:**
   Each depthwise-separable $3 \times 3$ block requires $9 C$ (depthwise) $+ C^2$ (pointwise $1 \times 1$) parameters. Two blocks require $2(9C + C^2)$ parameters. Relative to $25 C^2$:
   $$
   \frac{2(9 C + C^2)}{25 C^2} = \frac{2}{25}\left(\frac{9}{256} + 1\right) \approx 0.0828
   $$
   Only **8.28%** of the original $5 \times 5$ parameter budget remains—an over $12\times$ reduction.
:::

:::exercise Quadratic Resolution Scaling in Vision Transformers
Consider a ViT-Base encoder ($D = 768$, patch size $P = 16$, ignoring the single `[CLS]` token for simplicity) processing an image whose height and width are doubled from $224 \times 224$ to $448 \times 448$.
1. By what factor does the token count $N$ increase?
2. Compute the scaling factor for (a) the linear projection/MLP FLOPs ($O(N D^2)$) and (b) the attention score matrix $\mathbf{Q}\mathbf{K}^\top$ FLOPs ($O(N^2 D)$).
3. Calculate the exact attention-matrix memory footprint (in MB, FP16, batch size $B = 1$, $h = 12$ heads) if materialized naively without FlashAttention at $448 \times 448$ versus $1024 \times 1024$.
:::solution
1. **Token count scaling:**
   At $224 \times 224$: $N_1 = (224 / 16)^2 = 14^2 = 196$.
   At $448 \times 448$: $N_2 = (448 / 16)^2 = 28^2 = 784$.
   Doubling both spatial dimensions increases $N$ by a factor of $4\times$.

2. **FLOPs scaling:**
   * Linear/MLP projections scale linearly in $N$: **$4\times$ increase**.
   * Pairwise self-attention ($\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{A}\mathbf{V}$) scales as $N^2$: **$4^2 = 16\times$ increase**.

3. **Naive attention matrix memory (FP16 = 2 bytes/element):**
   The materialized attention tensor has shape $[B, h, N, N]$, occupying $2 B h N^2$ bytes.
   * At $448 \times 448$ ($N = 784$): $2 \times 1 \times 12 \times 784^2 \approx 1.475 \times 10^7\text{ bytes} \approx 14.07\text{ MB}$ per layer.
   * At $1024 \times 1024$ ($N = 64^2 = 4096$): $2 \times 1 \times 12 \times 4096^2 = 4.0265 \times 10^8\text{ bytes} \approx 384.0\text{ MB}$ per layer (over $4.6\text{ GB}$ across 12 layers for $B = 1$ alone). This illustrates why IO-aware tiled FlashAttention (which reduces attention memory from $O(N^2)$ to $O(N)$) is mandatory for high-resolution ViTs.
:::

:::exercise Vanishing Gradients of Plain IoU Loss on Disjoint Boxes
Consider a predicted bounding box $B = [0, 0, 2, 2]$ and ground-truth box $B^* = [4, 0, 6, 2]$ (given in $(x_1, y_1, x_2, y_2)$ coordinates).
1. Compute $\mathcal{L}_{\text{IoU}}(B, B^*) = 1 - \text{IoU}(B, B^*)$ and its gradient $\nabla_B \mathcal{L}_{\text{IoU}}$. Why does optimization stall?
2. Compute the exact value of $\mathcal{L}_{\text{CIoU}}(B, B^*)$ and show explicitly why it produces a non-zero restorative gradient pulling $B$ toward $B^*$.
:::solution
1. **Plain IoU Loss:**
   Because $x_2 = 2 < x_1^* = 4$, the intersection $|B \cap B^*| = 0$, so $\text{IoU}(B, B^*) = 0$ and $\mathcal{L}_{\text{IoU}} = 1$. Moreover, for any infinitesimal perturbation of $B$ that remains disjoint from $B^*$, the intersection stays identically zero, yielding:
   $$
   \nabla_B \mathcal{L}_{\text{IoU}} = \mathbf{0}
   $$
   Thus, standard IoU loss gives zero directional signal whenever boxes do not overlap, stalling localization of early-stage predictions.

2. **CIoU Loss:**
   * Centers: $\mathbf{c} = (1, 1)$ and $\mathbf{c}^* = (5, 1)$, so $\rho^2(\mathbf{c}, \mathbf{c}^*) = (5 - 1)^2 + (1 - 1)^2 = 16$.
   * Smallest enclosing box: $[0, 0, 6, 2]$, with width $c_w = 6$ and height $c_h = 2$, so $c_{\text{diag}}^2 = 6^2 + 2^2 = 40$.
   * Aspect ratios: both boxes are $2 \times 2$ squares, so $w/h = w^*/h^* = 1 \implies v = 0$ and $\alpha v = 0$.
   * Therefore:
     $$
     \mathcal{L}_{\text{CIoU}}(B, B^*) = 1 - 0 + \frac{16}{40} + 0 = 1.4
     $$
   Differentiating the distance ratio $\frac{\rho^2(\mathbf{c}, \mathbf{c}^*)}{c_{\text{diag}}^2}$ with respect to $x_c$ (holding $c_{\text{diag}}$ or including its variation as $B$ moves right) produces a strictly negative derivative $\frac{\partial \mathcal{L}_{\text{CIoU}}}{\partial x_c} < 0$, so gradient descent immediately shifts $B$ rightward toward $B^*$ until overlap is established.
:::

---

## 6. Primary Literature & Deep Bibliography

### Foundational & Seminal Works

1. **Hubel, D. H., & Wiesel, T. N. (1959).** *Receptive Fields of Single Neurones in the Cat's Striate Cortex.* Journal of Physiology, 148(3), 574–591. Discovers orientation- and position-selective simple and complex cells in mammalian visual cortex, directly inspiring local receptive field hierarchies and spatial pooling in convolutional networks.
2. **LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998).** *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE, 86(11), 2278–2324. Formalizes LeNet-5 and demonstrates that weight-shared convolutions, subsampling, and end-to-end backpropagation learn translation-equivariant visual features superior to hand-engineered pipelines.
3. **Lowe, D. G. (2004).** *Distinctive Image Features from Scale-Invariant Keypoints.* International Journal of Computer Vision (IJCV), 60(2), 91–110. Introduces SIFT for detecting and matching local image descriptors invariant to scale, rotation, and illumination shifts; the pinnacle of classical geometric vision and essential for 3D correspondence.
4. **Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012).** *ImageNet Classification with Deep Convolutional Neural Networks.* Advances in Neural Information Processing Systems (NeurIPS), 25, 1097–1105. Shows with AlexNet that GPU-trained deep CNNs on over one million labeled images dramatically slash visual classification error, triggering the decisive deep learning revolution in computer vision.

### Modern Architectures, Theory & Empirical Scaling

5. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 770–778. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385). Introduces identity skip connections in ResNet, eliminating gradient degradation in ultra-deep CNNs and establishing the standard visual backbone for classification, detection, and segmentation.
6. **Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016).** *You Only Look Once: Unified, Real-Time Object Detection.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 779–788. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640). Reframes object detection as a single-pass dense regression over bounding boxes and class probabilities, enabling real-time inference for robotics and edge vision systems.
7. **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** *Focal Loss for Dense Object Detection.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2980–2988. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002). Diagnoses extreme foreground–background class imbalance in one-stage detectors and introduces Focal Loss $(1 - p_t)^\gamma$, allowing dense single-stage detectors like RetinaNet to match or surpass two-stage architectures.
8. **Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., & Zagoruyko, S. (2020).** *End-to-End Object Detection with Transformers.* European Conference on Computer Vision (ECCV), 213–229. [arXiv:2005.12872](https://arxiv.org/abs/2005.12872). Formulates DETR as direct set prediction via Hungarian bipartite matching and learned object queries, eliminating hand-tuned anchor boxes and non-maximum suppression (NMS).
9. **Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., et al. (2021).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* International Conference on Learning Representations (ICLR). [arXiv:2010.11929](https://arxiv.org/abs/2010.11929). Demonstrates that a pure Transformer operating on sequences of flattened image patches surpasses CNNs when pretrained at scale, unifying vision and language backbones.
10. **Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., et al. (2023).** *Segment Anything.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 4015–4026. [arXiv:2304.02643](https://arxiv.org/abs/2304.02643). Introduces the promptable Segment Anything Model (SAM) and the SA-1B data engine of over one billion masks, enabling general-purpose zero-shot interactive segmentation.
11. **Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., et al. (2024).** *DINOv2: Learning Robust Visual Features without Supervision.* Transactions on Machine Learning Research (TMLR). [arXiv:2304.07193](https://arxiv.org/abs/2304.07193). Demonstrates that large-scale discriminative self-distillation on curated image data yields general-purpose ViT representations excelling at depth estimation, segmentation, and dense correspondence without manual labels.

### Textbooks, Surveys & Reference Monographs

12. **Hartley, R., & Zisserman, A. (2004).** *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press. The definitive mathematical treatise on projective geometry, camera calibration, epipolar geometry, and 3D reconstruction, indispensable for geometric and spatial vision.
13. **Forsyth, D. A., & Ponce, J. (2011).** *Computer Vision: A Modern Approach* (2nd ed.). Pearson. Classic graduate textbook rigorously covering image formation, linear filtering, stereopsis, optical flow, and statistical visual recognition.
14. **Szeliski, R. (2022).** *Computer Vision: Algorithms and Applications* (2nd ed.). Springer. Comprehensive modern reference bridging classical image processing, multi-view geometry, and deep visual architectures with a strong algorithmic and systems perspective.
