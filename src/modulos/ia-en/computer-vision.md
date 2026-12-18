# Computer Vision: How Machines Learn to See

For a person, recognizing a coffee mug on a table is instantaneous. The eyes capture light, and the brain reconstructs shapes, distances, and colors immediately. For a computer, a photo is just a grid of numbers: thousands or millions of pixels with color values between 0 and 255. Computer vision is the branch of artificial intelligence that teaches machines to interpret those numbers so they can identify which objects are in a scene, where they are located, and where they are moving.

> **In short:** Computer vision turns matrices of numbers into visual perception, enabling computers to recognize objects, people, and motion in real time.

## 1. Where It Comes From and How to Understand It Easily

Think about how a child learns to see. A child does not measure a dog with a ruler; first comes contrast between light and shadow, then edges and curves, later textures such as fur, and finally the full silhouette.

For decades, engineers tried to program vision by hand using algorithms like SIFT (*Scale-Invariant Feature Transform*, David Lowe, 1999) or HOG (*Histogram of Oriented Gradients*, Navneet Dalal and Bill Triggs, 2005). Although they could detect corners under laboratory conditions, they failed whenever lighting shifted or an object rotated slightly.

The breakthrough came from neuroscience. Between 1959 and 1962, David Hubel and Torsten Wiesel discovered that mammalian visual neurons process information in a hierarchical cascade: simple cells detect oriented lines, and complex cells combine those responses to abstract contours. This hierarchy inspired Kunihiko Fukushima's Neocognitron (1980) and Yann LeCun's LeNet-5 network (1998) for reading digits on postal checks.

The decisive shift happened in 2012. At the ImageNet competition, Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton presented AlexNet. Instead of designing hand-crafted rules, they trained a deep neural network on over a million photos using graphics processing units (GPUs). The algorithm learned on its own which features to look for, cut the error rate nearly in half, and sparked the modern deep learning era.

## 2. How It Works Under the Hood

Modern computer vision solves complex tasks through five key innovations:

### Convolutional Neural Networks (CNNs)
A convolutional network slides a mathematical filter (*kernel*), commonly 3×3 pixels, across the entire image. Like a magnifying glass sweeping over a canvas, it multiplies its values by the pixels it covers to highlight patterns: edges in early layers, textures in middle layers, and complex object parts in deeper layers. The output size is computed as:

```text
Output = floor((Input - Kernel + 2 × Padding) / Stride) + 1
```

Where *padding* adds zeros around the borders and *stride* defines how many pixels the filter jumps at each step.

### ResNet and Skip Connections (2015)
Stacking many layers caused vanishing gradients: the mathematical error signal weakened as it flowed backward during training. Kaiming He and Microsoft Research solved this with ResNet (*Residual Networks*), adding the original input to the output of each block (`y = F(x) + x`):

```python
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) + x)
```

If a layer adds no useful transformation, the network drives its weights toward zero and passes the signal through intact, making it possible to train stable networks with more than 100 layers.

### Vision Transformers, or ViT (2020)
Adapted by Alexey Dosovitskiy and Google Research, ViTs split an image into square patches (e.g., 16×16 pixels) and treat them like words using global self-attention:

```text
Attention(Q, K, V) = softmax((Q × Kᵀ) / √d) × V
```

Every patch attends to every other patch simultaneously, capturing long-range relationships rather than being limited to neighboring pixels.

### YOLO: Single-Pass Detection (2015-2016)
Before YOLO (*You Only Look Once*, Joseph Redmon et al.), locating objects required evaluating hundreds of regions separately. YOLO predicts bounding boxes and class labels in a single pass, exceeding 45 frames per second on live video.

### SAM: Segment Anything (2023)
Introduced by Meta AI in 2023, SAM (*Segment Anything Model*) splits visual segmentation in two: a heavy encoder that analyzes the image once, and a fast interactive decoder that traces any silhouette pixel by pixel in under 50 milliseconds after receiving a click or bounding box.

## 3. Where It Is Used Today in the Real World

- **Assisted medicine:** Detecting retinopathy in retinal scans, locating nodules, and outlining tumors in biopsies.
- **Autonomous vehicles:** Cameras running YOLO to track pedestrians, cyclists, and traffic lanes at over 60 frames per second.
- **Industrial inspection:** Factory quality control to detect microscopic defects in circuit boards and packaging.
- **Precision agriculture:** Drones equipped with Vision Transformers to spot weeds and optimize fertilizer use across crops.

## 4. What It Does Well, Where It Fails, and What Risks It Poses

| Approach / Model | What it does well | Where it fails | Ideal application |
| :--- | :--- | :--- | :--- |
| **Traditional CNNs** | Efficient with few photos and low compute. | Receptive field limited to local neighborhoods. | Sensors and lightweight mobile devices. |
| **ResNet** | Trains very deep networks without instability. | High memory usage during training. | General-purpose visual backbone. |
| **Vision Transformers** | Captures global relationships across distant regions. | Quadratic cost; demands large datasets. | Foundation models and multimodal systems. |
| **YOLO** | Ultra-fast real-time inference in a single pass. | Can miss tiny or tightly clustered objects. | Traffic cameras, drones, and robotics. |
| **SAM** | Interactively segments any object. | Heavy initial encoder; does not classify categories. | Data annotation and photo editing. |

### Risks and Critical Considerations
- **Adversarial attacks:** Subtle perturbations to specific pixels can trick a network into mistaking a stop sign for a speed-limit sign.
- **Demographic bias:** Training facial systems on unrepresentative datasets produces higher error rates for darker-skinned individuals and women.
- **Biometric surveillance:** Unconsented facial tracking in public spaces threatens privacy; accordingly, the European Union AI Act (2024) prohibits indiscriminate real-time biometric identification in public areas.

## 5. Related Topics

- **Vision-Language Models (VLMs):** Networks such as GPT-4o and Gemini that combine vision and language to reason over images.
- **Diffusion Models:** Generative algorithms (Stable Diffusion, Midjourney) that produce images from text.
- **Self-Supervised Learning (DINO, MAE):** Methods that train networks by masking parts of an image and asking the model to reconstruct them without human labels.
- **Semantic and Instance Segmentation:** Techniques for classifying scenes pixel by pixel or distinguishing each individual object.
