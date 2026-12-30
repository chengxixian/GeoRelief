# PanoVGGT inference modules

Selected inference files from [YijingGuo-June/PanoVGGT](https://github.com/YijingGuo-June/PanoVGGT/tree/754bd13e1bb577f1a83aab22c29b9ec477941c9a), copyright 2026 Yijing Guo, MIT. See LICENSE-MIT.txt. The Meta DINOv2 components and aggregator retain their Apache-2.0 notices. See LICENSE-Apache-2.0.txt.

GeoRelief uses package-relative imports, omits the secondary DINOv2 download and model hub mixin, initializes small buffers on CPU for meta-device loading, and lets PyTorch dispatch attention with bounded query tiles on HIP and CPU. The original pos_embed.py is excluded. GeoRelief supplies its own two-axis rotary encoding. Model weights are fetched separately from [the authors' repository](https://huggingface.co/YijingGuo/PanoVGGT).
