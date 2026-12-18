"""xNet-I with a ConvNeXt encoder, as in the paper's ablation (Table 1).

The paper's ablation uses an ImageNet-22k ConvNeXt-T encoder and a ConvNeXt-T
decoder. The released head only has Swin and DINOv2 encoders; this subclass
reuses SwinXConvI unchanged except that a timm ConvNeXt returns BCHW features.
Loaded through ``custom_imports`` in the replication configs.
"""
from depth.models.builder import HEADS
from depth.models.decode_heads.xnet import SwinXConvI


@HEADS.register_module()
class ConvXConvI(SwinXConvI):
    """xNet-I: ConvNeXt encoder x ConvNeXt pre-trained (or random) decoder."""

    def _encode_for_stem(self, image):
        encoded = self.m1(image)
        return self.rb4(encoded, bchw=True).permute(0, 3, 1, 2).contiguous()
