# Same as xnet_i_convnext_t_nyu795_22k.py, but the ConvNeXt-T decoder is
# randomly initialised (the paper's "xNet-I-0" row in Table 1).
_base_ = ['./xnet_i_convnext_t_nyu795_22k.py']
model = dict(decode_head=dict(decoder_pretrained=False))
