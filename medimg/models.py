import timm
import torch.nn as nn


def build_model(cfg, num_out):
    m = cfg["model"]
    return timm.create_model(m["name"], pretrained=m["pretrained"], num_classes=num_out,
                             drop_rate=m["drop_rate"], drop_path_rate=m["drop_path_rate"])


def build_seg(cfg):
    import segmentation_models_pytorch as smp
    m = cfg["model"]
    return getattr(smp, m["arch"])(encoder_name=m["encoder"],
                                   encoder_weights="imagenet" if m["pretrained"] else None,
                                   classes=1, activation=None)


def ema_wrap(model, decay):
    if not decay:
        return None
    from timm.utils import ModelEmaV2
    return ModelEmaV2(model, decay=decay)
