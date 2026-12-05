import pytest
import torch

from thyrovision.models import (
    build_model,
    head_parameters,
    set_backbone_trainable,
)


@pytest.mark.parametrize("name", ["resnet50", "efficientnet_b0"])
def test_output_is_one_logit_per_image(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 1)


@pytest.mark.parametrize("name", ["resnet50", "efficientnet_b0"])
def test_freeze_backbone_leaves_only_head_trainable(name):
    model = build_model(name, pretrained=False)
    set_backbone_trainable(model, False)
    head_ids = {id(p) for p in head_parameters(model)}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == head_ids
    assert len(head_ids) > 0


@pytest.mark.parametrize("name", ["resnet50", "efficientnet_b0"])
def test_unfreeze_makes_everything_trainable(name):
    model = build_model(name, pretrained=False)
    set_backbone_trainable(model, False)
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("vgg16", pretrained=False)
