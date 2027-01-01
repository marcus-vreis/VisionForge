import random
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from visionforge.models.factory import ModelFactory, final_linear, load_local_weights
from visionforge.utils.config import ModelConfig
from visionforge.utils.messages import Lang, using_lang


def make_model_config(**overrides: Any) -> ModelConfig:
    defaults: dict[str, Any] = {
        "name": "resnet18",
        "num_classes": 1,
        "pretrained": False,
    }
    defaults.update(overrides)
    return ModelConfig.model_validate(defaults)


class TestModelFactoryClassifierReplacement:
    @pytest.mark.parametrize("name", ["resnet18", "resnet34", "resnet50", "resnet101"])
    def test_resnet_output_size(self, name: str) -> None:
        """ResNet classifiers must output num_classes neurons."""
        config = make_model_config(name=name, num_classes=3)
        model = ModelFactory.create(config)
        out = model(torch.randn(1, 3, 64, 64))
        assert out.shape == (1, 3)

    @pytest.mark.parametrize("name", ["efficientnet_b1", "efficientnet_b7"])
    def test_efficientnet_output_size(self, name: str) -> None:
        """EfficientNet classifiers must output num_classes neurons."""
        config = make_model_config(name=name, num_classes=5)
        model = ModelFactory.create(config)
        out = model(torch.randn(1, 3, 64, 64))
        assert out.shape == (1, 5)

    @pytest.mark.parametrize("name", ["vgg16", "vgg19", "alexnet"])
    def test_vgg_alexnet_output_size(self, name: str) -> None:
        """VGG and AlexNet classifiers must output num_classes neurons."""
        config = make_model_config(name=name, num_classes=2)
        model = ModelFactory.create(config)
        out = model(torch.randn(1, 3, 64, 64))
        assert out.shape == (1, 2)

    def test_binary_output_single_neuron(self) -> None:
        """Binary config (num_classes=1) must produce a single-neuron output."""
        config = make_model_config(name="resnet18", num_classes=1)
        model = ModelFactory.create(config)
        out = model(torch.randn(1, 3, 64, 64))
        assert out.shape == (1, 1)


class TestModelFactoryWeights:
    def test_pretrained_false_produces_module(self) -> None:
        """ModelFactory must return an nn.Module when pretrained=False."""
        config = make_model_config(pretrained=False)
        model = ModelFactory.create(config)
        assert isinstance(model, nn.Module)

    def test_local_weights_loaded(self, tmp_path: Path) -> None:
        """When weights_path is set, local weights must be loaded."""
        # Save a minimal valid state dict to a file.
        config = make_model_config(name="resnet18", num_classes=1, pretrained=False)
        real_model = ModelFactory.create(config)
        weights_file = tmp_path / "weights.pth"
        torch.save(real_model.state_dict(), weights_file)

        config_with_path = make_model_config(
            name="resnet18",
            num_classes=1,
            pretrained=False,
            weights_path=weights_file,
        )
        loaded_model = ModelFactory.create(config_with_path)
        assert isinstance(loaded_model, nn.Module)

    def test_local_weights_skip_imagenet(self, tmp_path: Path) -> None:
        """When weights_path is set, ImageNet weights must not be fetched."""
        config = make_model_config(name="resnet18", num_classes=1, pretrained=False)
        real_model = ModelFactory.create(config)
        weights_file = tmp_path / "weights.pth"
        torch.save(real_model.state_dict(), weights_file)

        config_with_path = make_model_config(
            name="resnet18",
            num_classes=1,
            pretrained=True,
            weights_path=weights_file,
        )

        with patch("torchvision.models.resnet18") as mock_builder:
            mock_model = MagicMock(spec=nn.Module)
            mock_model.fc = nn.Linear(512, 1)
            mock_builder.return_value = mock_model
            ModelFactory.create(config_with_path)
            # weights=None should have been passed (not "IMAGENET1K_V1")
            _, kwargs = mock_builder.call_args
            assert kwargs.get("weights") is None

    @pytest.mark.parametrize("case", ["resume state", "another architecture", "tensor"])
    def test_a_file_with_no_weight_of_this_model_is_refused(
        self, tmp_path: Path, case: str
    ) -> None:
        """Training went on from random weights: weights_path also skips ImageNet."""
        trained = ModelFactory.create(make_model_config()).state_dict()
        content: dict[str, Any] = {
            # core/resume.py keeps the weights under "model".
            "resume state": {"format_version": 2, "epoch": 1, "model": trained},
            "another architecture": trained,
            "tensor": torch.zeros(3),
        }
        ckpt = tmp_path / "resume.pt"
        torch.save(content[case], ckpt)
        name = "alexnet" if case == "another architecture" else "resnet18"

        with using_lang("pt"), pytest.raises(ValueError, match="nenhum peso") as error:
            ModelFactory.create(make_model_config(name=name, weights_path=ckpt))

        assert str(ckpt) in str(error.value)
        assert "best_model.pth" in str(error.value)

    @pytest.mark.parametrize("case", ["empty", "random bytes", "cut", "whole model"])
    def test_a_file_that_is_no_checkpoint_is_refused(
        self, tmp_path: Path, case: str
    ) -> None:
        """torch answers each with another exception, none of them for the user."""
        ckpt = tmp_path / "mine.pth"
        torch.save(nn.Linear(1, 1) if case == "whole model" else {}, ckpt)
        if case == "empty":
            ckpt.write_bytes(b"")
        elif case == "random bytes":
            ckpt.write_bytes(random.Random(0).randbytes(512))
        elif case == "cut":
            ckpt.write_bytes(ckpt.read_bytes()[:-100])

        texts: dict[Lang, str] = {
            "pt": "não pôde ser lido",
            "en": "could not be read",
        }
        for lang, text in texts.items():
            with using_lang(lang), pytest.raises(ValueError, match=text) as error:
                load_local_weights(nn.Linear(1, 1), ckpt)
            assert str(ckpt) in str(error.value)
            assert "state_dict" in str(error.value)
            assert error.value.__cause__ is not None

    def test_a_file_the_system_does_not_open_keeps_its_own_error(
        self, tmp_path: Path
    ) -> None:
        """It may be a good checkpoint, locked or gone."""
        with pytest.raises(FileNotFoundError):
            load_local_weights(nn.Linear(1, 1), tmp_path / "gone.pth")

    def test_a_partial_checkpoint_still_loads(self, tmp_path: Path) -> None:
        trained = ModelFactory.create(make_model_config())
        partial = {k: v for k, v in trained.state_dict().items() if "layer4" not in k}
        torch.save(partial, tmp_path / "partial.pth")

        model = ModelFactory.create(
            make_model_config(weights_path=tmp_path / "partial.pth")
        )

        loaded = model.state_dict()
        assert all(torch.equal(loaded[k], v) for k, v in partial.items())

    @pytest.mark.parametrize("name", ["resnet18", "vgg16", "vit_b_16"])
    def test_a_run_with_other_classes_gives_everything_but_its_head(
        self, tmp_path: Path, name: str
    ) -> None:
        """Train on a big dataset, fine-tune on a small one (ADR-027)."""
        big = ModelFactory.create(make_model_config(name=name, num_classes=5))
        torch.save(big.state_dict(), tmp_path / "best_model.pth")
        config = make_model_config(
            name=name, num_classes=3, weights_path=tmp_path / "best_model.pth"
        )

        small = ModelFactory.create(config)

        head = final_linear(small)
        assert isinstance(head, nn.Linear)
        assert head.out_features == 3
        theirs, ours = big.state_dict(), small.state_dict()
        different = [k for k in ours if ours[k].shape != theirs[k].shape]
        assert len(different) == 2
        assert all(torch.equal(ours[k], theirs[k]) for k in ours if k not in different)

    def test_a_different_shape_inside_the_network_is_refused(
        self, tmp_path: Path
    ) -> None:
        """resnet50 has layers of resnet18's names and other shapes."""
        other = ModelFactory.create(make_model_config(name="resnet18"))
        ckpt = tmp_path / "other.pth"
        torch.save(other.state_dict(), ckpt)

        with using_lang("pt"), pytest.raises(ValueError, match="outra forma") as error:
            ModelFactory.create(make_model_config(name="resnet50", weights_path=ckpt))

        assert str(ckpt) in str(error.value)
        assert "layer1.0.conv1.weight" in str(error.value)
