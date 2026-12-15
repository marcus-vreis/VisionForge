"""The image corruptions of the robustness suite, on small tensors.

Each corruption is a pure function of the image, the severity and the seed: the
same inputs give the same output, severity 0 is the identity, the output stays a
``[0, 1]`` image of the same shape, and a higher severity moves the image further.
"""

from __future__ import annotations

import pytest
import torch

from visionforge.core import corruptions
from visionforge.core.corruptions import (
    CORRUPTION_NAMES,
    MAX_SEVERITY,
    apply_corruption,
    brightness,
    contrast,
    corrupt,
    gaussian_blur,
    gaussian_noise,
    jpeg,
)


def _image(seed: int = 0, size: int = 8) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(3, size, size, generator=generator)


class TestEveryCorruption:
    @pytest.mark.parametrize("name", CORRUPTION_NAMES)
    def test_severity_zero_is_the_identity(self, name: str) -> None:
        image = _image()
        out = corrupt(image, name, 0, seed=3)
        assert torch.equal(out, image)
        # A copy, so a caller that writes into it does not touch its input.
        assert out.data_ptr() != image.data_ptr()

    @pytest.mark.parametrize("name", CORRUPTION_NAMES)
    @pytest.mark.parametrize("severity", range(1, MAX_SEVERITY + 1))
    def test_the_output_is_an_image_of_the_same_shape(
        self, name: str, severity: int
    ) -> None:
        image = _image()
        out = corrupt(image, name, severity, seed=0)
        assert out.shape == image.shape
        assert out.dtype == image.dtype
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0

    @pytest.mark.parametrize("name", CORRUPTION_NAMES)
    def test_the_same_seed_gives_the_same_image(self, name: str) -> None:
        image = _image()
        assert torch.equal(
            corrupt(image, name, 3, seed=7), corrupt(image, name, 3, seed=7)
        )

    @pytest.mark.parametrize("name", CORRUPTION_NAMES)
    def test_every_level_changes_the_image(self, name: str) -> None:
        image = _image()
        for severity in range(1, MAX_SEVERITY + 1):
            assert not torch.equal(corrupt(image, name, severity), image), severity

    @pytest.mark.parametrize("name", CORRUPTION_NAMES)
    def test_the_input_is_not_written_to(self, name: str) -> None:
        image = _image()
        before = image.clone()
        corrupt(image, name, MAX_SEVERITY, seed=1)
        assert torch.equal(image, before)

    @pytest.mark.parametrize("severity", [-1, MAX_SEVERITY + 1])
    def test_a_severity_outside_the_levels_is_refused(self, severity: int) -> None:
        with pytest.raises(ValueError, match="severity"):
            corrupt(_image(), "gaussian_noise", severity)

    def test_an_unknown_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="fog"):
            corrupt(_image(), "fog", 1)

    def test_the_names_are_the_five_of_the_suite(self) -> None:
        assert CORRUPTION_NAMES == (
            "gaussian_noise",
            "gaussian_blur",
            "brightness",
            "contrast",
            "jpeg",
        )

    def test_each_name_has_one_parameter_per_level(self) -> None:
        assert set(corruptions.LEVELS) == set(CORRUPTION_NAMES)
        for name in CORRUPTION_NAMES:
            assert len(corruptions.LEVELS[name]) == MAX_SEVERITY, name


class TestGaussianNoise:
    def test_another_seed_gives_other_noise(self) -> None:
        image = torch.full((3, 8, 8), 0.5)
        assert not torch.equal(
            gaussian_noise(image, 0.1, seed=0), gaussian_noise(image, 0.1, seed=1)
        )

    def test_the_spread_follows_sigma(self) -> None:
        # Mid-grey and a small sigma: nothing is clipped, so the deviation is
        # the noise's own.
        image = torch.full((3, 64, 64), 0.5)
        noise = gaussian_noise(image, 0.05, seed=0) - image
        assert float(noise.std()) == pytest.approx(0.05, rel=0.05)
        assert abs(float(noise.mean())) < 0.005

    def test_a_higher_level_spreads_further(self) -> None:
        image = torch.full((3, 32, 32), 0.5)
        spreads = [
            float((corrupt(image, "gaussian_noise", s, seed=0) - image).std())
            for s in range(1, MAX_SEVERITY + 1)
        ]
        assert spreads == sorted(spreads)


class TestGaussianBlur:
    def test_a_flat_image_stays_flat(self) -> None:
        image = torch.full((3, 6, 6), 0.25)
        assert torch.allclose(gaussian_blur(image, 2.0), image)

    def test_it_smooths_a_single_bright_pixel(self) -> None:
        image = torch.zeros(1, 9, 9)
        image[0, 4, 4] = 1.0
        out = gaussian_blur(image, 1.0)
        assert float(out[0, 4, 4]) < 1.0
        assert float(out[0, 4, 5]) > 0.0
        # Symmetric around the pixel.
        assert torch.allclose(out[0, 4, 3], out[0, 4, 5])
        assert torch.allclose(out[0, 3, 4], out[0, 5, 4])

    def test_a_sigma_wider_than_the_image_still_blurs(self) -> None:
        # The kernel is capped to what reflect padding allows on a 4x4 image.
        image = _image(size=4)
        out = gaussian_blur(image, 6.0)
        assert out.shape == image.shape
        assert float(out.std()) < float(image.std())


class TestBrightness:
    def test_it_adds_the_shift_and_clips_at_one(self) -> None:
        image = torch.tensor([[[0.0, 0.5], [0.8, 1.0]]])
        expected = torch.tensor([[[0.3, 0.8], [1.0, 1.0]]])
        assert torch.allclose(brightness(image, 0.3), expected)


class TestContrast:
    def test_it_pulls_each_channel_towards_its_mean(self) -> None:
        image = torch.tensor([[[0.0, 1.0], [0.0, 1.0]], [[0.2, 0.2], [0.6, 0.6]]])
        # Means 0.5 and 0.4; half the distance from each.
        expected = torch.tensor(
            [[[0.25, 0.75], [0.25, 0.75]], [[0.3, 0.3], [0.5, 0.5]]]
        )
        assert torch.allclose(contrast(image, 0.5), expected)

    def test_factor_zero_leaves_only_the_mean(self) -> None:
        image = _image()
        out = contrast(image, 0.0)
        means = image.mean(dim=(1, 2), keepdim=True).expand_as(image)
        assert torch.allclose(out, means)


class TestJpeg:
    def test_a_flat_grey_survives_the_round_trip(self) -> None:
        image = torch.full((3, 16, 16), 128 / 255)
        assert torch.allclose(jpeg(image, 10), image, atol=2 / 255)

    def test_a_lower_quality_loses_more(self) -> None:
        image = _image(size=32)
        errors = [
            float((corrupt(image, "jpeg", s) - image).abs().mean())
            for s in (1, MAX_SEVERITY)
        ]
        assert errors[0] < errors[1]

    def test_a_single_channel_image_is_encoded_as_grey(self) -> None:
        image = torch.full((1, 16, 16), 64 / 255)
        out = jpeg(image, 25)
        assert out.shape == (1, 16, 16)
        assert torch.allclose(out, image, atol=2 / 255)

    def test_a_four_channel_image_is_refused(self) -> None:
        with pytest.raises(ValueError, match="channels"):
            jpeg(torch.zeros(4, 8, 8), 25)


class TestApplyCorruption:
    def test_a_batch_is_the_images_corrupted_one_by_one(self) -> None:
        batch = torch.stack([_image(0), _image(1), _image(2)])
        out = apply_corruption(batch, "gaussian_noise", 2, seed=5, first_index=10)
        assert out.shape == batch.shape
        for offset in range(3):
            alone = apply_corruption(
                batch[offset : offset + 1],
                "gaussian_noise",
                2,
                seed=5,
                first_index=10 + offset,
            )
            assert torch.equal(out[offset], alone[0])

    def test_the_noise_of_an_image_does_not_depend_on_its_batch(self) -> None:
        """The same image at the same index gets the same noise in any batching."""
        images = torch.stack([_image(i) for i in range(4)])
        whole = apply_corruption(images, "gaussian_noise", 3, seed=0, first_index=0)
        halves = torch.cat(
            [
                apply_corruption(
                    images[:2], "gaussian_noise", 3, seed=0, first_index=0
                ),
                apply_corruption(
                    images[2:], "gaussian_noise", 3, seed=0, first_index=2
                ),
            ]
        )
        assert torch.equal(whole, halves)

    def test_two_images_get_different_noise(self) -> None:
        flat = torch.full((2, 3, 8, 8), 0.5)
        out = apply_corruption(flat, "gaussian_noise", 1, seed=0, first_index=0)
        assert not torch.equal(out[0], out[1])

    def test_severity_zero_returns_the_batch_unchanged(self) -> None:
        batch = torch.stack([_image(0), _image(1)])
        out = apply_corruption(batch, "jpeg", 0, seed=0, first_index=0)
        assert torch.equal(out, batch)
