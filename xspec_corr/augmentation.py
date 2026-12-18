"""Cross-spectral channel permutation and radiometric augmentation."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany
# Adapted from CVGEvaluationHyperspectralOpticalFlow, b398107.

import torch

import torch.nn.functional as F

import random


def identity(x):
    return x


def identityFlipped(x):
    return 1.0 - x


def squareRoot(x):
    return torch.sqrt(x)


def squareRootFlipped(x):
    return 1.0 - torch.sqrt(x)


def squareRootFlippedFlipped(x):
    return torch.sqrt(1.0 - x)


def squareRootFlippedFlippedFlipped(x):
    return 1.0 - torch.sqrt(1.0 - x)


def powerTwo(x):
    return torch.pow(x, 2.0)


def powerTwoFlipped(x):
    return 1.0 - torch.pow(x, 2.0)


def powerTwoFlippedFlipped(x):
    return torch.pow(1.0 - x, 2.0)


def powerTwoFlippedFlippedFlipped(x):
    return 1.0 - torch.pow(1.0 - x, 2.0)


def powerFour(x):
    return torch.pow(x, 4.0)


def powerFourFlipped(x):
    return 1.0 - torch.pow(x, 4.0)


def powerFourFlippedFlipped(x):
    return torch.pow(1.0 - x, 4.0)


def powerFourFlippedFlippedFlipped(x):
    return 1.0 - torch.pow(1.0 - x, 4.0)


def log2(x):
    return torch.log2(x + 1.0)


def log2Flipped(x):
    return torch.log2(1.0 - x + 1.0)


def log2FlippedFlipped(x):
    return 1.0 - torch.log2(x + 1.0)


def log2FlippedFlippedFlipped(x):
    return 1.0 - torch.log2(1.0 - x + 1.0)


# TODO also use non-monotonic functions (over 0..1), such as f(x) = 0.5 * (x+1)^2


function_list = [
    identity,
    squareRoot,
    squareRootFlippedFlippedFlipped,
    powerTwo,
    powerTwoFlippedFlippedFlipped,
    powerFour,
    powerFourFlippedFlippedFlipped,
    log2,
    log2FlippedFlippedFlipped,
]

flipped_function_list = [
    identityFlipped,
    squareRootFlipped,
    squareRootFlippedFlipped,
    powerTwoFlipped,
    powerTwoFlippedFlipped,
    powerFourFlipped,
    powerFourFlippedFlipped,
    log2Flipped,
    log2FlippedFlipped,
]


def apply_random_function(
    x: torch.Tensor, use_flipped: bool, use_offset: bool
) -> torch.Tensor:
    assert torch.all(x >= 0.0) and torch.all(x <= 1.0), x

    # apply random function
    fl = function_list.copy()
    if use_flipped:
        fl.extend(flipped_function_list)
        assert len(fl) == len(function_list) + len(flipped_function_list)

    index = random.randint(0, len(fl) - 1)

    result = fl[index](x)

    assert torch.all(result >= 0.0) and torch.all(result <= 1.0)

    # add random offset
    if use_offset:
        max_offset = 0.5
        result += random.uniform(-max_offset, max_offset)
        result = result.clamp(0.0, 1.0)

    return result


def process_image(
    image: torch.Tensor,
    apply_channel_functions: bool,
    use_flipped: bool,
    use_offset: bool,
    permute_channels: bool = False,
    grayscaling: bool = False,
    normalize=True,
    low=0.0,
    high=255.0,
) -> torch.Tensor:
    assert low < high
    assert grayscaling != permute_channels, "You need to select one, but not both"

    # Expecting a tensor (image) of shape [batches, ch, height, width]
    original_shape = image.shape
    original_dim_was_three = False
    if image.dim() == 3:
        image = image.unsqueeze(0)
        original_dim_was_three = True
    assert image.dim() == 4
    batches, ch, height, width = image.shape

    # move to 0..1 space
    image = (image - low) / (high - low)

    # Apply random functions to channel
    if apply_channel_functions:
        for b in range(0, batches):
            for currentChannel in range(0, ch):
                image[b, currentChannel, :, :] = apply_random_function(
                    image[b, currentChannel, :, :],
                    use_flipped=use_flipped,
                    use_offset=use_offset,
                )

    # Normalize per channel
    if normalize:
        image_min = torch.amin(image, (2, 3)).unsqueeze(-1).unsqueeze(-1)
        image_max = torch.amax(image, (2, 3)).unsqueeze(-1).unsqueeze(-1)
        assert image_min.shape == torch.Size([batches, ch, 1, 1])
        span = image_max - image_min
        image = torch.where(span > 0, (image - image_min) / span.clamp_min(1e-12), image)

    image = image * (high - low) + low

    if grayscaling:
        # Average each pixel over all channels or alternatively permute channels
        image = torch.mean(image, dim=1, keepdim=True)
        assert image.shape == torch.Size([batches, 1, height, width])
        # Create new RGB image with the previous grayscale image duplicated to each channel
        image = image.expand(batches, 3, height, width)

    else:
        assert permute_channels
        for b in range(0, batches):
            perm = torch.randperm(ch)
            image[b] = image[b, perm]

    assert image.shape == torch.Size([batches, 3, height, width])

    if original_dim_was_three:
        image = image.squeeze(0)

    assert original_shape == image.shape

    return image


def use_just_one_channel(image, ch):
    original_shape = image.shape
    original_dim_was_three = False
    if image.dim() == 3:
        image = image.unsqueeze(0)
        original_dim_was_three = True
    assert image.dim() == 4
    batches, orig_ch, height, width = image.shape
    assert 0 <= ch < orig_ch
    image = image[:, ch:ch + 1, :, :]
    image = image.expand(batches, 3, height, width)

    assert image.shape == torch.Size([batches, 3, height, width])

    if original_dim_was_three:
        image = image.squeeze(0)

    assert original_shape == image.shape

    return image


def process_images(
    img1,
    img2,
    num_images_processed: int,
    apply_functions: bool,
    use_flipped: bool,
    use_offset: bool,
    use_red_and_blue: bool,
    permute_channels: bool = False,
    grayscaling: bool = False,
):
    assert 0 <= num_images_processed <= 2

    if use_red_and_blue:
        img1 = use_just_one_channel(img1, 2)
        img2 = use_just_one_channel(img2, 0)
    elif num_images_processed > 0:
        img2 = process_image(
            img2,
            apply_channel_functions=apply_functions,
            use_flipped=use_flipped,
            use_offset=use_offset,
            grayscaling=grayscaling,
            permute_channels=permute_channels,
            normalize=True,
        )
        if num_images_processed == 2:
            img1 = process_image(
                img1,
                apply_channel_functions=apply_functions,
                use_flipped=use_flipped,
                use_offset=use_offset,
                grayscaling=grayscaling,
                permute_channels=permute_channels,
                normalize=True,
            )

    return (img1, img2)
