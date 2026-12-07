import json

import numpy as np
from PIL import Image
import pytest

from camouflage.photo_pipeline import (
    compose_edit,
    letterbox,
    main,
    match_target,
    prepare_inputs,
    transform_box,
)


def inputs():
    image = Image.fromarray(np.arange(12 * 9 * 3, dtype=np.uint8).reshape(9, 12, 3))
    mask = Image.new("L", image.size)
    mask.paste(255, (3, 2, 9, 7))
    return image, mask


def test_padding_preserves_pixels_and_mask_alpha():
    image, mask = inputs()
    padded, api_mask, crop = prepare_inputs(image, mask, (16, 16))
    assert crop == [2, 3, 14, 12]
    np.testing.assert_array_equal(np.asarray(padded.crop(crop)), np.asarray(image))
    np.testing.assert_array_equal(
        np.asarray(api_mask.getchannel("A").crop(crop)), 255 - np.asarray(mask)
    )
    assert api_mask.getpixel((0, 0))[3] == 255


@pytest.mark.parametrize("feather", [0, 0.5, 3])
def test_compositing_never_changes_outside_even_with_feathering(feather):
    image, mask = inputs()
    generated = Image.new("RGB", (16, 16), "white")
    result, integrity = compose_edit(image, generated, mask, [2, 3, 14, 12], feather)
    outside = np.asarray(mask) == 0
    np.testing.assert_array_equal(np.asarray(result)[outside], np.asarray(image)[outside])
    assert integrity["outside_mask_changed_pixels"] == 0
    assert integrity["changed_pixels"] > 0


def test_invalid_crop_and_nonbinary_mask_are_rejected():
    image, mask = inputs()
    with pytest.raises(ValueError, match="outside"):
        compose_edit(image, image, mask, [-1, 0, 11, 9])
    with pytest.raises(ValueError, match="dimensions"):
        compose_edit(image, image, mask, [0, 0, 11, 9])
    mask.putpixel((0, 0), 128)
    with pytest.raises(ValueError, match="binary"):
        prepare_inputs(image, mask, (16, 16))


def test_full_target_and_partial_candidate_are_distinct():
    result = match_target([[2, 1, 8, 4]], [0.91], [0, 0, 10, 20])
    assert result["no_match"] and result["matched"] is None
    assert result["aggregate_score"] == 0
    assert result["center_inside_candidate"]["confidence"] == 0.91


def test_match_selects_highest_confidence_among_eligible_boxes_only():
    result = match_target(
        [[0, 0, 10, 20], [1, 1, 9, 19], [3, 1, 6, 4]], [0.6, 0.8, 0.99], [0, 0, 10, 20]
    )
    assert result["matched"]["confidence"] == 0.8
    assert result["center_inside_candidate"]["confidence"] == 0.99
    assert not result["no_match"]


def test_empty_detections_and_invalid_scores():
    result = match_target([], [], [0, 0, 10, 20])
    assert result["center_inside_candidate"] is None
    with pytest.raises(ValueError):
        match_target([[0, 0, 10, 20]], [], [0, 0, 10, 20])
    with pytest.raises(ValueError):
        match_target([[0, 0, 10, 20]], [float("nan")], [0, 0, 10, 20])


def test_letterbox_round_trip_uses_actual_dimensions():
    image = Image.new("RGB", (317, 701))
    pixels, geometry = letterbox(image)
    assert pixels.shape == (416, 416, 3)
    box = [5.5, 7.1, 301.0, 698.0]
    assert transform_box(transform_box(box, geometry), geometry, inverse=True) == pytest.approx(box)


def test_cli_prepare_compose_and_tampering_guard(tmp_path):
    image, mask = inputs()
    image.save(tmp_path / "photo.png")
    mask.save(tmp_path / "mask.png")
    prepared, composed = tmp_path / "prepared", tmp_path / "composed"
    main(
        [
            "prepare",
            "--image",
            str(tmp_path / "photo.png"),
            "--mask",
            str(tmp_path / "mask.png"),
            "--canvas",
            "16",
            "16",
            "--output",
            str(prepared),
        ]
    )
    Image.new("RGB", (16, 16), "red").save(tmp_path / "generated.png")
    command = [
        "compose",
        "--prepared",
        str(prepared),
        "--generated",
        str(tmp_path / "generated.png"),
        "--output",
        str(composed),
    ]
    main(command)
    assert json.loads((composed / "integrity.json").read_text())["outside_mask_changed_pixels"] == 0
    with pytest.raises(FileExistsError):
        main(command)
    Image.new("L", image.size, 255).save(prepared / "garment-mask.png")
    with pytest.raises(ValueError, match="changed"):
        main(command)
