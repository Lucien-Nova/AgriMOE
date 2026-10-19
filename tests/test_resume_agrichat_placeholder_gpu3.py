
from PIL import Image

from scripts.resume_agrichat_placeholder_gpu3 import compatible_rgb, patched_rgb_conversion


def test_1x1_palette_placeholder_becomes_constant_2x2_rgb():
    source = Image.new("P", (1, 1), color=7)
    source.putpalette([i for value in range(256) for i in (value, value, value)])
    output = compatible_rgb(source)
    assert output.mode == "RGB" and output.size == (2, 2)
    assert len(set(output.getdata())) == 1


def test_normal_rgb_image_is_byte_preserved():
    source = Image.new("RGB", (3, 2), color=(10, 20, 30))
    output = compatible_rgb(source)
    assert output.size == source.size and output.tobytes() == source.tobytes()


def test_process_patch_is_scoped_and_restored():
    original = Image.Image.convert
    source = Image.new("P", (1, 1))
    with patched_rgb_conversion():
        assert source.convert("RGB").size == (2, 2)
    assert Image.Image.convert is original
    assert source.convert("RGB").size == (1, 1)
