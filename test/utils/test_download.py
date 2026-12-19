from ppsci.utils.download import _is_a_single_dir
from ppsci.utils.download import _is_a_single_file


def test_is_a_single_file():
    assert _is_a_single_file(["weights.pdparams"]) is True
    assert _is_a_single_file(["dir/weights.pdparams"]) is False
    assert _is_a_single_file(["a.txt", "b.txt"]) is False
    assert _is_a_single_file([]) is False


def test_is_a_single_dir():
    assert _is_a_single_dir(["dir/a.txt", "dir/b.txt"]) is True
    assert _is_a_single_dir(["dir1/a.txt", "dir2/b.txt"]) is False
