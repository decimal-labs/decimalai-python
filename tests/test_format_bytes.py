from decimalai.cli.main import _format_bytes


def test_format_bytes():
    assert _format_bytes(100) == "100 B"
    assert _format_bytes(1023) == "1023 B"
    assert _format_bytes(1024) == "1.0 KB"
    assert _format_bytes(1536) == "1.5 KB"
    assert _format_bytes(1024**2) == "1.0 MB"
    assert _format_bytes(1024**3) == "1.0 GB"


def test_format_bytes_boundaries():
    assert _format_bytes(0) == "0 B"
    assert _format_bytes(1024**2 - 1) == "1024.0 KB"
    assert _format_bytes(1024**3 - 1) == "1024.0 MB"