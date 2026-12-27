import socket

from agrismart.utils.ports import find_free_port
from agrismart.utils.text import pretty_label


def test_pretty_label():
    assert pretty_label("Corn_(maize)___Common_rust_") == "Corn (maize) - Common rust"


def test_find_free_port_skips_busy_port():
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        port = busy.getsockname()[1]
        assert find_free_port(port, port) is None
        assert find_free_port(port, port + 5) not in (None, port)
