import pytest

from graphiti_core.driver.driver import GraphProvider

try:
    from graphiti_core.driver.falkordb_driver import FalkorDriver

    HAS_FALKORDB = True
except ImportError:
    FalkorDriver = None
    HAS_FALKORDB = False


def _build_query(query: str) -> str:
    driver = FalkorDriver.__new__(FalkorDriver)
    return driver.build_fulltext_query(query, ["group"])


@pytest.mark.skipif(not HAS_FALKORDB, reason="FalkorDB is not installed")
def test_business_code_uses_prefix_match():
    assert _build_query("MCS0015HP01") == "(MCS0015HP01*)"


@pytest.mark.skipif(not HAS_FALKORDB, reason="FalkorDB is not installed")
def test_business_code_and_text_use_and_semantics():
    assert _build_query("MCS0015HP01 color") == "(MCS0015HP01* color)"


@pytest.mark.skipif(not HAS_FALKORDB, reason="FalkorDB is not installed")
def test_ip_octets_do_not_use_prefix_match():
    assert _build_query("10.252.12.40") == "(10 252 12 40)"
