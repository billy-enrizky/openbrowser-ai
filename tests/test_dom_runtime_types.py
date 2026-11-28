"""DOM schemas retain the SDK's runtime literal constraints."""

from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from openbrowser.dom.views import EnhancedAXProperty, EnhancedDOMTreeNode


def test_accessibility_property_retains_sdk_enum():
    from cdp_use.cdp.accessibility.types import AXPropertyName

    adapter = TypeAdapter(EnhancedAXProperty)
    assert adapter.json_schema()['properties']['name']['enum'] == list(get_args(AXPropertyName))
    with pytest.raises(ValidationError):
        adapter.validate_python({'name': 'not-a-protocol-property', 'value': None})


def test_shadow_root_retains_sdk_enum():
    from cdp_use.cdp.dom.types import ShadowRootType

    adapter = TypeAdapter(EnhancedDOMTreeNode.__annotations__['shadow_root_type'])
    assert adapter.json_schema()['anyOf'][0]['enum'] == list(get_args(ShadowRootType))
    with pytest.raises(ValidationError):
        adapter.validate_python('not-a-protocol-shadow-root')
