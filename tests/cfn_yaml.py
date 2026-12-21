"""Safe CloudFormation YAML loading for tests.

``yaml.safe_load`` rejects CloudFormation short-form intrinsics such as ``!Ref`` and
``!GetAtt``. This loader builds on ``yaml.SafeLoader`` (no arbitrary object construction)
and keeps those tags as their plain scalar, list or mapping value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class _CloudFormationSafeLoader(yaml.SafeLoader):
    """SafeLoader that tolerates CloudFormation ``!Tag`` intrinsics."""


def _construct_intrinsic(loader: yaml.SafeLoader, _tag_suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_mapping(node, deep=True)


_CloudFormationSafeLoader.add_multi_constructor("!", _construct_intrinsic)


def load_cfn_template(path: Path) -> Any:
    """Parse a CloudFormation YAML template without executing or constructing objects."""
    loader = _CloudFormationSafeLoader(path.read_text())
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()
