"""Settings validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from config import Settings


@pytest.mark.parametrize(
    "field,value",
    [("CHUNK_SIZE", 0), ("TOP_K", 0), ("MIN_ANSWER_SCORE", 2.0)],
)
def test_out_of_range_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})
