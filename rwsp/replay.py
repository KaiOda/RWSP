"""Normalize timing measurements for deterministic evidence comparisons."""

_SUBMISSION_FIELDS = ("candidate", "source", "public_context")


def normalize_elapsed(
    value: object, *, traverse_tuples: bool = False, preserve_submissions: bool = False,
) -> object:
    """Zero only nonnegative integer timings, respecting the recorder's document shape."""
    def normalize(item):
        if type(item) is dict:
            fields = {}
            for key, field in item.items():
                if preserve_submissions and key in _SUBMISSION_FIELDS:
                    fields[key] = field
                elif key == "elapsed_ns" and type(field) is int and field >= 0:
                    fields[key] = 0
                else:
                    fields[key] = normalize(field)
            return fields
        if type(item) is list or (traverse_tuples and type(item) is tuple):
            return [normalize(field) for field in item]
        return item

    return normalize(value)
