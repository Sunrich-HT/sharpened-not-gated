"""Stimulus loader: every hard-coded name list, probe, template and corpus config
lives in data/*.json (the reproducibility data appendix). Scripts import from
here instead of embedding literals, so the data is inspectable and editable in one
place. Values are byte-identical to the original in-script literals (see
data/verify_stimuli.py). Path is resolved relative to this file, so it works from
any working directory.
"""
import json, os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))          # src/lib -> src -> package root
_D = os.path.join(_ROOT, "data")


def load(name):
    """Load data/<name>.json verbatim (list or dict of str)."""
    with open(os.path.join(_D, name + ".json")) as f:
        return json.load(f)


def load_pairs(name):
    """Load a list of [a, b] pairs as a list of (a, b) tuples (restores the
    tuple type the interchange scripts index with)."""
    return [tuple(x) for x in load(name)]


def load_tuple(name):
    """Load a 2-element [male_list, female_list] as a tuple of two lists (GN/RN)."""
    return tuple(load(name))


def load_skew():
    """Load the injection skew table with integer dose keys (JSON stringifies them)."""
    return {int(k): v for k, v in load("SKEW").items()}
