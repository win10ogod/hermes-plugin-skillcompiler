"""Hermes standalone entry point."""

from pathlib import Path


def register(ctx):
    if __package__ and __package__ != "hermes_plugin_skillcompiler":
        from .skillcompiler.hermes import register_plugin
    else:
        from skillcompiler.hermes import register_plugin
    register_plugin(ctx, Path(__file__).parent / "skills" / "skillcompiler" / "SKILL.md")
