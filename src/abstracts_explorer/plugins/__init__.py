"""
Download Plugins
================

This module provides downloadable plugin implementations for different data sources.

Available plugins:
- AAAIDownloaderPlugin: Official AAAI proceedings data
- AISTATSDownloaderPlugin: Official AISTATS conference data
- AGUDownloaderPlugin: AGU annual meeting data via m-anage
- CHIDownloaderPlugin: ACM CHI conference data (from SIGCHI program JSON)
- HAICONDownloaderPlugin: HAICON (Helmholtz AI Conference) data via ConfTool
- ICLRDownloaderPlugin: Official ICLR conference data
- ICMLDownloaderPlugin: Official ICML conference data
- IGARSSDownloaderPlugin: IGARSS conference data (via IEEE Xplore)
- IEEEVISDownloaderPlugin: Official IEEE VIS conference data
- ML4PSDownloaderPlugin: ML4PS workshop data
- NeurIPSDownloaderPlugin: Official NeurIPS conference data

The plugin framework is provided by the abstracts_explorer.plugin module.
"""

# Re-export plugin framework from abstracts_explorer.plugin
from abstracts_explorer.plugin import (
    # Plugin base classes
    DownloaderPlugin,
    HTTPDownloaderPlugin,
    # Registry
    PluginRegistry,
    register_plugin,
    get_plugin,
    get_all_plugins,
    list_plugins,
    list_plugin_names,
    # Conversion utilities
    convert_to_lightweight_schema,
    # HTTP utilities
    RateLimitCooldown,
    fetch_with_retries,
    get_failed_downloads_path,
    # Pydantic models
    LightweightPaper,
    # Validation functions
    sanitize_author_names,
    validate_lightweight_paper,
    validate_lightweight_papers,
)


import importlib
from typing import Any

_PLUGIN_CLASS_MODULES = {
    "AAAIDownloaderPlugin": "abstracts_explorer.plugins.aaai_downloader",
    "AISTATSDownloaderPlugin": "abstracts_explorer.plugins.aistats_downloader",
    "AGUDownloaderPlugin": "abstracts_explorer.plugins.agu_downloader",
    "CHIDownloaderPlugin": "abstracts_explorer.plugins.chi_downloader",
    "HAICONDownloaderPlugin": "abstracts_explorer.plugins.haicon_downloader",
    "ICLRDownloaderPlugin": "abstracts_explorer.plugins.iclr_downloader",
    "ICMLDownloaderPlugin": "abstracts_explorer.plugins.icml_downloader",
    "IGARSSDownloaderPlugin": "abstracts_explorer.plugins.igarss_downloader",
    "IEEEVISDownloaderPlugin": "abstracts_explorer.plugins.ieeevis_downloader",
    "ML4PSDownloaderPlugin": "abstracts_explorer.plugins.ml4ps_downloader",
    "NeurIPSDownloaderPlugin": "abstracts_explorer.plugins.neurips_downloader",
}


def load_plugins() -> None:
    """Import built-in plugin modules once, registering them lazily."""
    for module_path in sorted(set(_PLUGIN_CLASS_MODULES.values())):
        importlib.import_module(module_path)


def __getattr__(name: str) -> Any:
    """Lazily import a built-in plugin class on first access."""
    module_path = _PLUGIN_CLASS_MODULES.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    # Plugin base classes
    "DownloaderPlugin",
    "HTTPDownloaderPlugin",
    # Registry
    "PluginRegistry",
    "register_plugin",
    "get_plugin",
    "get_all_plugins",
    "list_plugins",
    "list_plugin_names",
    # Conversion utilities
    "convert_to_lightweight_schema",
    # HTTP utilities
    "RateLimitCooldown",
    "fetch_with_retries",
    "get_failed_downloads_path",
    # Pydantic models
    "LightweightPaper",
    # Validation functions
    "sanitize_author_names",
    "validate_lightweight_paper",
    "validate_lightweight_papers",
    # Plugin implementations
    "AAAIDownloaderPlugin",
    "AISTATSDownloaderPlugin",
    "AGUDownloaderPlugin",
    "CHIDownloaderPlugin",
    "HAICONDownloaderPlugin",
    "ICLRDownloaderPlugin",
    "ICMLDownloaderPlugin",
    "IGARSSDownloaderPlugin",
    "IEEEVISDownloaderPlugin",
    "ML4PSDownloaderPlugin",
    "NeurIPSDownloaderPlugin",
]
