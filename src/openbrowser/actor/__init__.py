"""CDP-Use High-Level Library

A Playwright-like library built on top of CDP (Chrome DevTools Protocol).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from .element import Element
	from .mouse import Mouse
	from .page import Page
	from .utils import Utils

_LAZY_IMPORTS = {
	'Element': ('.element', 'Element'),
	'Mouse': ('.mouse', 'Mouse'),
	'Page': ('.page', 'Page'),
	'Utils': ('.utils', 'Utils'),
}


def __getattr__(name: str):
	if name in _LAZY_IMPORTS:
		from importlib import import_module

		module_path, attr_name = _LAZY_IMPORTS[name]
		attr = getattr(import_module(f'openbrowser.actor{module_path}'), attr_name)
		globals()[name] = attr
		return attr
	raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = ['Page', 'Element', 'Mouse', 'Utils']
