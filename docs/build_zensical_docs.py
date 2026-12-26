#!/usr/bin/env python3
# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Build bilingual (zh + en) PaddleScience docs with Zensical from mkdocs.yml.

Supports two layouts:
1. Single-version layout (when --version is omitted):
       <output-dir>/          -> Chinese (default) + Chinese search.json
       <output-dir>/en/       -> English           + English search.json

2. Multi-version layout (when --version is provided, compatible with Zensical's
   built-in mike version selector):
       <output-dir>/index.html          -> redirects to zh/<default-version>/
       <output-dir>/zh/index.html       -> redirects to <default-version>/
       <output-dir>/zh/versions.json    -> version metadata for Chinese site
       <output-dir>/zh/<version>/       -> Chinese docs for <version>
       <output-dir>/en/index.html       -> redirects to <default-version>/
       <output-dir>/en/versions.json    -> version metadata for English site
       <output-dir>/en/<version>/       -> English docs for <version>
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

SCRIPT_REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_ASSET_DIRS = ("images", "stylesheets", "javascripts", "casts")
UNSUPPORTED_OR_STAGED_PLUGINS = {
    "i18n",
    "include-markdown",
    "mike",
    "git-revision-date-localized",
}
ZENSICAL_ONLY_FEATURES = ("navigation.instant",)
PYNAME_SENTINEL = "__PYNAME_TAG__:"
DOC_HREF_RE = re.compile(
    r'(<a\b[^>]*?\bhref=")https?://(?:'
    r"paddlepaddle\.github\.io/PaddleScience/(?:zh|en)/latest"
    r"|paddlescience-docs\.readthedocs\.io/(?:zh-cn|zh|en)/(?:latest|release-[0-9.]+)"
    r')/([^"]*)"',
    re.I,
)
EN_ANCHOR_MAP = {
    ("user_guide", "112"): "__tabbed_1_2",
    ("user_guide", "112-save-experiment-code-snapshot"): "__tabbed_1_2",
    ("user_guide", "114"): "__tabbed_2_2",
    ("user_guide", "114-automate-experiments"): "__tabbed_2_2",
    ("user_guide", "231"): "__tabbed_15_2",
    ("user_guide", "232-jet"): "__tabbed_15_3",
    ("user_guide", "233-cuda-graph"): "__tabbed_15_4",
    ("user_guide", "25"): "25-multi-task-learning",
    ("user_guide", "28"): "22-training-acceleration",
    ("user_guide", "28-training-acceleration"): "22-training-acceleration",
    ("user_guide", "281-graph-compilation"): "__tabbed_15_2",
    ("user_guide", "282-jet-forward-mode-differentiation"): "__tabbed_15_3",
    ("user_guide", "283-cuda-graph"): "__tabbed_15_4",
    ("development", "211-solver"): "211-build-solver",
    ("install_setup", "142-mesh"): "142-install-mesh-geometry-optional",
}


class _MkDocsLoader(yaml.SafeLoader):
    pass


def _construct_env_tag(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    default = None
    if isinstance(node, yaml.ScalarNode):
        var_names = [loader.construct_scalar(node)]
    elif isinstance(node, yaml.SequenceNode):
        child_nodes = node.value
        if len(child_nodes) > 1:
            default = loader.construct_object(child_nodes[-1])
            child_nodes = child_nodes[:-1]
        var_names = [loader.construct_scalar(child) for child in child_nodes]
    else:
        raise yaml.constructor.ConstructorError(
            None,
            None,
            f"expected scalar or sequence for !ENV, found {node.id}",
            node.start_mark,
        )
    for var in var_names:
        if var in os.environ:
            value = os.environ[var]
            tag = loader.resolve(yaml.ScalarNode, value, (True, False))
            return loader.construct_object(yaml.ScalarNode(tag, value))
    return default


_MkDocsLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/name:",
    lambda loader, suffix, node: f"{PYNAME_SENTINEL}{suffix}",
)
_MkDocsLoader.add_constructor("!ENV", _construct_env_tag)


def _dump_mkdocs_yaml(data: dict[str, Any]) -> str:
    dumped = yaml.dump(data, allow_unicode=True, sort_keys=False)
    return re.sub(
        rf"['\"]?{re.escape(PYNAME_SENTINEL)}([A-Za-z0-9_.]+)['\"]?",
        r"!!python/name:\1",
        dumped,
    )


def _translate_nav(
    items: list[Any],
    translations: dict[str, str],
    path_prefix: str | None = None,
) -> list[Any]:
    out = []
    for item in items:
        if isinstance(item, dict):
            new_dict = {}
            for k, v in item.items():
                tk = translations.get(k, k)
                if isinstance(v, list):
                    new_dict[tk] = _translate_nav(v, translations, path_prefix)
                elif (
                    isinstance(v, str)
                    and path_prefix
                    and not v.startswith(("http://", "https://"))
                ):
                    new_dict[tk] = f"{path_prefix}/{v}"
                else:
                    new_dict[tk] = v
            out.append(new_dict)
        elif (
            isinstance(item, str)
            and path_prefix
            and not item.startswith(("http://", "https://"))
        ):
            out.append(f"{path_prefix}/{item}")
        else:
            out.append(item)
    return out


def _extract_i18n_languages(plugins: list[Any]) -> list[dict[str, Any]]:
    for plugin in plugins:
        if isinstance(plugin, dict) and "i18n" in plugin:
            return plugin["i18n"].get("languages", [])
    return [
        {"locale": "zh", "default": True, "name": "简体中文", "build": True},
        {"locale": "en", "default": False, "name": "English", "build": True},
    ]


def _ensure_snippets_base_path(cfg: dict[str, Any]) -> None:
    """Ensure pymdownx.snippets resolves relative to repo root even on older branches."""
    exts = cfg.get("markdown_extensions")
    if not isinstance(exts, list):
        return
    for i, item in enumerate(exts):
        if item == "pymdownx.snippets":
            exts[i] = {"pymdownx.snippets": {"base_path": ["."]}}
            return
        if isinstance(item, dict) and "pymdownx.snippets" in item:
            settings = item["pymdownx.snippets"] or {}
            settings.setdefault("base_path", ["."])
            item["pymdownx.snippets"] = settings
            return


def _fetch_contributors() -> list[dict[str, str]] | None:
    """Prefetch repository contributors once at build time to avoid browser rate limits."""
    url = "https://api.github.com/repos/PaddlePaddle/PaddleScience/contributors?per_page=65&page=1"
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "PaddleScience-Docs-Builder",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        if isinstance(raw, list):
            items = [
                {"login": c["login"], "avatar_url": c["avatar_url"]}
                for c in raw
                if isinstance(c, dict) and c.get("login") and c.get("avatar_url")
            ]
            print(f"[build_zensical_docs] Prefetched {len(items)} contributors")
            return items
    except Exception as exc:
        print(f"[build_zensical_docs] Warning: could not prefetch contributors: {exc}")
    return None


def _rewrite_doc_links_in_html(
    site_dir: Path, locale_base_path: str, locale: str
) -> int:
    """Rewrite absolute doc links to stay inside this site."""
    if not locale_base_path.endswith("/"):
        locale_base_path += "/"

    total = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal total
        total += 1
        prefix = match.group(1)
        tail = match.group(2).lstrip("/")
        path_part, sep, frag = tail.partition("#")
        path_part = path_part.strip("/")
        if path_part.endswith(".md"):
            path_part = path_part[:-3]
        if locale == "en" and sep:
            frag = EN_ANCHOR_MAP.get((path_part, frag), frag)
        if path_part:
            target = f"{locale_base_path}{path_part}/"
        else:
            target = locale_base_path
        if sep and frag:
            target = f"{target}#{frag}"
        return f'{prefix}{target}"'

    for html_file in site_dir.rglob("*.html"):
        text = html_file.read_text(encoding="utf-8", errors="ignore")
        lower_text = text.lower()
        if (
            "paddlepaddle.github.io/paddlescience/" not in lower_text
            and "paddlescience-docs.readthedocs.io/" not in lower_text
        ):
            continue
        updated = DOC_HREF_RE.sub(repl, text)
        if updated != text:
            html_file.write_text(updated, encoding="utf-8")
    return total


def _rewrite_alternate_links_in_html(
    site_dir: Path,
    locale_base_paths: dict[str, str],
    site_dirs: dict[str, Path],
) -> int:
    """Point every language switcher link at the same page in the other locale.

    `extra.alternate` is global config, so Material renders the same link on
    every page: switching language always lands on the other locale's home
    page. Both locales share the same page tree, so rewrite each `hreflang`
    anchor to the counterpart page -- unless that page has no translation, in
    which case the locale root is kept so the link never 404s.
    """
    tag_re = re.compile(r"<(?:a|link)\b[^>]*hreflang=\"[^\"]+\"[^>]*>", re.I)
    hreflang_re = re.compile(r'hreflang="([^"]+)"', re.I)
    href_re = re.compile(r'href="[^"]*"')

    total = 0
    for html_file in site_dir.rglob("*.html"):
        text = html_file.read_text(encoding="utf-8", errors="ignore")
        if "hreflang=" not in text:
            continue
        rel = html_file.relative_to(site_dir).as_posix()
        page_url = "" if rel == "index.html" else rel[: -len("index.html")]

        def repl(match: re.Match[str]) -> str:
            nonlocal total
            tag = match.group(0)
            lang = hreflang_re.search(tag)
            if lang is None:
                return tag
            locale = lang.group(1)
            target_dir = site_dirs.get(locale)
            base = locale_base_paths.get(locale)
            if target_dir is None or base is None:
                return tag
            if not (target_dir / rel).is_file():
                return tag
            total += 1
            return href_re.sub(f'href="{base}{page_url}"', tag, count=1)

        updated = tag_re.sub(repl, text)
        if updated != text:
            html_file.write_text(updated, encoding="utf-8")
    return total


def _stage_locale_docs(
    src_docs: Path,
    locale: str,
    stage_docs: Path,
    override_extra_css: Path | None = None,
    override_contributors_js: Path | None = None,
    contributors_data: list[dict[str, str]] | None = None,
    legacy_single_locale: bool = False,
) -> None:
    if stage_docs.exists():
        shutil.rmtree(stage_docs)
    if legacy_single_locale:
        shutil.copytree(
            src_docs,
            stage_docs,
            ignore=shutil.ignore_patterns("requirements.txt"),
        )
    else:
        shutil.copytree(src_docs / locale, stage_docs)
        for asset_dir in SHARED_ASSET_DIRS:
            src = src_docs / asset_dir
            if src.is_dir():
                shutil.copytree(src, stage_docs / asset_dir)

        # Top-level pages (overview.md, quickstart.md, user_guide.md, etc.) reference
        # shared images as ../images/... because their source files live under docs/<locale>/.
        # Once flattened to docs_dir root, rewrite ../images/ -> images/ so Zensical
        # resolves them cleanly for directory URLs without modifying tracked files.
        for md_file in stage_docs.glob("*.md"):
            text = md_file.read_text(encoding="utf-8")
            updated = text.replace("(../images/", "(images/").replace(
                'src="../images/', 'src="images/'
            )
            if updated != text:
                md_file.write_text(updated, encoding="utf-8")

    # Preview-only helper written by `serve_locales`; never ship it in a build.
    for stale in (stage_docs / "javascripts").glob("zensical_serve_*.js"):
        stale.unlink()

    if override_extra_css is not None and override_extra_css.is_file():
        dst_css = stage_docs / "stylesheets" / "extra.css"
        dst_css.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(override_extra_css, dst_css)

    if override_contributors_js is not None and override_contributors_js.is_file():
        dst_js = stage_docs / "javascripts" / "contributors.js"
        dst_js.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(override_contributors_js, dst_js)

    if contributors_data:
        dst_json = stage_docs / "javascripts" / "contributors.json"
        dst_json.parent.mkdir(parents=True, exist_ok=True)
        dst_json.write_text(
            json.dumps(contributors_data, ensure_ascii=False), encoding="utf-8"
        )


def _filter_plugins(plugins: list[Any]) -> list[Any]:
    filtered = []
    for plugin in plugins:
        name = plugin if isinstance(plugin, str) else next(iter(plugin.keys()))
        if name in UNSUPPORTED_OR_STAGED_PLUGINS:
            continue
        if isinstance(plugin, dict) and "mkdocstrings" in plugin:
            # Normalize legacy mkdocstrings-python 0.x/1.x keys (setup_commands,
            # selection, ../ppsci and ./ppsci) so older branches build cleanly on 2.x.
            py_handler = (
                (plugin.get("mkdocstrings") or {}).get("handlers", {}).get("python")
            )
            if isinstance(py_handler, dict):
                py_handler.pop("setup_commands", None)
                py_handler.pop("selection", None)
                if py_handler.get("paths") in (["../ppsci"], ["./ppsci"]):
                    py_handler["paths"] = ["."]
        filtered.append(plugin)
    return filtered


def _apply_zensical_features(cfg: dict[str, Any]) -> None:
    """Enable features that conflict with the MkDocs i18n language switcher."""
    features = cfg["theme"].setdefault("features", [])
    for feature in ZENSICAL_ONLY_FEATURES:
        if feature not in features:
            features.append(feature)


def _needs_poll_watcher() -> bool:
    if "ZENSICAL_POLL_WATCHER" in os.environ:
        return os.environ["ZENSICAL_POLL_WATCHER"] == "1"
    inotify_path = Path("/proc/sys/fs/inotify/max_user_instances")
    if inotify_path.exists():
        try:
            return int(inotify_path.read_text().strip()) <= 128
        except ValueError:
            return False
    return False


def _redirect_html(target: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>Redirecting...</title>\n"
        f'  <link rel="canonical" href="{target}">\n'
        f'  <meta http-equiv="refresh" content="0; url={target}">\n'
        f'  <script>var h=window.location.hash;window.location.replace("{target}"+h);</script>\n'
        "</head>\n"
        "<body>\n"
        f'  <p>Redirecting to <a href="{target}">{target}</a>...</p>\n'
        "</body>\n"
        "</html>\n"
    )


def _update_versions_json(
    versions_file: Path,
    version: str,
    title: str,
    aliases: list[str],
    prepend: bool = True,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if versions_file.is_file():
        try:
            loaded = json.loads(versions_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                entries = loaded
        except json.JSONDecodeError:
            entries = []

    alias_set = set(aliases)
    cleaned: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("version") == version:
            continue
        existing_aliases = [a for a in entry.get("aliases", []) if a not in alias_set]
        cleaned.append(
            {
                "version": entry["version"],
                "title": entry.get("title", entry["version"]),
                "aliases": existing_aliases,
            }
        )

    new_entry = {
        "version": version,
        "title": title,
        "aliases": list(dict.fromkeys(aliases)),
    }
    if prepend:
        updated = [new_entry, *cleaned]
    else:
        updated = [*cleaned, new_entry]

    versions_file.write_text(
        json.dumps(updated, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return updated


def build_bilingual(
    source_dir: Path,
    site_url: str,
    output_dir: Path,
    zensical_cmd: list[str],
    version: str | None = None,
    title: str | None = None,
    aliases: list[str] | None = None,
    default_version: str | None = None,
    edit_branch: str | None = None,
    repo_url: str | None = None,
    override_extra_css: Path | None = None,
    clean_root: bool = False,
    keep_temp: bool = False,
) -> None:
    if not site_url.endswith("/"):
        site_url += "/"
    base_path = urlsplit(site_url).path
    if not base_path.endswith("/"):
        base_path += "/"

    mkdocs_path = source_dir / "mkdocs.yml"
    base_cfg = yaml.load(mkdocs_path.read_text(encoding="utf-8"), Loader=_MkDocsLoader)
    src_docs = source_dir / "docs"
    has_i18n = any(
        isinstance(plugin, dict) and "i18n" in plugin
        for plugin in base_cfg.get("plugins", [])
    )
    legacy_single_locale = (
        not has_i18n
        and (src_docs / "index.md").is_file()
        and not (src_docs / "en").is_dir()
    )
    if legacy_single_locale:
        languages = [{"locale": "zh", "default": True, "name": "简体中文", "build": True}]
    else:
        languages = [
            lang
            for lang in _extract_i18n_languages(base_cfg.get("plugins", []))
            if lang.get("build", True)
        ]

    default_locale = next(
        (lang["locale"] for lang in languages if lang.get("default", False)),
        languages[0]["locale"],
    )

    alternate = []
    for lang in languages:
        locale = lang["locale"]
        is_default = bool(lang.get("default", False))
        if version:
            link = f"{base_path}{locale}/{version}/"
        else:
            link = base_path if is_default else f"{base_path}{locale}/"
        alternate.append(
            {
                "name": lang.get("name", locale),
                "link": link,
                "lang": locale,
            }
        )
    if legacy_single_locale and version:
        alternate.append(
            {
                "name": "English",
                "link": f"{base_path}en/",
                "lang": "en",
            }
        )

    work_dir = source_dir / ".zensical_build"
    temp_configs: list[Path] = []
    env = os.environ.copy()
    if _needs_poll_watcher():
        env["ZENSICAL_POLL_WATCHER"] = "1"

    contributors_data = _fetch_contributors()
    override_contributors_js = (
        SCRIPT_REPO_ROOT / "docs" / "javascripts" / "contributors.js"
        if source_dir != SCRIPT_REPO_ROOT
        else None
    )

    try:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)

        built_sites: list[tuple[dict[str, Any], Path]] = []
        locale_base_paths: dict[str, str] = {}
        for lang in languages:
            locale = lang["locale"]
            is_default = bool(lang.get("default", False))
            stage_docs = work_dir / f"docs_{locale}"
            site_dir = work_dir / f"site_{locale}"
            _stage_locale_docs(
                source_dir / "docs",
                locale,
                stage_docs,
                override_extra_css=override_extra_css,
                override_contributors_js=override_contributors_js,
                contributors_data=contributors_data,
                legacy_single_locale=legacy_single_locale,
            )

            cfg = copy.deepcopy(base_cfg)
            cfg["docs_dir"] = str(stage_docs.relative_to(source_dir))
            cfg["site_dir"] = str(site_dir.relative_to(source_dir))
            if version:
                locale_base_path = f"{base_path}{locale}/{version}/"
                cfg["site_url"] = f"{site_url}{locale}/{version}/"
            else:
                locale_base_path = base_path if is_default else f"{base_path}{locale}/"
                cfg["site_url"] = site_url if is_default else f"{site_url}{locale}/"

            branch_ref = edit_branch or "develop"
            if repo_url:
                cfg["repo_url"] = repo_url.rstrip("/")
            if legacy_single_locale:
                cfg["edit_uri"] = f"edit/{branch_ref}/docs/"
            else:
                cfg["edit_uri"] = f"edit/{branch_ref}/docs/{locale}/"
            cfg["theme"]["language"] = locale
            _apply_zensical_features(cfg)

            translations = lang.get("nav_translations") or {}
            if translations:
                cfg["nav"] = _translate_nav(cfg["nav"], translations)

            cfg["plugins"] = _filter_plugins(cfg.get("plugins", []))
            _ensure_snippets_base_path(cfg)

            # Legacy 1.x configs reference the compromised/defunct polyfill.io domain.
            extra_js = cfg.get("extra_javascript")
            if isinstance(extra_js, list):
                cfg["extra_javascript"] = [
                    item
                    for item in extra_js
                    if not (isinstance(item, str) and "polyfill.io/" in item)
                ]

            extra = copy.deepcopy(cfg.get("extra") or {})
            if len(alternate) > 1:
                extra["alternate"] = alternate
            else:
                extra.pop("alternate", None)
            if version:
                version_cfg: dict[str, Any] = {
                    "provider": "mike",
                    "alias": True,
                }
                if default_version:
                    version_cfg["default"] = default_version
                extra["version"] = version_cfg
            else:
                extra.pop("version", None)
            cfg["extra"] = extra

            cfg_file = source_dir / f".zensical_{locale}.yml"
            cfg_file.write_text(_dump_mkdocs_yaml(cfg), encoding="utf-8")
            temp_configs.append(cfg_file)

            label = f"{locale}/{version}" if version else locale
            print(
                f"[build_zensical_docs] Building '{label}' from {source_dir} -> {site_dir}"
            )
            subprocess.run(
                [*zensical_cmd, "build", "-c", "-f", str(cfg_file)],
                cwd=source_dir,
                env=env,
                check=True,
            )
            rewritten = _rewrite_doc_links_in_html(site_dir, locale_base_path, locale)
            if rewritten:
                print(
                    f"[build_zensical_docs] Rewrote {rewritten} absolute doc link(s) -> {locale_base_path}"
                )
            locale_base_paths[locale] = locale_base_path
            built_sites.append((lang, site_dir))

        # Both locales are built now, so every page knows whether its
        # counterpart exists in the other language.
        site_dirs = {lang["locale"]: site for lang, site in built_sites}
        switched = 0
        for lang, site_dir in built_sites:
            switched += _rewrite_alternate_links_in_html(
                site_dir, locale_base_paths, site_dirs
            )
        if switched:
            print(
                f"[build_zensical_docs] Rewrote {switched} language switcher link(s) to their counterpart page"
            )

        if version:
            output_dir.mkdir(parents=True, exist_ok=True)
            locale_names = {lang["locale"] for lang in languages} | {"zh", "en"}
            if clean_root:
                is_first_mv = not (
                    output_dir / default_locale / "versions.json"
                ).is_file()
                for child in list(output_dir.iterdir()):
                    if child.name == ".git":
                        continue
                    if not is_first_mv and child.name in locale_names:
                        continue
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
                    else:
                        child.unlink()

            ver_title = title or version
            ver_aliases = aliases or []
            default_locale_effective_default = version
            for lang, site in built_sites:
                locale = lang["locale"]
                locale_dir = output_dir / locale
                locale_dir.mkdir(parents=True, exist_ok=True)

                target = locale_dir / version
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(site, target)

                entries = _update_versions_json(
                    locale_dir / "versions.json",
                    version=version,
                    title=ver_title,
                    aliases=ver_aliases,
                    prepend=bool(default_version == version or "latest" in ver_aliases),
                )

                for alias in ver_aliases:
                    if alias == version:
                        continue
                    alias_dir = locale_dir / alias
                    if alias_dir.exists() or alias_dir.is_symlink():
                        if alias_dir.is_dir() and not alias_dir.is_symlink():
                            shutil.rmtree(alias_dir)
                        else:
                            alias_dir.unlink()
                    alias_dir.mkdir(parents=True, exist_ok=True)
                    for html_file in site.rglob("*.html"):
                        rel = html_file.relative_to(site)
                        if rel.name == "404.html":
                            continue
                        stub_path = alias_dir / rel
                        stub_path.parent.mkdir(parents=True, exist_ok=True)
                        parent_prefix = "../" * len(rel.parts)
                        if rel.name == "index.html":
                            sub_dir = rel.parent.as_posix()
                            page_path = "" if sub_dir == "." else f"{sub_dir}/"
                        else:
                            page_path = rel.as_posix()
                        target_href = f"{parent_prefix}{version}/{page_path}"
                        stub_path.write_text(
                            _redirect_html(target_href), encoding="utf-8"
                        )

                effective_default = default_version or entries[0]["version"]
                if locale == default_locale:
                    default_locale_effective_default = effective_default
                (locale_dir / "index.html").write_text(
                    _redirect_html(f"{effective_default}/"), encoding="utf-8"
                )

            root_default = default_version or default_locale_effective_default
            (output_dir / "index.html").write_text(
                _redirect_html(f"{default_locale}/{root_default}/"), encoding="utf-8"
            )
            (output_dir / ".nojekyll").write_text("", encoding="utf-8")
            print(
                f"[build_zensical_docs] Merged version '{version}' into multi-version dir {output_dir}"
            )
        else:
            if output_dir.exists():
                shutil.rmtree(output_dir)

            default_site = next(
                site for lang, site in built_sites if lang.get("default", False)
            )
            shutil.copytree(default_site, output_dir)

            for lang, site in built_sites:
                if not lang.get("default", False):
                    target = output_dir / lang["locale"]
                    shutil.copytree(site, target)

            (output_dir / ".nojekyll").write_text("", encoding="utf-8")
            print(f"[build_zensical_docs] Merged bilingual site into {output_dir}")
    finally:
        if not keep_temp:
            for cfg_file in temp_configs:
                if cfg_file.exists():
                    cfg_file.unlink()
            if work_dir.exists():
                shutil.rmtree(work_dir)


def _split_dev_addr(dev_addr: str) -> tuple[str, int]:
    """Split a `HOST:PORT` dev address, defaulting the host to 127.0.0.1."""
    host, sep, port = dev_addr.rpartition(":")
    if not sep or not port.isdigit():
        raise ValueError(f"Invalid --dev-addr '{dev_addr}', expected HOST:PORT")
    return host or "127.0.0.1", int(port)


SERVE_SWITCH_JS = "zensical_serve_locale_switch.js"


def _write_serve_locale_switch_js(source_dir: Path, locales: list[str]) -> Path:
    """Generate the preview-only shim that keeps the language switcher in place.

    `extra.alternate` is global config, so both preview servers point their
    switcher at the other locale's home page. The deployed build rewrites
    those links in the generated HTML, which a live-reloading server cannot
    do, so the preview patches them client-side instead. The page list is
    baked in from the source tree, so a page with no translation still falls
    back to the other locale's home page instead of 404ing.

    The theme bundle ships its own per-page switcher, but it resolves the
    counterpart through the other locale's `sitemap.xml`. One server per
    locale means that fetch is cross-origin, CORS blocks it, the page map
    comes back empty and every switch lands on the locale home page -- so the
    shim also takes the click before the bundle's listener can rewrite it.
    """
    pages: dict[str, list[str]] = {}
    for locale in locales:
        locale_dir = source_dir / "docs" / locale
        urls = []
        for md_file in sorted(locale_dir.rglob("*.md")):
            rel = md_file.relative_to(locale_dir).as_posix()
            if rel == "index.md":
                urls.append(f"/{locale}/")
            elif rel.endswith("/index.md"):
                urls.append(f"/{locale}/{rel[: -len('index.md')]}")
            else:
                urls.append(f"/{locale}/{rel[:-3]}/")
        pages[locale] = urls

    script = f"""/* Preview-only helper generated by `docs/build_zensical_docs.py --serve`.
   Rewrites the language switcher so it lands on the current page instead of
   the other locale's home page. Safe to delete. */
(function () {{
  var pages = {json.dumps(pages, ensure_ascii=False)};

  // Zensical's Material bundle already switches per page, but it looks the
  // counterpart up in the other locale's sitemap.xml. The preview runs one
  // server per locale, so that cross-origin fetch is blocked by CORS, the
  // page map ends up empty and every switch falls back to the locale home
  // page. The anchors below already carry the right target, so stop the
  // click before the bundle's body listener gets to rewrite it.
  document.addEventListener("click", function (event) {{
    var anchor = event.target && event.target.closest
      ? event.target.closest("a[hreflang]")
      : null;
    if (anchor) {{
      event.stopImmediatePropagation();
      // navigation.tracking may have changed the hash after the initial rewrite.
      if (anchor.dataset.zensicalLocaleTarget === "same-page") {{
        anchor.hash = location.hash;
      }}
    }}
  }}, true);

  var current = (location.pathname.match(/^\\/(zh|en)\\//) || [])[1];
  if (!current) return;

  function rewriteLocaleLinks() {{
    var here = location.pathname;
    document.querySelectorAll("a[hreflang]").forEach(function (anchor) {{
      var lang = anchor.getAttribute("hreflang");
      if (lang === current || !pages[lang]) return;
      var target = here.replace(/^\\/(zh|en)\\//, "/" + lang + "/");
      var url = new URL(anchor.href);
      if (pages[lang].indexOf(target) === -1) {{
        url.pathname = "/" + lang + "/";
        url.hash = "";
        delete anchor.dataset.zensicalLocaleTarget;
      }} else {{
        url.pathname = target;
        url.hash = location.hash;
        anchor.dataset.zensicalLocaleTarget = "same-page";
      }}
      anchor.href = url.toString();
    }});
  }}
  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", rewriteLocaleLinks);
  }} else {{
    rewriteLocaleLinks();
  }}
  if (typeof document$ !== "undefined" && typeof document$.subscribe === "function") {{
    document$.subscribe(rewriteLocaleLinks);
  }}

  // The deployed build rewrites absolute doc links into same-site links
  // after generating the HTML, but the live preview server does not run that
  // post-processing. Rewrite them in the browser instead so README snippets
  // (e.g. the case tables) behave the same as in the build.
  var docPrefix =
    "https://paddlepaddle.github.io/PaddleScience/" + current + "/latest/";
  function rewriteDocLinks() {{
    document.querySelectorAll("a[href]").forEach(function (anchor) {{
      var href = anchor.href;
      if (href.indexOf(docPrefix) !== 0) return;
      var rest = href.substring(docPrefix.length).replace(/^\\/+/, "");
      var queryIndex = rest.indexOf("?");
      if (queryIndex !== -1) rest = rest.substring(0, queryIndex);
      var hashIndex = rest.indexOf("#");
      var hash = "";
      if (hashIndex !== -1) {{
        hash = rest.substring(hashIndex);
        rest = rest.substring(0, hashIndex);
      }}
      if (rest.endsWith(".md")) rest = rest.slice(0, -3);
      anchor.href = "/" + current + "/" + rest + hash;
    }});
  }}
  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", rewriteDocLinks);
  }} else {{
    rewriteDocLinks();
  }}
  if (typeof document$ !== "undefined" && typeof document$.subscribe === "function") {{
    document$.subscribe(rewriteDocLinks);
  }}
}})();
"""
    js_path = source_dir / "docs" / "javascripts" / SERVE_SWITCH_JS
    js_path.parent.mkdir(parents=True, exist_ok=True)
    js_path.write_text(script, encoding="utf-8")
    return js_path


def serve_locales(
    source_dir: Path,
    locales: list[str] | None,
    dev_addr: str,
    zensical_cmd: list[str],
) -> None:
    """Start one live-reloading Zensical dev server per locale, directly on docs/.

    Zensical serves a single docs_dir with a single nav and has no i18n
    support, so a bilingual preview is two independent servers on consecutive
    ports. Each one renders exactly the nav the deployed site uses for its
    language, and the header language switcher links across the ports.
    """
    mkdocs_path = source_dir / "mkdocs.yml"
    base_cfg = yaml.load(mkdocs_path.read_text(encoding="utf-8"), Loader=_MkDocsLoader)
    languages = [
        lang
        for lang in _extract_i18n_languages(base_cfg.get("plugins", []))
        if lang.get("build", True)
    ]
    lang_map = {lang["locale"]: lang for lang in languages}
    if not locales:
        locales = [lang["locale"] for lang in languages]
    for locale in locales:
        if locale not in lang_map:
            raise ValueError(
                f"Unknown locale '{locale}', expected one of {sorted(lang_map)}"
            )

    host, port = _split_dev_addr(dev_addr)
    addr_map = {loc: f"{host}:{port + i}" for i, loc in enumerate(locales)}
    alternate = [
        {
            "name": lang_map[loc].get("name", loc),
            "link": f"http://{addr_map[loc]}/",
            "lang": loc,
        }
        for loc in locales
    ]

    env = os.environ.copy()
    if _needs_poll_watcher():
        env["ZENSICAL_POLL_WATCHER"] = "1"

    switch_js = _write_serve_locale_switch_js(source_dir, locales)

    cfg_files: list[Path] = []
    procs: list[Any] = []
    try:
        for locale in locales:
            addr = addr_map[locale]
            cfg = copy.deepcopy(base_cfg)
            translations = lang_map[locale].get("nav_translations") or {}
            cfg["nav"] = _translate_nav(cfg["nav"], translations, path_prefix=locale)
            cfg["site_url"] = f"http://{addr}/"
            cfg["theme"]["language"] = locale
            _apply_zensical_features(cfg)
            # Concurrent servers must not share the default `site/` output.
            cfg["site_dir"] = f".zensical_serve_site_{locale}"

            other_locales = [loc for loc in lang_map if loc != locale]
            existing_excludes = [
                line.strip()
                for line in (cfg.get("exclude_docs") or "").splitlines()
                if line.strip()
            ]
            exclude_patterns = list(
                dict.fromkeys(
                    [f"{loc}/**" for loc in other_locales]
                    + existing_excludes
                    + ["build_zensical_docs.py", "requirements.txt", "__pycache__/"]
                )
            )
            cfg["exclude_docs"] = "\n".join(exclude_patterns) + "\n"

            plugins = _filter_plugins(cfg.get("plugins", []))
            plugins.append(
                {"redirects": {"redirect_maps": {"index.md": f"{locale}/index.md"}}}
            )
            cfg["plugins"] = plugins
            _ensure_snippets_base_path(cfg)

            extra = copy.deepcopy(cfg.get("extra") or {})
            extra.pop("version", None)
            if len(locales) > 1:
                extra["alternate"] = alternate
            cfg["extra"] = extra

            if switch_js is not None:
                scripts = list(cfg.get("extra_javascript") or [])
                scripts.append(f"javascripts/{SERVE_SWITCH_JS}")
                cfg["extra_javascript"] = scripts

            # docs/zh/index.md pulls in README.md through pymdownx.snippets, but only
            # files listed in `auto_append` are hashed for rebuilds, so a README edit
            # alone would not trigger one. Watching the READMEs explicitly makes the
            # dev server pick them up. Paths are relative to the config file, which
            # lives in the repo root.
            watch = list(cfg.get("watch") or [])
            for readme in ("README.md", "README_en.md"):
                if (source_dir / readme).is_file() and readme not in watch:
                    watch.append(readme)
            cfg["watch"] = watch

            cfg_file = source_dir / f".zensical_serve_{locale}.yml"
            cfg_file.write_text(_dump_mkdocs_yaml(cfg), encoding="utf-8")
            cfg_files.append(cfg_file)

            print(
                f"[build_zensical_docs] Serving locale '{locale}' "
                f"with Zensical at http://{addr}/",
                flush=True,
            )
            procs.append(
                subprocess.Popen(
                    [*zensical_cmd, "serve", "-f", str(cfg_file), "-a", addr],
                    cwd=source_dir,
                    env=env,
                )
            )

        def _stop(_signum: int, _frame: Any) -> None:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()

        prev_term = signal.signal(signal.SIGTERM, _stop)
        try:
            # Stop the whole preview as soon as one server exits, so a failed
            # start (e.g. a busy port) never leaves half the languages running.
            while all(proc.poll() is None for proc in procs):
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
            for proc in procs:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
    finally:
        for cfg_file in cfg_files:
            if cfg_file.exists():
                cfg_file.unlink()
        if switch_js is not None and switch_js.exists():
            switch_js.unlink()
        for locale in locales:
            shutil.rmtree(
                source_dir / f".zensical_serve_site_{locale}", ignore_errors=True
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Run a live-reloading `zensical serve` preview for --locale instead of building.",
    )
    parser.add_argument(
        "--locale",
        default=None,
        help=(
            "Locale to serve when --serve is enabled; omit to preview every "
            "locale (zh + en), one dev server per locale on consecutive ports."
        ),
    )
    parser.add_argument(
        "--dev-addr",
        default="127.0.0.1:8000",
        help="Host:port for --serve (default: 127.0.0.1:8000).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=SCRIPT_REPO_ROOT,
        help="Repository checkout directory to build docs from.",
    )
    parser.add_argument(
        "--site-url",
        default="https://paddlepaddle.github.io/PaddleScience/",
        help="Root URL where the site is served.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist"),
        help="Output/publish directory for the merged site.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Version directory name (enables multi-version /<lang>/<version>/ layout).",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Display title in the version selector (defaults to --version).",
    )
    parser.add_argument(
        "--alias",
        action="append",
        default=[],
        help="Optional alias for this version (repeatable, e.g. --alias latest).",
    )
    parser.add_argument(
        "--default-version",
        default=None,
        help="Default version for root/locale redirects and version selector.",
    )
    parser.add_argument(
        "--edit-branch",
        default=None,
        help="Git branch name used in edit_uri links (defaults to develop).",
    )
    parser.add_argument(
        "--repo-url",
        default=None,
        help="Override repo_url in generated config so edit/view links point to the built repository.",
    )
    parser.add_argument(
        "--override-extra-css",
        type=Path,
        default=None,
        help="Optional extra.css file to inject into staged docs (useful for older branches).",
    )
    parser.add_argument(
        "--clean-root",
        action="store_true",
        help="Remove non-locale files/dirs at output-dir root (for migrating single-version -> multi-version).",
    )
    parser.add_argument(
        "--zensical-bin",
        default=None,
        help="Path to zensical executable (defaults to `<sys.executable> -m zensical`).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary staged docs and configs for debugging.",
    )
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    out_dir = args.output_dir
    if not out_dir.is_absolute():
        out_dir = (SCRIPT_REPO_ROOT / out_dir).resolve()

    override_css = (
        args.override_extra_css.resolve() if args.override_extra_css else None
    )
    zensical_cmd = (
        [args.zensical_bin] if args.zensical_bin else [sys.executable, "-m", "zensical"]
    )
    if args.serve:
        serve_locales(
            source_dir=source_dir,
            locales=[args.locale] if args.locale else None,
            dev_addr=args.dev_addr,
            zensical_cmd=zensical_cmd,
        )
        return
    build_bilingual(
        source_dir=source_dir,
        site_url=args.site_url,
        output_dir=out_dir,
        zensical_cmd=zensical_cmd,
        version=args.version,
        title=args.title,
        aliases=args.alias,
        default_version=args.default_version,
        edit_branch=args.edit_branch,
        repo_url=args.repo_url,
        override_extra_css=override_css,
        clean_root=args.clean_root,
        keep_temp=args.keep_temp,
    )


if __name__ == "__main__":
    main()
