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
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

SCRIPT_REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_ASSET_DIRS = ("images", "stylesheets", "javascripts")
UNSUPPORTED_OR_STAGED_PLUGINS = {
    "i18n",
    "include-markdown",
    "mike",
    "git-revision-date-localized",
}
PYNAME_SENTINEL = "__PYNAME_TAG__:"
RTD_HREF_RE = re.compile(
    r'href="https?://paddlescience-docs\.readthedocs\.io/(?:zh-cn|en)/latest/([^"]*)"'
)
EN_ANCHOR_MAP = {
    ("user_guide", "112"): "112-save-experiment-code-snapshot",
    ("user_guide", "114"): "114-automate-experiments",
    ("user_guide", "25"): "25-multi-task-learning",
    ("user_guide", "28"): "28-graph-compilation",
    ("development", "211-solver"): "211-build-solver",
    ("install_setup", "142-mesh"): "142-install-mesh-geometry-optional",
}


class _MkDocsLoader(yaml.SafeLoader):
    pass


_MkDocsLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/name:",
    lambda loader, suffix, node: f"{PYNAME_SENTINEL}{suffix}",
)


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


def _rewrite_rtd_links_in_html(
    site_dir: Path, locale_base_path: str, locale: str
) -> int:
    """Rewrite paddlescience-docs.readthedocs.io hrefs to stay inside this site."""
    if not locale_base_path.endswith("/"):
        locale_base_path += "/"

    total = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal total
        total += 1
        tail = match.group(1).lstrip("/")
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
        return f'href="{target}"'

    for html_file in site_dir.rglob("*.html"):
        text = html_file.read_text(encoding="utf-8", errors="ignore")
        if "paddlescience-docs.readthedocs.io" not in text:
            continue
        updated = RTD_HREF_RE.sub(repl, text)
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
) -> None:
    if stage_docs.exists():
        shutil.rmtree(stage_docs)
    shutil.copytree(src_docs / locale, stage_docs)
    for asset_dir in SHARED_ASSET_DIRS:
        src = src_docs / asset_dir
        if src.is_dir():
            shutil.copytree(src, stage_docs / asset_dir)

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


def _filter_plugins(plugins: list[Any]) -> list[Any]:
    filtered = []
    for plugin in plugins:
        name = plugin if isinstance(plugin, str) else next(iter(plugin.keys()))
        if name in UNSUPPORTED_OR_STAGED_PLUGINS:
            continue
        if isinstance(plugin, dict) and "mkdocstrings" in plugin:
            # Normalize legacy mkdocstrings-python 0.x/1.x keys (setup_commands,
            # selection, ../ppsci) so older branches build cleanly on 2.x.
            py_handler = (
                (plugin.get("mkdocstrings") or {})
                .get("handlers", {})
                .get("python")
            )
            if isinstance(py_handler, dict):
                py_handler.pop("setup_commands", None)
                py_handler.pop("selection", None)
                if py_handler.get("paths") == ["../ppsci"]:
                    py_handler["paths"] = ["."]
        filtered.append(plugin)
    return filtered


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
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\">\n"
        "  <title>Redirecting...</title>\n"
        f"  <link rel=\"canonical\" href=\"{target}\">\n"
        f"  <meta http-equiv=\"refresh\" content=\"0; url={target}\">\n"
        f"  <script>var h=window.location.hash;window.location.replace(\"{target}\"+h);</script>\n"
        "</head>\n"
        "<body>\n"
        f"  <p>Redirecting to <a href=\"{target}\">{target}</a>...</p>\n"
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
        existing_aliases = [
            a for a in entry.get("aliases", []) if a not in alias_set
        ]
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
            cfg["edit_uri"] = f"edit/{branch_ref}/docs/{locale}/"
            cfg["theme"]["language"] = locale

            translations = lang.get("nav_translations") or {}
            if translations:
                cfg["nav"] = _translate_nav(cfg["nav"], translations)

            cfg["plugins"] = _filter_plugins(cfg.get("plugins", []))
            _ensure_snippets_base_path(cfg)

            extra = copy.deepcopy(cfg.get("extra") or {})
            extra["alternate"] = alternate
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
            print(f"[build_zensical_docs] Building '{label}' from {source_dir} -> {site_dir}")
            subprocess.run(
                [*zensical_cmd, "build", "-c", "-f", str(cfg_file)],
                cwd=source_dir,
                env=env,
                check=True,
            )
            rewritten = _rewrite_rtd_links_in_html(site_dir, locale_base_path, locale)
            if rewritten:
                print(
                    f"[build_zensical_docs] Rewrote {rewritten} ReadTheDocs link(s) -> {locale_base_path}"
                )
            built_sites.append((lang, site_dir))

        if version:
            output_dir.mkdir(parents=True, exist_ok=True)
            locale_names = {lang["locale"] for lang in languages}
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
                    (alias_dir / "index.html").write_text(
                        _redirect_html(f"../{version}/"), encoding="utf-8"
                    )

                effective_default = default_version or entries[0]["version"]
                (locale_dir / "index.html").write_text(
                    _redirect_html(f"{effective_default}/"), encoding="utf-8"
                )

            root_default = default_version or version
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


def serve_locale(
    source_dir: Path,
    locale: str,
    dev_addr: str,
    zensical_cmd: list[str],
) -> None:
    """Start a live-reloading Zensical dev server for a single locale directly on docs/."""
    mkdocs_path = source_dir / "mkdocs.yml"
    base_cfg = yaml.load(mkdocs_path.read_text(encoding="utf-8"), Loader=_MkDocsLoader)
    languages = [
        lang
        for lang in _extract_i18n_languages(base_cfg.get("plugins", []))
        if lang.get("build", True)
    ]
    lang_map = {lang["locale"]: lang for lang in languages}
    if locale not in lang_map:
        raise ValueError(
            f"Unknown locale '{locale}', expected one of {sorted(lang_map)}"
        )

    cfg = copy.deepcopy(base_cfg)
    lang_cfg = lang_map[locale]
    translations = lang_cfg.get("nav_translations") or {}
    cfg["nav"] = _translate_nav(cfg["nav"], translations, path_prefix=locale)
    cfg["site_url"] = f"http://{dev_addr}/"
    cfg["theme"]["language"] = locale

    other_locales = [loc for loc in lang_map if loc != locale]
    exclude_patterns = [f"{loc}/**" for loc in other_locales] + [
        "build_zensical_docs.py",
        "requirements.txt",
    ]
    cfg["exclude_docs"] = "\n".join(exclude_patterns) + "\n"

    plugins = _filter_plugins(cfg.get("plugins", []))
    plugins.append({"redirects": {"redirect_maps": {"index.md": f"{locale}/index.md"}}})
    cfg["plugins"] = plugins
    _ensure_snippets_base_path(cfg)

    extra = copy.deepcopy(cfg.get("extra") or {})
    extra.pop("version", None)
    cfg["extra"] = extra

    cfg_file = source_dir / f".zensical_serve_{locale}.yml"
    cfg_file.write_text(_dump_mkdocs_yaml(cfg), encoding="utf-8")

    env = os.environ.copy()
    if _needs_poll_watcher():
        env["ZENSICAL_POLL_WATCHER"] = "1"

    print(
        f"[build_zensical_docs] Serving locale '{locale}' with Zensical at http://{dev_addr}/"
    )
    proc = subprocess.Popen(
        [*zensical_cmd, "serve", "-f", str(cfg_file), "-a", dev_addr],
        cwd=source_dir,
        env=env,
    )

    def _stop(_signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.terminate()

    prev_term = signal.signal(signal.SIGTERM, _stop)
    try:
        proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        if cfg_file.exists():
            cfg_file.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Run a live-reloading `zensical serve` preview for --locale instead of building.",
    )
    parser.add_argument(
        "--locale",
        default="zh",
        help="Locale to serve when --serve is enabled (default: zh).",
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
        default="https://hydrogensulfate.github.io/PaddleScience/",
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

    override_css = args.override_extra_css.resolve() if args.override_extra_css else None
    zensical_cmd = (
        [args.zensical_bin] if args.zensical_bin else [sys.executable, "-m", "zensical"]
    )
    if args.serve:
        serve_locale(
            source_dir=source_dir,
            locale=args.locale,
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
