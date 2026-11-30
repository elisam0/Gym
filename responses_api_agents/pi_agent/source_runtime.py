# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pi built from a repository at one commit, on the Gym server host, for task sandboxes.

`install_pi_runtime.sh` installs a released Pi from npm inside each task sandbox. With `pi_source`, the agent server
builds Pi itself, once per commit and sandbox platform: it checks out Pi's monorepo at the commit, installs its locked
dependencies, builds it, packs its public packages and installs them, with their dependencies, into the layout the
installer produces (`node/bin/node` and `pi/node_modules/@earendil-works/pi-coding-agent/...`). Each sandbox then
receives that runtime as one archive, so it needs no network access of its own. The host needs git access to the
repository and network access to nodejs.org and the npm registry; Pi's build also downloads its model catalogs.

The runtime records the repository and commit it was built from in `source.json`, which session setup checks in the
sandbox, so a run reports the commit it ran rather than the version string in Pi's `package.json`.
"""

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import tarfile
import urllib.request
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.utils.install_lock import install_lock


LOG = logging.getLogger(__name__)

# The Node version install_pi_runtime.sh installs; Pi 1.x requires at least 22.19.0.
NODE_VERSION = "22.19.0"
# Changing how the runtime is built must not reuse runtimes built the earlier way.
LAYOUT = "pi-source-runtime-v1"
CLI_PACKAGE = "@earendil-works/pi-coding-agent"
CLI = f"pi/node_modules/{CLI_PACKAGE}/dist/cli.js"
SOURCE_RECORD = "source.json"
ARCHIVE = "pi-runtime.tar.gz"
MANIFEST = "manifest.json"
DEFAULT_CACHE_DIR = Path(__file__).parent / ".pi_source_runtimes"
# Git can print a URL as rewritten by a `url.<base>.insteadOf` setting that carries a token.
_URL_CREDENTIALS = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/\s]*@")

# Sandbox platform -> (npm --cpu, npm --libc, Node download directory).
_NODEJS_DIST = f"https://nodejs.org/dist/v{NODE_VERSION}"
_NODEJS_MUSL_DIST = f"https://unofficial-builds.nodejs.org/download/release/v{NODE_VERSION}"
TARGETS = {
    "linux-x64": ("x64", "glibc", _NODEJS_DIST),
    "linux-arm64": ("arm64", "glibc", _NODEJS_DIST),
    "linux-x64-musl": ("x64", "musl", _NODEJS_MUSL_DIST),
}

# Prints the sandbox's platform as a TARGETS key, as install_pi_runtime.sh detects it.
TARGET_PROBE = r"""
case "$(uname -s)/$(uname -m)" in
  Linux/x86_64) arch=x64 ;;
  Linux/aarch64) arch=arm64 ;;
  *) echo "Pi supports Linux x86_64/aarch64 sandboxes only, not $(uname -s)/$(uname -m)" >&2; exit 1 ;;
esac
if getconf GNU_LIBC_VERSION >/dev/null 2>&1; then
  echo "linux-$arch"
elif [[ "$(ldd --version 2>&1 || true)" == *musl* ]]; then
  echo "linux-$arch-musl"
else
  echo 'Pi requires glibc or musl; could not identify the sandbox libc' >&2
  exit 1
fi
"""


class PiSource(BaseModel):
    """A Pi monorepo (github.com/earendil-works/pi or a fork) at one full commit SHA."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    repository: str = Field(min_length=1, description="Git URL or local path of the Pi monorepo.")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$", description="Full 40-character commit SHA to build.")


class PiRelease(BaseModel):
    """An exact npm release prepared on the host for sandbox upload."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")

    @property
    def repository(self) -> str:
        return CLI_PACKAGE

    @property
    def commit(self) -> str:
        return self.version


RuntimeSource = PiSource | PiRelease


@dataclass(frozen=True)
class SourceRuntime:
    """A built runtime: the archive to unpack in a sandbox and what it was built from."""

    key: str
    archive: Path
    repository: str
    commit: str
    target: str
    package_version: str


def redact(text: str) -> str:
    """`text` without the credentials of any URL in it (`scheme://user:token@host`), for logs, errors and metadata."""
    return _URL_CREDENTIALS.sub(r"\1", text)


def runtime_key(source: RuntimeSource, target: str) -> str:
    """The cache entry of one runtime: everything that changes what the build makes."""
    parts = (LAYOUT, NODE_VERSION, source.repository, source.commit, target)
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:24]


class MissingSourceRuntime(FileNotFoundError):
    """The cache holds no finished build of the runtime, and building it here is not allowed."""


def find_source_runtime(source: RuntimeSource, target: str, cache_dir: Path) -> SourceRuntime | None:
    """A finished build in `cache_dir`, or None. It takes no lock, so it reads a shared cache (Lustre) as it is.

    A build is finished once its manifest exists, which is written last, and the archive must have the checksum the
    manifest records.
    """
    return _read_manifest(Path(cache_dir) / runtime_key(source, target), source, target)


def build_source_runtime(source: RuntimeSource, target: str, cache_dir: Path, *, build: bool = True) -> SourceRuntime:
    """The runtime for `target` from `cache_dir`, built there first when it is missing and `build` allows it."""
    found = find_source_runtime(source, target, cache_dir)
    if found is not None:
        return found
    if not build:
        raise MissingSourceRuntime(
            f"No prebuilt Pi runtime for {redact(source.repository)} at {source.commit} ({target}) in {cache_dir}: "
            "build it with `python -m responses_api_agents.pi_agent.source_runtime` before the run"
        )
    return build_source_runtimes(source, [target], cache_dir)[target]


def build_source_runtimes(source: RuntimeSource, targets: list[str], cache_dir: Path) -> dict[str, SourceRuntime]:
    """Build (or reuse) the runtimes for `targets` from one checkout and build of Pi.

    Safe to call from several worker processes at once: the build holds a lock, and a waiter reuses what it built.
    """
    unknown = [target for target in targets if target not in TARGETS]
    if unknown:
        raise ValueError(f"Pi cannot be built for sandbox platform(s) {unknown}; supported: {', '.join(TARGETS)}")
    cache_dir = Path(cache_dir)
    found = {target: find_source_runtime(source, target, cache_dir) for target in targets}
    if all(found.values()):
        return found
    build_key = hashlib.sha256(f"{LAYOUT}\0{source.repository}\0{source.commit}".encode()).hexdigest()[:24]
    with install_lock(cache_dir / f"{build_key}.lock"):
        missing = [target for target in targets if find_source_runtime(source, target, cache_dir) is None]
        if missing:
            work = cache_dir / f"{build_key}.build"
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            try:
                versions = _build(source, missing, cache_dir, work)
                for target in missing:
                    _store(source, target, work / f"runtime-{target}", versions[target], cache_dir)
            finally:
                shutil.rmtree(work, ignore_errors=True)
    built = {target: find_source_runtime(source, target, cache_dir) for target in targets}
    if not all(built.values()):
        raise RuntimeError(f"Pi runtimes for {', '.join(t for t, b in built.items() if b is None)} were not stored")
    return built


def _store(source: RuntimeSource, target: str, runtime: Path, package_version: str, cache_dir: Path) -> None:
    output = cache_dir / runtime_key(source, target)
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    with tarfile.open(output / ARCHIVE, "w:gz") as archive:
        for name in ("node", "pi", SOURCE_RECORD):
            archive.add(runtime / name, arcname=name)
    manifest = {
        "layout": LAYOUT,
        "node_version": NODE_VERSION,
        "repository": redact(source.repository),
        "commit": source.commit,
        "target": target,
        "package_version": package_version,
        "archive_sha256": _sha256(output / ARCHIVE),
    }
    # Written last, so a runtime without it is left from an interrupted build.
    (output / f"{MANIFEST}.tmp").write_text(json.dumps(manifest, indent=1))
    (output / f"{MANIFEST}.tmp").rename(output / MANIFEST)
    LOG.info("built Pi %s at %s for %s in %s", redact(source.repository), source.commit, target, output)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(output: Path, source: RuntimeSource, target: str) -> SourceRuntime | None:
    try:
        manifest = json.loads((output / MANIFEST).read_text())
    except (OSError, ValueError):
        return None
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("package_version"), str)
        or not manifest["package_version"].strip()
        or manifest.get("layout") != LAYOUT
        or manifest.get("node_version") != NODE_VERSION
        or manifest.get("repository") != redact(source.repository)
        or manifest.get("commit") != source.commit
        or manifest.get("target") != target
        or not (output / ARCHIVE).is_file()
        or manifest.get("archive_sha256") != _sha256(output / ARCHIVE)
    ):
        return None
    return SourceRuntime(
        key=output.name,
        archive=output / ARCHIVE,
        repository=source.repository,
        commit=source.commit,
        target=target,
        package_version=manifest["package_version"],
    )


def _run(command: list[str], *, cwd: Path, env: dict[str, str] | None = None, timeout_s: float = 600) -> str:
    message = redact(" ".join(command))
    LOG.info("pi_source: %s", message)
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as error:
            # npm and build scripts spawn children that must release their pipes and the build lock too.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise RuntimeError(f"Building Pi timed out after {timeout_s}s: `{message}`") from error
        if process.returncode != 0:
            details = redact("\n".join(part for part in (stderr, stdout) if part))[-8000:]
            raise RuntimeError(f"Building Pi failed: `{message}` exited {process.returncode}: {details}")
    return stdout


def _download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as output:  # noqa: S310
        shutil.copyfileobj(response, output)


def _build(source: RuntimeSource, targets: list[str], cache_dir: Path, work: Path) -> dict[str, str]:
    """Check out and build Pi once, then lay out a runtime for each target in `work/runtime-<target>`."""
    host_node = _node_binary(_host_target(), cache_dir)
    env = os.environ | {
        "PATH": f"{host_node.parent}{os.pathsep}{os.environ.get('PATH', '')}",
        "npm_config_update_notifier": "false",
        # Pi's root `prepare` script installs git hooks; the build does not need them.
        "HUSKY": "0",
    }
    npm = [str(host_node), str(host_node.parents[1] / "lib/node_modules/npm/bin/npm-cli.js")]

    if isinstance(source, PiRelease):
        packages, root = {}, {}
        dependencies = {CLI_PACKAGE: source.version}
    else:
        checkout = work / "src"
        _checkout(source, checkout)
        # Locked dependencies, without lifecycle scripts, then Pi's own build, as its release does.
        _run([*npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=checkout, env=env)
        _run([*npm, "run", "build"], cwd=checkout, env=env)

        packages = _cli_packages(checkout)
        tarballs = work / "packages"
        tarballs.mkdir()
        packed = json.loads(
            _run(
                [
                    *npm,
                    "pack",
                    "--ignore-scripts",
                    "--json",
                    "--pack-destination",
                    str(tarballs),
                    *(f"--workspace={path}" for path in packages.values()),
                ],
                cwd=checkout,
                env=env,
            )
        )
        root = json.loads((checkout / "package.json").read_text())
        dependencies = {item["name"]: f"file:{tarballs / item['filename']}" for item in packed}
    versions = {}
    for target in targets:
        cpu, libc, _ = TARGETS[target]
        runtime = work / f"runtime-{target}"
        prefix = runtime / "pi"
        prefix.mkdir(parents=True)
        (prefix / "package.json").write_text(
            json.dumps(
                {
                    "name": "nemo-gym-pi-runtime",
                    "private": True,
                    # Every package of Pi's own comes from this checkout; its other dependencies from the registry.
                    "dependencies": dependencies,
                    **({"overrides": root["overrides"]} if root.get("overrides") else {}),
                },
                indent=1,
            )
        )
        _run(
            [
                *npm,
                "install",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                "--omit=dev",
                "--os=linux",
                f"--cpu={cpu}",
                f"--libc={libc}",
            ],
            cwd=prefix,
            env=env,
        )
        _check_installed_from_checkout(prefix, set(packages))

        node = runtime / "node" / "bin"
        node.mkdir(parents=True)
        shutil.copy2(_node_binary(target, cache_dir), node / "node")
        # Pi is plain JavaScript, so the host's Node can report the version the sandbox's will.
        versions[target] = _run([str(host_node), str(runtime / CLI), "--version"], cwd=work, env=env).strip()
        if isinstance(source, PiRelease) and versions[target] != source.version:
            raise RuntimeError(f"Pi release {source.version} reports {versions[target]}")
        (runtime / SOURCE_RECORD).write_text(
            json.dumps(
                {
                    "repository": redact(source.repository),
                    "commit": source.commit,
                    "target": target,
                    "node_version": NODE_VERSION,
                    "package_version": versions[target],
                    "layout": LAYOUT,
                },
                indent=1,
            )
            + "\n"
        )
    return versions


def _checkout(source: PiSource, checkout: Path) -> None:
    checkout.mkdir()
    _run(["git", "init", "-q"], cwd=checkout)
    try:
        # Servers that allow fetching any reachable commit avoid downloading the whole history.
        _run(
            ["git", "fetch", "-q", "--depth=1", source.repository, source.commit],
            cwd=checkout,
        )
    except RuntimeError:
        _run(
            [
                "git",
                "fetch",
                "-q",
                source.repository,
                "+refs/heads/*:refs/remotes/origin/*",
                "+refs/tags/*:refs/tags/*",
            ],
            cwd=checkout,
        )
    _run(["git", "-c", "advice.detachedHead=false", "checkout", "-q", source.commit], cwd=checkout)
    head = _run(["git", "rev-parse", "HEAD"], cwd=checkout).strip()
    if head != source.commit:
        raise RuntimeError(f"Pi checkout is at {head}, not the requested commit {source.commit}")


def _cli_packages(checkout: Path) -> dict[str, str]:
    """Pi's own packages the CLI needs at run time, by name, with their workspace paths."""
    workspace = {}
    for manifest in sorted((checkout / "packages").glob("*/package.json")):
        package = json.loads(manifest.read_text())
        if not package.get("private"):
            workspace[package["name"]] = package
            workspace[package["name"]]["_path"] = str(manifest.parent.relative_to(checkout))
    if CLI_PACKAGE not in workspace:
        raise RuntimeError(f"The Pi checkout has no {CLI_PACKAGE} package under packages/")
    needed, pending = {}, [CLI_PACKAGE]
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        needed[name] = workspace[name]["_path"]
        for section in ("dependencies", "optionalDependencies", "peerDependencies"):
            pending += [dependency for dependency in workspace[name].get(section) or {} if dependency in workspace]
    return needed


def _check_installed_from_checkout(prefix: Path, packages: set[str]) -> None:
    """Fail if npm resolved any of Pi's own packages from the registry instead of the checkout."""
    lock = json.loads((prefix / "package-lock.json").read_text())
    registry = sorted(
        path
        for path, entry in lock.get("packages", {}).items()
        if path.rpartition("node_modules/")[2] in packages and not str(entry.get("resolved", "")).startswith("file:")
    )
    if registry:
        raise RuntimeError(
            "npm installed these Pi packages from the registry rather than the checkout (a version range in the "
            f"checkout does not match its own packages): {', '.join(registry)}"
        )


def _host_target() -> str:
    if platform.system() != "Linux":
        raise RuntimeError("Building Pi from source requires a Linux Gym server host")
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "linux-x64"
    if machine in ("aarch64", "arm64"):
        return "linux-arm64"
    raise RuntimeError(f"Building Pi from source does not support a {machine} Gym server host")


def _node_binary(target: str, cache_dir: Path) -> Path:
    """Node `NODE_VERSION` for `target`, downloaded once and checked against the release's SHA-256 sums."""
    _, _, dist = TARGETS[target]
    directory = cache_dir / f"node-v{NODE_VERSION}-{target}"
    binary = directory / "bin" / "node"
    with install_lock(cache_dir / f"node-v{NODE_VERSION}-{target}.lock"):
        if (directory / ".complete").is_file():
            return binary
        shutil.rmtree(directory, ignore_errors=True)
        download = cache_dir / f"node-v{NODE_VERSION}-{target}.download"
        shutil.rmtree(download, ignore_errors=True)
        download.mkdir(parents=True)
        try:
            archive = f"node-v{NODE_VERSION}-{target}.tar.gz"
            LOG.info("downloading %s/%s", dist, archive)
            _download(f"{dist}/{archive}", download / archive)
            _download(f"{dist}/SHASUMS256.txt", download / "SHASUMS256.txt")
            expected = next(
                (
                    line.split()[0]
                    for line in (download / "SHASUMS256.txt").read_text().splitlines()
                    if line.split()[1:] == [archive]
                ),
                None,
            )
            actual = _sha256(download / archive)
            if expected != actual:
                raise RuntimeError(f"{archive} does not match its SHA-256 in SHASUMS256.txt")
            with tarfile.open(download / archive, "r:gz") as tar:
                tar.extractall(download / "unpacked", filter="data")
            (download / "unpacked" / archive.removesuffix(".tar.gz")).rename(directory)
            (directory / ".complete").touch()
        finally:
            shutil.rmtree(download, ignore_errors=True)
    return binary


def main(argv: list[str] | None = None) -> int:
    """Prebuild runtimes into a cache that sessions then read (`pi_source_cache_dir`), or check one holds them."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m responses_api_agents.pi_agent.source_runtime",
        description="Build Pi from a repository at a commit for task sandboxes, into the cache pi_agent reads.",
    )
    parser.add_argument("--repository", help="Git URL or path of Pi's monorepo, as pi_source names it")
    parser.add_argument("--commit", help="Full 40-character commit SHA")
    parser.add_argument("--release", help="Exact npm release to prebuild instead of a Git source")
    parser.add_argument("--target", action="append", required=True, choices=list(TARGETS), help="Sandbox platform")
    parser.add_argument("--cache-dir", required=True, type=Path, help="The cache: pi_agent's pi_source_cache_dir")
    parser.add_argument("--validate-only", action="store_true", help="Only check the cache holds finished builds")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if bool(args.release) == bool(args.repository or args.commit):
        parser.error("give --release, or --repository and --commit")
    try:
        source = (
            PiRelease(version=args.release)
            if args.release
            else PiSource(repository=args.repository or "", commit=args.commit or "")
        )
    except ValueError as error:
        parser.error(str(error))
    if args.validate_only:
        missing = [t for t in args.target if find_source_runtime(source, t, args.cache_dir) is None]
        for target in args.target:
            # One line per target: the platform and its entry, which a caller copies or checks.
            print(f"{target} {runtime_key(source, target)} {'missing' if target in missing else 'ok'}")
        return 1 if missing else 0
    for target, runtime in build_source_runtimes(source, args.target, args.cache_dir).items():
        print(f"{target} {runtime.key} ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
