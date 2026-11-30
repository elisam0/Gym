# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pi built from a repository at a commit (`pi_source`): the host build and its use in sandbox sessions."""

import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.base_responses_api_agent import AgentSeedRejectedError
from responses_api_agents.pi_agent import runtime_providers, source_runtime
from responses_api_agents.pi_agent.app import PiAgentConfig
from responses_api_agents.pi_agent.source_runtime import (
    ARCHIVE,
    CLI,
    MANIFEST,
    SOURCE_RECORD,
    TARGET_PROBE,
    PiSource,
    SourceRuntime,
    build_source_runtime,
    redact,
    runtime_key,
)
from responses_api_agents.pi_agent.tests.test_sandbox import Sandbox, close_body, seed, setup  # noqa: F401


COMMIT = "71023aec1546d6d677a65669c5665c0927ce0dd0"
REPOSITORY = "https://gitlab.example/pi/pi-fork.git"
SOURCE = PiSource(repository=REPOSITORY, commit=COMMIT)
TARGET = "linux-x64"


def config(**overrides) -> PiAgentConfig:
    return PiAgentConfig(
        name="pi",
        host="localhost",
        port=8001,
        entrypoint="app.py",
        **({"pi_version": None, "pi_source": {"repository": REPOSITORY, "commit": COMMIT}} | overrides),
    )


# Configuration


@pytest.mark.parametrize("commit", [COMMIT[:12], COMMIT.upper(), "main", "v1.3.0", COMMIT + "0"])
def test_pi_source_requires_a_full_commit_sha(commit):
    # A branch, a tag or a short SHA could name another commit tomorrow, and the run would not say which.
    with pytest.raises(ValidationError, match="commit"):
        config(pi_source={"repository": REPOSITORY, "commit": commit})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pi_version": "0.80.2"}, "set pi_version to null"),
        ({"sandbox_runtime_dir": "/opt/pi"}, "pi_source and sandbox_runtime_dir each supply"),
        (
            {"pi_source": None, "pi_version": "0.80.2", "pi_release_upload": True, "sandbox_runtime_dir": "/opt/pi"},
            "pi_release_upload and sandbox_runtime_dir each supply",
        ),
        ({"pi_release_upload": True}, "pi_source and pi_release_upload each supply"),
    ],
    ids=["release-version", "prebuilt-runtime", "uploaded-and-prebuilt-release", "uploaded-release-and-source"],
)
def test_pi_source_excludes_other_runtimes(overrides, message):
    with pytest.raises(ValidationError, match=message):
        config(**overrides)


def test_release_install_is_unchanged_without_pi_source():
    release = config(pi_source=None, pi_version="0.80.2")
    assert release.pi_source is None and release.pi_version == "0.80.2"


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("https://user:secret@gitlab.example/pi.git", "https://gitlab.example/pi.git"),
        ("https://oauth2:tok@en@gitlab.example/pi.git", "https://gitlab.example/pi.git"),
        ("https://gitlab.example/pi.git", "https://gitlab.example/pi.git"),
        ("/srv/git/pi", "/srv/git/pi"),
        ("git@github.com:earendil-works/pi.git", "git@github.com:earendil-works/pi.git"),
        # Git reports a URL as an insteadOf rewrite made it, with the token the rewrite added.
        (
            "fatal: unable to access 'https://oauth2:glpat-x@gitlab.example/pi.git/': 403",
            "fatal: unable to access 'https://gitlab.example/pi.git/': 403",
        ),
    ],
)
def test_redact_removes_url_credentials_only(text, shown):
    assert redact(text) == shown


def test_build_errors_do_not_show_url_credentials(tmp_path):
    command = [sys.executable, "-c", "import sys; sys.exit('fetch https://oauth2:glpat-x@gitlab.example/pi.git')"]
    with pytest.raises(RuntimeError) as failed:
        source_runtime._run(command, cwd=tmp_path)
    assert "glpat-x" not in str(failed.value) and "https://gitlab.example/pi.git" in str(failed.value)


def test_runtime_key_names_repository_commit_and_platform():
    keys = {
        runtime_key(SOURCE, TARGET),
        runtime_key(SOURCE, "linux-x64-musl"),
        runtime_key(PiSource(repository=REPOSITORY, commit="0" * 40), TARGET),
        runtime_key(PiSource(repository=REPOSITORY + "x", commit=COMMIT), TARGET),
    }
    assert len(keys) == 4


# The sandbox platform probe


def probe(tmp_path: Path, *, machine="x86_64", glibc=True, ldd="musl libc (x86_64)") -> subprocess.CompletedProcess:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    scripts = {
        "uname": f'#!/bin/sh\n[ "$1" = -s ] && echo Linux || echo {machine}\n',
        "getconf": f"#!/bin/sh\nexit {0 if glibc else 1}\n",
        "ldd": f'#!/bin/sh\necho "{ldd}" >&2\nexit 1\n',
    }
    for name, script in scripts.items():
        (bindir / name).write_text(script)
        (bindir / name).chmod(0o755)
    return subprocess.run(
        [shutil.which("bash"), "-c", TARGET_PROBE],
        env={"PATH": str(bindir)},
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("bash") is None, reason="Linux shell probe")
@pytest.mark.parametrize(
    ("options", "target"),
    [
        ({}, "linux-x64"),
        ({"machine": "aarch64"}, "linux-arm64"),
        ({"glibc": False}, "linux-x64-musl"),
    ],
)
def test_probe_names_the_sandbox_platform(tmp_path, options, target):
    result = probe(tmp_path, **options)
    assert (result.returncode, result.stdout.strip()) == (0, target)


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("bash") is None, reason="Linux shell probe")
@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"machine": "riscv64"}, "x86_64/aarch64 sandboxes only"),
        ({"glibc": False, "ldd": "unknown"}, "could not identify the sandbox libc"),
    ],
)
def test_probe_explains_unsupported_platforms(tmp_path, options, error):
    result = probe(tmp_path, **options)
    assert result.returncode != 0 and error in result.stderr


# The host build


def write_package(root: Path, path: str, name: str, *, private=False, **dependencies) -> None:
    (root / path).mkdir(parents=True)
    (root / path / "package.json").write_text(
        json.dumps({"name": name, "version": "1.3.0", "private": private, "dependencies": dependencies})
    )


def test_cli_packages_are_the_cli_and_its_own_dependencies(tmp_path):
    write_package(tmp_path, "packages/coding-agent", source_runtime.CLI_PACKAGE, **{"@x/ai": "1.3.0", "chalk": "6"})
    write_package(tmp_path, "packages/ai", "@x/ai", **{"@x/tui": "1.3.0"})
    write_package(tmp_path, "packages/tui", "@x/tui")
    write_package(tmp_path, "packages/durable", "@x/durable")
    write_package(tmp_path, "packages/evals", "@x/evals", private=True)
    assert source_runtime._cli_packages(tmp_path) == {
        source_runtime.CLI_PACKAGE: "packages/coding-agent",
        "@x/ai": "packages/ai",
        "@x/tui": "packages/tui",
    }


def test_checkout_without_the_cli_package_is_refused(tmp_path):
    write_package(tmp_path, "packages/ai", "@x/ai")
    with pytest.raises(RuntimeError, match="no @earendil-works/pi-coding-agent"):
        source_runtime._cli_packages(tmp_path)


def test_pi_packages_from_the_registry_fail_the_build(tmp_path):
    # npm takes a package from the registry when the checkout's own version does not satisfy a dependent's range,
    # and the runtime would then mix the commit's code with a release's.
    (tmp_path / "package-lock.json").write_text(
        json.dumps(
            {
                "packages": {
                    "node_modules/@x/ai": {"resolved": "file:../packages/x-ai-1.3.0.tgz"},
                    "node_modules/@x/agent/node_modules/@x/ai": {"resolved": "https://registry.npmjs.org/@x/ai"},
                    "node_modules/chalk": {"resolved": "https://registry.npmjs.org/chalk"},
                }
            }
        )
    )
    with pytest.raises(RuntimeError, match="node_modules/@x/agent/node_modules/@x/ai"):
        source_runtime._check_installed_from_checkout(tmp_path, {"@x/ai", "@x/agent"})
    source_runtime._check_installed_from_checkout(tmp_path, {"@x/agent"})


@pytest.fixture
def repository(tmp_path) -> tuple[str, str]:
    """A local git repository with two commits; returns its path and the first commit."""
    if shutil.which("git") is None:
        pytest.skip("requires git")
    root = tmp_path / "pi"
    root.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(root)]
    subprocess.run([*git, "init", "-q"], check=True)
    commits = []
    for content in ("first", "second"):
        (root / "file").write_text(content)
        subprocess.run([*git, "add", "file"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", content], check=True)
        commits.append(subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True))
    return str(root), commits[0].stdout.strip()


def test_checkout_is_exactly_the_requested_commit(tmp_path, repository):
    path, first = repository
    checkout = tmp_path / "checkout"
    source_runtime._checkout(PiSource(repository=path, commit=first), checkout)
    assert (checkout / "file").read_text() == "first"


def test_unknown_commit_fails_the_checkout(tmp_path, repository):
    path, _ = repository
    with pytest.raises(RuntimeError, match="Building Pi failed"):
        source_runtime._checkout(PiSource(repository=path, commit="1" * 40), tmp_path / "checkout")


def fake_build(calls: list):
    """Stand in for the npm build: lay out a runtime as the real one does."""

    def build(source, targets, cache_dir, work):
        # The commit or the version: what the spec builds.
        calls.append((source.key_parts()[-1], list(targets)))
        for target in targets:
            runtime = work / f"runtime-{target}"
            (runtime / "node" / "bin").mkdir(parents=True)
            (runtime / "node" / "bin" / "node").write_text(f"node for {target}")
            (runtime / CLI).parent.mkdir(parents=True)
            (runtime / CLI).write_text("cli")
            (runtime / SOURCE_RECORD).write_text(json.dumps({**source.identity(), "target": target}))
        return dict.fromkeys(targets, "1.3.0")

    return build


def test_build_is_archived_with_its_source_record_and_reused(tmp_path):
    calls = []
    with patch.object(source_runtime, "_build", side_effect=fake_build(calls)):
        built = build_source_runtime(SOURCE, TARGET, tmp_path)
        again = build_source_runtime(SOURCE, TARGET, tmp_path)
        build_source_runtime(SOURCE, "linux-x64-musl", tmp_path)
    assert calls == [(COMMIT, [TARGET]), (COMMIT, ["linux-x64-musl"])]
    assert again == built
    assert (built.identity, built.target, built.package_version) == (SOURCE.identity(), TARGET, "1.3.0")
    with tarfile.open(built.archive) as archive:
        names = set(archive.getnames())
        record = json.loads(archive.extractfile(SOURCE_RECORD).read())
    assert {"node/bin/node", CLI, SOURCE_RECORD} <= names
    assert record["commit"] == COMMIT
    assert not list(tmp_path.glob("*.build"))


def test_interrupted_build_leaves_nothing_to_reuse(tmp_path):
    calls = []

    def failing(*args):
        calls.append(args)
        raise RuntimeError("npm ci failed")

    with patch.object(source_runtime, "_build", side_effect=failing):
        with pytest.raises(RuntimeError, match="npm ci failed"):
            build_source_runtime(SOURCE, TARGET, tmp_path)
    assert not (tmp_path / runtime_key(SOURCE, TARGET) / MANIFEST).exists()
    assert not list(tmp_path.glob("*.build"))
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        assert build_source_runtime(SOURCE, TARGET, tmp_path).package_version == "1.3.0"


def test_unknown_target_is_refused_before_building(tmp_path):
    with patch.object(source_runtime, "_build", side_effect=AssertionError("must not build")):
        with pytest.raises(ValueError, match="linux-x64-musl"):
            build_source_runtime(SOURCE, "linux-arm64-musl", tmp_path)


def test_one_checkout_and_build_serves_every_target(tmp_path):
    calls = []
    with patch.object(source_runtime, "_build", side_effect=fake_build(calls)):
        built = source_runtime.build_source_runtimes(SOURCE, [TARGET, "linux-x64-musl"], tmp_path)
        # A target already built is not built again with a new one.
        source_runtime.build_source_runtimes(SOURCE, [TARGET, "linux-x64-musl", "linux-arm64"], tmp_path)
    assert calls == [(COMMIT, [TARGET, "linux-x64-musl"]), (COMMIT, ["linux-arm64"])]
    for target, runtime in built.items():
        with tarfile.open(runtime.archive) as archive:
            assert archive.extractfile("node/bin/node").read().decode() == f"node for {target}"
        assert runtime.key == runtime_key(SOURCE, target)


def test_a_finished_build_is_read_without_a_lock(tmp_path):
    # A shared cache on Lustre may refuse flock; reading what is already built must not need it.
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        built = build_source_runtime(SOURCE, TARGET, tmp_path)
    with patch.object(source_runtime, "install_lock", side_effect=AssertionError("no lock to read a build")):
        assert source_runtime.find_source_runtime(SOURCE, TARGET, tmp_path) == built
        assert build_source_runtime(SOURCE, TARGET, tmp_path, build=False) == built


def test_a_damaged_or_foreign_build_is_not_used(tmp_path):
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        built = build_source_runtime(SOURCE, TARGET, tmp_path)
    manifest = built.archive.with_name(MANIFEST)
    record = json.loads(manifest.read_text())
    foreign = {"identity": {"repository": REPOSITORY, "commit": "0" * 40}}
    for change in ({"node_version": "20.0.0"}, foreign, {"layout": "older"}):
        manifest.write_text(json.dumps(record | change))
        assert source_runtime.find_source_runtime(SOURCE, TARGET, tmp_path) is None, change
    manifest.write_text(json.dumps(record))
    built.archive.write_bytes(built.archive.read_bytes() + b"truncated copy")
    assert source_runtime.find_source_runtime(SOURCE, TARGET, tmp_path) is None


def test_without_building_a_missing_runtime_is_an_error(tmp_path):
    with patch.object(source_runtime, "_build", side_effect=AssertionError("must not build")):
        with pytest.raises(source_runtime.MissingSourceRuntime, match="No prebuilt Pi runtime.*source_runtime"):
            build_source_runtime(SOURCE, TARGET, tmp_path, build=False)


def test_the_cache_key_covers_what_changes_the_build():
    with patch.object(source_runtime, "NODE_VERSION", "22.20.0"):
        newer_node = runtime_key(SOURCE, TARGET)
    with patch.object(source_runtime, "LAYOUT", "pi-source-runtime-v2"):
        newer_layout = runtime_key(SOURCE, TARGET)
    assert len({runtime_key(SOURCE, TARGET), newer_node, newer_layout}) == 3


def test_cli_prebuilds_and_validates_the_cache(tmp_path, capsys):
    arguments = ["--repository", REPOSITORY, "--commit", COMMIT, "--cache-dir", str(tmp_path)]
    targets = ["--target", TARGET, "--target", "linux-x64-musl"]
    assert source_runtime.main([*arguments, *targets, "--validate-only"]) == 1
    keys = {target: runtime_key(SOURCE, target) for target in (TARGET, "linux-x64-musl")}
    assert capsys.readouterr().out.splitlines() == [f"{t} {k} missing" for t, k in keys.items()]
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        assert source_runtime.main([*arguments, *targets]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{t} {k} ok" for t, k in keys.items()]
    with patch.object(source_runtime, "install_lock", side_effect=AssertionError("validation takes no lock")):
        assert source_runtime.main([*arguments, *targets, "--validate-only"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{t} {k} ok" for t, k in keys.items()]


def test_a_release_spec_installs_the_npm_package_and_checks_its_version(tmp_path):
    release = source_runtime.PiPackage(version="0.80.2")
    dependencies = release.dependencies(tmp_path, toolchain=None)
    assert dependencies.dependencies == {source_runtime.CLI_PACKAGE: "0.80.2"}
    assert not dependencies.local_packages
    assert release.identity() == {"package": source_runtime.CLI_PACKAGE, "version": "0.80.2"}
    release.accept_version("0.80.2")
    with pytest.raises(RuntimeError, match="reports version '0.80.3'"):
        release.accept_version("0.80.3")
    # A release and a commit never share a cache entry, nor two releases.
    keys = {
        runtime_key(release, TARGET),
        runtime_key(SOURCE, TARGET),
        runtime_key(source_runtime.PiPackage(version="0.80.3"), TARGET),
    }
    assert len(keys) == 3
    for version in ("latest", "0.80", "v0.80.2"):
        with pytest.raises(ValidationError):
            source_runtime.PiPackage(version=version)


def test_a_release_is_built_archived_and_reused_like_a_commit(tmp_path):
    release = source_runtime.PiPackage(version="0.80.2")
    calls = []
    with patch.object(source_runtime, "_build", side_effect=fake_build(calls)):
        built = build_source_runtime(release, TARGET, tmp_path)
        assert build_source_runtime(release, TARGET, tmp_path, build=False) == built
    assert calls == [("0.80.2", [TARGET])]
    with tarfile.open(built.archive) as archive:
        assert json.loads(archive.extractfile(SOURCE_RECORD).read())["version"] == "0.80.2"
    assert built.description == f"{source_runtime.CLI_PACKAGE}@0.80.2"


def test_cli_takes_a_release_or_a_commit(tmp_path, capsys):
    common = ["--target", TARGET, "--cache-dir", str(tmp_path), "--validate-only"]
    assert source_runtime.main(["--release", "0.80.2", *common]) == 1
    release_key = runtime_key(source_runtime.PiPackage(version="0.80.2"), TARGET)
    assert capsys.readouterr().out.splitlines() == [f"{TARGET} {release_key} missing"]
    for arguments in (["--release", "0.80.2", "--repository", REPOSITORY], ["--commit", COMMIT], []):
        with pytest.raises(SystemExit):
            source_runtime.main([*arguments, *common])
    with pytest.raises(SystemExit):
        source_runtime.main(["--release", "latest", *common])


def test_cli_entry_point_runs_as_a_module(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "responses_api_agents.pi_agent.source_runtime",
            "--repository",
            REPOSITORY,
            "--commit",
            COMMIT,
            "--target",
            TARGET,
            "--cache-dir",
            str(tmp_path),
            "--validate-only",
        ],
        cwd=Path(__file__).parents[3],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (result.returncode, result.stdout.split()[-1]) == (1, "missing"), result.stderr


def test_node_download_must_match_its_published_checksum(tmp_path):
    def download(url, destination):
        Path(destination).write_bytes(b"tampered" if url.endswith(".tar.gz") else b"")
        if url.endswith("SHASUMS256.txt"):
            digest = hashlib.sha256(b"original").hexdigest()
            Path(destination).write_text(f"{digest}  node-v{source_runtime.NODE_VERSION}-linux-x64.tar.gz\n")

    with patch.object(source_runtime.urllib.request, "urlretrieve", side_effect=download):
        with pytest.raises(RuntimeError, match="does not match its SHA-256"):
            source_runtime._node_binary(TARGET, tmp_path)
    assert not (tmp_path / f"node-v{source_runtime.NODE_VERSION}-{TARGET}").exists()


# Runtime providers: one per source, chosen from the configuration.


@pytest.mark.parametrize(
    ("overrides", "provider", "metadata", "local"),
    [
        (
            {"pi_source": None, "pi_version": "0.80.2"},
            runtime_providers.NpmRelease,
            {"pi_version": "0.80.2"},
            "0.80.2",
        ),
        (
            {"pi_source": None, "pi_version": "0.80.2", "sandbox_runtime_dir": "/opt/pi"},
            runtime_providers.PrebuiltDirectory,
            {"pi_version": "0.80.2"},
            "0.80.2",
        ),
        ({}, runtime_providers.SourceBuild, {"pi_source_repository": REPOSITORY, "pi_source_commit": COMMIT}, None),
        (
            {"pi_source": None, "pi_version": "0.80.2", "pi_release_upload": True},
            runtime_providers.UploadedRelease,
            {"pi_version": "0.80.2"},
            "0.80.2",
        ),
    ],
    ids=["npm-release", "prebuilt-directory", "source-build", "uploaded-release"],
)
def test_each_source_has_its_provider(overrides, provider, metadata, local):
    selected = runtime_providers.select_runtime_provider(config(**overrides), builds={})
    assert type(selected) is provider
    assert selected.metadata() == metadata
    if local is None:
        with pytest.raises(HTTPException) as refused:
            selected.local_pi_version()
        assert refused.value.status_code == 422
    else:
        assert selected.local_pi_version() == local


@pytest.mark.parametrize("version", [None, "latest", "0.80", "v0.80.2"])
def test_a_release_needs_an_exact_version_for_a_sandbox_session(version):
    for selected in (runtime_providers.NpmRelease(version), runtime_providers.PrebuiltDirectory(version, "/opt/pi")):
        with pytest.raises(HTTPException) as refused:
            selected.check_session_config()
        assert refused.value.status_code == 422
    # The local CLI path installs the latest release for no version, as before.
    assert runtime_providers.NpmRelease(None).local_pi_version() is None


def test_a_source_build_needs_no_version_and_reads_its_cache_setting(tmp_path):
    selected = runtime_providers.select_runtime_provider(
        config(pi_runtime_cache_dir=str(tmp_path), pi_runtime_build=False), builds={}
    )
    selected.check_session_config()
    assert (selected.cache_dir, selected.build) == (tmp_path, False)
    assert runtime_providers.select_runtime_provider(config(), builds={}).cache_dir == source_runtime.DEFAULT_CACHE_DIR


# Without pi_source: every path behaves as before pi_source existed.


def no_source_build(agent):
    return patch.object(
        runtime_providers.SourceBuild,
        "runtime_for",
        side_effect=AssertionError("no pi_source build without pi_source"),
    )


def test_release_install_without_pi_source_is_unchanged(setup):
    agent, sandbox = setup
    assert agent.config.pi_source is None and agent.config.pi_version == "0.80.2"
    with no_source_build(agent), TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        state = agent._session_records[created.json()["agent_session_id"]].state
        installer = f"{state.session.session_dir}/install_pi_runtime.sh"
        assert state.runtime == "/tmp/nemo-gym-pi-node-22.19.0-0.80.2"
        assert installer in sandbox.files
        commands = [call.args[0] for call in sandbox.exec.await_args_list]
        assert f"bash {installer} /tmp/nemo-gym-pi-node-22.19.0-0.80.2 0.80.2" in commands
        # No platform probe, archive upload or source check.
        assert not any("GNU_LIBC_VERSION" in command or SOURCE_RECORD in command for command in commands)
        assert not any(path.endswith("/pi-runtime.tar.gz") for path in sandbox.files)
        result = client.post("/ng-rollout/pi-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        metadata = result.json()["metadata"]
        assert metadata["pi_version"] == "0.80.2"
        assert not any(key.startswith("pi_source") for key in metadata)
        assert f"/tmp/nemo-gym-pi-node-22.19.0-0.80.2/{CLI}" in sandbox.files[f"{sandbox.directory}/params.sh"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200, closed.text


async def test_prebuilt_runtime_without_pi_source_is_unchanged(setup):
    agent, sandbox = setup
    agent.config.sandbox_runtime_dir = "/opt/pi"
    execute = sandbox.exec.side_effect

    async def report_version(command, **kwargs):
        if command.endswith("/dist/cli.js --version"):
            return SimpleNamespace(return_code=0, error_type=None, stdout="0.80.2\n", stderr="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = report_version
    with no_source_build(agent):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), seed())
    state = agent._session_records["pi-session"].state
    assert state.runtime == "/opt/pi"
    commands = [call.args[0] for call in sandbox.exec.await_args_list]
    assert f"/opt/pi/node/bin/node /opt/pi/{CLI} --version" in commands
    assert not any(path.endswith(("/install_pi_runtime.sh", "/pi-runtime.tar.gz")) for path in sandbox.files)


async def test_local_path_without_pi_source_installs_the_release(setup):
    agent, _ = setup
    with patch("responses_api_agents.pi_agent.app.ensure_pi", side_effect=RuntimeError("installing")) as install:
        with pytest.raises(RuntimeError, match="installing"):
            await agent._run_pi("task", None)
    install.assert_called_once_with("0.80.2")


# With pi_source: sandbox sessions


@pytest.fixture
def built(tmp_path) -> SourceRuntime:
    archive = tmp_path / ARCHIVE
    archive.write_bytes(b"runtime archive")
    return SourceRuntime(
        key="k" * 24,
        archive=archive,
        target=TARGET,
        package_version="1.3.0",
        identity=SOURCE.identity(),
        description=SOURCE.describe(),
    )


def source_sandbox(agent, sandbox, built, *, target=TARGET, present=False, reported="1.3.0", commit=COMMIT):
    """Answer the source runtime's probe, presence test and check as a sandbox with that runtime would."""
    agent.config.pi_version = None
    agent.config.pi_source = SOURCE
    execute = sandbox.exec.side_effect
    runtime = f"/tmp/nemo-gym-pi-source-{built.key}"

    async def answer(command, **kwargs):
        if "GNU_LIBC_VERSION" in command:
            return SimpleNamespace(return_code=0 if target else 1, error_type=None, stdout=f"{target}\n", stderr="")
        if f"test -f {runtime}/{SOURCE_RECORD}" in command:
            return SimpleNamespace(return_code=0 if present else 1, error_type=None, stdout="", stderr="")
        if "--version" in command:
            record = json.dumps({"repository": REPOSITORY, "commit": commit})
            return SimpleNamespace(return_code=0, error_type=None, stdout=f"{reported}\n{record}\n", stderr="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = answer

    async def build(target_name):
        assert target_name == target
        return built

    return runtime, patch.object(runtime_providers.SourceBuild, "runtime_for", side_effect=build)


def test_session_runs_pi_built_from_the_commit_and_reports_it(setup, built):
    agent, sandbox = setup
    runtime, building = source_sandbox(agent, sandbox, built)
    with building, TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        state = agent._session_records[created.json()["agent_session_id"]].state
        assert state.runtime == runtime
        directory = state.session.session_dir
        # Uploaded and unpacked, never installed from npm in the sandbox.
        assert sandbox.files[f"{directory}/pi-runtime.tar.gz"] == "runtime archive"
        assert not any(path.endswith("/install_pi_runtime.sh") for path in sandbox.files)
        commands = [call.args[0] for call in sandbox.exec.await_args_list]
        assert any(f"mv {runtime}.partial {runtime}" in command for command in commands)
        assert any(f"{runtime}/node/bin/node {runtime}/{CLI} --version" in command for command in commands)
        result = client.post("/ng-rollout/pi-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        metadata = result.json()["metadata"]
        assert metadata["pi_source_commit"] == COMMIT
        assert metadata["pi_source_repository"] == REPOSITORY
        assert "pi_version" not in metadata
        payload_command = sandbox.files[f"{sandbox.directory}/params.sh"]
        assert f"{runtime}/{CLI}" in payload_command
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200, closed.text


async def test_runtime_already_in_the_sandbox_is_not_uploaded_again(setup, built):
    agent, sandbox = setup
    _, building = source_sandbox(agent, sandbox, built, present=True)
    with building:
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), seed())
    assert not any(path.endswith("/pi-runtime.tar.gz") for path in sandbox.files)
    assert not any(".partial" in call.args[0] for call in sandbox.exec.await_args_list)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"commit": "0" * 40}, f"does not run Pi built from {REPOSITORY} at {COMMIT}"),
        ({"reported": "1.2.0"}, "does not run Pi built from"),
        ({"target": "linux-x64-musl"}, "a musl image must provide libstdc\\+\\+"),
        ({"target": ""}, "cannot run a pi_source build in this sandbox"),
    ],
    ids=["other-commit", "other-build", "musl-node-fails", "unsupported-platform"],
)
async def test_runtime_that_does_not_run_the_commit_refuses_the_seed(setup, built, options, match):
    agent, sandbox = setup
    if options.get("target") == "linux-x64-musl":
        # Node that cannot load in the image exits before printing anything.
        options = options | {"reported": ""}
    _, building = source_sandbox(agent, sandbox, built, **options)
    with building:
        with pytest.raises(AgentSeedRejectedError, match=match) as refused:
            await agent.seed_agent_session(Request({"type": "http", "session": {}}), seed())
    assert refused.value.status_code == 422


async def test_sessions_share_one_build_and_retry_a_failed_one(setup, tmp_path):
    agent, _ = setup
    agent.config.pi_version = None
    agent.config.pi_source = SOURCE
    agent.config.pi_runtime_cache_dir = str(tmp_path)
    release = threading.Event()
    calls = []

    def build_runtime(source, target, cache_dir, *, build):
        calls.append((source, target, cache_dir, build))
        release.wait(5)
        if len(calls) == 1:
            raise RuntimeError("repository unreachable")
        return "built"

    with patch.object(runtime_providers, "build_source_runtime", side_effect=build_runtime):
        # Each session asks the agent for its provider; they share the agent's builds.
        first = [asyncio.create_task(agent._runtime_provider().runtime_for(TARGET)) for _ in range(3)]
        await asyncio.sleep(0.05)
        release.set()
        results = await asyncio.gather(*first, return_exceptions=True)
        assert [str(result) for result in results] == ["repository unreachable"] * 3
        assert await agent._runtime_provider().runtime_for(TARGET) == "built"
    assert calls == [(SOURCE, TARGET, tmp_path, True)] * 2


async def test_a_missing_prebuild_refuses_the_session_when_building_is_off(setup, tmp_path):
    agent, sandbox = setup
    runtime, _ = source_sandbox(agent, sandbox, SimpleNamespace(key="k" * 24))
    agent.config.pi_runtime_cache_dir = str(tmp_path)
    agent.config.pi_runtime_build = False
    with patch.object(source_runtime, "_build", side_effect=AssertionError("the session must not build")):
        with pytest.raises(AgentSeedRejectedError, match="No prebuilt Pi runtime") as refused:
            await agent.seed_agent_session(Request({"type": "http", "session": {}}), seed())
    assert refused.value.status_code == 422
    assert not any(path.endswith("/pi-runtime.tar.gz") for path in sandbox.files)


async def test_a_prebuilt_runtime_is_used_when_building_is_off(setup, tmp_path):
    agent, sandbox = setup
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        built = build_source_runtime(SOURCE, TARGET, tmp_path)
    runtime, _ = source_sandbox(agent, sandbox, built)
    agent.config.pi_runtime_cache_dir = str(tmp_path)
    agent.config.pi_runtime_build = False
    with patch.object(source_runtime, "_build", side_effect=AssertionError("the session must not build")):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), seed())
    assert agent._session_records["pi-session"].state.runtime == runtime
    assert any(path.endswith("/pi-runtime.tar.gz") for path in sandbox.files)


async def test_session_runs_an_uploaded_release_and_reports_its_version(setup, tmp_path):
    agent, sandbox = setup
    agent.config.pi_release_upload = True
    release = source_runtime.PiPackage(version="0.80.2")
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        built = build_source_runtime(release, TARGET, tmp_path)
    agent.config.pi_runtime_cache_dir = str(tmp_path)
    agent.config.pi_runtime_build = False
    runtime = f"/tmp/nemo-gym-pi-source-{built.key}"
    execute = sandbox.exec.side_effect

    async def answer(command, **kwargs):
        if "GNU_LIBC_VERSION" in command:
            return SimpleNamespace(return_code=0, error_type=None, stdout=f"{TARGET}\n", stderr="")
        if f"test -f {runtime}/{SOURCE_RECORD}" in command:
            return SimpleNamespace(return_code=1, error_type=None, stdout="", stderr="")
        if "--version" in command:
            record = json.dumps(release.identity())
            return SimpleNamespace(return_code=0, error_type=None, stdout=f"1.3.0\n{record}\n", stderr="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = answer
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        state = agent._session_records[created.json()["agent_session_id"]].state
        assert state.runtime == runtime
        # Uploaded from the host's cache, never installed from npm in the sandbox.
        assert not any(path.endswith("/install_pi_runtime.sh") for path in sandbox.files)
        assert any(path.endswith("/pi-runtime.tar.gz") for path in sandbox.files)
        result = client.post("/ng-rollout/pi-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        metadata = result.json()["metadata"]
        assert metadata["pi_version"] == "0.80.2"
        assert not any(key.startswith("pi_source") for key in metadata)


async def test_host_path_refuses_pi_source(setup):
    agent, _ = setup
    agent.config.pi_version = None
    agent.config.pi_source = SOURCE
    with pytest.raises(HTTPException) as refused:
        await agent._run_pi("task", None)
    assert refused.value.status_code == 422


@pytest.mark.parametrize("names", ["source", "runtime"], ids=["source-setting-aliases", "runtime-settings"])
def test_cache_settings_select_prebuilt_runtime(tmp_path, names):
    overrides = {f"pi_{names}_cache_dir": str(tmp_path), f"pi_{names}_build": False}
    if names == "source":
        with pytest.warns(DeprecationWarning, match="is deprecated"):
            settings = config(**overrides)
    else:
        settings = config(**overrides)
    selected = runtime_providers.select_runtime_provider(settings, builds={})
    assert selected.cache_dir == tmp_path
    assert selected.build is False
