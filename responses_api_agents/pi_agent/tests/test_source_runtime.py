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
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.base_responses_api_agent import AgentSeedRejectedError
from responses_api_agents.pi_agent import source_runtime
from responses_api_agents.pi_agent.app import PiAgentConfig
from responses_api_agents.pi_agent.source_runtime import (
    ARCHIVE,
    CLI,
    MANIFEST,
    SOURCE_RECORD,
    TARGET_PROBE,
    PiPackage,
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
    ],
    ids=["release-version"],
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
    for change in (
        {"node_version": "20.0.0"},
        {"identity": {"repository": REPOSITORY, "commit": "0" * 40}},
        {"layout": "older"},
    ):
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

    with patch.object(source_runtime, "_download", side_effect=download):
        with pytest.raises(RuntimeError, match="does not match its SHA-256"):
            source_runtime._node_binary(TARGET, tmp_path)
    assert not (tmp_path / f"node-v{source_runtime.NODE_VERSION}-{TARGET}").exists()


# Without pi_source: every path behaves as before pi_source existed.


def no_source_build(agent):
    return patch.object(agent, "_source_runtime", side_effect=AssertionError("no pi_source build without pi_source"))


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
        assert not any("/pi-runtime.tar.gz." in path for path in sandbox.files)
        result = client.post("/ng-rollout/pi-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        metadata = result.json()["metadata"]
        assert metadata["pi_version"] == "0.80.2"
        assert not any(key.startswith("pi_source") for key in metadata)
        assert f"/tmp/nemo-gym-pi-node-22.19.0-0.80.2/{CLI}" in sandbox.files[f"{sandbox.directory}/params.sh"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200, closed.text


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
        identity=SOURCE.identity(),
        description=SOURCE.describe(),
        target=TARGET,
        package_version="1.3.0",
    )


def source_sandbox(
    agent, sandbox, built, *, target=TARGET, present=False, reported="1.3.0", commit=COMMIT, release=False
):
    """Answer the source runtime's probe, presence test and check as a sandbox with that runtime would."""
    agent.config.pi_version = None
    agent.config.pi_source = None if release else SOURCE
    agent.config.pi_version = "1.3.0" if release else None
    agent.config.pi_release_upload = release
    execute = sandbox.exec.side_effect
    runtime = f"/tmp/nemo-gym-pi-source-{built.key}"

    async def answer(command, **kwargs):
        if "GNU_LIBC_VERSION" in command:
            return SimpleNamespace(return_code=0 if target else 1, error_type=None, stdout=f"{target}\n", stderr="")
        if f"test -f {runtime}/{SOURCE_RECORD}" in command:
            return SimpleNamespace(return_code=0 if present else 1, error_type=None, stdout="", stderr="")
        if "--version" in command:
            record = json.dumps(built.identity if release else {"repository": REPOSITORY, "commit": commit})
            return SimpleNamespace(return_code=0, error_type=None, stdout=f"{reported}\n{record}\n", stderr="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = answer

    async def build(target_name):
        assert target_name == target
        return built

    return runtime, patch.object(agent, "_source_runtime", side_effect=build)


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
        assert sandbox.files[f"{directory}/pi-runtime.tar.gz.0.part"] == "runtime archive"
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
    assert not any("/pi-runtime.tar.gz." in path for path in sandbox.files)
    assert not any(".partial" in call.args[0] for call in sandbox.exec.await_args_list)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (
            {"commit": "0" * 40},
            f"does not run Pi built from {REPOSITORY} at {COMMIT}",
        ),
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

    def build(source, target, cache_dir, *, build):
        calls.append((source, target, cache_dir, build))
        release.wait(5)
        if len(calls) == 1:
            raise RuntimeError("repository unreachable")
        return "built"

    with patch("responses_api_agents.pi_agent.app.build_source_runtime", side_effect=build):
        first = [asyncio.create_task(agent._source_runtime(TARGET)) for _ in range(3)]
        await asyncio.sleep(0.05)
        release.set()
        results = await asyncio.gather(*first, return_exceptions=True)
        assert [str(result) for result in results] == ["repository unreachable"] * 3
        assert await agent._source_runtime(TARGET) == "built"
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
    assert not any("/pi-runtime.tar.gz." in path for path in sandbox.files)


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
    assert any("/pi-runtime.tar.gz." in path for path in sandbox.files)


async def test_host_path_refuses_pi_source(setup):
    agent, _ = setup
    agent.config.pi_version = None
    agent.config.pi_source = SOURCE
    with pytest.raises(HTTPException) as refused:
        await agent._run_pi("task", None)
    assert refused.value.status_code == 422


@pytest.mark.parametrize(
    "damage",
    ["array", "null", "missing-version", "null-version", "empty-version", "invalid-json"],
    ids=["array", "null", "missing-version", "null-version", "empty-version", "invalid-json"],
)
def test_manifest_damage_is_a_cache_miss(tmp_path, damage):
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        built = build_source_runtime(SOURCE, TARGET, tmp_path)
    manifest = built.archive.with_name(MANIFEST)
    record = json.loads(manifest.read_text())
    values = {
        "array": [],
        "null": None,
        "missing-version": {key: value for key, value in record.items() if key != "package_version"},
        "null-version": record | {"package_version": None},
        "empty-version": record | {"package_version": " "},
    }
    manifest.write_text("{" if damage == "invalid-json" else json.dumps(values[damage]))
    assert source_runtime.find_source_runtime(SOURCE, TARGET, tmp_path) is None
    with pytest.raises(source_runtime.MissingSourceRuntime):
        build_source_runtime(SOURCE, TARGET, tmp_path, build=False)
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        assert build_source_runtime(SOURCE, TARGET, tmp_path).package_version == "1.3.0"


def test_build_timeout_kills_descendants(tmp_path):
    from time import monotonic

    command = [
        sys.executable,
        "-c",
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); time.sleep(30)",
    ]
    started = monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        source_runtime._run(command, cwd=tmp_path, timeout_s=0.2)
    assert monotonic() - started < 5


def test_download_streams_with_a_timeout(tmp_path):
    import io

    destination = tmp_path / "download"
    with patch.object(source_runtime.urllib.request, "urlopen", return_value=io.BytesIO(b"payload")) as opened:
        source_runtime._download("https://nodejs.org/example", destination)
    opened.assert_called_once_with("https://nodejs.org/example", timeout=120)
    assert destination.read_bytes() == b"payload"


@pytest.mark.parametrize("failure", ["none", "upload", "unpack", "transport", "empty"], ids=str)
async def test_source_upload_is_bounded_and_reports_failures(setup, built, failure):
    agent, sandbox = setup
    runtime, building = source_sandbox(agent, sandbox, built)
    payload = b"" if failure == "empty" else b"x" * (2 * 1024 * 1024 + 1)
    built.archive.write_bytes(payload)
    original_upload = sandbox.upload
    execute = sandbox.exec.side_effect
    sizes = []

    async def upload(source, destination):
        if ".part" in destination:
            sizes.append(Path(source).stat().st_size)
            if failure == "upload":
                raise OSError("upload failed")
        await original_upload(source, destination)

    async def execute_with_failure(command, **kwargs):
        if "tar -xzf" in command and failure in {"unpack", "transport"}:
            return SimpleNamespace(
                return_code=1 if failure == "unpack" else None,
                error_type="timeout" if failure == "transport" else None,
                stdout=None,
                stderr="unpack failed",
            )
        return await execute(command, **kwargs)

    sandbox.upload = upload
    sandbox.exec.side_effect = execute_with_failure
    with building:
        if failure == "none":
            assert await agent._install_source_runtime(sandbox, "/tmp/pi", "/app") == runtime
        else:
            expected = {"upload": OSError, "empty": ValueError}.get(failure, RuntimeError)
            with pytest.raises(expected):
                await agent._install_source_runtime(sandbox, "/tmp/pi", "/app")
    assert all(size <= 1024 * 1024 for size in sizes)
    if failure == "none":
        assert sizes == [1024 * 1024, 1024 * 1024, 1]
        uploaded = [value for name, value in sandbox.files.items() if ".part" in name]
        assert "".join(uploaded).encode() == payload
        commands = [call.args[0] for call in sandbox.exec.await_args_list]
        assert any("cat /tmp/pi/pi-runtime.tar.gz.0.part" in command for command in commands)


def test_node_download_extracts_and_reuses_verified_archive(tmp_path, monkeypatch):
    distribution = tmp_path / "distribution"
    distribution.mkdir()
    name = f"node-v{source_runtime.NODE_VERSION}-{TARGET}"
    node = tmp_path / name / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_bytes(b"node executable")
    archive = distribution / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        output.add(node.parents[1], arcname=name)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (distribution / "SHASUMS256.txt").write_text(f"{digest}  {archive.name}\n")
    monkeypatch.setitem(source_runtime.TARGETS, TARGET, ("x64", "glibc", distribution.as_uri()))
    cache = tmp_path / "cache"
    installed = source_runtime._node_binary(TARGET, cache)
    assert installed.read_bytes() == b"node executable"
    archive.unlink()
    assert source_runtime._node_binary(TARGET, cache) == installed
    assert not list(cache.glob("*.download"))


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        pytest.param("Linux", "x86_64", "linux-x64", id="linux-x64"),
        pytest.param("Linux", "aarch64", "linux-arm64", id="linux-arm64"),
        pytest.param("Darwin", "arm64", None, id="unsupported-os"),
        pytest.param("Linux", "riscv64", None, id="unsupported-cpu"),
    ],
)
def test_host_target(system, machine, expected):
    with (
        patch.object(source_runtime.platform, "system", return_value=system),
        patch.object(source_runtime.platform, "machine", return_value=machine),
    ):
        if expected is None:
            with pytest.raises(RuntimeError, match="Building Pi from source"):
                source_runtime._host_target()
        else:
            assert source_runtime._host_target() == expected


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("git", "node", "npm")), reason="requires git, Node and npm"
)
def test_build_installs_packages_from_the_pinned_checkout(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    write_package(repository, "packages/coding-agent", source_runtime.CLI_PACKAGE, **{"@fixture/core": "1.3.0"})
    write_package(repository, "packages/core", "@fixture/core")
    (repository / "package.json").write_text(
        json.dumps({"private": True, "workspaces": ["packages/*"], "scripts": {"build": "node build.cjs"}})
    )
    (repository / "build.cjs").write_text(
        "const fs = require('fs'); fs.mkdirSync('packages/coding-agent/dist'); "
        "fs.writeFileSync('packages/coding-agent/dist/cli.js', \"console.log('1.3.0')\");"
    )
    monkeypatch.setenv("npm_config_cache", str(tmp_path / "npm-cache"))
    monkeypatch.setenv("npm_config_offline", "true")
    source_runtime._run([shutil.which("npm"), "install", "--package-lock-only", "--ignore-scripts"], cwd=repository)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "fixture"]):
        source_runtime._run([*git, *args], cwd=repository)
    commit = source_runtime._run(["git", "rev-parse", "HEAD"], cwd=repository).strip()
    toolchain = tmp_path / "node"
    (toolchain / "bin").mkdir(parents=True)
    node = toolchain / "bin" / "node"
    node.symlink_to(Path(shutil.which("node")).resolve())
    npm = toolchain / "lib" / "node_modules" / "npm"
    npm.parent.mkdir(parents=True)
    npm.symlink_to(Path(shutil.which("npm")).resolve().parents[1])
    source = PiSource(repository=str(repository), commit=commit)
    with patch.object(source_runtime, "_node_binary", return_value=node):
        built = build_source_runtime(source, TARGET, tmp_path / "cache")
    assert built.package_version == "1.3.0"
    with tarfile.open(built.archive) as archive:
        record = json.loads(archive.extractfile(SOURCE_RECORD).read())
        assert record["commit"] == commit
        assert b"1.3.0" in archive.extractfile(CLI).read()
        assert "pi/node_modules/@fixture/core/package.json" in archive.getnames()


def test_batch_build_reuses_finished_cache(tmp_path):
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        built = source_runtime.build_source_runtimes(SOURCE, [TARGET], tmp_path)
    with patch.object(source_runtime, "install_lock", side_effect=AssertionError("cache reads need no lock")):
        assert source_runtime.build_source_runtimes(SOURCE, [TARGET], tmp_path) == built


def test_build_refuses_to_return_an_unstored_runtime(tmp_path):
    with (
        patch.object(source_runtime, "_build", side_effect=fake_build([])),
        patch.object(source_runtime, "_store"),
        pytest.raises(RuntimeError, match="were not stored"),
    ):
        source_runtime.build_source_runtimes(SOURCE, [TARGET], tmp_path)


def test_checkout_refuses_a_different_head(tmp_path, repository):
    path, commit = repository
    execute = source_runtime._run

    def change_head(command, **kwargs):
        if command == ["git", "rev-parse", "HEAD"]:
            execute(["git", "fetch", "-q", path, "HEAD"], **kwargs)
            execute(["git", "checkout", "-q", "FETCH_HEAD"], **kwargs)
        return execute(command, **kwargs)

    with (
        patch.object(source_runtime, "_run", side_effect=change_head),
        pytest.raises(RuntimeError, match="not the requested"),
    ):
        source_runtime._checkout(PiSource(repository=path, commit=commit), tmp_path / "checkout")


def test_cli_package_dependencies_are_deduplicated(tmp_path):
    write_package(tmp_path, "packages/cli", source_runtime.CLI_PACKAGE, **{"@fixture/core": "1.3.0"})
    write_package(tmp_path, "packages/core", "@fixture/core", **{source_runtime.CLI_PACKAGE: "1.3.0"})
    assert source_runtime._cli_packages(tmp_path) == {
        source_runtime.CLI_PACKAGE: "packages/cli",
        "@fixture/core": "packages/core",
    }


def test_cli_rejects_an_unpinned_commit(tmp_path, capsys):
    with pytest.raises(SystemExit) as exited:
        source_runtime.main(
            ["--repository", REPOSITORY, "--commit", "main", "--target", TARGET, "--cache-dir", str(tmp_path)]
        )
    assert exited.value.code == 2
    assert "commit" in capsys.readouterr().err


async def test_source_upload_limits_concurrent_parts(setup, built):
    from responses_api_agents.pi_agent import app

    agent, sandbox = setup
    _, building = source_sandbox(agent, sandbox, built)
    entered, release = asyncio.Event(), asyncio.Event()
    active = peak = 0

    async def upload(source, destination):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 4:
            entered.set()
        try:
            await release.wait()
        finally:
            active -= 1

    sandbox.upload = upload
    with building, patch.object(app, "_SOURCE_UPLOAD_SLOTS", asyncio.Semaphore(4)):
        async with asyncio.TaskGroup() as group:
            for index in range(8):
                group.create_task(agent._install_source_runtime(sandbox, f"/tmp/pi-{index}", "/app"))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
            finally:
                release.set()
    assert peak == 4


@pytest.mark.parametrize(
    "field,value", [("cache_dir", "/shared/pi"), ("build", False)], ids=["cache-directory", "build-disabled"]
)
def test_source_cache_aliases_warn_and_preserve_values(field, value):
    with pytest.warns(DeprecationWarning, match=f"pi_source_{field} is deprecated"):
        parsed = config(**{f"pi_source_{field}": value})
    assert getattr(parsed, f"pi_runtime_{field}") == value


def test_source_and_release_upload_are_exclusive():
    with pytest.raises(ValidationError, match="pi_release_upload"):
        config(pi_release_upload=True)


def test_release_cli_prebuild_and_read_only_cache(tmp_path, capsys):
    spec = PiPackage(version="1.3.0")
    args = ["--release", spec.version, "--target", TARGET, "--cache-dir", str(tmp_path)]
    assert source_runtime.main([*args, "--validate-only"]) == 1
    assert capsys.readouterr().out.splitlines() == [f"{TARGET} {runtime_key(spec, TARGET)} missing"]
    calls = []
    with patch.object(source_runtime, "_build", side_effect=fake_build(calls)):
        assert source_runtime.main(args) == 0
    assert calls == [("1.3.0", [TARGET])]
    assert capsys.readouterr().out.splitlines() == [f"{TARGET} {runtime_key(spec, TARGET)} ok"]
    with patch.object(source_runtime, "_build", side_effect=AssertionError("must use prebuild")):
        built = build_source_runtime(spec, TARGET, tmp_path, build=False)
        assert source_runtime.main([*args, "--validate-only"]) == 0
    assert built.identity == spec.identity()
    manifest = json.loads(built.archive.with_name(MANIFEST).read_text())
    assert manifest["layout"] == "pi-host-runtime-v2"
    assert manifest["identity"] == spec.identity()
    with tarfile.open(built.archive) as archive:
        assert json.loads(archive.extractfile(SOURCE_RECORD).read())["version"] == "1.3.0"


async def test_release_read_only_cache_is_used(setup, tmp_path):
    agent, _ = setup
    spec = PiPackage(version="1.3.0")
    agent.config.pi_source = None
    agent.config.pi_version = spec.version
    agent.config.pi_release_upload = True
    agent.config.pi_runtime_cache_dir = str(tmp_path)
    agent.config.pi_runtime_build = False
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        expected = build_source_runtime(spec, TARGET, tmp_path)
    with patch.object(source_runtime, "_build", side_effect=AssertionError("must use prebuild")):
        assert await agent._source_runtime(TARGET) == expected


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


def test_release_session_uploads_prebuilt_runtime(setup, built):
    spec = PiPackage(version="1.3.0")
    built = replace(built, identity=spec.identity(), description=spec.describe())
    agent, sandbox = setup
    runtime, building = source_sandbox(agent, sandbox, built, release=True)
    with building, TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        state = agent._session_records[created.json()["agent_session_id"]].state
        assert state.runtime == runtime
        assert any("/pi-runtime.tar.gz." in path for path in sandbox.files)
        assert not any(path.endswith("/install_pi_runtime.sh") for path in sandbox.files)
        result = client.post("/ng-rollout/pi-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        assert result.json()["metadata"]["pi_version"] == spec.version
        assert "pi_source_commit" not in result.json()["metadata"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200, closed.text


@pytest.mark.parametrize(
    "version", [None, "latest", "v1.3.0"], ids=["missing-version", "floating-version", "tag-version"]
)
def test_release_upload_requires_an_exact_version(version):
    with pytest.raises(ValidationError):
        config(pi_source=None, pi_version=version, pi_release_upload=True)
