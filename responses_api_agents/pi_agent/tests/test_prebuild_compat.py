# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Slurm evaluation's release and source prebuild contracts."""

import json
from unittest.mock import patch

import pytest

from responses_api_agents.pi_agent import source_runtime
from responses_api_agents.pi_agent.tests.test_sandbox import setup  # noqa: F401
from responses_api_agents.pi_agent.tests.test_source_runtime import (
    COMMIT,
    REPOSITORY,
    SOURCE,
    TARGET,
    config,
    fake_build,
)


@pytest.mark.parametrize("release", [False, True], ids=["git-source", "npm-release"])
def test_slurm_prebuild_arguments_name_both_platforms(tmp_path, capsys, release):
    args = ["--release", "1.3.0"] if release else ["--repository", REPOSITORY, "--commit", COMMIT]
    args += ["--target", TARGET, "--target", "linux-x64-musl", "--cache-dir", str(tmp_path)]
    assert source_runtime.main([*args, "--validate-only"]) == 1
    assert len(capsys.readouterr().out.splitlines()) == 2
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        assert source_runtime.main(args) == 0
    capsys.readouterr()
    assert source_runtime.main([*args, "--validate-only"]) == 0
    assert all(line.endswith(" ok") for line in capsys.readouterr().out.splitlines())


@pytest.mark.parametrize("release", [False, True], ids=["git-source", "npm-release"])
async def test_slurm_settings_read_shared_cache_without_building(setup, tmp_path, release):
    agent, _ = setup
    spec = source_runtime.PiRelease(version="1.3.0") if release else SOURCE
    agent.config.pi_source = None if release else SOURCE
    agent.config.pi_release_upload = release
    agent.config.pi_version = "1.3.0" if release else None
    agent.config.pi_runtime_cache_dir = str(tmp_path)
    agent.config.pi_runtime_build = False
    with patch.object(source_runtime, "_build", side_effect=fake_build([])):
        expected = source_runtime.build_source_runtime(spec, TARGET, tmp_path)
    with patch.object(source_runtime, "_build", side_effect=AssertionError("evaluation nodes must not build")):
        assert await agent._source_runtime(TARGET) == expected


def test_release_build_installs_exact_package(tmp_path):
    node = tmp_path / "node" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_text("node")
    work = tmp_path / "work"
    work.mkdir()

    def npm(command, *, cwd, **kwargs):
        if "install" in command:
            (cwd / "package-lock.json").write_text(json.dumps({"packages": {}}))
        return "1.3.0"

    with (
        patch.object(source_runtime, "_node_binary", return_value=node),
        patch.object(source_runtime, "_run", side_effect=npm),
    ):
        assert source_runtime._build(source_runtime.PiRelease(version="1.3.0"), [TARGET], tmp_path, work) == {
            TARGET: "1.3.0"
        }
    package = json.loads((work / f"runtime-{TARGET}" / "pi" / "package.json").read_text())
    assert package["dependencies"] == {source_runtime.CLI_PACKAGE: "1.3.0"}


def test_release_and_source_cannot_be_selected_together():
    with pytest.raises(ValueError, match="set only one"):
        config(pi_release_upload=True)
