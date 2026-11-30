# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a sandbox session's Pi runtime comes from: one provider per source, chosen from the configuration.

A provider puts a runtime in the sandbox and says which Pi it is:
    check_session_config()  refuse (HTTP 422) a configuration that cannot seed a sandbox session, before connecting
    prepare(setup)          make the runtime ready in the sandbox and return its directory, which holds `node/` and
                            `pi/` as install_pi_runtime.sh lays them out
    metadata()              what each response records of the Pi it ran
    local_pi_version()      the release the local CLI path installs (refuses with HTTP 422 a source it cannot run there)

    NpmRelease          `pi_version`, installed from npm in the sandbox by install_pi_runtime.sh
    PrebuiltDirectory   `sandbox_runtime_dir`, already in the sandbox; checked to run `pi_version`
    UploadedRelease     `pi_version` with `pi_release_upload`, built on the host (or prebuilt) and uploaded
    SourceBuild         `pi_source`, a repository at a commit, built on the host (or prebuilt) and uploaded
The last two are HostBuilt: their runtime comes from the host's cache (source_runtime.py), so the sandbox needs no
network access for Pi.
"""

import asyncio
import json
import re
import shlex
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from nemo_gym.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.sandbox.api import AsyncSandbox
from responses_api_agents.pi_agent.source_runtime import (
    CLI,
    DEFAULT_CACHE_DIR,
    SOURCE_RECORD,
    TARGET_PROBE,
    TARGETS,
    MissingSourceRuntime,
    PiPackage,
    PiSource,
    RuntimeSpec,
    SourceRuntime,
    build_source_runtime,
    redact,
    runtime_key,
)


INSTALLER = Path(__file__).with_name("install_pi_runtime.sh")
_NODE = "node/bin/node"


@dataclass(frozen=True)
class RuntimeSetup:
    """The session a runtime is prepared for: its sandbox, private directory, task directory and time budget."""

    sandbox: AsyncSandbox
    directory: str
    workdir: str
    timeout: float


def _details(result: Any) -> str:
    return "\n".join(part for part in (result.stderr, result.stdout) if part)[-16000:]


class PiRuntimeProvider(ABC):
    def check_session_config(self) -> None:
        """Refuse a configuration that cannot seed a sandbox session; nothing to refuse by default."""

    @abstractmethod
    async def prepare(self, setup: RuntimeSetup) -> str: ...

    @abstractmethod
    def metadata(self) -> dict[str, str]: ...

    @abstractmethod
    def local_pi_version(self) -> Optional[str]: ...


class ReleaseIdentity:
    """A released Pi, named by its npm version `self.version`, wherever its runtime comes from."""

    version: Optional[str]

    def check_session_config(self) -> None:
        if not self.version or not re.fullmatch(r"\d+\.\d+\.\d+", self.version):
            raise HTTPException(422, "Pi requires an exact pi_version, for example 0.80.2, or a pi_source")

    def metadata(self) -> dict[str, str]:
        return {"pi_version": self.version}

    def local_pi_version(self) -> Optional[str]:
        # None installs the latest release on the local path.
        return self.version


class PiRelease(ReleaseIdentity, PiRuntimeProvider, ABC):
    """A released Pi whose runtime the sandbox gets by itself."""

    def __init__(self, version: Optional[str]):
        self.version = version


class NpmRelease(PiRelease):
    """Installs the release in the sandbox; the sandbox must reach nodejs.org and npm."""

    def runtime_dir(self) -> str:
        return f"/tmp/nemo-gym-pi-node-22.19.0-{self.version}"

    async def prepare(self, setup: RuntimeSetup) -> str:
        # Install only the agent runtime in the existing task sandbox.
        # Resources has already prepared the task repository and its dependencies.
        runtime = self.runtime_dir()
        installer = f"{setup.directory}/{INSTALLER.name}"
        await setup.sandbox.upload(INSTALLER, installer)
        installed = await setup.sandbox.exec(
            f"bash {shlex.quote(installer)} {shlex.quote(runtime)} {shlex.quote(self.version)}",
            cwd=setup.workdir,
            timeout_s=setup.timeout,
        )
        if installed.return_code != 0 or installed.error_type:
            # Background execution puts the installer log in stdout and may
            # leave only a generic "exit status 1" in stderr. Preserve both.
            raise RuntimeError(
                f"Pi sandbox installation failed (exit {installed.return_code}, "
                f"error_type={installed.error_type}): {_details(installed)}"
            )
        return runtime


class PrebuiltDirectory(PiRelease):
    """A release already in the sandbox (`sandbox_runtime_dir`), for sandboxes that cannot download one."""

    def __init__(self, version: Optional[str], directory: str):
        super().__init__(version)
        self.directory = directory

    async def prepare(self, setup: RuntimeSetup) -> str:
        runtime = self.directory
        checked = await setup.sandbox.exec(
            f"{shlex.quote(runtime + '/' + _NODE)} {shlex.quote(runtime + '/' + CLI)} --version",
            cwd=setup.workdir,
            timeout_s=setup.timeout,
        )
        reported = (checked.stdout or "").strip()
        if checked.error_type:
            # A transport failure or timeout may pass on another attempt.
            raise RuntimeError(
                f"Pi could not check the runtime in {runtime} (error_type={checked.error_type}): {_details(checked)}"
            )
        if checked.return_code != 0 or reported != self.version:
            # A missing runtime or another version fails the same way every time: refuse the seed.
            raise AgentSeedRejectedError(
                f"Pi runtime in {runtime} does not run pi_version {self.version} "
                f"(exit {checked.return_code}): {_details(checked)}"
            )
        return runtime


class HostBuilt(PiRuntimeProvider, ABC):
    """A runtime built on the host, or prebuilt into its cache (`pi_runtime_cache_dir`), and uploaded into the sandbox.

    `builds` holds the agent's builds, by runtime, so that its sessions share one.
    """

    def __init__(self, cache_dir: Path, *, build: bool, builds: dict[str, asyncio.Task]):
        self.cache_dir = cache_dir
        self.build = build
        self.builds = builds

    @abstractmethod
    def spec(self) -> RuntimeSpec:
        """What the runtime is built from."""

    async def runtime_for(self, target: str) -> SourceRuntime:
        """The runtime for `target`: built once, then shared by every session."""
        spec = self.spec()
        key = runtime_key(spec, target)
        task = self.builds.get(key)
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):
            # A failed build (say, an unreachable repository) is attempted again by the next session.
            task = asyncio.create_task(
                asyncio.to_thread(build_source_runtime, spec, target, self.cache_dir, build=self.build)
            )
            self.builds[key] = task
        # Cancelling one session's seed must not cancel the build the others wait for.
        return await asyncio.shield(task)

    async def prepare(self, setup: RuntimeSetup) -> str:
        target = await self._sandbox_target(setup)
        try:
            built = await self.runtime_for(target)
        except MissingSourceRuntime as error:
            # Without a build here, every session would fail the same way until the cache holds it.
            raise AgentSeedRejectedError(str(error)) from error
        runtime = f"/tmp/nemo-gym-pi-source-{built.key}"
        await self._upload(setup, built, runtime)
        await self._check(setup, built, runtime, target)
        return runtime

    async def _run(self, setup: RuntimeSetup, command: str, what: str, *, cwd: str) -> Any:
        result = await setup.sandbox.exec(f"bash -c {shlex.quote(command)}", timeout_s=setup.timeout, cwd=cwd)
        if result.error_type:
            # A transport failure or timeout may pass on another attempt.
            raise RuntimeError(f"Pi could not {what} (error_type={result.error_type}): {_details(result)}")
        return result

    async def _sandbox_target(self, setup: RuntimeSetup) -> str:
        probe = await self._run(setup, TARGET_PROBE, "identify the sandbox platform", cwd=setup.workdir)
        target = (probe.stdout or "").strip()
        if probe.return_code != 0 or target not in TARGETS:
            raise AgentSeedRejectedError(
                f"Pi cannot run a pi_source build in this sandbox: {(probe.stderr or probe.stdout or '').strip()}"
            )
        return target

    async def _upload(self, setup: RuntimeSetup, built: SourceRuntime, runtime: str) -> None:
        """Upload and unpack the runtime unless the sandbox already has it."""
        record = f"{runtime}/{SOURCE_RECORD}"
        present = await self._run(setup, f"test -f {shlex.quote(record)}", "look for the Pi runtime", cwd="/")
        if present.return_code == 0:
            return
        archive, partial = f"{setup.directory}/pi-runtime.tar.gz", f"{runtime}.partial"
        await setup.sandbox.upload(built.archive, archive)
        # Unpacked beside its final place, then moved there, so an interrupted unpack is never taken for one.
        unpacked = await self._run(
            setup,
            f"set -e; rm -rf {shlex.quote(partial)}; mkdir -p {shlex.quote(partial)}; "
            f"tar -xzf {shlex.quote(archive)} -C {shlex.quote(partial)}; rm -f {shlex.quote(archive)}; "
            f"rm -rf {shlex.quote(runtime)}; mv {shlex.quote(partial)} {shlex.quote(runtime)}",
            "unpack the Pi runtime",
            cwd="/",
        )
        if unpacked.return_code != 0:
            raise RuntimeError(f"Pi runtime could not be unpacked (exit {unpacked.return_code}): {_details(unpacked)}")

    async def _check(self, setup: RuntimeSetup, built: SourceRuntime, runtime: str, target: str) -> None:
        """Refuse a runtime that does not start, or does not record what it was built from."""
        record = f"{runtime}/{SOURCE_RECORD}"
        checked = await self._run(
            setup,
            f"{shlex.quote(runtime + '/' + _NODE)} {shlex.quote(runtime + '/' + CLI)} --version "
            f"&& cat {shlex.quote(record)}",
            "check the Pi runtime",
            cwd=setup.workdir,
        )
        reported, _, recorded = (checked.stdout or "").strip().partition("\n")
        try:
            record = json.loads(recorded)
        except ValueError:
            record = {}
        identified = isinstance(record, dict) and all(record.get(k) == v for k, v in built.identity.items())
        if checked.return_code != 0 or reported.strip() != built.package_version or not identified:
            # Node that cannot start in this image (say, an Alpine without the C++ library it needs) fails every time.
            # The runtime carries no C++ library: unlike install_pi_runtime.sh it cannot install one offline.
            hint = " (a musl image must provide libstdc++ for Pi's Node)" if target.endswith("-musl") else ""
            raise AgentSeedRejectedError(
                f"Pi runtime in {runtime} does not run Pi built from {built.description}"
                f"{hint} (exit {checked.return_code}): {_details(checked)}"
            )


class SourceBuild(HostBuilt):
    """`pi_source`: a repository at a commit."""

    def __init__(self, source: PiSource, cache_dir: Path, *, build: bool, builds: dict[str, asyncio.Task]):
        super().__init__(cache_dir, build=build, builds=builds)
        self.source = source

    def spec(self) -> RuntimeSpec:
        return self.source

    def metadata(self) -> dict[str, str]:
        # A build from source is named by its commit, never by the version in its package.json.
        return {"pi_source_repository": redact(self.source.repository), "pi_source_commit": self.source.commit}

    def local_pi_version(self) -> Optional[str]:
        # The host would otherwise install and run the npm release, under a commit it did not run.
        raise HTTPException(422, "pi_source runs Pi in sandbox sessions only, not on the Gym server host")


class UploadedRelease(ReleaseIdentity, HostBuilt):
    """`pi_version` with `pi_release_upload`: an npm release, installed on the host rather than in the sandbox."""

    def __init__(self, version: Optional[str], cache_dir: Path, *, build: bool, builds: dict[str, asyncio.Task]):
        super().__init__(cache_dir, build=build, builds=builds)
        self.version = version

    def spec(self) -> RuntimeSpec:
        return PiPackage(version=self.version)


def select_runtime_provider(config: Any, builds: dict[str, asyncio.Task]) -> PiRuntimeProvider:
    """The provider of the configured source; PiAgentConfig allows only one of them."""
    cache = Path(config.pi_runtime_cache_dir) if config.pi_runtime_cache_dir else DEFAULT_CACHE_DIR
    if config.pi_source is not None:
        return SourceBuild(config.pi_source, cache, build=config.pi_runtime_build, builds=builds)
    if config.pi_release_upload:
        return UploadedRelease(config.pi_version, cache, build=config.pi_runtime_build, builds=builds)
    if config.sandbox_runtime_dir:
        return PrebuiltDirectory(config.pi_version, config.sandbox_runtime_dir)
    return NpmRelease(config.pi_version)
