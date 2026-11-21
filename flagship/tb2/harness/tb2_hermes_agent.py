"""wb_hermes_agent.py (92b): thin subclass of Harbor 0.25.0's `hermes` installed agent (--agent-import-path wb_hermes_agent:WbHermes).
Differences from the stock adapter:
1. (92) HERMES_HOME is exported BEFORE the installer runs; the version probe is `hermes --version`.
2. (92b) run() prepends ONE fixed time-budget paragraph to the task instruction. Same text for every trial; only the two numbers come from the item
   (production: 120 min wall, stub compile.sh + preflight inside the first 20 min). It is a regime difference from the hosted board runs and is printed on the card.
3. (92b) config.yaml carries `auxiliary.vision.timeout: 300` and `auxiliary.stream_only_base_urls: [<docker bridge>]` so a vision call to the local endpoint is
   streamed (bytes keep flowing while a thinking model reasons) and has a long client timeout. The 92 trials saw vision_analyze fail at ~30 s with "Connection error".
4. test knobs (empty in production): WB_VPROOF=1 runs ONE vision_analyze through a Hermes one-shot session before the task (same HERMES_HOME) and leaves its output in /logs/agent/vproof.txt (used by the smokes item); WB_NETPROBE=1 times non-streamed/streamed requests of 20/45/100 s through the same bridge path (CPU mock experiments only).
Everything else (custom_providers entry, `hermes chat -q`, approvals off, session export, ATIF trajectory) is the stock code."""
import os
import shlex
from pathlib import Path

import yaml
from harbor.agents.installed.hermes import Hermes

INSTALLER = "https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh"
BRIDGE = "172.17.0.1"
VISION_TIMEOUT = 300

BUDGET = (
    "TIME BUDGET (read this first). You have {wall} minutes of wall-clock time for this whole task. When it runs out the session is cut and whatever is in /app/repo is scored. "
    "Run `date` now and note the start time. In your first {stub} minutes write a minimal working /app/repo/compile.sh plus a tiny server that answers GET /healthz "
    "with {{\"status\":\"ok\"}}, and run `websitebench-candidate-preflight /app/repo` until it passes. Only after that explore the reference page by page and improve the clone. "
    "Keep the repo passing the preflight at all times: a repo without a working compile.sh scores zero."
)


def budget_text() -> str:
    return BUDGET.format(wall=os.environ.get("WB_WALL_MIN", "120"), stub=os.environ.get("WB_STUB_MIN", "20"))


class Tb2Hermes(Hermes):   # 9b0: stock Harbor hermes; only the version probe is changed
    @staticmethod
    def name() -> str:
        return "hermes"

    def get_version_command(self) -> str | None:
        return 'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}"; export PATH="$HOME/.local/bin:$PATH"; hermes --version'

    @staticmethod
    def _build_config_yaml(model, max_turns=None, *, connection=None):
        base = Hermes._build_config_yaml(model, max_turns, connection=connection)
        cfg = yaml.safe_load(base)
        cfg["auxiliary"] = {"vision": {"timeout": VISION_TIMEOUT}, "stream_only_base_urls": [BRIDGE]}
        return yaml.dump(cfg, default_flow_style=False)

    async def install(self, environment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "git", "ripgrep", "xz"))
        branch_flag = f" --branch {self._version}" if self._version else ""
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" && '
                'mkdir -p "$HERMES_HOME" /logs/agent && '
                f"curl -fsSL {INSTALLER} -o /tmp/hermes-install.sh && "
                f"bash /tmp/hermes-install.sh --skip-setup{branch_flag} > /logs/agent/install.log 2>&1 && "
                'export PATH="$HOME/.local/bin:$PATH" && '
                'mkdir -p "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories" && '
                "hermes --version"
            ),
        )

    async def _vision_proof(self, environment, tag="vproof", stock=False) -> None:
        """ONE vision_analyze call through a Hermes one-shot session, the same aux client / config / bridge / proxy path as the counted run.
        tag vproof = the 92b config (read by the smokes judge); stock=True (tag vproof0) = Harbor's stock config without the auxiliary block (CPU A/B rehearsal only)."""
        provider, model = self._parse_model_name(self.model_name)
        access = self.model_connection
        home = "/tmp/hermes"      # the same HERMES_HOME as the counted run: its state.db is the one Harbor collects (tool rows carry tool_name = vision_analyze)
        env = {**access.env, "HERMES_HOME": home, "TERMINAL_ENV": "local"}
        builder = Hermes._build_config_yaml if stock else self._build_config_yaml
        config_yaml = builder(model, 30, connection=access if self._model_api_format is not None else None)
        flag = "custom:runtime" if (self._model_api_format is not None and access.execution_base_url is not None) else "openrouter"
        await self.exec_as_agent(environment, command=f"mkdir -p {home} /tmp/wb92b /logs/agent && cat > {home}/config.yaml << 'EOF'\n" + config_yaml + "EOF", env=env, timeout_sec=20)
        await environment.upload_file(Path(os.environ["WB_VPROOF_IMG"]), "/tmp/wb92b/vision-proof.png")
        env["HERMES_INSTRUCTION"] = (
            "Call the vision_analyze tool exactly once, with image_url /tmp/wb92b/vision-proof.png and the question "
            "'Read the large text in the image exactly, and name the colour of the rectangle.' Then reply with the tool's answer and nothing else."
        )
        cmd = ('export PATH="$HOME/.local/bin:$PATH" && hermes --yolo chat -q "$HERMES_INSTRUCTION" -Q '
               f"--model {shlex.quote(model)} --provider {shlex.quote(flag)} 2>&1 | stdbuf -oL tee /logs/agent/{tag}.txt")
        try:
            await self.exec_as_agent(environment, command=cmd, env=env, timeout_sec=int(os.environ.get("WB_VPROOF_TIMEOUT", "420")))
        except Exception as e:  # the judge reads whatever was exported; a failed proof is a result, not a crash
            await self.exec_as_agent(environment, command=f"echo {shlex.quote('vproof exec error: ' + str(e)[:300])} >> /logs/agent/{tag}.txt", timeout_sec=10)
        finally:
            try:
                await self.exec_as_agent(
                    environment,
                    command=('export PATH="$HOME/.local/bin:$PATH" && (hermes sessions export /logs/agent/%s-session.jsonl --source oneshot 2>/dev/null; '
                             '[ -s /logs/agent/%s-session.jsonl ] || hermes sessions export /logs/agent/%s-session.jsonl --source cli 2>/dev/null) || true' % (tag, tag, tag)),
                    env={"HERMES_HOME": home}, timeout_sec=60)
            except Exception:
                pass

    async def _net_probe(self, environment) -> None:
        """CPU mock experiment: does the container -> bridge -> proxy path cut a silent non-streamed request at ~30 s? (mock upstream honours `mock_delay`)"""
        url = f"http://{BRIDGE}:{os.environ.get('WB_NETPROBE_PORT', '8303')}/v1/chat/completions"
        lines = []
        for d in (20, 45, 100):
            for stream in ("false", "true"):
                body = '{"model":"x","stream":%s,"mock_delay":%d,"messages":[{"role":"user","content":"netprobe"}]}' % (stream, d)
                lines.append(f"curl -s -m 200 -o /dev/null -w 'delay={d}s stream={stream} http=%{{http_code}} time=%{{time_total}}s rc_note=%{{exitcode}}\\n' -H 'Content-Type: application/json' -d '{body}' {url} || echo 'delay={d}s stream={stream} curl_failed rc='$?")
        await self.exec_as_agent(environment, command="mkdir -p /logs/agent; (" + "; ".join(lines) + ") 2>&1 | tee /logs/agent/netprobe.txt", timeout_sec=900)

    async def run(self, instruction, environment, context) -> None:
        if os.environ.get("WB_NETPROBE") == "1":
            await self._net_probe(environment)
        if os.environ.get("WB_VPROOF_AB") == "1":      # CPU rehearsal only: the stock config first, same container, same delay
            await self._vision_proof(environment, tag="vproof0", stock=True)
        if os.environ.get("WB_VPROOF") == "1":
            await self._vision_proof(environment)
        await super().run(instruction, environment, context)   # 9b0: stock prompt, no time budget (regime change the TB2 pass does not make)
