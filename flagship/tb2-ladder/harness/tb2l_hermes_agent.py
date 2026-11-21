"""tb2l_hermes_agent.py (flagship ladder): the 9b0 agent (tb2_hermes_agent.Tb2Hermes: stock Harbor hermes adapter, version-probe fix)
with ONE change: install() uses the Hermes Agent already baked into the per-task image (tb2l/<task>:hermes-v0.22.7, built by
bake/bake.sh with the same installer flags and HERMES_HOME the take-time install uses) instead of installing it at take time.
If the baked agent is missing or reports another version, it falls back to the stock take-time install and writes
/logs/agent/BAKE-MISS, which the ladder's take classifier reads as a harness note (the take is not comparable on minutes).
Prompt, config, tools, run() and session export are the 9b0 code unchanged."""
from tb2_hermes_agent import Tb2Hermes

WANT = "v0.22.7"


class Tb2lHermes(Tb2Hermes):
    async def install(self, environment) -> None:
        probe = await environment.exec(
            command='export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}"; export PATH="$HOME/.local/bin:$PATH"; hermes --version 2>&1 | head -1',
            timeout_sec=60,
        )
        out = (probe.stdout or "") + (probe.stderr or "")
        if probe.return_code == 0 and ("Hermes Agent " + WANT) in out:
            await self.exec_as_agent(
                environment,
                command=('export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" && mkdir -p "$HERMES_HOME/sessions" "$HERMES_HOME/skills" '
                         '"$HERMES_HOME/memories" /logs/agent && cp /opt/hermes-bake-version.txt /logs/agent/baked-version.txt 2>/dev/null; true'),
                timeout_sec=60,
            )
            return
        await self.exec_as_agent(environment, command="mkdir -p /logs/agent && echo " + repr(out[:300]) + " > /logs/agent/BAKE-MISS", timeout_sec=30)
        await super().install(environment)
