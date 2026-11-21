#!/usr/bin/env python3
"""mock_gw.py PORT BIND: agenttest v2's mock_openai.py (scripted OpenAI-compatible server, no model) bound to BIND so a task
container can reach it over the docker bridge. CPU proof of the baked-agent path only; never part of a counted take."""
import runpy, sys
port, bind = sys.argv[1], sys.argv[2]
import http.server
_orig = http.server.ThreadingHTTPServer.__init__
def _init(self, addr, h, *a, **k):
    return _orig(self, (bind, addr[1]), h, *a, **k)
http.server.ThreadingHTTPServer.__init__ = _init
sys.argv = ["mock_openai.py", port]
runpy.run_path("/home/witcheer/agenttest-v2/code/mock_openai.py", run_name="__main__")
