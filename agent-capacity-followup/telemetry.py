"""Board telemetry: 1 Hz sampler (nvidia-smi, or the mock's /telemetry), energy integration."""
import json
import subprocess
import threading
import time
import urllib.request


def read_nvidia():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=power.draw,memory.used,memory.total,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi rc={out.returncode}")
    p, mu, mt, util, temp = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    return {"w": float(p), "mem_mib": float(mu), "mem_total_mib": float(mt), "util": float(util), "temp": float(temp)}


def read_mock(base_url):
    with urllib.request.urlopen(base_url.rstrip("/") + "/telemetry", timeout=5) as r:
        d = json.loads(r.read())
    return {"w": float(d["power_w"]), "mem_mib": float(d["mem_mib"]), "mem_total_mib": float(d["mem_total_mib"]),
            "util": float(d.get("util", 0)), "temp": float(d.get("temp", 0))}


class Sampler:
    """Background sampler. Each sample: epoch + reading. Errors are counted, not hidden."""

    def __init__(self, kind, base_url=None, period_s=1.0):
        self.kind, self.base_url, self.period = kind, base_url, period_s
        self.samples, self.errors = [], 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _read(self):
        return read_nvidia() if self.kind == "nvidia" else read_mock(self.base_url)

    def _run(self):
        while not self._stop.is_set():
            try:
                s = self._read()
                s["t"] = time.time()
                self.samples.append(s)
            except Exception:
                self.errors += 1
            self._stop.wait(self.period)

    def start(self):
        self._edge()
        self._th.start()
        return self

    def _edge(self):
        try:
            point = self._read()
            point['t'] = time.time()
            self.samples.append(point)
        except Exception:
            self.errors += 1

    def stop(self):
        self._stop.set()
        self._th.join(timeout=11)
        if self._th.is_alive():
            self.errors += 1
        self._edge()
        return self.samples


def integrate_joules(samples, t0, t1):
    """Trapezoidal integral of watts over [t0, t1]. None when fewer than two samples cover the window."""
    pts = [(s['t'], s['w']) for s in samples]
    if len(pts) < 2 or pts[0][0] > t0 or pts[-1][0] < t1 or t1 <= t0:
        return None
    j = 0.0
    for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
        lo, hi = max(t0, ta), min(t1, tb)
        if tb <= ta:
            return None
        if hi <= lo:
            continue
        if tb - ta > 3.0:
            return None
        j += (wa + (wb-wa)*((lo-ta)+(hi-ta))/(2*(tb-ta))) * (hi-lo)
    return j


def summarise(samples, t0, t1):
    pts = [s for s in samples if t0 <= s["t"] <= t1]
    if not pts:
        return {"n": 0}
    return {"n": len(pts), "mean_w": round(sum(p["w"] for p in pts) / len(pts), 2),
            "peak_mem_mib": max(p["mem_mib"] for p in pts), "mem_total_mib": pts[0]["mem_total_mib"],
            "joules": integrate_joules(samples, t0, t1)}
