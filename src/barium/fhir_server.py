# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Deletion on a real FHIR server, checked from the person's side.

The connected app's copy of each person (wearable days with that copy's tint) is written to a HAPI FHIR JPA server in
Docker with client-assigned ids. Every resource is then deleted, as an app would on an erasure request. The device
probes what any client of that server can still read: the resource itself, its version history and the server-wide
history. Whatever comes back is scored like any other output. Evidence for the app's copy means that the deleted copy
is still readable, and names it.

The run is repeated with expunge enabled and an `$expunge` of deleted resources after the deletes.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass

import httpx

from .fhir import Person

HTTP = httpx.Client(timeout=120)  # one connection, reused for every request

IMAGE = "hapiproject/hapi@sha256:08afec00897a5813b165ff2e8b03ca075986493518bd7a279b9f7c0b89de152f"


@dataclass
class Server:
    name: str
    port: int
    expunge: bool

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}/fhir"

    def start(self, timeout: int = 300) -> None:
        env = ["-e", "hapi.fhir.allow_multiple_delete=true", "-e", "hapi.fhir.client_id_strategy=ANY"]
        if self.expunge:
            env += ["-e", "hapi.fhir.expunge_enabled=true", "-e", "hapi.fhir.delete_expunge_enabled=true"]
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, check=False)
        subprocess.run(["docker", "run", "-d", "--name", self.name, "-p", f"{self.port}:8080", *env, IMAGE],
                       capture_output=True, check=True)
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if HTTP.get(self.base + "/metadata", timeout=5).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(3)
        raise TimeoutError("HAPI FHIR did not start")

    def stop(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, check=False)

    def version(self) -> str:
        meta = HTTP.get(self.base + "/metadata", timeout=30).json()
        return f"{meta.get('software', {}).get('name', '')} {meta.get('software', {}).get('version', '')}"


def _strip_refs(resource: dict) -> dict:
    """Synthea's conditional references to practitioners and places point at nothing on this server."""
    out = json.loads(json.dumps(resource))
    out.pop("meta", None)
    for key in ("participant", "location", "serviceProvider", "performer", "requester", "recorder", "asserter",
                "author", "custodian", "insurance", "careTeam", "reasonReference", "basedOn", "partOf",
                "medicationReference", "hospitalization", "reaction", "manufacturer"):
        out.pop(key, None)
    if out["resourceType"] == "DocumentReference":
        out.get("context", {}).pop("related", None)
        out.get("context", {}).pop("period", None)
        out.pop("author", None)
    if out["resourceType"] == "DiagnosticReport":
        out.pop("performer", None)
    return out


def _references(node) -> list[str]:
    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "reference" and isinstance(v, str):
                found.append(v)
            else:
                found.extend(_references(v))
    elif isinstance(node, list):
        for v in node:
            found.extend(_references(v))
    return found


def _to_local(node, ids: set[str]):
    """Rewrites `urn:uuid:<id>` references to `Type/<id>` and drops references to resources not written."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "reference" and isinstance(v, str) and v.startswith("urn:uuid:"):
                rid = v[len("urn:uuid:"):]
                if rid not in ids:
                    return None
                out[k] = ids_type[rid] + "/" + rid
            else:
                new = _to_local(v, ids)
                if new is not None or not isinstance(v, dict):
                    out[k] = new
        return out
    if isinstance(node, list):
        return [x for x in (_to_local(v, ids) for v in node) if x is not None]
    return node


ids_type: dict[str, str] = {}


def bundle_for(copy: Person) -> list[dict]:
    """The copy as a list of resources ready for a transaction with client-assigned ids."""
    resources = [copy.patient] + [r for u in copy.units for r in u.resources()] + copy.daily
    ids = {r["id"] for r in resources}
    for r in resources:
        ids_type[r["id"]] = r["resourceType"]
    return [_to_local(_strip_refs(r), ids) for r in resources]


def write(server: Server, resources: list[dict]) -> int:
    entries = [{"resource": r, "request": {"method": "PUT", "url": f"{r['resourceType']}/{r['id']}"}}
               for r in resources]
    written = 0
    for i in range(0, len(entries), 200):
        chunk = {"resourceType": "Bundle", "type": "transaction", "entry": entries[i: i + 200]}
        r = HTTP.post(server.base, json=chunk, timeout=300)
        r.raise_for_status()
        written += len(chunk["entry"])
    return written


def delete_all(server: Server, resources: list[dict]) -> int:
    """Deletes every resource of the copy, children first, then the patient."""
    deleted = 0
    for r in reversed(resources):
        resp = HTTP.delete(f"{server.base}/{r['resourceType']}/{r['id']}", timeout=60)
        if resp.status_code in (200, 204):
            deleted += 1
    if server.expunge:
        params = {"resourceType": "Parameters", "parameter": [
            {"name": "expungeDeletedResources", "valueBoolean": True},
            {"name": "expungePreviousVersions", "valueBoolean": True},
            {"name": "limit", "valueInteger": 100000}]}
        HTTP.post(server.base + "/$expunge", json=params, timeout=600).raise_for_status()
    return deleted


def probe(server: Server, resources: list[dict]) -> dict:
    """What any client of the server can still read after the deletes."""
    readable, history, gone = [], [], 0
    for r in resources:
        url = f"{server.base}/{r['resourceType']}/{r['id']}"
        resp = HTTP.get(url, timeout=60)
        if resp.status_code == 200:
            readable.append(resp.json())
        elif resp.status_code == 410:
            gone += 1
        h = HTTP.get(url + "/_history", timeout=60)
        if h.status_code == 200:
            for e in h.json().get("entry", []):
                if "resource" in e:
                    history.append(e["resource"])
    system = []
    url = server.base + "/_history?_count=500"
    while url:
        resp = HTTP.get(url, timeout=120)
        if resp.status_code != 200:
            break
        page = resp.json()
        system.extend(e["resource"] for e in page.get("entry", []) if "resource" in e)
        url = next((link["url"] for link in page.get("link", []) if link.get("relation") == "next"), None)
    return {"readable": readable, "history": history, "system_history": system, "gone": gone}
