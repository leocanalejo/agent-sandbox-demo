"""Creates (once) or updates what the sessions use: the environment, the agent and the uploaded CSVs.

The control plane, run by hand; sessions (managed_agents/agent.py) only read the IDs it saves.
Idempotent: a second run changes nothing unless the config or a CSV changed. An agent change is an update,
which Managed Agents stores as a new version (sessions can pin one); it never creates a second agent.

Usage, from the project root:
    python -m managed_agents.setup
"""
import hashlib
import json

from anthropic import Anthropic
from dotenv import load_dotenv

from managed_agents.config import AGENT, ENVIRONMENT, STATE_FILE, csv_files


def digest(obj) -> str:
    data = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")


def ensure_environment(client: Anthropic, state: dict) -> None:
    if state.get("environment_id"):
        print(f"environment: {state['environment_id']} (kept)")
        return
    env = client.beta.environments.create(**ENVIRONMENT)
    state["environment_id"] = env.id
    print(f"environment: {env.id} (created)")


def ensure_files(client: Anthropic, state: dict) -> None:
    """Uploads each CSV whose content changed (or was never uploaded). Keyed by file name."""
    files = state.setdefault("files", {})
    for path in csv_files():
        sha = digest(path.read_bytes())
        if files.get(path.name, {}).get("sha256") == sha:
            continue
        with path.open("rb") as f:
            meta = client.files.upload(file=(path.name, f, "text/csv"))
        files[path.name] = {"file_id": meta.id, "sha256": sha}
        print(f"uploaded {path.name}: {meta.id}")
    print(f"files: {len(files)} CSVs")


def ensure_agent(client: Anthropic, state: dict) -> None:
    config_sha = digest(AGENT)
    if not state.get("agent_id"):
        agent = client.beta.agents.create(**AGENT)
        print(f"agent: {agent.id} v{agent.version} (created)")
    elif state.get("agent_config_sha256") != config_sha:
        current = client.beta.agents.retrieve(state["agent_id"])
        agent = client.beta.agents.update(state["agent_id"], version=current.version, **AGENT)
        print(f"agent: {agent.id} v{agent.version} (updated from v{current.version})")
    else:
        print(f"agent: {state['agent_id']} v{state['agent_version']} (kept)")
        return
    state.update(agent_id=agent.id, agent_version=agent.version, agent_config_sha256=config_sha)


def main() -> None:
    load_dotenv(".env")
    client = Anthropic()
    state = load_state()
    try:
        ensure_environment(client, state)
        ensure_files(client, state)
        ensure_agent(client, state)
    finally:
        save_state(state)   # keep whatever was created, even if a later step failed
    print(f"saved {STATE_FILE.name}")


if __name__ == "__main__":
    main()
