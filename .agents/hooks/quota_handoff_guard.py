#!/usr/bin/env python3
"""Reusable PreInvocation + PostToolUse hook enforcing low-quota handoff & pause.

Portable across any repository (Python 3 stdlib only, transient state kept in
$PLUGIN_DATA or OS temp dir so target repos stay clean).

How it prevents multi-worker swarms from draining quota to 0% before handoff:
1. Shared per-(workspace, reset_window) state tracks active conversations and
   the lowest `[quota]` percentage observed by *any* agent in that workspace.
2. Uses a concurrency-aware threshold:
   - Single-agent conversation: <= 6% remaining (AGY_QUOTA_SINGLE_WARN_PCT)
   - Active swarm (>= 2 recent conversations or swarm metadata): <= 15%
     remaining (AGY_QUOTA_SWARM_WARN_PCT), leaving ample headroom for concurrent
     in-flight turns plus the `gemini-4-hydrogen-xhigh` handoff agent.
3. On trigger:
   - Non-handoff swarm workers are IMMEDIATELY hard-stopped (`terminationBehavior:
     "terminate"`, ZERO LLM tokens burned!). At most ONE single worker across the
     entire workspace gets one brief turn to post `@coordinator [quota-pause]` ONLY
     if the coordinator has not already seen the low-quota trigger (so a sleeping
     coordinator wakes up without 4+ workers burning 10–13% quota posting status).
   - The coordinator is instructed to immediately spawn/ping a
     `gemini-4-hydrogen-xhigh` handoff worker (`[QUOTA_HANDOFF_AGENT]`, exempt from
     the guard) to write `documentations/gemini/YYYY-MM-DD_HH-MM-SS_<topic>-handoff.md`.
   - Once the fresh handoff file exists on disk, the coordinator gets one final
     reply turn to report the handoff path to the user, and any further
     invocation in that quota window hard-terminates cleanly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

QUOTA_RE = re.compile(
    r"\[quota\]\s+model\s+(\S+)\s+is\s+low\s+on\s+quota\s+\((\d+)%\s+remaining,\s+resets\s+at\s+([0-9T:\-]+Z)\)"
)
HANDOFF_MARKER = "[QUOTA_HANDOFF_AGENT]"
TAIL_BYTES = 131072
HEAD_BYTES = 16384
ACTIVE_CONV_WINDOW_SECS = 900.0
DEFAULT_SINGLE_WARN_PCT = 6
DEFAULT_SWARM_WARN_PCT = 15
DEFAULT_HARD_STOP_PCT = 2


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_iso_utc(ts: str) -> datetime | None:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _read_transcript_info(transcript_path: Path) -> dict[str, Any]:
    """Extract handoff marker, role hints, and latest [quota] match."""
    info: dict[str, Any] = {
        "is_handoff_agent": False,
        "is_coordinator_hint": False,
        "is_worker_hint": False,
        "latest_quota": None,
    }
    if not transcript_path.is_file():
        return info

    # Coordinator's conversation brain directory owns `.system_generated/swarm/`.
    try:
        sys_gen = transcript_path.parent.parent
        if (sys_gen / "swarm").is_dir():
            info["is_coordinator_hint"] = True
    except Exception:
        pass

    size = transcript_path.stat().st_size
    with transcript_path.open("rb") as f:
        head_text = f.read(min(size, HEAD_BYTES)).decode("utf-8", errors="replace")
        if HANDOFF_MARKER in head_text:
            info["is_handoff_agent"] = True
        if '"name":"swarm_wait"' in head_text or "Swarm Worker" in head_text or "on the swarm message board" in head_text:
            info["is_worker_hint"] = True
        if '"name":"swarm"' in head_text and '"action":"add"' in head_text:
            info["is_coordinator_hint"] = True

        if size > TAIL_BYTES:
            f.seek(size - TAIL_BYTES)
        else:
            f.seek(0)
        tail_text = f.read().decode("utf-8", errors="replace")

    if HANDOFF_MARKER in tail_text:
        info["is_handoff_agent"] = True
    if '"name":"swarm"' in tail_text and '"action":"add"' in tail_text:
        info["is_coordinator_hint"] = True

    latest: tuple[str, int, str] | None = None
    for line in tail_text.splitlines():
        candidate = line
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                content = obj.get("content")
                if isinstance(content, str):
                    candidate = content
            except Exception:
                pass
        for match in QUOTA_RE.finditer(candidate):
            latest = (match.group(1), int(match.group(2)), match.group(3))

    info["latest_quota"] = latest
    return info


def _find_repo_root(payload: dict[str, Any]) -> Path:
    ws = payload.get("workspacePaths")
    if isinstance(ws, list) and ws and isinstance(ws[0], str):
        p = Path(ws[0])
        if p.exists():
            return p.resolve()
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd:
        p = Path(cwd)
        if p.exists():
            return p.resolve()
    return Path.cwd().resolve()


def _default_state_path(repo_root: Path) -> Path:
    override = os.environ.get("AGY_QUOTA_STATE_FILE")
    if override:
        return Path(override)
    base = Path(os.environ.get("PLUGIN_DATA") or tempfile.gettempdir())
    digest = hashlib.sha256(str(repo_root).lower().encode("utf-8")).hexdigest()[:12]
    return base / f"agy_quota_handoff_state_{digest}.json"


def _load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_name(f"{state_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, state_path)
    except Exception:
        pass


def _find_recent_handoff(handoff_dir: Path, since_epoch: float) -> Path | None:
    if not handoff_dir.is_dir():
        return None
    newest_path: Path | None = None
    newest_mtime = since_epoch - 5.0
    for entry in handoff_dir.glob("*.md"):
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if mtime >= newest_mtime:
            newest_mtime = mtime
            newest_path = entry
    return newest_path


def _pick_active_window(
    windows: dict[str, Any], now_utc: datetime
) -> tuple[str, dict[str, Any]] | tuple[None, None]:
    active: list[tuple[str, dict[str, Any]]] = []
    for reset_iso, entry in list(windows.items()):
        if not isinstance(entry, dict):
            continue
        reset_dt = _parse_iso_utc(reset_iso)
        if reset_dt is None or now_utc >= reset_dt:
            windows.pop(reset_iso, None)
            continue
        active.append((reset_iso, entry))
    if not active:
        return None, None
    active.sort(key=lambda item: float(item[1].get("updated_at", 0.0)), reverse=True)
    return active[0]


def evaluate_hook(
    payload: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    event_name = str(payload.get("hookEventName") or "PreInvocation")
    model_name = str(payload.get("modelName") or "")
    if "hydrogen" in model_name.lower():
        return {}

    repo_root = _find_repo_root(payload)
    resolved_state_path = state_path or _default_state_path(repo_root)
    now = now_utc or datetime.now(timezone.utc)
    now_epoch = time.time()
    conv_id = str(payload.get("conversationId") or "default")

    transcript_raw = payload.get("transcriptPath")
    tinfo: dict[str, Any] = {
        "is_handoff_agent": False,
        "is_coordinator_hint": False,
        "is_worker_hint": False,
        "latest_quota": None,
    }
    if isinstance(transcript_raw, str) and transcript_raw:
        tinfo = _read_transcript_info(Path(transcript_raw))

    if tinfo["is_handoff_agent"]:
        return {}

    state = _load_state(resolved_state_path)
    active_convs = state.setdefault("active_conversations", {})
    if not isinstance(active_convs, dict):
        active_convs = {}
        state["active_conversations"] = active_convs

    # Prune stale conversation entries and record this conversation.
    for cid, meta in list(active_convs.items()):
        if not isinstance(meta, dict) or now_epoch - float(meta.get("seen_at", 0.0)) > ACTIVE_CONV_WINDOW_SECS:
            active_convs.pop(cid, None)

    is_coordinator = bool(tinfo["is_coordinator_hint"])
    is_worker = bool(tinfo["is_worker_hint"]) and not is_coordinator
    if not is_coordinator and not is_worker:
        # If another active conversation in this repo is a coordinator, treat this one as a worker.
        if any(
            cid != conv_id and isinstance(m, dict) and m.get("role") == "coordinator"
            for cid, m in active_convs.items()
        ):
            is_worker = True

    role = "coordinator" if is_coordinator else ("worker" if is_worker else "single")
    active_convs[conv_id] = {"seen_at": now_epoch, "role": role}

    is_swarm = (
        is_coordinator
        or is_worker
        or len(active_convs) >= 2
        or any(isinstance(m, dict) and m.get("role") in ("coordinator", "worker") for m in active_convs.values())
    )

    windows = state.setdefault("windows", {})
    if not isinstance(windows, dict):
        windows = {}
        state["windows"] = windows

    latest_quota = tinfo["latest_quota"]
    if latest_quota is not None:
        q_model, q_pct, q_reset_iso = latest_quota
        reset_dt = _parse_iso_utc(q_reset_iso)
        if reset_dt is not None and now < reset_dt:
            win = windows.setdefault(
                q_reset_iso,
                {
                    "model": q_model,
                    "lowest_pct": q_pct,
                    "updated_at": now_epoch,
                    "triggered_at": None,
                    "notified": {},
                    "reported_handoff": False,
                },
            )
            win["model"] = q_model
            win["lowest_pct"] = min(int(win.get("lowest_pct", q_pct)), q_pct)
            win["updated_at"] = now_epoch

    reset_iso, win = _pick_active_window(windows, now)
    _save_state(resolved_state_path, state)

    # PostToolUse only updates shared state; never modifies tool results.
    if event_name == "PostToolUse" or reset_iso is None or win is None:
        return {}

    single_warn = _env_int("AGY_QUOTA_SINGLE_WARN_PCT", DEFAULT_SINGLE_WARN_PCT)
    swarm_warn = _env_int("AGY_QUOTA_SWARM_WARN_PCT", DEFAULT_SWARM_WARN_PCT)
    hard_stop = _env_int("AGY_QUOTA_HARD_STOP_PCT", DEFAULT_HARD_STOP_PCT)
    warn_pct = swarm_warn if is_swarm else single_warn

    pct = int(win.get("lowest_pct", 100))
    quota_model = str(win.get("model") or model_name or "model")
    if pct > warn_pct:
        return {}

    if win.get("triggered_at") is None:
        win["triggered_at"] = now_epoch

    triggered_at = float(win["triggered_at"])
    notified = win.setdefault("notified", {})
    if not isinstance(notified, dict):
        notified = {}
        win["notified"] = notified

    handoff_dir = repo_root / "documentations" / "gemini"
    saved_handoff = _find_recent_handoff(handoff_dir, triggered_at)

    # 1) Non-handoff swarm workers: ZERO-TOKEN instant hard-terminate by default!
    #    Only allow AT MOST ONE worker across the entire workspace to send a single
    #    1-line `@coordinator [quota-pause]` wakeup if the coordinator hasn't been
    #    notified yet (prevents N parallel workers from burning 10-13% quota posting).
    if is_worker:
        wake_poster = win.get("wake_poster_conv_id")
        coord_already_notified = bool(win.get("coordinator_notified"))
        if saved_handoff is not None or coord_already_notified or wake_poster is not None or notified.get(conv_id):
            _save_state(resolved_state_path, state)
            return {
                "injectSteps": [
                    {
                        "errorMessage": {
                            "userMessage": (
                                f"Quota guard immediately paused worker ({pct}% remaining on {quota_model}, "
                                f"resets {reset_iso}) with zero extra LLM calls. Waiting cleanly until reset."
                            )
                        }
                    }
                ],
                "terminationBehavior": "terminate",
            }
        win["wake_poster_conv_id"] = conv_id
        notified[conv_id] = now_epoch
        _save_state(resolved_state_path, state)
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": (
                            f"[QUOTA_BRAKE_STOP_NOW] Shared workspace quota reached {pct}% on {quota_model} "
                            f"(threshold {warn_pct}%, resets {reset_iso}).\n"
                            "- You are the SINGLE designated wakeup ping (all other workers are paused with 0 tokens).\n"
                            "- STOP all work immediately: do NOT run commands, edit files, or summarize other workers.\n"
                            "- Post ONE 1-line `post_message`: `@coordinator [quota-pause] Quota hit "
                            f"{pct}% (resets {reset_iso}); triggering handoff.` and call `swarm_wait` immediately."
                        )
                    }
                }
            ]
        }

    # Mark coordinator/single-agent aware so no worker ever spends a wakeup turn after this.
    win["coordinator_notified"] = True

    # 2) Coordinator or single-agent: if fresh handoff file already exists on disk:
    if saved_handoff is not None:
        if win.get("reported_handoff") or pct <= hard_stop:
            _save_state(resolved_state_path, state)
            return {
                "injectSteps": [
                    {
                        "errorMessage": {
                            "userMessage": (
                                f"Quota for {quota_model} reached {pct}% (resets {reset_iso}). "
                                f"Handoff is saved at {saved_handoff.as_posix()}. "
                                "Pausing cleanly until limits reset."
                            )
                        }
                    }
                ],
                "terminationBehavior": "terminate",
            }
        # Give coordinator/single-agent one final turn to tell the user the exact handoff path and stop.
        win["reported_handoff"] = True
        _save_state(resolved_state_path, state)
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": (
                            f"[QUOTA_HANDOFF_COMPLETE] Handoff saved at `{saved_handoff.as_posix()}` "
                            f"({pct}% remaining on {quota_model}, resets {reset_iso}). "
                            "Report the handoff path to the user concisely and end your turn immediately "
                            "(do NOT start new work or call tools)."
                        )
                    }
                }
            ]
        }

    # 3) Coordinator or single-agent: no handoff file yet -> trigger once (or re-remind at <= hard_stop).
    already_notified = bool(notified.get(conv_id))
    if already_notified and pct > hard_stop:
        _save_state(resolved_state_path, state)
        return {}

    notified[conv_id] = now_epoch
    _save_state(resolved_state_path, state)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suggested = f"documentations/gemini/{stamp}_<topic>-handoff.md"
    urgency = (
        f"CRITICAL ({pct}% remaining, no handoff saved yet)"
        if pct <= hard_stop
        else f"LOW QUOTA ({pct}% remaining; threshold {warn_pct}%)"
    )

    if is_coordinator or is_swarm:
        action_line = (
            "- Immediately spawn a handoff worker on `gemini-4-hydrogen-xhigh` "
            f'(`swarm{{action:"add", name:"handoff", model:"gemini-4-hydrogen-xhigh", fork:"coordinator"}}`, '
            f"include `{HANDOFF_MARKER}` in its brief) to write a complete structured handoff at `{suggested}` "
            "(completed work, changed files, verified results/benchmarks, active swarm/task state, exact next steps). "
            "Wait for `handoff` to finish, tell the user the exact handoff file path, and pause cleanly until reset."
        )
    else:
        action_line = (
            f"- Immediately write (or delegate with `{HANDOFF_MARKER}`) a complete structured handoff at `{suggested}` "
            "(completed work, changed files, verified results/benchmarks, exact next steps), report the path to the "
            "user, and pause cleanly until reset."
        )

    msg = (
        f"[QUOTA_HANDOFF_REQUIRED] {urgency} on {quota_model} (resets at {reset_iso}).\n"
        "- Do NOT switch models (for yourself or swarm workers) and do NOT start new work.\n"
        f"{action_line}"
    )
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": msg,
                }
            }
        ]
    }


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        out = evaluate_hook(payload)
    except Exception:
        out = {}
    sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
