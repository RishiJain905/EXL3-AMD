import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

HOOK_PATH = Path(__file__).resolve().parents[1] / ".agents" / "hooks" / "quota_handoff_guard.py"


def _load_hook_module():
    spec = importlib.util.spec_from_file_location("quota_handoff_guard", HOOK_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class QuotaHandoffHookTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load_hook_module()
        self.now = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
        self.future_iso = "2026-11-30T15:00:00Z"
        self.past_iso = "2026-11-30T11:00:00Z"

    def _write_transcript(self, path: Path, lines: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")

    def test_single_agent_threshold_and_reset_expiry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            state_path = Path(tmp) / "state.json"
            transcript = Path(tmp) / "conv-1" / ".system_generated" / "logs" / "transcript.jsonl"
            self._write_transcript(
                transcript,
                [
                    {
                        "type": "SYSTEM_MESSAGE",
                        "content": f"[quota] model gemini-4-neon-xhigh is low on quota (7% remaining, resets at {self.future_iso})",
                    }
                ],
            )
            payload = {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-1",
                "workspacePaths": [str(root)],
                "transcriptPath": str(transcript),
                "modelName": "gemini-4-neon-xhigh",
            }
            self.assertEqual(self.mod.evaluate_hook(payload, now_utc=self.now, state_path=state_path), {})

            self._write_transcript(
                transcript,
                [
                    {
                        "type": "SYSTEM_MESSAGE",
                        "content": f"[quota] model gemini-4-neon-xhigh is low on quota (3% remaining, resets at {self.past_iso})",
                    }
                ],
            )
            self.assertEqual(self.mod.evaluate_hook(payload, now_utc=self.now, state_path=state_path), {})

    def test_swarm_shared_state_freezes_workers_at_15pct_and_wakes_coordinator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            state_path = Path(tmp) / "state.json"

            # Coordinator brain folder has `.system_generated/swarm/`
            coord_sys = Path(tmp) / "coord-1" / ".system_generated"
            (coord_sys / "swarm").mkdir(parents=True)
            coord_tr = coord_sys / "logs" / "transcript.jsonl"
            self._write_transcript(coord_tr, [{"type": "USER", "content": "Run swarm"}])

            # Worker 1 observes 14% remaining (coordinator hasn't seen any quota line yet!)
            w1_tr = Path(tmp) / "worker-1" / ".system_generated" / "logs" / "transcript.jsonl"
            self._write_transcript(
                w1_tr,
                [
                    {"type": "USER", "content": "You are working on the swarm message board"},
                    {
                        "type": "SYSTEM_MESSAGE",
                        "content": f"[quota] model gemini-4-neon-xhigh is low on quota (14% remaining, resets at {self.future_iso})",
                    },
                ],
            )
            # Worker 2 hasn't even seen a quota line in its own transcript yet!
            w2_tr = Path(tmp) / "worker-2" / ".system_generated" / "logs" / "transcript.jsonl"
            self._write_transcript(w2_tr, [{"type": "USER", "content": "You are working on the swarm message board"}])

            # Register coordinator first
            coord_payload = {
                "hookEventName": "PreInvocation",
                "conversationId": "coord-1",
                "workspacePaths": [str(root)],
                "transcriptPath": str(coord_tr),
                "modelName": "gemini-4-neon-xhigh",
            }
            self.assertEqual(self.mod.evaluate_hook(coord_payload, now_utc=self.now, state_path=state_path), {})

            # Worker 1 hits PostToolUse with 14% -> records shared state silently
            w1_post = {
                "hookEventName": "PostToolUse",
                "conversationId": "worker-1",
                "workspacePaths": [str(root)],
                "transcriptPath": str(w1_tr),
                "modelName": "gemini-4-neon-xhigh",
            }
            self.assertEqual(self.mod.evaluate_hook(w1_post, now_utc=self.now, state_path=state_path), {})

            # Worker 2 enters PreInvocation -> gets the SINGLE designated 1-line wakeup turn!
            w2_pre = {
                "hookEventName": "PreInvocation",
                "conversationId": "worker-2",
                "workspacePaths": [str(root)],
                "transcriptPath": str(w2_tr),
                "modelName": "gemini-4-neon-xhigh",
            }
            brake = self.mod.evaluate_hook(w2_pre, now_utc=self.now, state_path=state_path)
            self.assertIn("[QUOTA_BRAKE_STOP_NOW]", brake["injectSteps"][0]["systemMessage"]["systemMessage"])
            self.assertIn("SINGLE designated wakeup ping", brake["injectSteps"][0]["systemMessage"]["systemMessage"])
            self.assertNotIn("terminationBehavior", brake)

            # Worker 1 (another worker) enters PreInvocation -> IMMEDIATELY HARD TERMINATED (0 extra LLM calls)!
            w1_pre = {
                "hookEventName": "PreInvocation",
                "conversationId": "worker-1",
                "workspacePaths": [str(root)],
                "transcriptPath": str(w1_tr),
                "modelName": "gemini-4-neon-xhigh",
            }
            w1_stop = self.mod.evaluate_hook(w1_pre, now_utc=self.now, state_path=state_path)
            self.assertEqual(w1_stop.get("terminationBehavior"), "terminate")

            # If Worker 2 tries a 2nd turn instead of parking -> HARD TERMINATE!
            hard_stop = self.mod.evaluate_hook(w2_pre, now_utc=self.now, state_path=state_path)
            self.assertEqual(hard_stop.get("terminationBehavior"), "terminate")

            # Coordinator wakes up (even with NO quota line in coordinator transcript) -> gets [QUOTA_HANDOFF_REQUIRED]!
            coord_trigger = self.mod.evaluate_hook(coord_payload, now_utc=self.now, state_path=state_path)
            msg = coord_trigger["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("[QUOTA_HANDOFF_REQUIRED]", msg)
            self.assertIn("gemini-4-hydrogen-xhigh", msg)
            self.assertIn("documentations/gemini/", msg)

            # Handoff worker on gemini-4-hydrogen-xhigh is completely exempt!
            handoff_tr = Path(tmp) / "handoff-1" / ".system_generated" / "logs" / "transcript.jsonl"
            self._write_transcript(handoff_tr, [{"type": "USER", "content": "[QUOTA_HANDOFF_AGENT] write handoff"}])
            handoff_payload = {
                "hookEventName": "PreInvocation",
                "conversationId": "handoff-1",
                "workspacePaths": [str(root)],
                "transcriptPath": str(handoff_tr),
                "modelName": "gemini-4-hydrogen-xhigh",
            }
            self.assertEqual(self.mod.evaluate_hook(handoff_payload, now_utc=self.now, state_path=state_path), {})

            # Handoff worker saves timestamped handoff in documentations/gemini/
            handoff_dir = root / "documentations" / "gemini"
            handoff_dir.mkdir(parents=True, exist_ok=True)
            handoff_file = handoff_dir / "2026-11-30_12-00-05_inkling2-opt-v3-handoff.md"
            handoff_file.write_text("# Handoff\n", encoding="utf-8")

            # Coordinator gets one final turn to report handoff path, then subsequent turns terminate cleanly!
            report_turn = self.mod.evaluate_hook(coord_payload, now_utc=self.now, state_path=state_path)
            self.assertIn("[QUOTA_HANDOFF_COMPLETE]", report_turn["injectSteps"][0]["systemMessage"]["systemMessage"])
            self.assertNotIn("terminationBehavior", report_turn)

            final_stop = self.mod.evaluate_hook(coord_payload, now_utc=self.now, state_path=state_path)
            self.assertEqual(final_stop.get("terminationBehavior"), "terminate")
            self.assertIn("2026-11-30_12-00-05_inkling2-opt-v3-handoff.md", final_stop["injectSteps"][0]["errorMessage"]["userMessage"])

    def test_cli_entrypoint_handles_stdin_stdout_json(self):
        proc = subprocess.run(
            [sys.executable, str(HOOK_PATH)],
            input=json.dumps({"modelName": "gemini-4-neon-xhigh"}),
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout), {})


if __name__ == "__main__":
    unittest.main()
