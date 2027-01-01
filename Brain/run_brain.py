"""
Brain/run_brain.py
Non-invasive bridge connecting C:/AI_Automation/Brain to C:/AI_Automation/Omni_Voice.

Modes:
  python Brain/run_brain.py --text   -> Interactive CLI chat mode (no mic needed)
  python Brain/run_brain.py          -> Live OmniVoice V2 pipeline with Brain on_command
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Brain import IntelligenceCore


def build_brain() -> IntelligenceCore:
    return IntelligenceCore()


def run_text_mode(speaker_id: str = "Ankan") -> None:
    core = build_brain()
    print("=" * 55)
    print(f"  Omni_Voice Brain (Text Mode) | Speaker: {speaker_id}")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 55)
    while True:
        try:
            text = input(f"\n[{speaker_id}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Brain Text Mode.")
            break
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        reply = core.process_command(speaker_id, text)
        print(f"[Brain]> {reply}")


def run_voice_mode(skip_wake_word: bool = False) -> None:
    from Omni_Voice.pipeline.orchestrator_v2 import OmniVoicePipelineV2

    core = build_brain()
    pipe = OmniVoicePipelineV2(
        cfg_path=str(ROOT_DIR / "Omni_Voice" / "pipeline" / "config.yaml"),
        on_command=core.process_command,
        skip_wake_word=skip_wake_word,
    )
    pipe.run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Omni_Voice Brain Runner")
    parser.add_argument("--text", action="store_true", help="Run in interactive text CLI mode")
    parser.add_argument("--speaker", default="Ankan", help="Speaker ID for text mode")
    parser.add_argument("--skip-wake-word", action="store_true", help="Bypass wake word in voice mode")
    args = parser.parse_args()

    if args.text:
        run_text_mode(speaker_id=args.speaker)
    else:
        run_voice_mode(skip_wake_word=args.skip_wake_word)


if __name__ == "__main__":
    main()
