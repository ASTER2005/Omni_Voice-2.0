import sys
import os

# Ensure the Brain package is discoverable
sys.path.append("c:/AI_Automation")

from Brain import MemorySystem, IntelligenceCore, SecurityLayer

def test_brain_baseline():
    print("--- Initializing Brain Baseline ---")
    
    # 1. Initialize Memory
    memory = MemorySystem()
    print("Memory System Online.")
    
    # 2. Initialize Intelligence Core
    core = IntelligenceCore(memory)
    print("Intelligence Core Online.")
    
    # 3. Initialize Security Layer
    security = SecurityLayer()
    print("Security Layer Online.")
    
    speaker = "Ankan"
    command = "What is your status?"
    
    print(f"\nProcessing command for {speaker}: '{command}'")
    
    # Simple Security Check
    if security.validate_action(speaker, "query_brain"):
        response = core.process_command(speaker, command)
        print(f"Brain Response: {response}")
    else:
        print("Access Denied by Security Layer.")

    # Check Memory Persistence
    print("\nVerifying Memory Context:")
    print(memory.get_context())

if __name__ == "__main__":
    test_brain_baseline()
