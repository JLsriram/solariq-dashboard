#!/usr/bin/env python3
"""
Solar Performance Agent - Easy Runner
=====================================

Just run: python run.py

No API keys needed for the basic agent!
"""

import sys
import os
from pathlib import Path

# Add src to path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir / "src"))

# Now import
from agent import SimpleAgent

def main():
    print("=" * 60)
    print("☀️  Solar Performance Agent")
    print("=" * 60)
    print("\nLoading data...")
    
    agent = SimpleAgent()
    
    print("\n✓ Ready! Type your questions (or 'quit' to exit)")
    print("\nExample queries:")
    print("  • portfolio summary")
    print("  • show underperformers in Texas")
    print("  • diagnose plant 64233")
    print("  • benchmark for California")
    print()
    
    while True:
        try:
            query = input("You: ").strip()
            if not query:
                continue
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            response = agent.query(query)
            print(f"\nAgent:\n{response}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
