import os
import re
import sys
from openai import OpenAI
from dotenv import load_dotenv
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown

console = Console()
load_dotenv()

client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.getenv("GEMINI_API_KEY"),
)

MODEL_NAME = "gemini-3.1-flash-lite"
# Store user inputs
user_inputs_history = []
MAX_USER_HISTORY = 5  # Keeps last 5 user inputs to prevent bloat

console.print(
    "[bold green]--- Google AI Studio Gemma Chat (Clean Single Response) ---[/bold green]"
)
console.print("Type 'exit' or 'quit' (or press Ctrl+C) to stop.\n")

while True:
    try:
        user_prompt = input("> ").strip()

        if not user_prompt:
            continue

        if user_prompt.lower() in ["exit", "quit"]:
            console.print("[yellow]Exiting chat. Goodbye![/yellow]")
            break

        # Maintain user input history with a sliding window
        user_inputs_history.append(user_prompt)
        if len(user_inputs_history) > MAX_USER_HISTORY:
            user_inputs_history.pop(0)

        # Build payload: explicit instructions to ONLY answer the LATEST query
        context_summary = "\n".join([f"- {inp}" for inp in user_inputs_history[:-1]])

        messages_history = [
            {
                "role": "system",
                "content": (
                    "You are a assistna. Provide direct, clean and as much less as possible. "
                    "Respond ONLY to the user's latest prompt. Do not re-answer previous questions."
                ),
            }
        ]

        # Add prior user queries as context reference if they exist
        if context_summary:
            messages_history.append(
                {
                    "role": "system",
                    "content": f"Prior topics/questions from user for context:\n{context_summary}",
                }
            )

        # Add current user prompt
        messages_history.append({"role": "user", "content": user_prompt})

        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages_history,
            stream=True,
        )

        full_raw_response = ""

        # Live stream formatted markdown for ONLY the active turn
        with Live(
            Markdown(""),
            console=console,
            refresh_per_second=12,
            vertical_overflow="visible",
        ) as live:
            for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    full_raw_response += content

                # Clean thinking blocks dynamically
                clean_text = re.sub(
                    r"<thought>.*?</thought>", "", full_raw_response, flags=re.DOTALL
                )
                clean_text = re.sub(
                    r"<thought>.*$", "", clean_text, flags=re.DOTALL
                ).strip()

                if clean_text:
                    live.update(Markdown(clean_text))

        console.print()  # Add space between responses

    except KeyboardInterrupt:
        console.print("\n[yellow]Exiting chat. Goodbye![/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}\n")
