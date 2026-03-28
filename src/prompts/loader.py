import os

def load_prompt(template_name: str) -> str:
    """Load a prompt template from the prompts directory."""
    prompt_path = os.path.join(os.path.dirname(__file__), f"{template_name}.txt")

    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt template '{template_name}' not found at {prompt_path}")
    
    with open(prompt_path, "r", encoding="utf-8") as file:
        return file.read()