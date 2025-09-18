def prompt_generation(prompt):
    return [
    ("system", "You are a helpful assistant."),
    ("human", prompt),
]

def save_prompt(location: str, content:str) -> None:
    """Saves the prompt to a filelocation."""
    with open(location, 'w+') as prompt_file:
      prompt_file.write(content)