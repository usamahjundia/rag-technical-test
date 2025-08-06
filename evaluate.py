from dspy import Example

def read_and_load_examples(example_dir: str) -> list[Example]:
    with open(example_dir, "r") as f:
        lines = f.read().splitlines()
    examples = []
    last_q = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        text = line[3:]
        if line.startswith("Q"):
            last_q = text
        elif line.startswith("A"):
            if last_q is None:
                raise ValueError(f"No Question for answer {text}")
            examples.append(
                Example(question=last_q, answer=text).with_inputs("question")
            )
            last_q = None
    return examples

def evaluate_rag
        
        