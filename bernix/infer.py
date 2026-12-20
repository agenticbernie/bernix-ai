import argparse
import json
from pathlib import Path


def generate(directory, prompt):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from peft import PeftModel

    torch.set_num_threads(1)
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(directory)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        manifest["base_model"], revision=manifest["base_revision"]
    )
    model = PeftModel.from_pretrained(base, directory).eval()
    with torch.inference_mode():
        tokens = model.generate(
            **tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128),
            max_new_tokens=64,
            do_sample=False,
        )
    return tokenizer.decode(tokens[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Ensure training/inference children cannot outlive the API process on Linux.
    import ctypes, os, signal

    parent = int(os.environ.get("BERNIX_PARENT_PID", os.getppid()))
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    if os.getppid() != parent:
        raise SystemExit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter")
    parser.add_argument("input")
    args = parser.parse_args()
    output = generate(args.adapter, args.input)
    print(json.dumps({"input": args.input, "output": output}))
