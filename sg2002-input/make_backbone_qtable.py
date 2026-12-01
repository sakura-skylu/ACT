import argparse
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("top_mlir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scope", default="/backbone/")
    args = parser.parse_args()
    if not args.scope.startswith("/backbone/"):
        parser.error("INT8 scope must be within the visual backbone")
    text = args.top_mlir.read_text(encoding="utf-8")
    locations = dict(re.findall(r'^#(loc\d+) = loc\("([^"]+)"\)', text, re.M))
    operators = {}
    for line in text.splitlines():
        match = re.search(r'"top\.(\w+)"\(.* loc\(#(loc\d+)\)$', line)
        if match and match[1] not in {"Input", "Weight", "None"}:
            name = locations.get(match[2])
            if name:
                operators[name] = name.startswith(args.scope)
            else:
                raise ValueError(f"Unresolved TOP operation: {line}")
    backbone = sum(operators.values())
    if not backbone or not len(operators) > backbone:
        raise ValueError("Expected named backbone and non-backbone operations")
    entries = [f"{name} BF16\n" for name, in_backbone in operators.items() if not in_backbone]
    args.output.write_text(f"# Global INT8. Force operations outside {args.scope} to BF16.\n"
                           + "".join(entries), encoding="utf-8")
    print(f"{backbone} backbone operations eligible for INT8, {len(entries)} BF16 overrides")


if __name__ == "__main__":
    main()
