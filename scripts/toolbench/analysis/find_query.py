import json
import argparse


def main():
    parser = argparse.ArgumentParser(description="Find a query record by query_id")
    parser.add_argument("--json_path", type=str, required=True, help="Path to the JSON file")
    parser.add_argument("--query_id", type=int, required=True, help="The query_id to search for")
    args = parser.parse_args()

    with open(args.json_path, "r") as f:
        data = json.load(f)

    for item in data:
        if item.get("query_id") == args.query_id:
            print(json.dumps(item, indent=2, ensure_ascii=False))
            return

    print(f"query_id {args.query_id} not found")


if __name__ == "__main__":
    main()
