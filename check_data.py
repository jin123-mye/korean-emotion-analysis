import json
import os

def find_first_json(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith('.json'):
                return os.path.join(dirpath, f)
    return None

path = "046.공감형 대화/01-1.정식개방데이터/Training/02.라벨링데이터"
json_path = find_first_json(path)

with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print("=== info ===")
print(json.dumps(data['info'], ensure_ascii=False, indent=2))

print("\n=== utterances 첫 3개 ===")
for item in data['utterances'][:3]:
    print(json.dumps(item, ensure_ascii=False, indent=2))