import re
from collections import Counter
from datasets import load_dataset

ds = load_dataset('Lux1997/Tool-REX-Tools')

# 按 prefix 统计各 split
for split in ['code', 'web', 'customized']:
    prefixes = Counter()
    for row in ds[split]:
        prefix = re.sub(r'\d+$', '', row['id'])
        prefixes[prefix] += 1
    print(f'=== {split} ({len(ds[split])} tools) ===')
    for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
        print(f'  {p}: {c}')
    print()

# 总计
all_prefixes = Counter()
for split in ds:
    for row in ds[split]:
        prefix = re.sub(r'\d+$', '', row['id'])
        all_prefixes[prefix] += 1
print(f'=== Total ({sum(all_prefixes.values())} tools) ===')
for p, c in sorted(all_prefixes.items(), key=lambda x: -x[1]):
    print(f'  {p}: {c}')