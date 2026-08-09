import os

RESUMES_PATH = 'data/resumes'

print("=" * 50)
print("DATASET EXPLORATION")
print("=" * 50)

total = 0
category_counts = {}

for category in sorted(os.listdir(RESUMES_PATH)):
    category_path = os.path.join(RESUMES_PATH, category)

    if os.path.isdir(category_path):
        pdfs = [f for f in os.listdir(category_path) if f.endswith('.pdf')]
        count = len(pdfs)
        category_counts[category] = count
        total += count
        print(f"{category:<30} {count} resumes")

print("-" * 50)
print(f"{'TOTAL':<30} {total} resumes")
print()

it_count = category_counts.get('INFORMATION-TECHNOLOGY', 0)
eng_count = category_counts.get('ENGINEERING', 0)
print(f"IT resumes:          {it_count}")
print(f"Engineering resumes: {eng_count}")
print(f"Combined total:      {it_count + eng_count}")