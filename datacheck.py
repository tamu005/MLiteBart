import json
import os
from collections import defaultdict


def check_jsonl_file(file_path, sample_lines=3):
    """
    检查 JSONL 文件并返回统计信息
    :param file_path: 文件路径
    :param sample_lines: 随机预览行数
    :return: 字典形式的检查结果
    """
    result = {
        "file_exists": False,
        "valid_jsonl": False,
        "total_lines": 0,
        "field_counts": defaultdict(int),
        "sample_data": []
    }

    # 1. 检查文件是否存在
    if not os.path.exists(file_path):
        return result

    result["file_exists"] = True

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            result["total_lines"] = len(lines)

            # 2. 随机抽取样本并验证格式
            import random
            sample_indices = random.sample(range(len(lines)), min(sample_lines, len(lines)))

            for i, line in enumerate(lines):
                try:
                    data = json.loads(line.strip())

                    # 3. 字段统计（仅首次遍历所有字段）
                    if i == 0:
                        for key in data.keys():
                            result["field_counts"][key] = 0

                    for key in data.keys():
                        result["field_counts"][key] += 1

                    # 4. 保存样本数据
                    if i in sample_indices:
                        result["sample_data"].append(data)

                except json.JSONDecodeError:
                    result["valid_jsonl"] = False
                    return result

            result["valid_jsonl"] = True

    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")

    return result


# 要检查的文件路径列表
file_paths = [
    r"D:\mBART-50\plusdata\dev.jsonl",
    r"D:\mBART-50\plusdata\test.jsonl",
    r"D:\mBART-50\plusdata\train.jsonl"
]

# 执行检查并打印结果
for path in file_paths:
    print(f"\nChecking file: {os.path.basename(path)}")
    report = check_jsonl_file(path)

    print(f"1. 文件存在: {'是' if report['file_exists'] else '否'}")
    print(f"2. 有效JSONL格式: {'是' if report['valid_jsonl'] else '否'}")
    print(f"3. 总行数: {report['total_lines']}")

    if report['valid_jsonl']:
        print("4. 字段分布:")
        for field, count in report['field_counts'].items():
            print(f"   - {field}: {count}/{report['total_lines']} ({(count / report['total_lines']) * 100:.1f}%)")

        print("\5. 随机样本预览:")
        for i, sample in enumerate(report['sample_data'], 1):
            print(f"   [样本{i}] {json.dumps(sample, ensure_ascii=False, indent=2)}")