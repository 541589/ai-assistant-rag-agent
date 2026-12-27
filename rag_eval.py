from rag_service import retrieve_with_details
import json


def evaluate_retrieval(expected, retrieved):
    if not isinstance(expected, list) or not isinstance(retrieved, list):
        raise TypeError("参数必须是列表")

    expecteds = set(expected)
    retrieveds = set(retrieved)

    correct = expecteds & retrieveds
    missing = expecteds - retrieveds
    irrelevant = retrieveds - expecteds

    if not expecteds:
        raise ValueError("人工标注数据不能为空")

    recall = len(correct) / len(expecteds)

    precision = (
        len(correct) / len(retrieveds)
        if retrieveds else 0.0
    )

    return {
        "correct": sorted(correct),
        "missing": sorted(missing),
        "irrelevant": sorted(irrelevant),
        "recall": recall,
        "precision": precision
    }


# 读取评测数据集
with open("rag_eval_dataset.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)


# 设置需要测试的参数
top_ks = [3, 6, 9]
thresholds = [0.15, 0.35, 0.52, 0.55, 0.60]


for top_k in top_ks:

    for threshold in thresholds:

        recalls = []
        precisions = []
        missed_count = 0

        for case in dataset["cases"]:

            question = case["question"]
            expected = case["expected_chunk_indices"]

            retrieved = []

            result = retrieve_with_details(
                question,
                top_k=top_k,
                similarity_threshold=threshold
            )

            for x in result:

                chunk_index = x.get("chunk_index")

                if chunk_index is not None:
                    retrieved.append(chunk_index)

            metrics = evaluate_retrieval(
                expected=expected,
                retrieved=retrieved
            )

            recalls.append(metrics["recall"])
            precisions.append(metrics["precision"])

            if metrics["recall"] == 0:
                missed_count += 1

        avg_recall = sum(recalls) / len(recalls)
        avg_precision = sum(precisions) / len(precisions)

        print(f"TOP_K：{top_k}")
        print(f"相似度阈值：{threshold}")
        print(f"平均召回率：{avg_recall:.2%}")
        print(f"平均精确率：{avg_precision:.2%}")
        print(f"未命中题数：{missed_count}")
        print("-" * 40)