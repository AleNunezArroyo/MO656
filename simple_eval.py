import torch
import ijson
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =====================================================================
# CONFIG
# =====================================================================
MODEL_PATH = "models/bert-base-uncased.pth"
TOKENIZER_NAME = "bert-base-uncased"
DATASET_PATH = "evaluation_dataset_complete.json"
LOG_PATH = "evaluation_perturbed.log"

# =====================================================================
# EVALUACIÓN
# =====================================================================
def evaluate_original_claims():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(TOKENIZER_NAME, num_labels=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.to(device)
    model.eval()

    total = correct = TP = FP = TN = FN = 0
    item_counter = 0

    with open(LOG_PATH, "w", encoding="utf-8") as flog, open(DATASET_PATH, "r", encoding="utf-8") as f:
        for item in ijson.items(f, "item"):
            claim_text = item.get("perturbed_claim", "") or ""
            evidence = " ".join([f"[{s},{r},{o}]" for s, r, o in item.get("perturbed_evidence", [])])
            label = 1 if item.get("perturbed_label", "") == "SUPPORTED" else 0

            inputs = tokenizer(f"{claim_text} | {evidence}", return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.inference_mode():
                pred = torch.argmax(model(**inputs).logits, dim=-1).item()

            item_counter += 1
            total += 1
            correct += int(pred == label)

            # Contadores TP, FP, TN, FN
            if label == 1 and pred == 1: TP += 1
            elif label == 0 and pred == 1: FP += 1
            elif label == 0 and pred == 0: TN += 1
            elif label == 1 and pred == 0: FN += 1

            # Guardar inmediatamente
            flog.write(f"{item_counter}: pred={pred}, label={label}\n")
            flog.flush()  

            # Liberar memoria
            del inputs, pred
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if item_counter % 100 == 0:
                print(f"Procesados {item_counter} items...")

    print("\n=== RESULTADOS FINALES ===")
    print(f"Total items evaluados: {total}")
    print(f"Log guardado en: {LOG_PATH}")


if __name__ == "__main__":
    evaluate_original_claims()