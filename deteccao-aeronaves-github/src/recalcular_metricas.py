"""Recalcula métricas dos JSON reais, sem baixar imagens nem instalar dependências."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "resultados" / "baseline"


def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = lambda x: max(0, x[2]-x[0])*max(0, x[3]-x[1])
    union = area(a)+area(b)-inter
    return inter/union if union else 0.0


def summarize(payload, gt):
    rows = payload["rows"]
    ids = [r["image_id"] for r in rows]
    if len(ids) != len(gt) or set(ids) != set(gt) or len(ids) != len(set(ids)):
        raise ValueError(f"IDs de teste incompatíveis: {payload['method']}")
    tp = fp = fn = 0
    overlaps, times = [], []
    for r in rows:
        box = gt[r["image_id"]]
        if list(r["bbox"]) != box:
            raise ValueError(f"Anotação incompatível: {r['image_id']}")
        pred = r["predictions"]
        if any(len(d) != 5 or not all(math.isfinite(x) for x in d) or d[2]<=d[0] or d[3]<=d[1] for d in pred):
            raise ValueError(f"Predição inválida: {r['image_id']}")
        best = max((iou(d, box) for d in pred), default=0.0)
        hit = int(best >= 0.5)
        tp += hit; fp += len(pred)-hit; fn += 1-hit
        overlaps.append(best)
        elapsed = float(r["seconds"])
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Tempo inválido")
        times.append(elapsed)
    p = tp/(tp+fp) if tp+fp else 0.0
    rec = tp/(tp+fn) if tp+fn else 0.0
    return {"Método":payload["method"], "Dispositivo":payload["device"], "Imagens":len(rows),
            "TP":tp, "FP":fp, "FN":fn, "Precision":p, "Recall":rec,
            "F1":2*p*rec/(p+rec) if p+rec else 0.0,
            "IoU melhor médio":sum(overlaps)/len(rows),
            "ms/imagem":1000*sum(times)/len(rows),
            "FPS":len(rows)/sum(times) if sum(times)>0 else float("nan")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsons", nargs="*", type=Path, help="JSON de detecções; padrão: os quatro da referência")
    parser.add_argument("--output", type=Path, help="CSV de saída opcional")
    args = parser.parse_args()
    files = args.jsons or [BASE / (name+".json") for name in ("HOG", "SIFT", "YOLO_COCO", "YOLO_COCO_CPU")]
    gt = {r["image_id"]:r["bbox"] for r in json.loads((BASE/"manifest.json").read_text(encoding="utf-8"))["splits"]["test"]}
    result = [summarize(json.loads(path.read_text(encoding="utf-8")), gt) for path in files]
    for row in result:
        print(f"{row['Método']:16} TP={row['TP']:2} FP={row['FP']:4} FN={row['FN']:2} "
              f"P={row['Precision']:.4f} R={row['Recall']:.4f} F1={row['F1']:.4f} "
              f"IoU={row['IoU melhor médio']:.4f} ms/imagem={row['ms/imagem']:.2f}")
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]))
            writer.writeheader(); writer.writerows(result)
        print("CSV:", args.output)

if __name__ == "__main__":
    main()
